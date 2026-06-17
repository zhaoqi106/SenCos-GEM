#!/usr/bin/python
#-*-coding:utf-8-*- 
#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Finetune:to do some downstream task
"""

# ---- make project root importable ----
import sys
import pathlib
# Ascend directories until we find the repository root containing 'pahelix'
_repo_path = pathlib.Path(__file__).resolve()
for _ in range(6):  # safety stop at 6 levels up
    if (_repo_path / 'pahelix').exists():
        if str(_repo_path) not in sys.path:
            sys.path.insert(0, str(_repo_path))
        break
    _repo_path = _repo_path.parent
# Freeze discovered project root (directory containing 'pahelix')
PROJECT_ROOT = _repo_path
# --------------------------------------

import os
from os.path import join, exists, basename
import argparse
import numpy as np
import time  # add timing for per-epoch measurement
from multiprocessing import Pool
import multiprocessing as mp

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Sampler
try:
    # Optional dependency; not required for GeoGNN finetuning.
    from mamba_ssm.modules.mamba2 import Mamba2  # noqa: F401
except Exception:
    Mamba2 = None  # noqa: N816

from pahelix.model_zoo.gem_model import GeoGNNModel
from pahelix.utils import load_json_config
from pahelix.datasets.inmemory_dataset import InMemoryDataset

from src.model_graphfilmsenet import DownstreamGraphFiLMSENETModel
from src.featurizer import DownstreamTransformFn, DownstreamCollateFn
from src.utils import get_dataset, create_splitter, get_downstream_task_names, get_dataset_stat, \
        calc_rocauc_score, calc_rmse, calc_mae, exempt_parameters

try:
    # Optional: nice progress bars for preprocessing.
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

# ------------------------ CUDA device -------------------------
# Use GPU if available; otherwise fall back to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --------------------------------------------------------------

def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _dist_is_initialized() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _dist_is_initialized() else 1


def _is_main_process() -> bool:
    return _get_rank() == 0


def _log(*args, **kwargs):
    """Print only on rank0 in distributed runs."""
    if _is_main_process():
        print(*args, **kwargs)


class _DistributedEvalSampler(Sampler):
    """
    Distributed sampler without padding/repetition.
    Indices are partitioned as: rank, rank+world_size, ...
    """
    def __init__(self, dataset, num_replicas=None, rank=None):
        self.dataset = dataset
        self.num_replicas = int(num_replicas) if num_replicas is not None else _get_world_size()
        self.rank = int(rank) if rank is not None else _get_rank()

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        n = len(self.dataset)
        if self.rank >= n:
            return 0
        # count of numbers in [rank, n) with step = num_replicas
        return 1 + (n - 1 - self.rank) // self.num_replicas


def _init_distributed_from_env(args):
    """
    Initialize torch.distributed when launched by torchrun.
    Sets global `device` to the correct per-process GPU.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        return

    # torchrun provides RANK/WORLD_SIZE/LOCAL_RANK and MASTER_ADDR/MASTER_PORT.
    backend = getattr(args, "dist_backend", "") or ("nccl" if torch.cuda.is_available() else "gloo")
    init_method = getattr(args, "dist_url", "env://")
    dist.init_process_group(backend=backend, init_method=init_method)

    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    args.local_rank = int(os.environ.get("LOCAL_RANK", str(getattr(args, "local_rank", 0))))

    global device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
    else:
        device = torch.device("cpu")


def _maybe_autofill_paths(args):
    """
    Convenience: if user only sets --dataset_name, auto-fill --data_path and --cached_data_path.
    - data_path: <PROJECT_ROOT>/data/chemrl_datasets/<dataset_name> (if exists)
    - cached_data_path: <PROJECT_ROOT>/work/cached_<dataset_name>
    Disable with --no_auto_paths.
    """
    if bool(getattr(args, "no_auto_paths", False)):
        return

    ds = str(getattr(args, "dataset_name", "") or "")
    if not ds:
        return

    # Only auto-change when user is effectively using the built-in defaults.
    default_data_path = "data/chemrl_datasets/qm9"
    default_cached_path = "work/cached_qm9"

    # data_path: only override if not provided or left at default for a different dataset
    if (not getattr(args, "data_path", None)) or (args.data_path == default_data_path and ds != "qm9"):
        cand = (PROJECT_ROOT / "data" / "chemrl_datasets" / ds).resolve()
        if cand.exists():
            if getattr(args, "data_path", None) != str(cand):
                _log(f"[paths] auto --data_path -> {cand}")
            args.data_path = str(cand)

    # cached_data_path: override if not provided or left at default for a different dataset
    if (getattr(args, "cached_data_path", None) in (None, "")) or (args.cached_data_path == default_cached_path and ds != "qm9"):
        cand = (PROJECT_ROOT / "work" / f"cached_{ds}").resolve()
        if getattr(args, "cached_data_path", None) != str(cand):
            _log(f"[paths] auto --cached_data_path -> {cand}")
        args.cached_data_path = str(cand)


# ------------------------ Preprocess (multiprocess) ------------------------
_WORKER_TRANSFORM_FN = None


def _init_transform_worker(is_inference: bool = False):
    """Initializer for multiprocessing Pool: create a transform_fn per worker."""
    global _WORKER_TRANSFORM_FN
    _WORKER_TRANSFORM_FN = DownstreamTransformFn(is_inference=is_inference)


def _transform_worker(raw_data):
    """Apply DownstreamTransformFn in a worker process; return None on failures."""
    try:
        return _WORKER_TRANSFORM_FN(raw_data)
    except Exception:
        return None


def _transform_worker_indexed(args_tuple):
    """Worker wrapper that preserves input order.

    Args:
        args_tuple: (idx:int, raw_data:dict)
    Returns:
        (idx:int, out:dict|None)
    """
    idx, raw_data = args_tuple
    try:
        return idx, _WORKER_TRANSFORM_FN(raw_data)
    except Exception:
        return idx, None


def _preprocess_dataset_inplace(dataset, *, num_workers: int = 0, chunksize: int = 128):
    """
    Apply DownstreamTransformFn over dataset.data_list.
    When num_workers > 0, uses multiprocessing to parallelize preprocessing.
    """
    n = len(dataset.data_list)
    _log(f"Applying transform_fn to {n} samples... (preprocess_num_workers={int(num_workers)})")

    # If the raw samples contain RDKit Mol objects, they are not picklable.
    # In that case we strip 'mol' to allow multiprocess preprocessing (smiles is enough).
    raw_list = dataset.data_list
    if int(num_workers) and int(num_workers) > 0:
        cleaned = []
        for d in raw_list:
            if isinstance(d, dict) and ("mol" in d):
                dd = dict(d)
                dd.pop("mol", None)
                cleaned.append(dd)
            else:
                cleaned.append(d)
        raw_list = cleaned

        ctx = mp.get_context("fork") if hasattr(mp, "get_context") else mp
        # Preserve the original sample order to make scaffold split reproducible.
        # (imap_unordered returns results in completion order, which is nondeterministic.)
        ordered = [None] * n
        with ctx.Pool(processes=int(num_workers), initializer=_init_transform_worker, initargs=(False,)) as p:
            # NOTE:
            # - imap is ordered; with chunksize>1 the main process may not receive ANY result
            #   until the *first chunk* finishes, making tqdm look stuck at 0%.
            # - imap_unordered streams finished samples sooner; we re-order by idx to keep determinism.
            show_bar = (tqdm is not None and _is_main_process())
            cs = max(1, int(chunksize))
            if show_bar and cs > 1:
                _log(f"[preprocess] chunksize={cs} can delay progress updates; using chunksize=1 for responsive tqdm")
                cs = 1
            it = p.imap_unordered(_transform_worker_indexed, enumerate(raw_list), chunksize=cs)
            if show_bar:
                it = tqdm(it, total=n, desc="preprocess", dynamic_ncols=True)
            for k, (idx, out) in enumerate(it, start=1):
                if out is not None:
                    ordered[int(idx)] = out
                if tqdm is None and (k % 1000 == 0):
                    _log(f"Processed {k}/{n} samples")
        new_data_list = [x for x in ordered if x is not None]
    else:
        transform_fn = DownstreamTransformFn()
        new_data_list = []
        it = raw_list
        if tqdm is not None and _is_main_process():
            it = tqdm(it, total=n, desc="preprocess", dynamic_ncols=True)
        for j, d in enumerate(it, start=1):
            transformed_data = transform_fn(d)
            if transformed_data is not None:
                new_data_list.append(transformed_data)
            if tqdm is None and (j % 1000 == 0):
                _log(f"Processed {j}/{n} samples")

    dataset.data_list = new_data_list
    _log(f"Finished applying transform_fn. New dataset size: {len(dataset.data_list)}")

def soft_tanimoto_loss_with_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Soft Tanimoto/Jaccard loss for multi-label fingerprints.
    - logits: (B, D) raw logits
    - target: (B, D) in {0,1}
    Returns scalar loss = 1 - mean_jaccard over batch.
    """
    # probabilities in [0,1]
    p = torch.sigmoid(logits)
    t = target
    # intersection / union per sample
    inter = (p * t).sum(dim=1)
    union = (p + t - p * t).sum(dim=1)
    jac = (inter + eps) / (union + eps)
    return 1.0 - jac.mean()

def _compute_e3fp_from_smiles_and_pos(args_tuple):
    """
    Worker: compute folded E3FP bit vector from (smiles, atom_pos).
    Returns uint8 vector of shape (bits,).
    """
    smiles, atom_pos, bits, level, radius_multiplier, stereo = args_tuple
    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        from e3fp.pipeline import fprints_from_mol
    except Exception:
        return np.zeros((int(bits),), dtype=np.uint8)

    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return np.zeros((int(bits),), dtype=np.uint8)

    atom_pos = np.asarray(atom_pos, dtype=np.float32)
    if atom_pos.ndim != 2 or atom_pos.shape[1] != 3 or atom_pos.shape[0] != mol.GetNumAtoms():
        return np.zeros((int(bits),), dtype=np.uint8)

    # Attach provided coordinates as the single conformer
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = atom_pos[i]
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    try:
        mol.RemoveAllConformers()
    except Exception:
        pass
    mol.AddConformer(conf, assignId=True)

    try:
        fps = fprints_from_mol(
            mol,
            fprint_params={
                "first": 1,
                "level": int(level),
                "radius_multiplier": float(radius_multiplier),
                "stereo": bool(stereo),
            },
            save=False,
        )
        if not fps:
            return np.zeros((int(bits),), dtype=np.uint8)
        fp = fps[0].fold(bits=int(bits))
        vec = fp.to_vector(sparse=False, dtype=np.uint8)
        return vec.astype(np.uint8, copy=False)
    except Exception:
        return np.zeros((int(bits),), dtype=np.uint8)


def ensure_e3fp_in_dataset(dataset, *, bits, level, radius_multiplier, stereo=True, num_workers=0):
    """
    If sample dicts do not contain 'e3fp', compute and add it in-place.
    Requires each sample to have 'smiles' and 'atom_pos' (after DownstreamTransformFn).
    """
    if len(dataset) == 0:
        return
    sample0 = dataset.data_list[0]
    if "e3fp" in sample0:
        return

    # check e3fp availability early for clearer error
    try:
        import e3fp  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Requested aux target 'e3fp' but python package 'e3fp' is not installed. "
            "Install with: pip install e3fp"
        ) from e

    jobs = []
    for d in dataset.data_list:
        jobs.append(
            (
                d.get("smiles", ""),
                d.get("atom_pos", None),
                int(bits),
                int(level),
                float(radius_multiplier),
                bool(stereo),
            )
        )

    n = len(jobs)
    t0 = time.time()
    if int(num_workers) and int(num_workers) > 0:
        with Pool(processes=int(num_workers)) as p:
            vecs = list(p.imap(_compute_e3fp_from_smiles_and_pos, jobs, chunksize=128))
    else:
        vecs = [_compute_e3fp_from_smiles_and_pos(x) for x in jobs]

    for d, v in zip(dataset.data_list, vecs):
        d["e3fp"] = v
    _log(f"[E3FP] computed {bits}-bit E3FP for {n} molecules in {time.time()-t0:.1f}s")


def estimate_e3fp_pos_weight(dataset, *, max_samples=20000, seed=0):
    """
    Estimate scalar pos_weight for BCEWithLogits on sparse multi-label E3FP bits.
    pos_weight ~= (1-p)/p where p is mean bit density.
    Uses up to max_samples evenly-strided samples to avoid a full pass.
    """
    n = len(dataset)
    if n == 0:
        return 1.0
    stride = max(1, n // int(max_samples))
    xs = []
    for i in range(0, n, stride):
        v = np.asarray(dataset.data_list[i].get("e3fp", None))
        if v is None:
            continue
        v = v.reshape(-1).astype(np.float32)
        xs.append(v)
        if len(xs) >= int(max_samples):
            break
    if not xs:
        return 1.0
    X = np.stack(xs, axis=0)
    p = float(X.mean())
    return float((1.0 - p) / (p + 1e-8))


def train(
        args, 
        model, label_mean, label_std,
        train_dataset, collate_fn, 
        criterion, encoder_opt, head_opt,
        epoch_id=0, sampler=None):
    """
    Define the train function 
    Args:
        args,model,train_dataset,collate_fn,criterion,encoder_opt,head_opt;
    Returns:
        the average of the list loss
    """
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(epoch_id))
    data_gen = train_dataset.get_data_loader(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=(sampler is None),
            sampler=sampler,
            collate_fn=collate_fn)
    list_loss = []
    model.train()
    for batch in data_gen:
        # Support optional aux targets returned by collate_fn
        if len(batch) == 3:
            atom_bond_graphs, bond_angle_graphs, labels = batch
            aux = None
        elif len(batch) == 4:
            atom_bond_graphs, bond_angle_graphs, labels, aux = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")
        if len(labels) < args.batch_size * 0.5:
            continue

        # Keep compatibility with datasets that provide a .tensor() (pgl) or already PyG Batch
        if hasattr(atom_bond_graphs, "tensor"):
            atom_bond_graphs = atom_bond_graphs.tensor()
        if hasattr(bond_angle_graphs, "tensor"):
            bond_angle_graphs = bond_angle_graphs.tensor()

        # scale labels and send to device
        scaled_labels = (labels - label_mean) / (label_std + 1e-5)
        scaled_labels = torch.tensor(scaled_labels, dtype=torch.float32, device=device)

        # Move graphs to the same device (PyG Batch has .to method)
        atom_bond_graphs = atom_bond_graphs.to(device)
        bond_angle_graphs = bond_angle_graphs.to(device)

        out = model(atom_bond_graphs, bond_angle_graphs)
        if isinstance(out, tuple):
            preds, aux_preds = out  # aux_preds: dict(name -> logits/preds)
        else:
            preds, aux_preds = out, None

        main_loss = criterion(preds, scaled_labels)
        loss = main_loss
        # Optional: high-dimensional descriptor alignment losses (aux targets)
        if aux is not None and aux_preds is not None:
            aux_w = float(getattr(args, "aux_weight", 0.0) or 0.0)
            if aux_w > 0:
                aux_loss = 0.0
                for name, target_np in aux.items():
                    target = torch.tensor(target_np, dtype=torch.float32, device=device)
                    pred = aux_preds[name]
                    if name in ("morgan_fp", "maccs_fp", "e3fp"):
                        # binary multi-label
                        target = (target > 0).float()
                        if name == "e3fp":
                            loss_type = str(getattr(args, "e3fp_loss", "bce")).lower()
                            if loss_type in ("tanimoto", "jaccard"):
                                aux_loss = aux_loss + soft_tanimoto_loss_with_logits(pred, target)
                            elif loss_type in ("bce+tanimoto", "tanimoto+bce", "bce_jaccard", "bce+jaccard"):
                                # Combine bitwise BCE (with optional pos_weight) and set-similarity Tanimoto.
                                # Useful when you want both calibration (BCE) and overlap (Tanimoto).
                                pw = float(getattr(args, "e3fp_pos_weight", 0.0) or 0.0)
                                if pw > 0:
                                    vec = getattr(args, "_e3fp_pos_weight_vec", None)
                                    if vec is None or vec.numel() != pred.shape[1] or vec.device != pred.device:
                                        vec = torch.full((pred.shape[1],), pw, dtype=torch.float32, device=pred.device)
                                        setattr(args, "_e3fp_pos_weight_vec", vec)
                                    bce = torch.nn.functional.binary_cross_entropy_with_logits(pred, target, pos_weight=vec)
                                else:
                                    bce = torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
                                tan = soft_tanimoto_loss_with_logits(pred, target)
                                aux_loss = aux_loss + bce + tan
                            else:
                                # Default: BCEWithLogits (optionally re-weight positives to avoid all-zero collapse)
                                pw = float(getattr(args, "e3fp_pos_weight", 0.0) or 0.0)
                                if pw > 0:
                                    # cache a per-dim vector on args for speed
                                    vec = getattr(args, "_e3fp_pos_weight_vec", None)
                                    if vec is None or vec.numel() != pred.shape[1] or vec.device != pred.device:
                                        vec = torch.full((pred.shape[1],), pw, dtype=torch.float32, device=pred.device)
                                        setattr(args, "_e3fp_pos_weight_vec", vec)
                                    aux_loss = aux_loss + torch.nn.functional.binary_cross_entropy_with_logits(
                                        pred, target, pos_weight=vec
                                    )
                                else:
                                    aux_loss = aux_loss + torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
                        else:
                            aux_loss = aux_loss + torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
                    elif name in ("daylight_fg_counts",):
                        # count vector; regress log(1+count)
                        aux_loss = aux_loss + torch.nn.functional.smooth_l1_loss(pred, torch.log1p(target))
                    else:
                        aux_loss = aux_loss + torch.nn.functional.mse_loss(pred, target)
                loss = loss + aux_w * aux_loss
                # Lightweight debug print (occasionally) to confirm aux loss is active
                if getattr(args, "aux_debug", False) and (len(list_loss) % 50 == 0):
                    _log(f"[aux] main_loss={main_loss.item():.6f} aux_loss={float(aux_loss):.6f} aux_w={aux_w}")

        loss.backward()
        encoder_opt.step()
        head_opt.step()
        encoder_opt.zero_grad()
        head_opt.zero_grad()

        list_loss.append(loss.detach().cpu().numpy())

    if len(list_loss) == 0:
        local_sum = 0.0
        local_cnt = 0.0
    else:
        local_sum = float(np.sum(list_loss))
        local_cnt = float(len(list_loss))

    if _dist_is_initialized():
        t = torch.tensor([local_sum, local_cnt], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if float(t[1].item()) <= 0.0:
            return float("nan")
        return float((t[0] / t[1]).item())

    if local_cnt <= 0.0:
        return float("nan")
    return float(local_sum / local_cnt)


def evaluate(
        args, 
        model, label_mean, label_std,
        test_dataset, collate_fn, metric,
        sampler=None):
    """
    Define the evaluate function
    In the dataset, a proportion of labels are blank. So we use a `valid` tensor 
    to help eliminate these blank labels in both training and evaluation phase.
    """
    data_gen = test_dataset.get_data_loader(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            sampler=sampler,
            collate_fn=collate_fn)

    model.eval()

    # Distributed evaluation: compute global sum/count without gathering.
    if _dist_is_initialized():
        label_mean_t = torch.as_tensor(label_mean, dtype=torch.float32, device=device)
        label_std_t = torch.as_tensor(label_std, dtype=torch.float32, device=device)
        sum_sq = torch.zeros((), dtype=torch.float32, device=device)
        sum_abs = torch.zeros((), dtype=torch.float32, device=device)
        count = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            for batch in data_gen:
                if len(batch) == 3:
                    atom_bond_graphs, bond_angle_graphs, labels = batch
                elif len(batch) == 4:
                    atom_bond_graphs, bond_angle_graphs, labels, _aux = batch
                else:
                    raise ValueError(f"Unexpected batch size: {len(batch)}")
                if hasattr(atom_bond_graphs, "tensor"):
                    atom_bond_graphs = atom_bond_graphs.tensor()
                if hasattr(bond_angle_graphs, "tensor"):
                    bond_angle_graphs = bond_angle_graphs.tensor()

                labels_t = torch.as_tensor(labels, dtype=torch.float32, device=device)
                atom_bond_graphs = atom_bond_graphs.to(device)
                bond_angle_graphs = bond_angle_graphs.to(device)

                out = model(atom_bond_graphs, bond_angle_graphs)
                scaled_preds = out[0] if isinstance(out, tuple) else out
                preds = scaled_preds * label_std_t + label_mean_t

                err = preds - labels_t
                sum_sq = sum_sq + (err * err).sum()
                sum_abs = sum_abs + err.abs().sum()
                count = count + float(err.numel())

        dist.all_reduce(sum_sq, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_abs, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

        if float(count.item()) <= 0.0:
            return float("nan")
        if metric == 'rmse':
            return float(torch.sqrt(sum_sq / count).item())
        return float((sum_abs / count).item())

    # Single-process evaluation (original behavior).
    total_pred = []
    total_label = []
    with torch.no_grad():
        for batch in data_gen:
            if len(batch) == 3:
                atom_bond_graphs, bond_angle_graphs, labels = batch
            elif len(batch) == 4:
                atom_bond_graphs, bond_angle_graphs, labels, _aux = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
            if hasattr(atom_bond_graphs, "tensor"):
                atom_bond_graphs = atom_bond_graphs.tensor()
            if hasattr(bond_angle_graphs, "tensor"):
                bond_angle_graphs = bond_angle_graphs.tensor()

            labels = torch.tensor(labels, dtype=torch.float32)
            atom_bond_graphs = atom_bond_graphs.to(device)
            bond_angle_graphs = bond_angle_graphs.to(device)

            out = model(atom_bond_graphs, bond_angle_graphs)
            scaled_preds = out[0] if isinstance(out, tuple) else out
            preds = scaled_preds.detach().cpu().numpy() * label_std + label_mean
            total_pred.append(preds)
            total_label.append(labels.numpy())
    total_pred = np.concatenate(total_pred, 0)
    total_label = np.concatenate(total_label, 0)
    if metric == 'rmse':
        return calc_rmse(total_label, total_pred)
    else:
        return calc_mae(total_label, total_pred)


def get_label_stat(dataset):
    """tbd"""
    labels = np.array([data['label'] for data in dataset])
    return np.min(labels), np.max(labels), np.mean(labels)


def get_metric(dataset_name):
    """tbd"""
    if dataset_name in ['esol', 'freesolv', 'lipophilicity']:
        return 'rmse'
    elif dataset_name in ['qm7', 'qm8', 'qm9', 'qm9_gdb']:
        return 'mae'
    else:
        raise ValueError(dataset_name)


def main(args):
    """
    Call the configuration function of the model, build the model and load data, then start training.
    model_config:
        a json file  with the hyperparameters,such as dropout rate ,learning rate,num tasks and so on;
    num_tasks:
        it means the number of task that each dataset contains, it's related to the dataset;
    """
    ### config for the body
    compound_encoder_config = load_json_config(args.compound_encoder_config)
    if not args.dropout_rate is None:
        compound_encoder_config['dropout_rate'] = args.dropout_rate
    # Per-layer SE in GeoGNN blocks (enabled by default; disable with --no_layer_se)
    compound_encoder_config['use_layer_se'] = (not getattr(args, "no_layer_se", False))
    if getattr(args, "encoder_se_reduction", None) is not None:
        compound_encoder_config['se_reduction'] = int(args.encoder_se_reduction)
    # Optional: enable edge-conditioned FiLM inside GeoGNN message passing
    if getattr(args, "use_edge_film", False):
        compound_encoder_config['use_edge_film'] = True
        compound_encoder_config['edge_film_hidden_mult'] = float(getattr(args, "edge_film_hidden_mult", 2.0))
        compound_encoder_config['edge_film_dropout'] = float(getattr(args, "edge_film_dropout", 0.0))
    # Optional: enable edge-conditioned FiLM on bond-angle graph message passing
    if getattr(args, "use_bond_angle_edge_film", False):
        compound_encoder_config['use_bond_angle_edge_film'] = True

    ### config for the downstream task
    task_type = 'regr'
    metric = get_metric(args.dataset_name)
    task_names = get_downstream_task_names(args.dataset_name, args.data_path)
    dataset_stat = get_dataset_stat(args.dataset_name, args.data_path, task_names)
    label_mean = np.reshape(dataset_stat['mean'], [1, -1])
    label_std = np.reshape(dataset_stat['std'], [1, -1])

    model_config = load_json_config(args.model_config)
    if not args.dropout_rate is None:
        model_config['dropout_rate'] = args.dropout_rate
    model_config['task_type'] = task_type
    model_config['num_tasks'] = len(task_names)
    # Keep downstream prediction head dropout fixed across runs.
    model_config['head_dropout_rate'] = 0.0
    model_config['se_reduction'] = 4 

    # Optional: aux high-dimensional descriptor alignment head(s)
    aux_targets = []
    # Backward compatible flag
    if getattr(args, "aux_morgan_fp", False):
        aux_targets.append("morgan_fp")
    # New flag: comma-separated list, e.g. "morgan_fp,maccs_fp,daylight_fg_counts" or "all"
    if getattr(args, "aux_targets", ""):
        extra = [x.strip() for x in str(args.aux_targets).split(",") if x.strip()]
        if len(extra) == 1 and extra[0].lower() == "all":
            extra = ["morgan_fp", "maccs_fp", "daylight_fg_counts"]
        aux_targets.extend(extra)
    # Dedup while preserving order
    seen = set()
    aux_targets = [x for x in aux_targets if not (x in seen or seen.add(x))]

    ### load data    
    if args.task == 'data':
        # In DDP runs, only rank0 should write cached data to disk.
        if _dist_is_initialized() and (not _is_main_process()):
            dist.barrier()
            return
        _log('Preprocessing data...')
        dataset = get_dataset(args.dataset_name, args.data_path, task_names)
        _preprocess_dataset_inplace(
            dataset,
            num_workers=int(getattr(args, "preprocess_num_workers", 0) or 0),
            chunksize=int(getattr(args, "preprocess_chunksize", 128) or 128),
        )
        if "e3fp" in aux_targets:
            ensure_e3fp_in_dataset(
                dataset,
                bits=int(getattr(args, "e3fp_bits", 1024)),
                level=int(getattr(args, "e3fp_level", 5)),
                radius_multiplier=float(getattr(args, "e3fp_radius_multiplier", 1.718)),
                stereo=(not bool(getattr(args, "e3fp_no_stereo", False))),
                num_workers=int(getattr(args, "e3fp_num_workers", 0)),
            )
        dataset.save_data(args.cached_data_path)
        if _dist_is_initialized():
            dist.barrier()
        return
    else:
        if args.cached_data_path is None or args.cached_data_path == "":
            _log('Processing data...')
            dataset = get_dataset(args.dataset_name, args.data_path, task_names)
            _preprocess_dataset_inplace(
                dataset,
                num_workers=int(getattr(args, "preprocess_num_workers", 0) or 0),
                chunksize=int(getattr(args, "preprocess_chunksize", 128) or 128),
            )
            if "e3fp" in aux_targets:
                ensure_e3fp_in_dataset(
                    dataset,
                    bits=int(getattr(args, "e3fp_bits", 1024)),
                    level=int(getattr(args, "e3fp_level", 5)),
                    radius_multiplier=float(getattr(args, "e3fp_radius_multiplier", 1.718)),
                    stereo=(not bool(getattr(args, "e3fp_no_stereo", False))),
                    num_workers=int(getattr(args, "e3fp_num_workers", 0)),
                )
        else:
            _log('Read preprocessing data...')
            dataset = InMemoryDataset(npz_data_path=args.cached_data_path)
            if "e3fp" in aux_targets:
                ensure_e3fp_in_dataset(
                    dataset,
                    bits=int(getattr(args, "e3fp_bits", 1024)),
                    level=int(getattr(args, "e3fp_level", 5)),
                    radius_multiplier=float(getattr(args, "e3fp_radius_multiplier", 1.718)),
                    stereo=(not bool(getattr(args, "e3fp_no_stereo", False))),
                    num_workers=int(getattr(args, "e3fp_num_workers", 0)),
                )

    # Auto-tune E3FP pos_weight if requested (0 => auto)
    if "e3fp" in aux_targets and float(getattr(args, "e3fp_pos_weight", 0.0) or 0.0) <= 0.0:
        pw = estimate_e3fp_pos_weight(dataset, max_samples=int(getattr(args, "e3fp_pos_weight_samples", 20000)))
        args.e3fp_pos_weight = float(pw)
        _log(f"[E3FP] auto pos_weight={args.e3fp_pos_weight:.2f} (use --e3fp_pos_weight to override)")

    # Infer aux target dims from dataset sample and set model_config accordingly
    if len(aux_targets) > 0:
        sample0 = dataset.data_list[0]
        aux_target_dims = {}
        for name in aux_targets:
            if name not in sample0:
                raise KeyError(
                    f"Requested aux target '{name}' but it is not present in dataset sample. "
                    f"Sample keys example: {list(sample0.keys())[:30]}"
                )
            aux_target_dims[name] = int(np.array(sample0[name]).reshape(-1).shape[0])
        model_config["aux_target_dims"] = aux_target_dims

    _log('model_config:')
    _log(model_config)

    ### build model (after aux dims are known)
    compound_encoder = GeoGNNModel(compound_encoder_config).to(device)
    model = DownstreamGraphFiLMSENETModel(model_config, compound_encoder).to(device)
    if metric == 'square':
        criterion = nn.MSELoss()
    else:
        criterion = nn.L1Loss()
    encoder_params = list(compound_encoder.parameters())
    head_params = exempt_parameters(list(model.parameters()), encoder_params)
    encoder_opt = torch.optim.Adam(encoder_params, lr=args.encoder_lr)
    head_opt = torch.optim.Adam(head_params, lr=args.head_lr)
    _log('Total param num: %s' % (len(list(model.parameters()))))
    _log('Encoder param num: %s' % (len(encoder_params)))
    _log('Head param num: %s' % (len(head_params)))
    if _is_main_process():
        for i, param in enumerate(model.named_parameters()):
            # paddle printed param[1].name; in PyTorch we print shape for debugging
            print(i, param[0], tuple(param[1].shape))

    if not args.init_model is None and not args.init_model == "":
        state_dict = torch.load(args.init_model, map_location=device)
        strict_load = not (bool(compound_encoder_config.get('use_edge_film', False)) or
                           bool(compound_encoder_config.get('use_layer_se', False)) or
                           bool(compound_encoder_config.get('use_bond_angle_edge_film', False)))
        incompatible = compound_encoder.load_state_dict(state_dict, strict=strict_load)
        _log('Load state_dict from %s (strict=%s)' % (args.init_model, strict_load))
        # When strict=False, log missing/unexpected keys for transparency.
        if not strict_load:
            try:
                _log('Missing keys:', incompatible.missing_keys)
                _log('Unexpected keys:', incompatible.unexpected_keys)
            except Exception:
                pass

    # Wrap model with DDP after weights are loaded.
    if _dist_is_initialized():
        find_unused = bool(getattr(args, "ddp_find_unused_parameters", False))
        if device.type == "cuda":
            model = DDP(model, device_ids=[int(getattr(args, "local_rank", 0))],
                        output_device=int(getattr(args, "local_rank", 0)),
                        find_unused_parameters=find_unused)
        else:
            model = DDP(model, find_unused_parameters=find_unused)

    splitter = create_splitter(args.split_type)
    train_dataset, valid_dataset, test_dataset = splitter.split(
            dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1)
    _log("Train/Valid/Test num: %s/%s/%s" % (
            len(train_dataset), len(valid_dataset), len(test_dataset)))
    _log('Train min/max/mean %s/%s/%s' % get_label_stat(train_dataset))
    _log('Valid min/max/mean %s/%s/%s' % get_label_stat(valid_dataset))
    _log('Test min/max/mean %s/%s/%s' % get_label_stat(test_dataset))

    ### start train
    list_val_metric, list_test_metric = [], []
    collate_fn = DownstreamCollateFn(
            atom_names=compound_encoder_config['atom_names'], 
            bond_names=compound_encoder_config['bond_names'],
            bond_float_names=compound_encoder_config['bond_float_names'],
            bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
            task_type=task_type,
            aux_targets=(aux_targets if len(aux_targets) > 0 else None))

    # Samplers for DDP
    if _dist_is_initialized():
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        valid_sampler = _DistributedEvalSampler(valid_dataset)
        test_sampler = _DistributedEvalSampler(test_dataset)
    else:
        train_sampler = None
        valid_sampler = None
        test_sampler = None

    for epoch_id in range(args.max_epoch):
        epoch_start = time.time()  # timing start
        train_loss = train(
                args, model, label_mean, label_std, 
                train_dataset, collate_fn, 
                criterion, encoder_opt, head_opt,
                epoch_id=epoch_id, sampler=train_sampler)
        val_metric = evaluate(
                args, model, label_mean, label_std, 
                valid_dataset, collate_fn, metric,
                sampler=valid_sampler)
        test_metric = evaluate(
                args, model, label_mean, label_std, 
                test_dataset, collate_fn, metric,
                sampler=test_sampler)

        list_val_metric.append(val_metric)
        list_test_metric.append(test_metric)
        test_metric_by_eval = list_test_metric[np.argmin(list_val_metric)]
        if _is_main_process():
            print("epoch:%s train/loss:%s" % (epoch_id, train_loss))
            print("epoch:%s val/%s:%s" % (epoch_id, metric, val_metric))
            print("epoch:%s test/%s:%s" % (epoch_id, metric, test_metric))
            print("epoch:%s test/%s_by_eval:%s" % (epoch_id, metric, test_metric_by_eval))
            print("epoch:%s time(sec):%.2f" % (epoch_id, time.time() - epoch_start))

        if args.save_model:
            if _is_main_process():
                os.makedirs(f"{args.model_dir}/epoch{epoch_id}", exist_ok=True)
                torch.save(compound_encoder.state_dict(),
                           f"{args.model_dir}/epoch{epoch_id}/compound_encoder.pt")
                if _dist_is_initialized():
                    torch.save(model.module.state_dict(),
                               f"{args.model_dir}/epoch{epoch_id}/model.pt")
                else:
                    torch.save(model.state_dict(),
                               f"{args.model_dir}/epoch{epoch_id}/model.pt")

    outs = {
        'model_config': basename(args.model_config).replace('.json', ''),
        'metric': '',
        'dataset': args.dataset_name, 
        'split_type': args.split_type, 
        'batch_size': args.batch_size,
        'dropout_rate': args.dropout_rate,
        'head_dropout_rate': model_config['head_dropout_rate'],
        'encoder_lr': args.encoder_lr,
        'head_lr': args.head_lr,
    }
    best_epoch_id = np.argmin(list_val_metric)
    for metric_name, value in [
            ('test_%s' % metric, list_test_metric[best_epoch_id]),
            ('max_valid_%s' % metric, np.min(list_val_metric)),
            ('max_test_%s' % metric, np.min(list_test_metric))]:
        outs['metric'] = metric_name
        if _is_main_process():
            print('\t'.join(['FINAL'] + ["%s:%s" % (k, outs[k]) for k in outs] + [str(value)]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=['train', 'data'], default='train')

    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_epoch", type=int, default=200)
    # Preprocess (for --task data and when building cache on the fly)
    parser.add_argument("--preprocess_num_workers", type=int, default=0,
                        help="Workers for dataset preprocessing/featurization (0=single process)")
    parser.add_argument("--preprocess_chunksize", type=int, default=128,
                        help="multiprocessing imap chunksize for preprocessing (default: 128)")
    parser.add_argument("--no_auto_paths", action="store_true",
                        help="Disable auto mapping of --data_path/--cached_data_path from --dataset_name")
    # DDP (torchrun) knobs
    parser.add_argument("--dist_url", type=str, default="env://",
                        help="torch.distributed init method (default: env:// for torchrun)")
    parser.add_argument("--dist_backend", type=str, default="",
                        help="torch.distributed backend override (nccl/gloo). Default: auto")
    parser.add_argument("--local_rank", type=int, default=0,
                        help="Local rank for distributed launch (legacy; torchrun uses env LOCAL_RANK)")
    parser.add_argument("--ddp_find_unused_parameters", action="store_true",
                        help="DDP find_unused_parameters=True (slower; use only if needed)")
    parser.add_argument("--dataset_name", 
            choices=['esol', 'freesolv', 'lipophilicity', 
                'qm7', 'qm8', 'qm9', 'qm9_gdb'], default='qm9')
    parser.add_argument("--data_path", type=str, default='data/chemrl_datasets/qm9')
    parser.add_argument("--cached_data_path", type=str, default='work/cached_qm9')
    parser.add_argument("--split_type", 
            choices=['random', 'scaffold', 'random_scaffold', 'index'], default='scaffold')

    parser.add_argument("--compound_encoder_config", type=str, default='pretrained_compound/ChemRL/GEM/model_configs/geognn_l9.json')
    parser.add_argument("--model_config", type=str, default='pretrained_compound/ChemRL/GEM/model_configs/down_mlp3.json')
    # Leave empty by default; provide path to .pth if you want to load pretrained weights
    parser.add_argument("--init_model", type=str, default='weight/pretrain_graphfilmsenet.pth')
    parser.add_argument("--model_dir", type=str, default='work/finetune_qm9')
    parser.add_argument("--encoder_lr", type=float, default=0.001)
    parser.add_argument("--head_lr", type=float, default=0.001)
    parser.add_argument("--save_model", action="store_true", help="save checkpoint each epoch")
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    # Per-layer SE (encoder)
    parser.add_argument("--no_layer_se", action="store_true",
                        help="Disable per-layer SE inside GeoGNN blocks (default: enabled)")
    parser.add_argument("--encoder_se_reduction", type=int, default=None,
                        help="SE reduction ratio for encoder per-layer SE (overrides compound_encoder_config if set)")
    # Edge-FiLM (geometry-driven) in GeoGNN message passing
    parser.add_argument("--use_edge_film", action="store_true",
                        help="Enable edge-conditioned FiLM in GeoGNN (m_{j->i}=gamma(edge)*h_j+beta(edge))")
    parser.add_argument("--use_bond_angle_edge_film", action="store_true",
                        help="Enable edge-conditioned FiLM on bond-angle graph message passing")
    parser.add_argument("--edge_film_hidden_mult", type=float, default=2.0,
                        help="Hidden width multiplier for edge FiLM MLP (default: 2.0)")
    parser.add_argument("--edge_film_dropout", type=float, default=0.0,
                        help="Dropout in edge FiLM MLP (default: 0.0)")
    # Aux: high-dimensional descriptor alignment (fingerprint reconstruction)
    parser.add_argument("--aux_morgan_fp", action="store_true",
                        help="Add auxiliary task: reconstruct Morgan fingerprint (BCE) from graph_repr")
    parser.add_argument("--aux_targets", type=str, default="",
                        help="Comma-separated aux targets to reconstruct from graph_repr, "
                             "e.g. 'morgan_fp,maccs_fp,daylight_fg_counts' or 'all'")
    parser.add_argument("--e3fp_bits", type=int, default=1024,
                        help="Folded E3FP bit vector length (default: 1024)")
    parser.add_argument("--e3fp_level", type=int, default=5,
                        help="E3FP iteration level (default: 5)")
    parser.add_argument("--e3fp_radius_multiplier", type=float, default=1.718,
                        help="E3FP radius multiplier (default: 1.718)")
    parser.add_argument("--e3fp_no_stereo", action="store_true",
                        help="Disable stereochemistry in E3FP")
    parser.add_argument("--e3fp_num_workers", type=int, default=0,
                        help="Workers to compute E3FP at startup (0=single process)")
    parser.add_argument("--e3fp_loss", type=str, default="bce",
                        choices=["bce", "tanimoto", "bce+tanimoto"],
                        help="Aux loss for E3FP bits: 'bce' (default), 'tanimoto' (Jaccard), or 'bce+tanimoto'")
    parser.add_argument("--e3fp_pos_weight", type=float, default=0.0,
                        help="Positive class weight for E3FP BCE (0=auto estimate; typical ~50-60)")
    parser.add_argument("--e3fp_pos_weight_samples", type=int, default=20000,
                        help="Max samples to estimate E3FP pos_weight when auto (default: 20000)")
    parser.add_argument("--aux_weight", type=float, default=0.1,
                        help="Weight for auxiliary loss (default: 0.1)")
    parser.add_argument("--aux_debug", action="store_true",
                        help="Print main/aux loss occasionally to verify aux branch is active")
    args = parser.parse_args()

    _init_distributed_from_env(args)
    _maybe_autofill_paths(args)
    main(args)

    if _dist_is_initialized():
        dist.barrier()
        dist.destroy_process_group()