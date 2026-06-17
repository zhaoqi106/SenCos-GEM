#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Finetune (classification) with GraphFiLM + SENET downstream head.

This script mirrors:
- finetune_class.py (classification datasets, valid-mask, ROC-AUC)
- finetune_graphfilmsenet_regr.py (GraphFiLM+SENET head wiring, optional DDP, caching helpers)

Usage example:
  python finetune_graphfilmsenet_class.py --dataset_name bbbp --split_type scaffold \
    --compound_encoder_config model_configs/geognn_l9.json \
    --model_config model_configs/down_mlp3.json \
    --init_model /path/to/epoch40.pth \
    --cached_data_path work/cached_bbbp \
    --model_dir work/finetune_bbbp_graphfilmsenet
"""

# ---- make project root importable ----
import sys
import pathlib

_repo_path = pathlib.Path(__file__).resolve()
for _ in range(6):  # safety stop
    if (_repo_path / "pahelix").exists():
        if str(_repo_path) not in sys.path:
            sys.path.insert(0, str(_repo_path))
        break
    _repo_path = _repo_path.parent
PROJECT_ROOT = _repo_path
# --------------------------------------

import os
from os.path import basename
import argparse
import time
from multiprocessing import Pool
import multiprocessing as mp
import numpy as np

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Sampler
from torch.utils.data.distributed import DistributedSampler

from pahelix.model_zoo.gem_model import GeoGNNModel
from pahelix.utils import load_json_config
from pahelix.datasets.inmemory_dataset import InMemoryDataset

from src.model_graphfilmsenet import DownstreamGraphFiLMSENETModel
from src.featurizer import DownstreamTransformFn, DownstreamCollateFn
from src.utils import (
    get_dataset,
    create_splitter,
    get_downstream_task_names,
    calc_rocauc_score,
    exempt_parameters,
)

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

# ------------------------ CUDA device -------------------------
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

    default_data_path = "data/chemrl_datasets/bbbp"
    default_cached_path = "work/cached_bbbp"

    if (not getattr(args, "data_path", None)) or (args.data_path == default_data_path and ds != "bbbp"):
        cand = (PROJECT_ROOT / "data" / "chemrl_datasets" / ds).resolve()
        if cand.exists():
            if getattr(args, "data_path", None) != str(cand):
                _log(f"[paths] auto --data_path -> {cand}")
            args.data_path = str(cand)

    if (getattr(args, "cached_data_path", None) in (None, "")) or (
        args.cached_data_path == default_cached_path and ds != "bbbp"
    ):
        cand = (PROJECT_ROOT / "work" / f"cached_{ds}").resolve()
        if getattr(args, "cached_data_path", None) != str(cand):
            _log(f"[paths] auto --cached_data_path -> {cand}")
        args.cached_data_path = str(cand)


# ------------------------ Preprocess (multiprocess) ------------------------
_WORKER_TRANSFORM_FN = None


def _init_transform_worker(is_inference: bool = False):
    global _WORKER_TRANSFORM_FN
    _WORKER_TRANSFORM_FN = DownstreamTransformFn(is_inference=is_inference)


def _transform_worker(raw_data):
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

    raw_list = dataset.data_list
    if int(num_workers) and int(num_workers) > 0:
        # Strip RDKit mol objects which are not picklable.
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
    p = torch.sigmoid(logits)
    t = target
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
    _log(f"[E3FP] computed {bits}-bit E3FP for {n} molecules in {time.time() - t0:.1f}s")


def estimate_e3fp_pos_weight(dataset, *, max_samples=20000):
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


def get_pos_neg_ratio(dataset):
    """Rough positive/negative ratio for multi-task labels (-1/1)."""
    labels = np.array([data["label"] for data in dataset])
    return float(np.mean(labels == 1)), float(np.mean(labels == -1))


def train(
    args,
    model,
    train_dataset,
    collate_fn,
    criterion,
    encoder_opt,
    head_opt,
    *,
    epoch_id=0,
    sampler=None,
):
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(epoch_id))
    data_gen = train_dataset.get_data_loader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
    )
    list_loss = []
    model.train()
    for batch in data_gen:
        # classification collate: [ab, ba, valids, labels] (+ optional aux)
        if len(batch) == 4:
            atom_bond_graphs, bond_angle_graphs, valids, labels = batch
            aux = None
        elif len(batch) == 5:
            atom_bond_graphs, bond_angle_graphs, valids, labels, aux = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")

        if len(labels) < args.batch_size * 0.5:
            continue

        if hasattr(atom_bond_graphs, "tensor"):
            atom_bond_graphs = atom_bond_graphs.tensor()
        if hasattr(bond_angle_graphs, "tensor"):
            bond_angle_graphs = bond_angle_graphs.tensor()

        atom_bond_graphs = atom_bond_graphs.to(device)
        bond_angle_graphs = bond_angle_graphs.to(device)
        labels_t = torch.as_tensor(labels, dtype=torch.float32, device=device)
        valids_t = torch.as_tensor(valids, dtype=torch.float32, device=device)

        out = model(atom_bond_graphs, bond_angle_graphs)
        if isinstance(out, tuple):
            preds, aux_preds = out
        else:
            preds, aux_preds = out, None

        # preds are probabilities in [0,1] (model applies Sigmoid when task_type='class')
        loss_mat = criterion(preds, labels_t)
        main_loss = torch.sum(loss_mat * valids_t) / (torch.sum(valids_t) + 1e-12)
        loss = main_loss

        # Optional: aux descriptor alignment
        if aux is not None and aux_preds is not None:
            aux_w = float(getattr(args, "aux_weight", 0.0) or 0.0)
            if aux_w > 0:
                aux_loss = 0.0
                for name, target_np in aux.items():
                    target = torch.as_tensor(target_np, dtype=torch.float32, device=device)
                    pred = aux_preds[name]
                    if name in ("morgan_fp", "maccs_fp", "e3fp"):
                        target = (target > 0).float()
                        if name == "e3fp":
                            loss_type = str(getattr(args, "e3fp_loss", "bce")).lower()
                            if loss_type in ("tanimoto", "jaccard"):
                                aux_loss = aux_loss + soft_tanimoto_loss_with_logits(pred, target)
                            elif loss_type in ("bce+tanimoto", "tanimoto+bce", "bce_jaccard", "bce+jaccard"):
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
                                pw = float(getattr(args, "e3fp_pos_weight", 0.0) or 0.0)
                                if pw > 0:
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
                        aux_loss = aux_loss + torch.nn.functional.smooth_l1_loss(pred, torch.log1p(target))
                    else:
                        aux_loss = aux_loss + torch.nn.functional.mse_loss(pred, target)
                loss = loss + aux_w * aux_loss
                if getattr(args, "aux_debug", False) and (len(list_loss) % 50 == 0):
                    _log(f"[aux] main_loss={main_loss.item():.6f} aux_loss={float(aux_loss):.6f} aux_w={aux_w}")

        loss.backward()
        encoder_opt.step()
        head_opt.step()
        encoder_opt.zero_grad()
        head_opt.zero_grad()

        list_loss.append(loss.detach().cpu().numpy())

    local_sum = float(np.sum(list_loss)) if list_loss else 0.0
    local_cnt = float(len(list_loss)) if list_loss else 0.0
    if _dist_is_initialized():
        t = torch.tensor([local_sum, local_cnt], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if float(t[1].item()) <= 0.0:
            return float("nan")
        return float((t[0] / t[1]).item())
    if local_cnt <= 0.0:
        return float("nan")
    return float(local_sum / local_cnt)


def evaluate(args, model, test_dataset, collate_fn, *, num_tasks: int, sampler=None):
    data_gen = test_dataset.get_data_loader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        sampler=sampler,
        collate_fn=collate_fn,
    )
    model.eval()

    total_pred = []
    total_label = []
    total_valid = []
    with torch.no_grad():
        for batch in data_gen:
            if len(batch) == 4:
                atom_bond_graphs, bond_angle_graphs, valids, labels = batch
            elif len(batch) == 5:
                atom_bond_graphs, bond_angle_graphs, valids, labels, _aux = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            if hasattr(atom_bond_graphs, "tensor"):
                atom_bond_graphs = atom_bond_graphs.tensor()
            if hasattr(bond_angle_graphs, "tensor"):
                bond_angle_graphs = bond_angle_graphs.tensor()

            atom_bond_graphs = atom_bond_graphs.to(device)
            bond_angle_graphs = bond_angle_graphs.to(device)

            out = model(atom_bond_graphs, bond_angle_graphs)
            preds = out[0] if isinstance(out, tuple) else out

            total_pred.append(preds.detach().cpu().numpy())
            total_label.append(np.asarray(labels))
            total_valid.append(np.asarray(valids))

    if total_pred:
        pred_np = np.concatenate(total_pred, 0)
        label_np = np.concatenate(total_label, 0)
        valid_np = np.concatenate(total_valid, 0)
    else:
        pred_np = np.zeros((0, int(num_tasks)), dtype=np.float32)
        label_np = np.zeros((0, int(num_tasks)), dtype=np.float32)
        valid_np = np.zeros((0, int(num_tasks)), dtype=np.float32)

    if _dist_is_initialized():
        gathered = [None for _ in range(_get_world_size())]
        dist.all_gather_object(gathered, (pred_np, label_np, valid_np))
        if _is_main_process():
            pred_parts = [x[0] for x in gathered if x is not None and getattr(x[0], "size", 0) > 0]
            label_parts = [x[1] for x in gathered if x is not None and getattr(x[1], "size", 0) > 0]
            valid_parts = [x[2] for x in gathered if x is not None and getattr(x[2], "size", 0) > 0]
            preds_all = np.concatenate(pred_parts, axis=0) if len(pred_parts) > 0 else pred_np
            labels_all = np.concatenate(label_parts, axis=0) if len(label_parts) > 0 else label_np
            valids_all = np.concatenate(valid_parts, axis=0) if len(valid_parts) > 0 else valid_np
            auc = float(calc_rocauc_score(labels_all, preds_all, valids_all))
        else:
            auc = 0.0
        auc_t = torch.tensor([auc], dtype=torch.float32, device=device)
        dist.broadcast(auc_t, src=0)
        return float(auc_t.item())

    return float(calc_rocauc_score(label_np, pred_np, valid_np))


def main(args):
    # ---- configs ----
    compound_encoder_config = load_json_config(args.compound_encoder_config)
    if args.dropout_rate is not None:
        compound_encoder_config["dropout_rate"] = float(args.dropout_rate)

    # Encoder knobs (match finetune_graphfilmsenet_regr.py)
    compound_encoder_config["use_layer_se"] = (not bool(getattr(args, "no_layer_se", False)))
    if getattr(args, "encoder_se_reduction", None) is not None:
        compound_encoder_config["se_reduction"] = int(args.encoder_se_reduction)
    if getattr(args, "use_edge_film", False):
        compound_encoder_config["use_edge_film"] = True
        compound_encoder_config["edge_film_hidden_mult"] = float(getattr(args, "edge_film_hidden_mult", 2.0))
        compound_encoder_config["edge_film_dropout"] = float(getattr(args, "edge_film_dropout", 0.0))
    if getattr(args, "use_bond_angle_edge_film", False):
        compound_encoder_config["use_bond_angle_edge_film"] = True

    model_config = load_json_config(args.model_config)
    if args.dropout_rate is not None:
        model_config["dropout_rate"] = float(args.dropout_rate)

    task_names = get_downstream_task_names(args.dataset_name, args.data_path)
    model_config["task_type"] = "class"
    model_config["num_tasks"] = int(len(task_names))
    # Keep downstream prediction head dropout fixed across runs.
    model_config["head_dropout_rate"] = 0.2
    if getattr(args, "head_se_reduction", None) is not None:
        model_config["se_reduction"] = int(args.head_se_reduction)
    else:
        model_config.setdefault("se_reduction", 4)

    # ---- optional aux targets ----
    aux_targets = []
    if getattr(args, "aux_morgan_fp", False):
        aux_targets.append("morgan_fp")
    if getattr(args, "aux_targets", ""):
        extra = [x.strip() for x in str(args.aux_targets).split(",") if x.strip()]
        if len(extra) == 1 and extra[0].lower() == "all":
            extra = ["morgan_fp", "maccs_fp", "daylight_fg_counts"]
        aux_targets.extend(extra)
    seen = set()
    aux_targets = [x for x in aux_targets if not (x in seen or seen.add(x))]

    # ---- load/preprocess data ----
    if args.task == "data":
        # Only rank0 should write cache in DDP runs.
        if _dist_is_initialized() and (not _is_main_process()):
            dist.barrier()
            return
        _log("Preprocessing data...")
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

    if args.cached_data_path is None or args.cached_data_path == "":
        _log("Processing data (no cache provided)...")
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
        _log("Read preprocessing data...")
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

    if "e3fp" in aux_targets and float(getattr(args, "e3fp_pos_weight", 0.0) or 0.0) <= 0.0:
        pw = estimate_e3fp_pos_weight(dataset, max_samples=int(getattr(args, "e3fp_pos_weight_samples", 20000)))
        args.e3fp_pos_weight = float(pw)
        _log(f"[E3FP] auto pos_weight={args.e3fp_pos_weight:.2f} (use --e3fp_pos_weight to override)")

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

    _log("model_config:")
    _log(model_config)

    # ---- build model ----
    compound_encoder = GeoGNNModel(compound_encoder_config).to(device)
    model = DownstreamGraphFiLMSENETModel(model_config, compound_encoder).to(device)
    criterion = nn.BCELoss(reduction="none")

    encoder_params = list(compound_encoder.parameters())
    head_params = exempt_parameters(list(model.parameters()), encoder_params)
    encoder_opt = torch.optim.Adam(encoder_params, lr=float(args.encoder_lr))
    head_opt = torch.optim.Adam(head_params, lr=float(args.head_lr))

    _log("Total param num: %s" % (len(list(model.parameters()))))
    _log("Encoder param num: %s" % (len(encoder_params)))
    _log("Head param num: %s" % (len(head_params)))

    if args.init_model is not None and str(args.init_model) != "":
        state_dict = torch.load(args.init_model, map_location=device)
        strict_load = not (
            bool(compound_encoder_config.get("use_edge_film", False))
            or bool(compound_encoder_config.get("use_layer_se", False))
            or bool(compound_encoder_config.get("use_bond_angle_edge_film", False))
        )
        incompatible = compound_encoder.load_state_dict(state_dict, strict=strict_load)
        _log("Load state_dict from %s (strict=%s)" % (args.init_model, strict_load))
        if not strict_load:
            try:
                _log("Missing keys:", incompatible.missing_keys)
                _log("Unexpected keys:", incompatible.unexpected_keys)
            except Exception:
                pass

    if _dist_is_initialized():
        find_unused = bool(getattr(args, "ddp_find_unused_parameters", False))
        if device.type == "cuda":
            model = DDP(
                model,
                device_ids=[int(getattr(args, "local_rank", 0))],
                output_device=int(getattr(args, "local_rank", 0)),
                find_unused_parameters=find_unused,
            )
        else:
            model = DDP(model, find_unused_parameters=find_unused)

    # ---- split ----
    splitter = create_splitter(args.split_type)
    train_dataset, valid_dataset, test_dataset = splitter.split(dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1)
    _log("Train/Valid/Test num: %s/%s/%s" % (len(train_dataset), len(valid_dataset), len(test_dataset)))
    if _is_main_process():
        try:
            _log("Train pos/neg ratio %s/%s" % get_pos_neg_ratio(train_dataset))
            _log("Valid pos/neg ratio %s/%s" % get_pos_neg_ratio(valid_dataset))
            _log("Test pos/neg ratio %s/%s" % get_pos_neg_ratio(test_dataset))
        except Exception:
            pass

    collate_fn = DownstreamCollateFn(
        atom_names=compound_encoder_config["atom_names"],
        bond_names=compound_encoder_config["bond_names"],
        bond_float_names=compound_encoder_config.get("bond_float_names", []),
        bond_angle_float_names=compound_encoder_config.get("bond_angle_float_names", []),
        task_type="class",
        aux_targets=(aux_targets if len(aux_targets) > 0 else None),
    )

    if _dist_is_initialized():
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        valid_sampler = _DistributedEvalSampler(valid_dataset)
        test_sampler = _DistributedEvalSampler(test_dataset)
    else:
        train_sampler = None
        valid_sampler = None
        test_sampler = None

    # ---- train ----
    list_val_auc, list_test_auc = [], []
    for epoch_id in range(int(args.max_epoch)):
        epoch_start = time.time()
        train_loss = train(
            args,
            model,
            train_dataset,
            collate_fn,
            criterion,
            encoder_opt,
            head_opt,
            epoch_id=epoch_id,
            sampler=train_sampler,
        )
        val_auc = evaluate(
            args,
            model,
            valid_dataset,
            collate_fn,
            num_tasks=len(task_names),
            sampler=valid_sampler,
        )
        test_auc = evaluate(
            args,
            model,
            test_dataset,
            collate_fn,
            num_tasks=len(task_names),
            sampler=test_sampler,
        )

        list_val_auc.append(float(val_auc))
        list_test_auc.append(float(test_auc))
        test_auc_by_eval = float(list_test_auc[int(np.argmax(list_val_auc))])

        if _is_main_process():
            _log(f"epoch:{epoch_id} time:{time.time() - epoch_start:.1f}s")
            _log(f"epoch:{epoch_id} train/loss:{train_loss}")
            _log(f"epoch:{epoch_id} val/auc:{val_auc}")
            _log(f"epoch:{epoch_id} test/auc:{test_auc}")
            _log(f"epoch:{epoch_id} test/auc_by_eval:{test_auc_by_eval}")

        if bool(getattr(args, "save_model", False)) and _is_main_process():
            os.makedirs(f"{args.model_dir}/epoch{epoch_id}", exist_ok=True)
            # Save encoder separately for convenience
            torch.save(compound_encoder.state_dict(), f"{args.model_dir}/epoch{epoch_id}/compound_encoder.pt")
            if _dist_is_initialized():
                torch.save(model.module.state_dict(), f"{args.model_dir}/epoch{epoch_id}/model.pt")
            else:
                torch.save(model.state_dict(), f"{args.model_dir}/epoch{epoch_id}/model.pt")

    # ---- report ----
    outs = {
        "model_config": basename(args.model_config).replace(".json", ""),
        "metric": "",
        "dataset": args.dataset_name,
        "split_type": args.split_type,
        "batch_size": args.batch_size,
        "dropout_rate": args.dropout_rate,
        "head_dropout_rate": model_config["head_dropout_rate"],
        "encoder_lr": args.encoder_lr,
        "head_lr": args.head_lr,
    }
    if len(list_val_auc) == 0:
        return
    offset = 20 if len(list_val_auc) > 20 else 0
    best_epoch_id = int(np.argmax(list_val_auc[offset:]) + offset)
    for metric, value in [
        ("test_auc", list_test_auc[best_epoch_id]),
        ("max_valid_auc", float(np.max(list_val_auc))),
        ("max_test_auc", float(np.max(list_test_auc))),
    ]:
        outs["metric"] = metric
        if _is_main_process():
            print("\t".join(["FINAL"] + [f"{k}:{outs[k]}" for k in outs] + [str(value)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["train", "data"], default="train")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_epoch", type=int, default=100)
    # Preprocess (for --task data and when building cache on the fly)
    parser.add_argument("--preprocess_num_workers", type=int, default=0, help="Workers for preprocessing (0=single)")
    parser.add_argument("--preprocess_chunksize", type=int, default=128, help="multiprocessing chunksize (default: 128)")
    parser.add_argument("--no_auto_paths", action="store_true", help="Disable auto mapping of data/cache paths")

    # DDP (torchrun) knobs
    parser.add_argument("--dist_url", type=str, default="env://", help="torch.distributed init method (default: env://)")
    parser.add_argument("--dist_backend", type=str, default="", help="backend override (nccl/gloo). Default: auto")
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for distributed launch")
    parser.add_argument("--ddp_find_unused_parameters", action="store_true", help="DDP find_unused_parameters=True")

    parser.add_argument(
        "--dataset_name",
        choices=["bace", "bbbp", "clintox", "hiv", "muv", "pcba", "sider", "tox21", "toxcast"],
        default="bbbp",
    )
    parser.add_argument("--data_path", type=str, default="data/chemrl_datasets/bbbp")
    parser.add_argument("--cached_data_path", type=str, default="work/cached_bbbp")
    parser.add_argument("--split_type", choices=["random", "scaffold", "random_scaffold", "index"], default="scaffold")

    parser.add_argument("--compound_encoder_config", type=str, default="model_configs/geognn_l9.json")
    parser.add_argument("--model_config", type=str, default="model_configs/down_mlp3.json")
    parser.add_argument("--init_model", type=str, default="", help="Path to pretrained encoder weights (.pth). Empty=skip")
    parser.add_argument("--model_dir", type=str, default="work/finetune_bbbp_graphfilmsenet")
    parser.add_argument("--encoder_lr", type=float, default=0.001)
    parser.add_argument("--head_lr", type=float, default=0.001)
    parser.add_argument("--save_model", action="store_true", help="Save checkpoints each epoch")
    parser.add_argument("--dropout_rate", type=float, default=0.2)

    # Encoder SE / Edge-FiLM knobs (same as regr script)
    parser.add_argument("--no_layer_se", action="store_true", help="Disable per-layer SE inside GeoGNN blocks")
    parser.add_argument("--encoder_se_reduction", type=int, default=None, help="SE reduction ratio for encoder blocks")
    parser.add_argument("--use_edge_film", action="store_true", help="Enable edge-conditioned FiLM in GeoGNN")
    parser.add_argument("--use_bond_angle_edge_film", action="store_true", help="Enable FiLM on bond-angle graph MP")
    parser.add_argument("--edge_film_hidden_mult", type=float, default=2.0, help="Hidden width multiplier for edge FiLM MLP")
    parser.add_argument("--edge_film_dropout", type=float, default=0.0, help="Dropout in edge FiLM MLP")

    # Downstream head SE reduction (GraphFiLM+SENET head)
    parser.add_argument("--head_se_reduction", type=int, default=None, help="SE reduction ratio for downstream SENET head")

    # Aux: high-dimensional descriptor alignment (optional)
    parser.add_argument("--aux_morgan_fp", action="store_true", help="Aux task: reconstruct Morgan fingerprint (BCE) from graph_repr")
    parser.add_argument(
        "--aux_targets",
        type=str,
        default="",
        help="Comma-separated aux targets to reconstruct from graph_repr, e.g. 'morgan_fp,maccs_fp,daylight_fg_counts,e3fp' or 'all'",
    )
    parser.add_argument("--e3fp_bits", type=int, default=1024, help="Folded E3FP bit vector length (default: 1024)")
    parser.add_argument("--e3fp_level", type=int, default=5, help="E3FP iteration level (default: 5)")
    parser.add_argument("--e3fp_radius_multiplier", type=float, default=1.718, help="E3FP radius multiplier (default: 1.718)")
    parser.add_argument("--e3fp_no_stereo", action="store_true", help="Disable stereochemistry in E3FP")
    parser.add_argument("--e3fp_num_workers", type=int, default=0, help="Workers to compute E3FP at startup (0=single process)")
    parser.add_argument(
        "--e3fp_loss",
        type=str,
        default="bce",
        choices=["bce", "tanimoto", "bce+tanimoto"],
        help="Aux loss for E3FP bits",
    )
    parser.add_argument("--e3fp_pos_weight", type=float, default=0.0, help="Positive class weight for E3FP BCE (0=auto estimate)")
    parser.add_argument("--e3fp_pos_weight_samples", type=int, default=20000, help="Max samples to estimate E3FP pos_weight when auto")
    parser.add_argument("--aux_weight", type=float, default=0.1, help="Weight for auxiliary loss (default: 0.1)")
    parser.add_argument("--aux_debug", action="store_true", help="Print main/aux loss occasionally to verify aux branch is active")

    args = parser.parse_args()
    _init_distributed_from_env(args)
    _maybe_autofill_paths(args)
    main(args)

    if _dist_is_initialized():
        dist.barrier()
