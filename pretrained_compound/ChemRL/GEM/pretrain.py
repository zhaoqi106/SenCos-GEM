#!/usr/bin/python
#-*-coding:utf-8-*-
#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
GEM pretrain
"""

import os
from os.path import join, exists, basename
import sys
import argparse
import time
import numpy as np
from glob import glob
import logging
import itertools
import multiprocessing as mp
import json
import random
from collections import deque
from contextlib import nullcontext
from queue import Queue
from threading import Thread

import torch
import torch.distributed as dist
try:
    # New API (PyTorch 2.x): torch.amp.autocast / torch.amp.GradScaler
    from torch.amp import autocast as _autocast  # type: ignore
    from torch.amp import GradScaler  # type: ignore
    _AUTOCAST_NEEDS_DEVICE = True
except Exception:
    # Fallback for older PyTorch
    from torch.cuda.amp import autocast as _autocast  # type: ignore
    from torch.cuda.amp import GradScaler  # type: ignore
    _AUTOCAST_NEEDS_DEVICE = False
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch_geometric.data import Data 

try:
    # Optional: progress bar for huge preprocessing jobs.
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None


script_path = os.path.realpath(__file__) # Get the real path of the current script
script_dir = os.path.dirname(script_path)
project_root = os.path.abspath(os.path.join(script_dir, "../../..")) 
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pahelix.datasets.inmemory_dataset import InMemoryDataset
from pahelix.utils import load_json_config
from pahelix.featurizers.gem_featurizer import GeoPredTransformFn, GeoPredCollateFn
from pahelix.model_zoo.gem_model import GeoGNNModel, GeoPredModel
from src.utils import exempt_parameters
from pahelix.utils.data_utils import save_data_list_to_npz, load_npz_to_data_list


_WORKER_TRANSFORM_FN = None


def _dist_is_initialized() -> bool:
    try:
        return dist.is_available() and dist.is_initialized()
    except Exception:
        return False


def _get_rank() -> int:
    if _dist_is_initialized():
        try:
            return int(dist.get_rank())
        except Exception:
            return 0
    return 0


def _get_local_rank() -> int:
    # torchrun sets LOCAL_RANK; slurm often sets SLURM_LOCALID.
    for k in ("LOCAL_RANK", "SLURM_LOCALID"):
        v = os.environ.get(k, None)
        if v is not None and str(v).strip() != "":
            try:
                return int(v)
            except Exception:
                pass
    return 0


def _init_transform_worker(pretrain_tasks, mask_ratio, debug: bool = False):
    global _WORKER_TRANSFORM_FN
    _WORKER_TRANSFORM_FN = GeoPredTransformFn(pretrain_tasks, mask_ratio, verbose=bool(debug))


def _set_geo_consistency_weight(model, weight: float):
    """Set geometry consistency weight on model (supports DDP-wrapped)."""
    m = model.module if hasattr(model, "module") else model
    if hasattr(m, "set_geo_consistency_weight"):
        m.set_geo_consistency_weight(weight)


def _resolve_cached_npz_files(npz_dir: str):
    """List cached shard files and split them across DDP ranks by file index."""
    files = sorted(glob(join(npz_dir, "*.npz")))
    if getattr(dist, "is_available", lambda: False)() and _dist_is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        files = [fp for i, fp in enumerate(files) if (i % world_size) == rank]
    return files


def _get_npz_sample_count(npz_file: str) -> int:
    """Read sample count from one cached npz shard without materializing all records."""
    merged = np.load(npz_file, allow_pickle=True)
    try:
        seq_names = sorted(name for name in merged.files if name.endswith(".seq_len"))
        if len(seq_names) == 0:
            raise RuntimeError(f"No '.seq_len' metadata found in cached shard: {npz_file}")
        return int(len(merged[seq_names[0]]))
    finally:
        try:
            merged.close()
        except Exception:
            pass


def _build_stream_segments(file_infos, sample_start: int = 0, sample_end: int | None = None):
    """
    Convert a list of (npz_file, count) into local [start, end) slices per shard.
    The split semantics match concatenating all local shards then slicing by sample index.
    """
    total = int(sum(int(cnt) for _, cnt in file_infos))
    sample_start = max(0, int(sample_start))
    if sample_end is None:
        sample_end = total
    sample_end = max(sample_start, min(total, int(sample_end)))

    segments = []
    cursor = 0
    for fp, cnt in file_infos:
        cnt = int(cnt)
        next_cursor = cursor + cnt
        seg_start = max(sample_start, cursor)
        seg_end = min(sample_end, next_cursor)
        if seg_start < seg_end:
            local_start = int(seg_start - cursor)
            local_end = int(seg_end - cursor)
            segments.append((str(fp), local_start, local_end, local_end - local_start))
        cursor = next_cursor
    return segments, int(sample_end - sample_start), total


class NPZShardReader:
    """Lazy view over one cached npz shard without materializing all samples at once."""
    def __init__(self, npz_file: str):
        self.npz_file = str(npz_file)
        self._merged = np.load(self.npz_file, allow_pickle=True)
        self.names = sorted(
            name for name in self._merged.files
            if not name.endswith(".seq_len") and not name.endswith(".singular")
        )
        if len(self.names) == 0:
            raise RuntimeError(f"No payload arrays found in cached shard: {self.npz_file}")

        self.values = {}
        self.singular = {}
        self.offsets = {}
        self.length = None
        for name in self.names:
            values = self._merged[name]
            seq_lens = np.asarray(self._merged[name + ".seq_len"], dtype=np.int64)
            singular = int(np.asarray(self._merged[name + ".singular"]).reshape(-1)[0])
            offsets = np.zeros(len(seq_lens) + 1, dtype=np.int64)
            np.cumsum(seq_lens, out=offsets[1:])
            self.values[name] = values
            self.singular[name] = singular
            self.offsets[name] = offsets
            if self.length is None:
                self.length = int(len(seq_lens))
        self.length = int(self.length or 0)

    def __len__(self):
        return int(self.length)

    def get_sample(self, idx: int):
        idx = int(idx)
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)
        out = {}
        for name in self.names:
            offsets = self.offsets[name]
            start = int(offsets[idx])
            end = int(offsets[idx + 1])
            if self.singular[name]:
                out[name] = self.values[name][start]
            else:
                out[name] = self.values[name][start:end]
        return out

    def close(self):
        try:
            self._merged.close()
        except Exception:
            pass


class NPZShardIterableDataset(IterableDataset):
    """
    Iterable dataset over cached npz shards.
    Uses DataLoader workers to parallelize shard decoding and collate_fn execution.
    """
    def __init__(
        self,
        file_infos,
        *,
        sample_start: int = 0,
        sample_end: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.file_infos = [(str(fp), int(cnt)) for fp, cnt in file_infos]
        self.segments, self.total_samples, self.local_total_samples = _build_stream_segments(
            self.file_infos,
            sample_start=sample_start,
            sample_end=sample_end,
        )
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = mp.Value("i", 0)

    def __len__(self):
        return int(self.total_samples)

    def set_epoch(self, epoch: int):
        try:
            with self._epoch.get_lock():
                self._epoch.value = int(epoch)
        except Exception:
            self._epoch.value = int(epoch)

    def _get_epoch(self) -> int:
        try:
            return int(self._epoch.value)
        except Exception:
            return 0

    def __iter__(self):
        if self.total_samples <= 0:
            return iter(())

        epoch = self._get_epoch()
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else int(worker_info.id)
        worker_count = 1 if worker_info is None else int(worker_info.num_workers)

        epoch_seed = int(self.seed + epoch)
        rng = random.Random(epoch_seed)
        segments = list(self.segments)
        if self.shuffle and len(segments) > 1:
            rng.shuffle(segments)

        seg_pairs = list(enumerate(segments))
        if worker_count > 1:
            seg_pairs = [pair for i, pair in enumerate(seg_pairs) if (i % worker_count) == worker_id]

        for seg_order, segment in seg_pairs:
            fp, local_start, local_end, _ = segment
            seg_rng = random.Random(epoch_seed + int(seg_order) * 1000003 + int(worker_id) * 10007)
            reader = NPZShardReader(fp)
            try:
                indices = list(range(int(local_start), int(local_end)))
                if self.shuffle and len(indices) > 1:
                    seg_rng.shuffle(indices)
                for idx in indices:
                    yield reader.get_sample(idx)
            finally:
                reader.close()


class NPZShardStreamingLoader:
    """
    Stream cached npz shards one shard at a time to avoid loading all cached data into RAM.
    Shard order and in-shard sample order can be shuffled per epoch.
    """
    def __init__(
        self,
        file_infos,
        *,
        batch_size: int,
        collate_fn,
        shuffle: bool,
        sample_start: int = 0,
        sample_end: int | None = None,
        seed: int = 0,
        prefetch_shards: int = 1,
    ):
        self.file_infos = [(str(fp), int(cnt)) for fp, cnt in file_infos]
        self.batch_size = int(batch_size)
        self.collate_fn = collate_fn
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.prefetch_shards = max(1, int(prefetch_shards))
        self.segments, self.total_samples, self.local_total_samples = _build_stream_segments(
            self.file_infos,
            sample_start=sample_start,
            sample_end=sample_end,
        )
        self._epoch = 0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        if self.total_samples <= 0:
            return 0
        return int((self.total_samples + self.batch_size - 1) / self.batch_size)

    def _load_one_segment(self, segment, *, seg_seed: int):
        fp, local_start, local_end, seg_count = segment
        data_list = load_npz_to_data_list(fp)
        if local_start != 0 or local_end != len(data_list):
            data_list = data_list[local_start:local_end]
        if self.shuffle and len(data_list) > 1:
            rng = random.Random(int(seg_seed))
            rng.shuffle(data_list)
        return data_list

    def __iter__(self):
        if self.total_samples <= 0:
            return iter(())
        return self._iter_impl()

    def _iter_impl(self):
        epoch_seed = int(self.seed + self._epoch)
        rng = random.Random(epoch_seed)
        segments = list(self.segments)
        if self.shuffle and len(segments) > 1:
            rng.shuffle(segments)
        seg_seeds = [rng.randrange(0, 2**31 - 1) for _ in segments]

        q: Queue = Queue(maxsize=self.prefetch_shards)
        sentinel = object()

        def _producer():
            try:
                for seg, seg_seed in zip(segments, seg_seeds):
                    q.put(("data", self._load_one_segment(seg, seg_seed=seg_seed)))
            except Exception as exc:
                q.put(("error", exc))
            finally:
                q.put(("done", sentinel))

        th = Thread(target=_producer, daemon=True)
        th.start()

        batch = []
        while True:
            kind, payload = q.get()
            if kind == "error":
                raise payload
            if kind == "done":
                break

            shard_data = payload
            try:
                for sample in shard_data:
                    batch.append(sample)
                    if len(batch) >= self.batch_size:
                        yield self.collate_fn(batch)
                        batch = []
            finally:
                del shard_data

        if len(batch) > 0:
            yield self.collate_fn(batch)


def _test_enabled(args) -> bool:
    """Whether to run per-epoch evaluation on a held-out test split."""
    try:
        return bool(getattr(args, "enable_test", False)) and float(getattr(args, "test_ratio", 0.0)) > 0.0
    except Exception:
        return bool(getattr(args, "enable_test", False))


def _transform_smiles_worker(item):
    try:
        # item can be either:
        # - "SMILES" (str) [legacy]
        # - (file_idx, line_idx, "SMILES") for resume bookkeeping
        if isinstance(item, tuple) and len(item) == 3:
            fi, li, smiles = item
            out = _WORKER_TRANSFORM_FN(smiles)
            return (int(fi), int(li), out)
        return _WORKER_TRANSFORM_FN(item)
    except Exception:
        if isinstance(item, tuple) and len(item) == 3:
            fi, li, _ = item
            return (int(fi), int(li), None)
        return None


def _iter_smiles_from_parts(data_path: str):
    """
    Yield SMILES lines from data_path/part-* (or all files), skipping blank lines and a header 'smiles'.
    """
    files = _list_smiles_files(data_path)

    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.lower() == "smiles":
                    continue
                yield s


def _list_smiles_files(data_path: str):
    # Accept either a directory of part-* files OR a single SMILES file.
    if os.path.isfile(data_path):
        return [data_path]
    if not os.path.isdir(data_path):
        raise RuntimeError(f"data_path does not exist or is not a directory/file: {data_path}")

    files = sorted(glob(join(data_path, "part-*")))
    if not files:
        files = sorted(glob(join(data_path, "*")))
        files = [f for f in files if os.path.isfile(f) and not os.path.basename(f).startswith(".")]
    if not files:
        raise RuntimeError(f"No files found under data_path directory: {data_path}")
    return files


def _iter_smiles_with_pos(files, *, start_file_idx: int = 0, start_line_idx: int = 0):
    """
    Yield (file_idx, line_idx, smiles) from a list of files.
    - line_idx counts physical lines (0-based) within each file.
    - skips blank lines and a header line exactly equal to 'smiles' (case-insensitive).
    """
    for fi in range(int(start_file_idx), len(files)):
        fp = files[fi]
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for li, line in enumerate(f):
                if fi == int(start_file_idx) and li < int(start_line_idx):
                    continue
                s = line.strip()
                if not s:
                    continue
                if s.lower() == "smiles":
                    continue
                yield fi, li, s


def _load_resume_state(state_path: str):
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_resume_state(state_path: str, state: dict):
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, state_path)


def _next_part_index(out_dir: str):
    """Return next shard index based on existing part-*.npz files."""
    files = sorted(glob(join(out_dir, "part-*.npz")))
    if not files:
        return 0
    mx = -1
    for fp in files:
        base = os.path.basename(fp)
        try:
            n = int(base.split("-")[1].split(".")[0])
            mx = max(mx, n)
        except Exception:
            continue
    return mx + 1


def preprocess_to_cache(args, model_config):
    """
    Precompute GeoPredTransformFn(smiles)->graph dicts and write to a npz shard directory.
    This is intended for huge corpora like zinc20m_smiles.
    """
    out_dir = args.cached_data_path
    if not out_dir:
        raise ValueError("--cached_data_path must be set in --task data mode (directory path).")
    os.makedirs(out_dir, exist_ok=True)

    pretrain_tasks = model_config["pretrain_tasks"]
    mask_ratio = model_config["mask_ratio"]
    max_per_file = int(getattr(args, "max_num_per_file", 10000) or 10000)
    num_workers = int(getattr(args, "preprocess_num_workers", 0) or 0)
    chunksize = int(getattr(args, "preprocess_chunksize", 128) or 128)
    resume = bool(getattr(args, "resume", True))
    rewind_lines = int(getattr(args, "resume_rewind_lines", 0) or 0)
    state_path = str(getattr(args, "resume_state_path", "") or join(out_dir, ".state.json"))
    npz_compress = bool(getattr(args, "npz_compress", True))

    print(f"[preprocess] input={args.data_path} output={out_dir}")
    print(f"[preprocess] workers={num_workers} chunksize={chunksize} max_num_per_file={max_per_file} npz_compress={npz_compress}")

    files = _list_smiles_files(args.data_path)

    # Resume support: continue writing shard indices and restart reading near last checkpoint.
    start_file_idx = 0
    start_line_idx = 0
    part_idx = 0
    if resume:
        part_idx = _next_part_index(out_dir)
        st = _load_resume_state(state_path)
        if isinstance(st, dict):
            try:
                start_file_idx = int(st.get("file_idx", 0))
                start_line_idx = int(st.get("line_idx", 0))
            except Exception:
                start_file_idx, start_line_idx = 0, 0
        print(f"[preprocess][resume] next_part_idx={part_idx} start_at file_idx={start_file_idx} line_idx={start_line_idx}")

    buf = []
    written = 0

    # Track in-flight positions to checkpoint safely without a fixed rewind.
    pending_pos = deque()  # input order: positions submitted to workers but not yet confirmed done
    done_pos = set()       # positions completed but not yet popped from pending_pos
    last_generated = None  # last position generated from iterator (file_idx, line_idx)
    history_pos = deque(maxlen=max(0, rewind_lines)) if rewind_lines > 0 else None

    def _next_pos_after(pos):
        # pos is (fi, li) where li is physical line index; next start is li+1 in same file.
        fi, li = pos
        return int(fi), int(li) + 1

    def _resume_point():
        # Earliest safe restart point: first not-yet-confirmed input position.
        if pending_pos:
            return pending_pos[0]
        if last_generated is None:
            return (int(start_file_idx), int(start_line_idx))
        return _next_pos_after(last_generated)

    def pos_iter():
        nonlocal last_generated
        for fi, li, smi in _iter_smiles_with_pos(files, start_file_idx=start_file_idx, start_line_idx=start_line_idx):
            pos = (int(fi), int(li))
            last_generated = pos
            pending_pos.append(pos)
            if history_pos is not None:
                history_pos.append(pos)
            yield (int(fi), int(li), smi)

    smiles_iter = pos_iter()
    show_bar = (tqdm is not None) and (not args.distributed or dist.get_rank() == 0)

    def checkpoint_state():
        if not resume:
            return
        # Default (rewind_lines==0): checkpoint to the earliest not-yet-confirmed position.
        fi, li = _resume_point()
        # Optional: if user requests rewind, go back to oldest retained position in history window.
        if rewind_lines > 0 and history_pos:
            fi, li = history_pos[0]
        st = {
            "data_path": args.data_path,
            "out_dir": out_dir,
            "files": [os.path.basename(x) for x in files],
            "file_idx": int(fi),
            "line_idx": int(li),
            "next_part_idx": int(part_idx),
            "written": int(written),
            "max_num_per_file": int(max_per_file),
            "preprocess_num_workers": int(num_workers),
            "preprocess_chunksize": int(chunksize),
            "resume_rewind_lines": int(rewind_lines),
            "pending_inflight": int(len(pending_pos)),
            "npz_compress": bool(npz_compress),
            "timestamp": time.time(),
        }
        try:
            _write_resume_state(state_path, st)
        except Exception as e:
            print(f"[preprocess][resume] failed to write state: {e}")

    if num_workers > 0:
        ctx = mp.get_context("fork") if hasattr(mp, "get_context") else mp
        with ctx.Pool(
            processes=num_workers,
            initializer=_init_transform_worker,
            initargs=(pretrain_tasks, mask_ratio, bool(args.DEBUG)),
        ) as p:
            it = p.imap_unordered(_transform_smiles_worker, smiles_iter, chunksize=max(1, chunksize))
            if show_bar:
                it = tqdm(it, desc="preprocess", unit="smiles", dynamic_ncols=True)
            for item in it:
                # item is either Data/None (legacy) or (fi, li, Data/None)
                if isinstance(item, tuple) and len(item) == 3:
                    fi, li, out = item
                    pos = (int(fi), int(li))
                    done_pos.add(pos)
                    # advance frontier
                    while pending_pos and pending_pos[0] in done_pos:
                        done_pos.discard(pending_pos[0])
                        pending_pos.popleft()
                else:
                    out = item

                if out is None:
                    continue
                buf.append(out)
                if len(buf) >= max_per_file:
                    fn = join(out_dir, f"part-{part_idx:06d}.npz")
                    save_data_list_to_npz(buf, fn, compress=npz_compress)
                    written += len(buf)
                    buf.clear()
                    part_idx += 1
                    checkpoint_state()
                    if part_idx % 10 == 0:
                        print(f"[preprocess] wrote {written} samples -> {part_idx} shards")
    else:
        transform_fn = GeoPredTransformFn(pretrain_tasks, mask_ratio, verbose=bool(args.DEBUG))
        it = smiles_iter
        if show_bar:
            it = tqdm(it, desc="preprocess", unit="smiles", dynamic_ncols=True)
        for fi, li, smi in it:
            out = transform_fn(smi)
            pos = (int(fi), int(li))
            done_pos.add(pos)
            while pending_pos and pending_pos[0] in done_pos:
                done_pos.discard(pending_pos[0])
                pending_pos.popleft()
            if out is None:
                continue
            buf.append(out)
            if len(buf) >= max_per_file:
                fn = join(out_dir, f"part-{part_idx:06d}.npz")
                save_data_list_to_npz(buf, fn, compress=npz_compress)
                written += len(buf)
                buf.clear()
                part_idx += 1
                checkpoint_state()
                if part_idx % 10 == 0:
                    print(f"[preprocess] wrote {written} samples -> {part_idx} shards")

    if buf:
        fn = join(out_dir, f"part-{part_idx:06d}.npz")
        save_data_list_to_npz(buf, fn, compress=npz_compress)
        written += len(buf)
        buf.clear()
        part_idx += 1
        checkpoint_state()

    print(f"[preprocess] DONE wrote {written} samples into {part_idx} npz shards at {out_dir}")


def train(args, model, optimizer, data_gen, scaler: GradScaler | None = None, epoch_id: int | None = None):
    """tbd"""
    model.train()
    epoch_target = getattr(data_gen, "dataset", data_gen)
    if epoch_id is not None and hasattr(epoch_target, "set_epoch"):
        try:
            epoch_target.set_epoch(int(epoch_id))
        except Exception:
            pass
    
    steps = get_steps_per_epoch(args, data_gen)
    step = 0
    list_loss = []

    it = data_gen
    show_bar = (tqdm is not None) and bool(getattr(args, "progress_bar", True)) and (not getattr(args, "distributed", False) or _get_rank() == 0)
    bar = None
    if show_bar:
        bar = tqdm(total=steps, desc="train", unit="step", dynamic_ncols=True)

    for graph_dict, feed_dict in it:
        if getattr(args, "distributed", False) and bool(getattr(args, "DEBUG", False)):
            print('rank:%s step:%s' % (_get_rank(), step))
        # if dist.get_rank() == 1:
        #     time.sleep(100000)
        # Move graph objects to device
        for k in graph_dict:
            graph_dict[k] = graph_dict[k].to('cuda', non_blocking=True)
        # Move feed_dict tensors to device
        for k in feed_dict:
            feed_dict[k] = feed_dict[k].to('cuda', non_blocking=True)

        amp_enabled = bool(getattr(args, "amp", False))
        optimizer.zero_grad(set_to_none=True)
        if amp_enabled:
            amp_ctx = _autocast("cuda", enabled=True) if _AUTOCAST_NEEDS_DEVICE else _autocast(enabled=True)
        else:
            amp_ctx = nullcontext()
        with amp_ctx:
            train_loss = model(graph_dict, feed_dict)
            if isinstance(train_loss, torch.Tensor) and train_loss.numel() > 1:
                train_loss = train_loss.mean()

        if scaler is not None and scaler.is_enabled():
            scaler.scale(train_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            train_loss.backward()
            optimizer.step()

        loss_val = float(train_loss.detach().float().item())
        list_loss.append(loss_val)
        step += 1
        if bar is not None:
            bar.update(1)
            if step % 20 == 0:
                try:
                    bar.set_postfix(loss=f"{loss_val:.4f}")
                except Exception:
                    pass
        if step >= steps:
            break
    if bar is not None:
        bar.close()
    return np.mean(list_loss)


@torch.no_grad()
def evaluate(args, model, test_dataset, collate_fn):
    """tbd"""
    model.eval()
    if hasattr(test_dataset, "get_data_loader"):
        data_gen = test_dataset.get_data_loader(
                batch_size=args.batch_size, 
                num_workers=args.num_workers, 
                shuffle=False, 
                collate_fn=collate_fn)
    else:
        data_gen = test_dataset

    dict_loss = {'loss': []}
    for graph_dict, feed_dict in data_gen:
        # Move graph objects to device
        for k in graph_dict:
            graph_dict[k] = graph_dict[k].to('cuda', non_blocking=True)
        # Move feed_dict tensors to device
        for k in feed_dict:
            feed_dict[k] = feed_dict[k].to('cuda', non_blocking=True)
        amp_enabled = bool(getattr(args, "amp", False))
        if amp_enabled:
            amp_ctx = _autocast("cuda", enabled=True) if _AUTOCAST_NEEDS_DEVICE else _autocast(enabled=True)
        else:
            amp_ctx = nullcontext()
        with amp_ctx:
            loss, sub_losses = model(graph_dict, feed_dict, return_subloss=True)

        for name in sub_losses:
            if not name in dict_loss:
                dict_loss[name] = []
            v_np = sub_losses[name].detach().cpu().numpy()
            dict_loss[name].append(v_np)
        dict_loss['loss'].append(float(loss.detach().float().item()))
    dict_loss = {name: np.mean(dict_loss[name]) for name in dict_loss}
    return dict_loss


def get_steps_per_epoch(args, data_gen=None):
    """tbd"""
    if args.dataset == 'zinc':
        if _test_enabled(args):
            train_frac = max(0.0, min(1.0, 1 - float(args.test_ratio)))
        else:
            train_frac = 1.0
        train_num = int(20000000 * train_frac)
    else:
        raise ValueError(args.dataset)
    if args.DEBUG:
        train_num = 100
    steps_per_epoch = int(train_num / args.batch_size)
    if args.distributed:
        steps_per_epoch = int(steps_per_epoch / dist.get_world_size())
    if data_gen is not None:
        try:
            steps_per_epoch = min(int(steps_per_epoch), int(len(data_gen)))
        except Exception:
            pass
    # Ensure all ranks run the same number of steps to avoid DDP hangs.
    if getattr(args, "distributed", False) and _dist_is_initialized():
        try:
            t = torch.tensor([steps_per_epoch], device="cuda", dtype=torch.long)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            steps_per_epoch = int(t.item())
        except Exception:
            pass
    return max(1, int(steps_per_epoch))


def load_smiles_to_dataset(data_path):
    """tbd"""
    files = sorted(glob('%s/*' % data_path))
    data_list = []
    for file in files:
        with open(file, 'r') as f:
            tmp_data_list = [line.strip() for line in f.readlines()]
        data_list.extend(tmp_data_list)
    dataset = InMemoryDataset(data_list=data_list)
    return dataset


def main(args):
    """tbd"""
    if bool(getattr(args, "tf32", False)) and torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

    compound_encoder_config = load_json_config(args.compound_encoder_config)
    model_config = load_json_config(args.model_config)
    if not args.dropout_rate is None:
        compound_encoder_config['dropout_rate'] = args.dropout_rate
        model_config['dropout_rate'] = args.dropout_rate

    # Dynamic multi-task loss re-weighting (SCAGE-style).
    # Only affects GeoPredModel loss aggregation; preprocessing is unaffected.
    model_config["dynamic_mt_loss"] = bool(getattr(args, "dynamic_mt_loss", True))
    model_config["dynamic_mt_batch_considered"] = int(getattr(args, "dynamic_mt_batch_considered", 200))

    if getattr(args, "distributed", False):
        local_rank = _get_local_rank()
        torch.cuda.set_device(local_rank)
    compound_encoder = GeoGNNModel(compound_encoder_config).to('cuda')
    model = GeoPredModel(model_config, compound_encoder).to('cuda')
    if getattr(args, "distributed", False):
        local_rank = _get_local_rank()
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler(enabled=bool(getattr(args, "amp", False)))
    # Printing all parameters is very slow/noisy; skip for --task data by default.
    print('Total param num: %s' % (len(list(model.parameters()))))
    if getattr(args, "task", "train") != "data" or bool(getattr(args, "print_params", False)):
        for i, (name, param) in enumerate(model.named_parameters()):
            print(i, name, param.shape)

    if not args.init_model is None and not args.init_model == "":
        compound_encoder.load_state_dict(torch.load(args.init_model))
        print('Load state_dict from %s' % args.init_model)

    # data-only: preprocess and exit
    if getattr(args, "task", "train") == "data":
        preprocess_to_cache(args, model_config)
        return
    
    # Generate cached_data_path if not provided
    if args.cached_data_path is None:
        cache_dir = './cached_data'
        os.makedirs(cache_dir, exist_ok=True)
        data_file_name = os.path.basename(args.data_path.strip('/')) # Remove trailing slash if any
        args.cached_data_path = os.path.join(cache_dir, f'cached_{data_file_name}.npz')
        print('No cached_data_path provided. Auto-generating: %s' % args.cached_data_path)

    test_enabled = _test_enabled(args)
    if not test_enabled:
        print("Testing disabled: skip held-out test split and per-epoch evaluate().")

    collate_fn = GeoPredCollateFn(
            atom_names=compound_encoder_config['atom_names'],
            bond_names=compound_encoder_config['bond_names'], 
            bond_float_names=compound_encoder_config['bond_float_names'],
            bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
            pretrain_tasks=model_config['pretrain_tasks'],
            mask_ratio=model_config['mask_ratio'],
            Cm_vocab=model_config['Cm_vocab'])

    # get dataset
    train_dataset = None
    test_dataset = None
    train_data_gen = None
    test_eval_source = None
    if exists(args.cached_data_path):
        print('Loading dataset from cached_data_path: %s' % args.cached_data_path)
        load_workers = int(getattr(args, "load_num_workers", 0) or 0)
        if os.path.isdir(args.cached_data_path):
            files = _resolve_cached_npz_files(args.cached_data_path)
            if len(files) == 0:
                raise RuntimeError(f"No .npz shard files found under cached_data_path: {args.cached_data_path}")
            file_infos = [(fp, _get_npz_sample_count(fp)) for fp in files]
            local_total_samples = int(sum(cnt for _, cnt in file_infos))
            if test_enabled:
                train_sample_count = int(local_total_samples * (1 - args.test_ratio))
                test_sample_count = int(local_total_samples - train_sample_count)
            else:
                train_sample_count = int(local_total_samples)
                test_sample_count = 0
            rank_seed = 20260318 + (_get_rank() * 1000003)
            stream_prefetch_shards = int(getattr(args, "stream_prefetch_shards", 1) or 1)
            stream_num_workers = int(getattr(args, "num_workers", 0) or 0)
            if stream_num_workers > 0:
                train_stream_dataset = NPZShardIterableDataset(
                    file_infos,
                    sample_start=0,
                    sample_end=train_sample_count,
                    shuffle=True,
                    seed=rank_seed,
                )
                train_data_gen = DataLoader(
                    train_stream_dataset,
                    batch_size=args.batch_size,
                    num_workers=stream_num_workers,
                    shuffle=False,
                    collate_fn=collate_fn,
                    pin_memory=True,
                    persistent_workers=True,
                    prefetch_factor=max(1, stream_prefetch_shards),
                )
                if test_enabled and test_sample_count > 0:
                    test_stream_dataset = NPZShardIterableDataset(
                        file_infos,
                        sample_start=train_sample_count,
                        sample_end=local_total_samples,
                        shuffle=False,
                        seed=rank_seed + 17,
                    )
                    test_eval_source = DataLoader(
                        test_stream_dataset,
                        batch_size=args.batch_size,
                        num_workers=stream_num_workers,
                        shuffle=False,
                        collate_fn=collate_fn,
                        pin_memory=True,
                        persistent_workers=True,
                        prefetch_factor=max(1, stream_prefetch_shards),
                    )
                print(
                    f"[stream] mp shard loader enabled: local_shards={len(file_infos)} "
                    f"local_samples={local_total_samples} workers={stream_num_workers} "
                    f"prefetch_factor={max(1, stream_prefetch_shards)}"
                )
            else:
                train_data_gen = NPZShardStreamingLoader(
                    file_infos,
                    batch_size=args.batch_size,
                    collate_fn=collate_fn,
                    shuffle=True,
                    sample_start=0,
                    sample_end=train_sample_count,
                    seed=rank_seed,
                    prefetch_shards=stream_prefetch_shards,
                )
                if test_enabled and test_sample_count > 0:
                    test_eval_source = NPZShardStreamingLoader(
                        file_infos,
                        batch_size=args.batch_size,
                        collate_fn=collate_fn,
                        shuffle=False,
                        sample_start=train_sample_count,
                        sample_end=local_total_samples,
                        seed=rank_seed + 17,
                        prefetch_shards=1,
                    )
                print(f"[stream] shard loader enabled: local_shards={len(file_infos)} local_samples={local_total_samples} prefetch_shards={stream_prefetch_shards}")
            print("Train/Test num: %s/%s" % (train_sample_count, test_sample_count))
        else:
            dataset = InMemoryDataset(npz_data_path=args.cached_data_path, load_num_workers=load_workers)
            if test_enabled:
                test_index = int(len(dataset) * (1 - args.test_ratio))
                train_dataset = dataset[:test_index]
                test_dataset = dataset[test_index:]
                print("Train/Test num: %s/%s" % (len(train_dataset), len(test_dataset)))
            else:
                train_dataset = dataset
                test_dataset = None
                print("Train/Test num: %s/%s" % (len(train_dataset), 0))
    else:
        dataset = load_smiles_to_dataset(args.data_path)
        if args.DEBUG:
            dataset = dataset[100:180]
        if args.distributed:
            world_size = dist.get_world_size()
            rank = dist.get_rank()
        else:
            world_size = 1
            rank = 0
        dataset = dataset[rank::world_size]
        smiles_lens = [len(smiles) for smiles in dataset]
        print('Total size:%s' % (len(dataset)))
        print('Dataset smiles min/max/avg length: %s/%s/%s' % (
                np.min(smiles_lens), np.max(smiles_lens), np.mean(smiles_lens)))
        transform_fn = GeoPredTransformFn(model_config['pretrain_tasks'], model_config['mask_ratio'], verbose=bool(args.DEBUG))
        tn = int(getattr(args, "preprocess_num_workers", 0) or 0)
        if tn > 0 and not args.DEBUG:
            print(f"Applying transform_fn with multiprocessing workers={tn} to {len(dataset.data_list)} samples...")
            dataset.transform(transform_fn, num_workers=tn, drop_none=True)
        else:
            print(f"Applying transform_fn (single-process) to {len(dataset.data_list)} samples...")
            new_data_list = []
            for i, data in enumerate(dataset.data_list):
                transformed_data = transform_fn(data)
                if transformed_data is not None:
                    new_data_list.append(transformed_data)
                if (i + 1) % 1000 == 0:
                    print(f"Processed {i + 1}/{len(dataset.data_list)} samples")
            dataset.data_list = new_data_list
        print(f"Finished applying transform_fn. New dataset size: {len(dataset.data_list)}")
        if args.cached_data_path:
            print('Saving dataset to cached_data_path: %s' % args.cached_data_path)
            dataset.save_data(args.cached_data_path)

        if test_enabled:
            test_index = int(len(dataset) * (1 - args.test_ratio))
            train_dataset = dataset[:test_index]
            test_dataset = dataset[test_index:]
            print("Train/Test num: %s/%s" % (len(train_dataset), len(test_dataset)))
        else:
            train_dataset = dataset
            test_dataset = None
            print("Train/Test num: %s/%s" % (len(train_dataset), 0))

    if train_data_gen is None:
        train_data_gen = train_dataset.get_data_loader(
                batch_size=args.batch_size, 
                num_workers=int(args.num_workers), 
                shuffle=True, 
                collate_fn=collate_fn,
                pin_memory=True,
                persistent_workers=bool(int(args.num_workers) > 0),
                prefetch_factor=2 if int(args.num_workers) > 0 else None)
    if test_eval_source is None:
        test_eval_source = test_dataset

    list_test_loss = []
    for epoch_id in range(args.max_epoch):
        # Warmup schedule for geometry consistency weight.
        base_geo_w = float(model_config.get("geo_consistency_weight", 0.0))
        geo_warmup_epochs = int(model_config.get("geo_consistency_warmup_epochs", 0) or 0)
        if geo_warmup_epochs > 0:
            scale = min(1.0, float(epoch_id + 1) / float(geo_warmup_epochs))
            cur_geo_w = base_geo_w * scale
        else:
            cur_geo_w = base_geo_w
        _set_geo_consistency_weight(model, cur_geo_w)
        if (not args.distributed or dist.get_rank() == 0) and geo_warmup_epochs > 0:
            print(f"geo_consistency_weight: {cur_geo_w:.4f} (base={base_geo_w}, warmup_epochs={geo_warmup_epochs})")
        s = time.time()
        train_loss = train(args, model, opt, train_data_gen, scaler=scaler, epoch_id=epoch_id)
        if test_enabled and test_eval_source is not None and len(test_eval_source) > 0:
            test_loss = evaluate(args, model, test_eval_source, collate_fn)
        else:
            test_loss = None
        if not args.distributed or dist.get_rank() == 0:
            os.makedirs(args.model_dir, exist_ok=True)
            torch.save(compound_encoder.state_dict(), 
                '%s/epoch%d.pth' % (args.model_dir, epoch_id))
            print("epoch:%d train/loss:%s" % (epoch_id, train_loss))
            if test_loss is not None:
                list_test_loss.append(test_loss['loss'])
                print("epoch:%d test/loss:%s" % (epoch_id, test_loss))
            else:
                print("epoch:%d test:disabled" % epoch_id)
            print("Time used:%ss" % (time.time() - s))
    
    if not args.distributed or dist.get_rank() == 0:
        if len(list_test_loss) > 0:
            print('Best epoch id:%s' % np.argmin(list_test_loss))
        else:
            print('Best epoch id: N/A (testing disabled)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=['train', 'data'], default='train',
                        help="train: run pretrain; data: only preprocess and write cached npz shards")
    parser.add_argument("--DEBUG", action='store_true', default=False)
    parser.add_argument("--distributed", action='store_true', default=False)

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--dataset", type=str, default='zinc')
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument("--enable_test", dest="enable_test", action="store_true",
                            help="Enable held-out test split and per-epoch evaluation.")
    test_group.add_argument("--disable_test", dest="enable_test", action="store_false",
                            help="Disable held-out test split and per-epoch evaluation (default).")
    parser.set_defaults(enable_test=False)
    parser.add_argument("--compound_encoder_config", type=str)
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--init_model", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--cached_data_path", type=str, default=None)
    # Mixed precision / TF32 knobs (speed).
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true",
                           help="Enable torch.cuda.amp mixed precision (default: disabled).")
    amp_group.add_argument("--no_amp", dest="amp", action="store_false",
                           help="Disable mixed precision.")
    parser.set_defaults(amp=False)
    tf32_group = parser.add_mutually_exclusive_group()
    tf32_group.add_argument("--tf32", dest="tf32", action="store_true",
                            help="Enable TF32 matmul on Ampere+ (default: disabled).")
    tf32_group.add_argument("--no_tf32", dest="tf32", action="store_false",
                            help="Disable TF32.")
    parser.set_defaults(tf32=False)
    # Dynamic multi-task loss re-weighting (ported from SCAGE).
    mt_group = parser.add_mutually_exclusive_group()
    mt_group.add_argument("--dynamic_mt_loss", dest="dynamic_mt_loss", action="store_true",
                          help="Enable dynamic multi-task loss re-weighting (default: enabled for training).")
    mt_group.add_argument("--no_dynamic_mt_loss", dest="dynamic_mt_loss", action="store_false",
                          help="Disable dynamic multi-task loss re-weighting (use plain sum).")
    parser.set_defaults(dynamic_mt_loss=False)
    parser.add_argument("--dynamic_mt_batch_considered", type=int, default=200,
                        help="Window size for dynamic mt loss statistics (default: 200).")
    parser.add_argument("--print_params", action="store_true", default=False,
                        help="Print all parameter names/shapes (default: False; auto-skipped for --task data).")
    parser.add_argument("--load_num_workers", type=int, default=0,
                        help="Multiprocess workers to load cached_data_path npz shards (0=single process).")
    parser.add_argument("--stream_prefetch_shards", type=int, default=1,
                        help="How many cached npz shards to prefetch in streaming mode (default: 1).")
    pb_group = parser.add_mutually_exclusive_group()
    pb_group.add_argument("--progress_bar", dest="progress_bar", action="store_true",
                          help="Show tqdm progress bar during training (default: True if tqdm installed).")
    pb_group.add_argument("--no_progress_bar", dest="progress_bar", action="store_false",
                          help="Disable progress bar.")
    parser.set_defaults(progress_bar=True)
    # Preprocess-only knobs (for --task data)
    parser.add_argument("--preprocess_num_workers", type=int, default=0,
                        help="Workers for preprocessing SMILES->GeoPred graphs (0=single process)")
    parser.add_argument("--preprocess_chunksize", type=int, default=128,
                        help="multiprocessing imap chunksize for preprocessing (default: 128)")
    parser.add_argument("--max_num_per_file", type=int, default=10000,
                        help="Max samples per output npz shard (default: 10000)")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true",
                              help="Enable resume for --task data mode (append shards; uses a state file).")
    resume_group.add_argument("--no_resume", dest="resume", action="store_false",
                              help="Disable resume (start from beginning; may overwrite existing part-*.npz).")
    parser.set_defaults(resume=True)
    parser.add_argument("--resume_state_path", type=str, default="",
                        help="Where to store resume state (default: <cached_data_path>/.state.json)")
    parser.add_argument("--resume_rewind_lines", type=int, default=0,
                        help="When checkpointing resume state, rewind this many input lines (default: 0).")
    npz_group = parser.add_mutually_exclusive_group()
    npz_group.add_argument("--npz_compress", dest="npz_compress", action="store_true",
                           help="Write npz shards with compression (smaller, slower).")
    npz_group.add_argument("--npz_uncompressed", dest="npz_compress", action="store_false",
                           help="Write npz shards without compression (bigger, faster).")
    parser.set_defaults(npz_compress=True)
    args = parser.parse_args()

    if args.distributed:
        dist.init_process_group(backend='nccl')

    main(args)