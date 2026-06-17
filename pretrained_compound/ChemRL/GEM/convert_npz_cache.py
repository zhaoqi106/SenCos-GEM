#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert a directory of part-*.npz shards between compressed/uncompressed formats.

This avoids recomputing RDKit/3D features: it only re-saves existing npz shards.

Example:
  python3 convert_npz_cache.py \
    --src /path/to/cached_zinc20m_geopred \
    --dst /path/to/cached_zinc20m_geopred_uncompressed \
    --uncompressed \
    --num_workers 16
"""

import argparse
import os
from os.path import join
from glob import glob
import multiprocessing as mp

import numpy as np

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None


def _convert_one(args_tuple):
    src_fp, dst_fp, compress, overwrite = args_tuple
    if (not overwrite) and os.path.exists(dst_fp) and os.path.getsize(dst_fp) > 0:
        return "skip"

    os.makedirs(os.path.dirname(dst_fp), exist_ok=True)
    with np.load(src_fp, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}

    # NOTE: np.savez* appends ".npz" if the filename does not end with ".npz".
    # Ensure our temp path ends with ".npz" so os.replace can find it.
    tmp = dst_fp + ".tmp.npz"
    if compress:
        np.savez_compressed(tmp, **data)
    else:
        np.savez(tmp, **data)
    os.replace(tmp, dst_fp)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, required=True, help="Source cache dir containing part-*.npz")
    ap.add_argument("--dst", type=str, required=True, help="Destination cache dir")
    mode = ap.add_mutually_exclusive_group(required=False)
    mode.add_argument("--compressed", dest="compress", action="store_true", help="Write compressed npz (default).")
    mode.add_argument("--uncompressed", dest="compress", action="store_false", help="Write uncompressed npz.")
    ap.set_defaults(compress=True)
    ap.add_argument("--num_workers", type=int, default=0, help="Multiprocessing workers (0=single process).")
    ap.add_argument("--overwrite", action="store_true", default=False, help="Overwrite existing dst files.")
    args = ap.parse_args()

    src = args.src
    dst = args.dst
    files = sorted(glob(join(src, "part-*.npz")))
    if not files:
        raise RuntimeError(f"No part-*.npz found under src={src}")

    tasks = []
    for fp in files:
        out_fp = join(dst, os.path.basename(fp))
        tasks.append((fp, out_fp, bool(args.compress), bool(args.overwrite)))

    print(f"[convert_npz_cache] src={src}")
    print(f"[convert_npz_cache] dst={dst}")
    print(f"[convert_npz_cache] files={len(tasks)} compress={bool(args.compress)} workers={int(args.num_workers)} overwrite={bool(args.overwrite)}")

    ok = skip = 0
    if int(args.num_workers) > 0:
        ctx = mp.get_context("fork") if hasattr(mp, "get_context") else mp
        with ctx.Pool(processes=int(args.num_workers)) as p:
            it = p.imap_unordered(_convert_one, tasks, chunksize=1)
            if tqdm is not None:
                it = tqdm(it, total=len(tasks), desc="convert", unit="file", dynamic_ncols=True)
            for r in it:
                if r == "ok":
                    ok += 1
                else:
                    skip += 1
    else:
        it = tasks
        if tqdm is not None:
            it = tqdm(it, total=len(tasks), desc="convert", unit="file", dynamic_ncols=True)
        for t in it:
            r = _convert_one(t)
            if r == "ok":
                ok += 1
            else:
                skip += 1

    print(f"[convert_npz_cache] done ok={ok} skip={skip}")


if __name__ == "__main__":
    main()

