# -*- coding: utf-8 -*-
"""Convert the large RBP positional TSV into a numpy memmap cache.

Outputs a directory with values.npy ([site,30,6,7] float32), site_ids.txt and
metadata.json, matching the format expected by RBPPositionalMemmap.
The TSV is read in chunks so memory use stays bounded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--meta", required=True, help="sidecar .tsv.json with rbp/bin/feature order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunksize", type=int, default=4000)
    args = ap.parse_args()

    tsv = Path(args.tsv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    side = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    n_rbp = len(side["rbps"])
    n_bin = len(side["bins"])
    n_feat = len(side["features"])
    n_col = n_rbp * n_bin * n_feat

    # Total site count from sidecar; fall back to counting if absent.
    total = int(side.get("site_count", 0))
    if total <= 0:
        with tsv.open("r", encoding="utf-8") as fh:
            total = sum(1 for _ in fh) - 1

    values_path = out / "values.npy"
    mmap = np.lib.format.open_memmap(
        values_path, mode="w+", dtype=np.float32, shape=(total, n_rbp, n_bin, n_feat)
    )
    site_ids_path = out / "site_ids.txt"
    site_fh = site_ids_path.open("w", encoding="utf-8", newline="\n")

    written = 0
    reader = pd.read_csv(tsv, sep="\t", chunksize=args.chunksize, low_memory=False)
    for chunk in reader:
        ids = chunk["site_id"].astype(str).tolist()
        # feature columns keep the TSV header order; reshape assumes RBP x bin x feature
        vals = chunk.drop(columns=["site_id"]).to_numpy(dtype=np.float32)
        if vals.shape[1] != n_col:
            raise ValueError(f"Expected {n_col} feature cols, got {vals.shape[1]}")
        mmap[written:written + len(ids)] = vals.reshape(len(ids), n_rbp, n_bin, n_feat)
        for sid in ids:
            site_fh.write(sid + "\n")
        written += len(ids)
        print(f"converted {written}/{total}", flush=True)

    site_fh.close()
    del mmap
    if written != total:
        raise ValueError(f"row count mismatch: wrote {written}, expected {total}")

    metadata = {
        "dataset": str(tsv),
        "site_count": total,
        "rbps": side["rbps"],
        "bins": side["bins"],
        "features": side["features"],
        "shape": [n_rbp, n_bin, n_feat],
        "array_shape": [total, n_rbp, n_bin, n_feat],
        "dtype": "float32",
        "storage": "numpy_memmap",
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "complete").write_text("ok", encoding="utf-8")
    print("DONE", out)


if __name__ == "__main__":
    main()
