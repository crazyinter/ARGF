# -*- coding: utf-8 -*-
"""E4f: train ARGF in one region, evaluate held-out sites across all regions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from argf.region_data import build_region_bundle, REGIONS
from argf.runner import train_and_evaluate
from argf.metrics_util import macro_aupr_fn, predict_loader, _device
from argf.paths import PATHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-region", default="CDS")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    if args.smoke:
        bundle = build_region_bundle(args.train_region, batch_size=64,
                                     max_rows=args.max_rows or 8000)
        epochs = args.epochs or 2
    else:
        bundle = build_region_bundle(args.train_region, batch_size=256,
                                     max_rows=args.max_rows)
        epochs = args.epochs or 50

    res = train_and_evaluate(
        bundle, "argf", epochs=epochs, patience=99 if args.smoke else 8,
        seed=42, tag=f"e4_region/{args.train_region}",
    )

    # load the trained model and score every region's held-out set
    from argf.baselines import ARGFFusionModel, build_config
    cfg = build_config(num_classes=len(bundle.class_names),
                       rbp_pos_shape=bundle.rbp_pos_shape)
    net = ARGFFusionModel(cfg, "argf").to(_device())
    net.load_state_dict(torch.load(
        PATHS.outputs / "e4_region" / args.train_region / "model.pt",
        map_location=_device()))
    net.eval()

    per_region = {}
    for region, loader in bundle.region_test_loaders.items():
        diag = predict_loader(net, loader, collect_gates=True)
        per_region[region] = {
            "macro_AUPR": macro_aupr_fn(diag["labels"], diag["probs"])["macro_AUPR"],
            "rbp_gate_mean": float(np.nanmean(diag["rbp_gate"])),
            "struct_gate_mean": float(np.nanmean(diag["struct_gate"])),
            "n_test": int(len(diag["labels"])),
        }

    payload = {
        "train_region": args.train_region,
        "region_counts": bundle.region_counts,
        "argf_cds_test_metrics": res["test_metrics"],
        "per_region_heldout": per_region,
    }
    out = PATHS.outputs / "e4_region"
    out.mkdir(parents=True, exist_ok=True)
    (out / "e4_region_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E4 REGION DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
