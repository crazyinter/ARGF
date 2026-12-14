# -*- coding: utf-8 -*-
"""E4 cross-species: train/evaluate ARGF on mouse mm10 (self-contained).

The mouse model uses a single 41-nt sequence branch (the downloaded BED files
only contain 41-nt windows) and has no aligned RBP modality, so the RBP
availability anchor must stay at zero and the RBP gate must close.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from argf.crossdomain_data import build_mouse_loaders, MOUSE_CLASSES
from argf.runner import train_and_evaluate
from argf.metrics_util import macro_aupr_fn, predict_loader, _device
from argf.paths import PATHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    if args.smoke:
        bundle = build_mouse_loaders(batch_size=64, max_rows=args.max_rows or 3000)
        epochs = args.epochs or 2
    else:
        bundle = build_mouse_loaders(batch_size=256, max_rows=args.max_rows)
        epochs = args.epochs or 50

    overrides = {
        "multi_length_lengths": (41,),
        "multi_length_columns": ("sequence_41nt",),
    }

    argf_res = train_and_evaluate(
        bundle, "argf", epochs=epochs, patience=99 if args.smoke else 8,
        seed=42, tag="e4_mouse/argf", config_overrides=overrides,
    )
    seq_res = train_and_evaluate(
        bundle, "sequence", epochs=epochs, patience=99 if args.smoke else 8,
        seed=42, tag="e4_mouse/sequence", config_overrides=overrides,
    )

    # gate diagnostics: RBP modality is absent, anchor and gate must be zero
    from argf.baselines import ARGFFusionModel, build_config
    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    net = ARGFFusionModel(cfg, "argf").to(_device())
    net.load_state_dict(torch.load(PATHS.outputs / "e4_mouse" / "argf" / "model.pt",
                                  map_location=_device()))
    net.eval()
    diag = predict_loader(net, bundle.test_loader, collect_gates=True)

    payload = {
        "class_names": bundle.class_names,
        "counts": bundle.counts,
        "argf_test_metrics": argf_res["test_metrics"],
        "sequence_test_metrics": seq_res["test_metrics"],
        "rbp_anchor_mean": float(np.nanmean(diag["rbp_anchor"])),
        "rbp_gate_mean": float(np.nanmean(diag["rbp_gate"])),
        "struct_gate_mean": float(np.nanmean(diag["struct_gate"])),
    }
    out = PATHS.outputs / "e4_mouse"
    out.mkdir(parents=True, exist_ok=True)
    (out / "e4_mouse_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E4 MOUSE DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
