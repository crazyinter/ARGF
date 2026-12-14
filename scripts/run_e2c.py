# -*- coding: utf-8 -*-
"""E2c: prior and scale sensitivity.

Three real analyses on the same internal test split:

1. Gate-prior sensitivity. Full-scale trained models at gate-init logits. The
   E5 runs (-3/-2/-1) are reused; the more extreme 0 and -4 are added. For each
   prior we report the test Macro AUPR and the mean structure/RBP gates, which
   checks whether the gate ordering is a prior artefact.
2. Fixed-scale sensitivity. Inference-time scan of structure_scale and
   rbp_pos_scale on the fixed E1 B6 weights. These are deterministic forward
   constants, so the scan needs no retraining and involves no randomness.
3. Anchor-temperature sensitivity. Inference-time scan of k in {5, 10, 20} on
   the same weights, reporting Macro AUPR and the mean RBP gate/anchor.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from argf.data_builder import build_dataloaders
from argf.runner import train_and_evaluate
from argf.baselines import ARGFFusionModel, build_config
from argf.metrics_util import predict_loader, macro_aupr_fn, _device
from argf.paths import PATHS

SCALE_GRID = [0.1, 0.25, 0.5, 1.0]
K_GRID = [5.0, 10.0, 20.0]
PRIOR_ORDER = [-4.0, -3.0, -2.0, -1.0, 0.0]


def load_model(weights_path, num_classes, rbp_pos_shape):
    cfg = build_config(num_classes=num_classes, rbp_pos_shape=rbp_pos_shape)
    net = ARGFFusionModel(cfg, "argf").to(_device())
    net.load_state_dict(torch.load(weights_path, map_location=_device()))
    net.eval()
    return net


def macro_aupr(rec):
    return macro_aupr_fn(rec["labels"], rec["probs"])["macro_AUPR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
        epochs = 2
    else:
        bundle = build_dataloaders(batch_size=256, seed=42)
        epochs = 50

    ncls = len(bundle.class_names)
    shape = bundle.rbp_pos_shape
    test_loader = bundle.test_loader

    # ---- Part 1: gate-prior sensitivity (full-scale trained models) ----
    prior_rows = {}
    for init in PRIOR_ORDER:
        e2c_tag = f"e2c/prior_{init}"
        e2c_model = PATHS.outputs / e2c_tag / "model.pt"
        e5_model = PATHS.outputs / "e5" / f"gateinit_{init}" / "model.pt"
        if e2c_model.exists():
            wpath = e2c_model
        elif e5_model.exists():
            wpath = e5_model
        else:
            train_and_evaluate(
                bundle, "argf", epochs=epochs, seed=42,
                config_overrides={"gate_init_logit": float(init),
                                  "rbp_pos_gate_init_logit": float(init) + 0.5},
                patience=99 if args.smoke else 8,
                tag=e2c_tag,
            )
            wpath = e2c_model
        net = load_model(wpath, ncls, shape)
        rec = predict_loader(net, test_loader, collect_gates=True)
        prior_rows[f"prior_{init}"] = {
            "gate_init_logit": init,
            "macro_AUPR": float(macro_aupr(rec)),
            "mean_struct_gate": float(np.nanmean(rec["struct_gate"])),
            "mean_rbp_gate": float(np.nanmean(rec["rbp_gate"])),
            "weights_source": str(wpath.relative_to(PATHS.outputs)),
        }

    # ---- Parts 2 and 3 run on the fixed E1 B6 weights ----
    b6_path = PATHS.outputs / "e1" / "B6_argf" / "model.pt"
    base_net = load_model(b6_path, ncls, shape)

    # Part 2a: structure scale scan (RBP scale held at its default 0.1)
    struct_scale_rows = {}
    for s in SCALE_GRID:
        base_net.cfg.structure_scale = float(s)
        rec = predict_loader(base_net, test_loader, collect_gates=False)
        struct_scale_rows[f"struct_scale_{s}"] = float(macro_aupr(rec))
    base_net.cfg.structure_scale = 0.5

    # Part 2b: RBP scale scan (structure scale held at its default 0.5)
    rbp_scale_rows = {}
    for s in SCALE_GRID:
        base_net.cfg.rbp_pos_scale = float(s)
        rec = predict_loader(base_net, test_loader, collect_gates=False)
        rbp_scale_rows[f"rbp_scale_{s}"] = float(macro_aupr(rec))
    base_net.cfg.rbp_pos_scale = 0.1

    # Part 3: anchor-temperature scan
    k_rows = {}
    for k in K_GRID:
        base_net.anchor_temperature = float(k)
        rec = predict_loader(base_net, test_loader, collect_gates=True)
        k_rows[f"k_{k}"] = {
            "macro_AUPR": float(macro_aupr(rec)),
            "mean_rbp_gate": float(np.nanmean(rec["rbp_gate"])),
            "mean_rbp_anchor": float(np.nanmean(rec["rbp_anchor"])),
        }
    base_net.anchor_temperature = 10.0

    payload = {
        "gate_prior_sensitivity": prior_rows,
        "structure_scale_sensitivity": struct_scale_rows,
        "rbp_scale_sensitivity": rbp_scale_rows,
        "anchor_temperature_sensitivity": k_rows,
        "protocol_note": (
            "Prior points are full-scale trained models (E5 runs reused; 0 and "
            "-4 added). Scale and anchor-temperature points are inference-time "
            "scans of deterministic forward constants on the fixed E1 B6 "
            "weights; no retraining and no randomness are involved."
        ),
    }
    out = PATHS.outputs / "e2c"
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2c_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("E2c DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
