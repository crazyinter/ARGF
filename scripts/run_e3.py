# -*- coding: utf-8 -*-
"""E3: external independent validation on NaRMBench (frozen model, zero tuning).

All fusion strategies are scored on the same external sites under their present
classes; paired bootstrap and a coverage/drift analysis are reported.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.stats import ks_2samp

from argf.data_builder import build_dataloaders
from argf.external_data import build_external_loader
from argf.runner import train_and_evaluate
from argf.baselines import ARGFFusionModel, build_config
from argf.metrics_util import predict_loader, _device, evaluate_external_subset
from argf.stats import paired_cluster_bootstrap, bh_fdr
from argf.metrics_util import macro_aupr_fn
from argf.paths import PATHS

# external present classes using internal names
EXTERNAL_CLASSES = ["m1A", "m5C", "m7G", "m6A", "Y", "AtoI"]
STRATEGY_LIST = [
    ("B0_sequence", "sequence"),
    ("B1_early", "early"),
    ("B2_late", "late"),
    ("B3_static_residual", "static_residual"),
    ("B4_cross_attention", "cross_attention"),
    ("B5_highway", "highway"),
    ("B6_argf", "argf"),
]


def _load_or_train(bundle, label, strategy, epochs, smoke):
    model_path = PATHS.outputs / "e1" / label / "model.pt"
    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    net = ARGFFusionModel(cfg, strategy).to(_device())
    if model_path.exists():
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    else:
        train_and_evaluate(bundle, strategy, epochs=epochs,
                           patience=99 if smoke else 8, seed=42, tag=f"e1/{label}")
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    if args.smoke:
        bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
        epochs, boot = 2, 200
    else:
        bundle = build_dataloaders(batch_size=256, seed=42)
        epochs, boot = 50, args.boot

    external = build_external_loader(batch_size=256)

    external_results = {}
    six_probs = {}
    for label, strategy in STRATEGY_LIST:
        net = _load_or_train(bundle, label, strategy, epochs, args.smoke)
        pred = predict_loader(net, external.loader)
        m = evaluate_external_subset(
            pred["probs"], pred["labels"], EXTERNAL_CLASSES, bundle.class_names
        )
        external_results[label] = {
            "macro_AUPR": m["macro_AUPR_ovr"],
            "macro_AUC": m["macro_AUC_ovr"],
            "macro_F1": m["macro_F1"],
            "MCC": m["MCC"],
        }
        # store renormalised 6-class probs/labels for paired bootstrap
        present_idx = [list(bundle.class_names).index(n) for n in EXTERNAL_CLASSES]
        sub = pred["probs"][:, present_idx]
        six_probs[label] = sub / sub.sum(axis=1, keepdims=True)

    index_map = {list(bundle.class_names).index(n): k for k, n in enumerate(EXTERNAL_CLASSES)}
    ext_labels = np.asarray([index_map[int(l)] for l in pred["labels"]])

    # paired bootstrap B6 vs others on external
    comparisons = {}
    for label, _ in STRATEGY_LIST[:-1]:
        cmp = paired_cluster_bootstrap(
            ext_labels, six_probs["B6_argf"], six_probs[label],
            external.cluster_ids, macro_aupr_fn, n_boot=boot, seed=42
        )
        comparisons[label] = cmp["summary"]["macro_AUPR"]
    qvals = bh_fdr([comparisons[l]["p_value"] for l, _ in STRATEGY_LIST[:-1]])
    for (label, _), q in zip(STRATEGY_LIST[:-1], qvals):
        comparisons[label]["q_value_bh"] = float(q)

    # coverage / drift: RBP presence internal vs external
    def presence_coverage(loader):
        vals = []
        for batch in loader:
            rbp = batch["rbp_pos"]
            vals.append((rbp[..., 0] > 0).float().mean().item())
        return float(np.mean(vals))

    drift = {
        "internal_rbp_presence": presence_coverage(bundle.test_loader),
        "external_rbp_presence": presence_coverage(external.loader),
    }

    out = PATHS.outputs / "e3"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "external_results": external_results,
        "comparisons_argf_vs": comparisons,
        "coverage_drift": drift,
    }
    (out / "e3_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E3 DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
