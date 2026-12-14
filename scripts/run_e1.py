# -*- coding: utf-8 -*-
"""E1: fusion baseline comparison under identical training budgets.

Usage:
  python run_e1.py --smoke            # fast pipeline check
  python run_e1.py                    # full run (long, background)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from argf.data_builder import build_dataloaders
from argf.runner import train_and_evaluate
from argf.stats import paired_cluster_bootstrap, bh_fdr
from argf.metrics_util import macro_aupr_fn
from argf.paths import PATHS

# label -> strategy
ORDER = [
    ("B0_sequence", "sequence"),
    ("B1_early", "early"),
    ("B2_late", "late"),
    ("B3_static_residual", "static_residual"),
    ("B4_cross_attention", "cross_attention"),
    ("B5_highway", "highway"),
    ("B6_argf", "argf"),
]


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

    results = {}
    for label, strategy in ORDER:
        print(f"=== E1 training {label} ({strategy}) ===", flush=True)
        res = train_and_evaluate(
            bundle, strategy=strategy, epochs=epochs,
            patience=8 if not args.smoke else 99, seed=42,
            tag=f"e1/{label}",
        )
        results[label] = res

    # paired bootstrap: B6 vs every other strategy
    main_res = results["B6_argf"]
    labels = main_res["test_labels"]
    cluster = main_res["test_cluster_ids"]
    comparisons = {}
    for label, _ in ORDER[:-1]:
        cmp = paired_cluster_bootstrap(
            labels,
            main_res["test_probs"],
            results[label]["test_probs"],
            cluster,
            macro_aupr_fn,
            n_boot=boot,
            seed=42,
        )
        comparisons[label] = cmp["summary"]["macro_AUPR"]

    # BH correction across the six paired comparisons
    qvals = bh_fdr([comparisons[l]["p_value"] for l, _ in ORDER[:-1]])
    for (label, _), q in zip(ORDER[:-1], qvals):
        comparisons[label]["q_value_bh"] = float(q)

    # compact summary table
    summary = {}
    for label, _ in ORDER:
        m = results[label]["test_metrics"]
        summary[label] = {
            "macro_AUPR": m["macro_AUPR_ovr"],
            "macro_AUC": m["macro_AUC_ovr"],
            "macro_F1": m["macro_F1"],
            "MCC": m["MCC"],
            "balanced_accuracy": m["balanced_accuracy"],
        }
    out = PATHS.outputs / "e1"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "comparisons_argf_vs": comparisons}
    (out / "e1_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # save raw arrays for downstream E2/E3
    np.savez_compressed(
        out / "e1_predictions.npz",
        **{f"{l}_probs": results[l]["test_probs"] for l, _ in ORDER},
        labels=labels,
        cluster=np.asarray(cluster),
    )
    print("E1 DONE. Summary:", json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
