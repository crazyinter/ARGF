# -*- coding: utf-8 -*-
"""E5: robustness and sensitivity analysis.

Multi-seed stability (mean +/- SD across seeds), class-weight power sensitivity,
and gate-initialisation sensitivity. Each variant is a full retraining run.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from argf.data_builder import build_dataloaders
from argf.runner import train_and_evaluate
from argf.paths import PATHS


def _summ(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "values": [float(x) for x in a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
        epochs = 2
        seeds = [42, 17]
        weight_powers = [0.0, 0.5]
        gate_inits = [-2.0, -1.0]
    else:
        bundle = build_dataloaders(batch_size=256, seed=42)
        epochs = 50
        seeds = [42, 17, 73]
        weight_powers = [0.0, 0.5, 1.0]
        gate_inits = [-3.0, -2.0, -1.0]

    # ---- multi-seed stability ----
    seed_scores = []
    for i, seed in enumerate(seeds):
        res = train_and_evaluate(
            bundle, "argf", epochs=epochs, seed=seed,
            patience=99 if args.smoke else 8,
            tag=f"e5/seed_{seed}",
        )
        seed_scores.append(res["test_metrics"]["macro_AUPR_ovr"])
    multi_seed = _summ(seed_scores)

    # ---- class-weight power sensitivity ----
    weight_sens = {}
    for power in weight_powers:
        res = train_and_evaluate(
            bundle, "argf", epochs=epochs, seed=42,
            class_weight_power=power,
            patience=99 if args.smoke else 8,
            tag=f"e5/weight_{power}",
        )
        weight_sens[f"power_{power}"] = res["test_metrics"]["macro_AUPR_ovr"]

    # ---- gate-init sensitivity ----
    gate_sens = {}
    for init in gate_inits:
        res = train_and_evaluate(
            bundle, "argf", epochs=epochs, seed=42,
            config_overrides={"gate_init_logit": float(init),
                              "rbp_pos_gate_init_logit": float(init) + 0.5},
            patience=99 if args.smoke else 8,
            tag=f"e5/gateinit_{init}",
        )
        gate_sens[f"gate_init_{init}"] = res["test_metrics"]["macro_AUPR_ovr"]

    out = PATHS.outputs / "e5"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "multi_seed_stability": multi_seed,
        "class_weight_sensitivity": weight_sens,
        "gate_init_sensitivity": gate_sens,
    }
    (out / "e5_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E5 DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
