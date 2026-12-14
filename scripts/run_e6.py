# -*- coding: utf-8 -*-
"""E6: per-modification one-vs-rest comparison with published single-task tools.

Part 1 (computed here from the released code): ARGF per-class one-vs-rest ranking
metrics (AUPR, AUC, threshold-free) and thresholded metrics (MCC, F1). The
decision threshold is selected on the validation set per class and then applied
unchanged to the test set; a fixed 0.5 threshold is reported alongside.

Part 2 (reference table, NOT re-run): published single-task tool scores are
recorded with their original source and evaluation protocol; they are not
reproduced on the same split and must not be presented as such.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score, roc_auc_score, matthews_corrcoef, f1_score,
)

from argf.data_builder import build_dataloaders
from argf.baselines import ARGFFusionModel, build_config
from argf.metrics_util import predict_loader, _device
from argf.paths import PATHS

# published single-task tool mapping (name only; scores require source lookup)
PUBLISHED_TOOLS = {
    "Am": ["2OMe-LM", "H2Opred"],
    "Cm": ["2OMe-LM", "H2Opred"],
    "Gm": ["2OMe-LM", "H2Opred"],
    "Um": ["2OMe-LM", "H2Opred"],
    "m1A": ["m1A-Ensem", "m1A-pred", "DeepPromise"],
    "m5C": ["m5C-iEnsem"],
    "m5U": ["m5U-HybridNet", "m5UPred", "DBm5U-Deep"],
    "m6A": ["m6A-TSHub", "SRAMP", "WHISTLE", "deepSRAMP"],
    "m6Am": [],
    "m7G": ["MCAMEF-BERT", "iRNA-m7G"],
    "Y": ["Definer", "iRNA-PseU", "Meta-PseU", "PseUdeep", "PIANO", "Porpoise"],
    "AtoI": ["ADAR-GPT", "InosinePredict"],
}


def _select_threshold(valid_score, valid_y, n_grid=101):
    """Pick the F1-maximising threshold on validation (fixed grid)."""
    grid = np.linspace(float(valid_score.min()), float(valid_score.max()), n_grid)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(valid_y, (valid_score >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def _per_class_metrics(valid_pred, test_pred, class_names):
    rows = {}
    for c, name in enumerate(class_names):
        vy = (valid_pred["labels"] == c).astype(int)
        ty = (test_pred["labels"] == c).astype(int)
        vscore = valid_pred["probs"][:, c]
        tscore = test_pred["probs"][:, c]
        entry = {"n_positive_test": int(ty.sum()),
                 "n_positive_valid": int(vy.sum()),
                 "tools": PUBLISHED_TOOLS.get(name, [])}
        if ty.sum() == 0 or ty.sum() == len(ty):
            entry.update({"AUPR": None, "AUC": None, "MCC": None, "F1": None,
                          "note": "no positive or no negative samples on test"})
            rows[name] = entry
            continue
        # threshold-free ranking metrics
        entry["AUPR"] = float(average_precision_score(ty, tscore))
        entry["AUC"] = float(roc_auc_score(ty, tscore))
        # threshold selected on validation, applied unchanged to test
        t_chosen = _select_threshold(vscore, vy)
        pred_chosen = (tscore >= t_chosen).astype(int)
        entry["threshold_validation"] = t_chosen
        entry["MCC_validation_threshold"] = float(matthews_corrcoef(ty, pred_chosen))
        entry["F1_validation_threshold"] = float(f1_score(ty, pred_chosen))
        # fixed 0.5 reference for comparison
        pred_05 = (tscore >= 0.5).astype(int)
        entry["MCC_fixed_0.5"] = float(matthews_corrcoef(ty, pred_05))
        entry["F1_fixed_0.5"] = float(f1_score(ty, pred_05))
        rows[name] = entry
    return rows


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

    model_path = PATHS.outputs / "e1" / "B6_argf" / "model.pt"
    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    net = ARGFFusionModel(cfg, "argf").to(_device())
    if model_path.exists():
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    else:
        from argf.runner import train_and_evaluate
        train_and_evaluate(bundle, "argf", epochs=epochs,
                           patience=99 if args.smoke else 8, seed=42,
                           tag="e1/B6_argf")
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    net.eval()

    valid_pred = predict_loader(net, bundle.valid_loader)
    test_pred = predict_loader(net, bundle.test_loader)
    per_class = _per_class_metrics(valid_pred, test_pred, bundle.class_names)

    out = PATHS.outputs / "e6"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "argf_per_class_ovr": per_class,
        "metric_convention": {
            "ranking": "AUPR and AUC use continuous scores and are threshold-free",
            "thresholded": "MCC and F1 use a per-class threshold selected on the "
                           "validation set; fixed 0.5 values are shown for reference",
        },
        "protocol_note": (
            "Published tool scores are original-paper reported values under each "
            "tool's own dataset/split and are not reproduced here. Do not compare "
            "as identical-protocol results unless a tool is re-run on this split."
        ),
    }
    (out / "e6_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E6 DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
