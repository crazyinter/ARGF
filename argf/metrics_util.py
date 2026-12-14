# -*- coding: utf-8 -*-
"""Metric helpers: model inference, external subset evaluation, bootstrap metrics."""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)

from .data_builder import _load_original


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_loader(model, loader, collect_gates: bool = False) -> Dict[str, object]:
    device = _device()
    model.eval()
    probs, labels, s_gates, r_gates = [], [], [], []
    s_contrib, r_contrib, anchors = [], [], []
    s_raw, r_raw = [], []
    with torch.no_grad():
        for batch in loader:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(b)
            probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
            labels.append(b["label"].cpu().numpy())
            if collect_gates:
                if out.get("struct_gate") is not None:
                    s_gates.append(out["struct_gate"].cpu().numpy())
                    r_gates.append(out["rbp_gate"].cpu().numpy())
                    s_contrib.append(out["struct_contribution"].cpu().numpy())
                    r_contrib.append(out["rbp_contribution"].cpu().numpy())
                    anchors.append(out["rbp_anchor"].cpu().numpy())
                    s_raw.append(out["struct_raw_delta"].cpu().numpy())
                    r_raw.append(out["rbp_raw_delta"].cpu().numpy())
    result = {
        "probs": np.concatenate(probs),
        "labels": np.concatenate(labels),
    }
    if collect_gates and s_gates:
        result["struct_gate"] = np.concatenate(s_gates)
        result["rbp_gate"] = np.concatenate(r_gates)
        result["struct_contribution"] = np.concatenate(s_contrib)
        result["rbp_contribution"] = np.concatenate(r_contrib)
        result["rbp_anchor"] = np.concatenate(anchors)
        result["struct_raw_delta"] = np.concatenate(s_raw)
        result["rbp_raw_delta"] = np.concatenate(r_raw)
    return result


def macro_aupr_fn(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """metric_fn for the bootstrap: macro AUPR plus per-class AUPR.

    Keys are fixed across resamples (one per score column); classes that are
    absent in a resample receive NaN instead of dropping the key.
    """
    out = {}
    per_class = []
    for c in range(scores.shape[1]):
        y = (labels == c).astype(int)
        if np.unique(y).size > 1:
            v = float(average_precision_score(y, scores[:, c]))
            per_class.append(v)
            out[f"AUPR_class{c}"] = v
        else:
            out[f"AUPR_class{c}"] = float("nan")
    out["macro_AUPR"] = float(np.mean(per_class)) if per_class else float("nan")
    return out


def evaluate_external_subset(
    probs12: np.ndarray,
    labels12: np.ndarray,
    present_names: Sequence[str],
    internal_class_names: Sequence[str],
) -> Dict[str, object]:
    """Score the external benchmark on its 6 present classes.

    The corresponding 12-class columns are extracted and renormalised; labels
    are remapped to 0..5. Evaluation runs in a temporary 6-class global state.
    """
    _, base = _load_original()
    present_idx = [list(internal_class_names).index(n) for n in present_names]
    sub_probs = probs12[:, present_idx]
    sub_probs = sub_probs / sub_probs.sum(axis=1, keepdims=True)
    # remap internal labels to the 0..5 subset
    index_map = {old: new for new, old in enumerate(present_idx)}
    sub_labels = np.asarray([index_map[int(l)] for l in labels12])

    base.configure_classes(list(present_names))
    metrics = base.evaluate(sub_probs, sub_labels)
    # restore internal 12-class global state for later calls
    base.configure_classes(list(internal_class_names))
    return metrics


def _safe(fn, *args):
    try:
        return float(fn(*args))
    except ValueError:
        return float("nan")


def evaluate_generic(probs: np.ndarray, labels: np.ndarray, class_names: List[str]) -> Dict[str, object]:
    """Self-contained evaluation for an arbitrary label space.

    Unlike the original base.evaluate (which reads a global human CLASS_NAMES),
    this derives every column from the supplied class_names, so it works for
    the mouse 6-class space and any other independent label space.
    """
    pred = probs.argmax(axis=1)
    onehot = np.eye(len(class_names), dtype=np.int32)[labels]
    per_class = {}
    for idx, name in enumerate(class_names):
        y = (labels == idx).astype(int)
        p = probs[:, idx]
        q = (pred == idx).astype(int)
        per_class[name] = {
            "support": int(y.sum()),
            "AUC_ovr": _safe(roc_auc_score, y, p) if np.unique(y).size > 1 else float("nan"),
            "AUPR_ovr": _safe(average_precision_score, y, p) if np.unique(y).size > 1 else float("nan"),
            "F1": _safe(lambda a, b: f1_score(a, b, zero_division=0), y, q),
            "Precision": _safe(lambda a, b: precision_score(a, b, zero_division=0), y, q),
            "Recall": _safe(lambda a, b: recall_score(a, b, zero_division=0), y, q),
            "MCC_ovr": _safe(matthews_corrcoef, y, q),
        }
    return {
        "accuracy": _safe(accuracy_score, labels, pred),
        "balanced_accuracy": _safe(balanced_accuracy_score, labels, pred),
        "macro_F1": _safe(lambda a, b: f1_score(a, b, average="macro", zero_division=0), labels, pred),
        "weighted_F1": _safe(lambda a, b: f1_score(a, b, average="weighted", zero_division=0), labels, pred),
        "MCC": _safe(matthews_corrcoef, labels, pred),
        "macro_AUC_ovr": _safe(lambda a, b: roc_auc_score(a, b, multi_class="ovr", average="macro"), onehot, probs),
        "macro_AUPR_ovr": float(np.nanmean([per_class[n]["AUPR_ovr"] for n in class_names])),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, pred, labels=list(range(len(class_names)))).tolist(),
    }
