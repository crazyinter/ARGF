# -*- coding: utf-8 -*-
"""Cross-species (mouse mm10) data builder for the E4 generalisation test.

The mouse RMBase v3 data ship as BED files with a 41-nt window but no
RNAfold structure and no aligned RBP positional modality. This module:
  * parses the six mouse modification BED files,
  * folds each window with ViennaRNA (RNA.fold),
  * derives the same structure scalars used by the human pipeline,
  * builds a self-contained 6-class dataset (its own label space, its own
    train/valid/test split), with RBP inputs all zero so the deterministic
    availability anchor closes the RBP gate.

Nothing here is fabricated: every label and sequence comes from the
downloaded RMBase files; every structure is computed locally.
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data_builder import _load_original
from .paths import PATHS, PROJECT_ROOT

# mouse mod types in the fixed evaluation order
MOUSE_CLASSES = ["m6A", "m5C", "m1A", "m7G", "Pseudo", "Nm"]
MOUSE_BED_PATTERN = "mouse.mm10.{mod}.allSite.uniqID.anno.score.conserved.guide.resort.col25.bed"
SEQ_COL = 18  # 0-based index of the 41-nt sequence in the BED rows
LENGTH = 41


def _mouse_dir() -> Path:
    return PROJECT_ROOT / "crossdomain_data" / "mouse"


def parse_dot_bracket(dot: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    stack: List[int] = []
    pairs: List[Tuple[int, int]] = []
    flags = [0] * len(dot)
    for idx, ch in enumerate(dot, start=1):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            left = stack.pop()
            pairs.append((left, idx))
            flags[left - 1] = 1
            flags[idx - 1] = 1
    pairs.sort()
    return flags, pairs


def loop_span_around_center(flags: List[int], center: int) -> int:
    left = right = center
    while left - 1 >= 0 and flags[left - 1] == 0:
        left -= 1
    while right + 1 < len(flags) and flags[right + 1] == 0:
        right += 1
    return right - left + 1


def structure_scalars(seq: str, dot: str, mfe: float) -> Dict[str, float]:
    flags, _ = parse_dot_bracket(dot)
    center = len(flags) // 2
    c11 = flags[max(0, center - 5): min(len(flags), center + 6)]
    c21 = flags[max(0, center - 10): min(len(flags), center + 11)]
    return {
        "center_paired": float(flags[center]),
        "central_11nt_paired_fraction": sum(c11) / max(len(c11), 1),
        "central_21nt_paired_fraction": sum(c21) / max(len(c21), 1),
        "paired_fraction_window": sum(flags) / max(len(flags), 1),
        "MFE_per_nt": float(mfe) / max(len(seq), 1),
        "loop_span_around_center": float(loop_span_around_center(flags, center)),
    }


def _read_bed_rows() -> List[Dict[str, object]]:
    """Read the raw BED rows (no folding yet)."""
    rows: List[Dict[str, object]] = []
    base = _mouse_dir()
    for cls in MOUSE_CLASSES:
        path = base / MOUSE_BED_PATTERN.format(mod=cls)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= SEQ_COL:
                    continue
                seq = parts[SEQ_COL].upper().replace("U", "T")
                if len(seq) != LENGTH:
                    continue
                rows.append({
                    "site_id": parts[3],
                    "mod_type": cls,
                    "label": MOUSE_CLASSES.index(cls),
                    "sequence": seq,
                })
    return rows


def fold_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Fold the selected rows in place with ViennaRNA."""
    import RNA
    for r in rows:
        dot, mfe = RNA.fold(r["sequence"].replace("T", "U"))
        r["dot_bracket"] = dot
        r["mfe"] = float(mfe)
    return rows


def _stratified_split(rows: List[Dict[str, object]], seed: int = 42) -> Tuple[List, List, List]:
    rng = np.random.default_rng(seed)
    train, valid, test = [], [], []
    for cls in MOUSE_CLASSES:
        idx = [i for i, r in enumerate(rows) if r["mod_type"] == cls]
        perm = rng.permutation(idx)
        n = len(perm)
        n_test = max(1, int(round(n * 0.1)))
        n_valid = max(1, int(round(n * 0.1)))
        test += [rows[i] for i in perm[:n_test]]
        valid += [rows[i] for i in perm[n_test:n_test + n_valid]]
        train += [rows[i] for i in perm[n_test + n_valid:]]
    return train, valid, test


class MouseDataset(Dataset):
    def __init__(self, rows: List[Dict[str, object]], struct_stats: Dict[str, List[float]]):
        _, base = _load_original()
        self.rows = rows
        self.site_ids = [r["site_id"] for r in rows]
        self.mod_types = [r["mod_type"] for r in rows]
        self.labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
        self.seq = torch.stack([base.encode_sequence(r["sequence"], LENGTH) for r in rows])

        flags_list, partner_list, weight_list = [], [], []
        scalar_rows = []
        for r in rows:
            flags, pairs = parse_dot_bracket(r["dot_bracket"])
            flags_list.append(flags)
            partner = [-1] * LENGTH
            weight = [0.0] * LENGTH
            for left, right in pairs:
                partner[left - 1] = right - 1
                partner[right - 1] = left - 1
                weight[left - 1] = 1.0
                weight[right - 1] = 1.0
            partner_list.append(partner)
            weight_list.append(weight)
            scalars = structure_scalars(r["sequence"], r["dot_bracket"], r["mfe"])
            scalar_rows.append([scalars[k] for k in (
                "center_paired", "central_11nt_paired_fraction",
                "central_21nt_paired_fraction", "paired_fraction_window",
                "MFE_per_nt", "loop_span_around_center")])

        self.paired_flags = torch.as_tensor(np.asarray(flags_list, dtype=np.float32))
        self.pair_partner = torch.as_tensor(np.asarray(partner_list), dtype=torch.int16)
        self.pair_weights = torch.as_tensor(np.asarray(weight_list, dtype=np.float32))
        struct_norm, _ = base.normalize_matrix(np.asarray(scalar_rows, dtype=np.float32), struct_stats)
        self.struct = torch.as_tensor(struct_norm, dtype=torch.float32)

        # single (41 nt) length branch; pad the other length slots with the same
        # encoded 41-nt window so the multi-length branch has all three keys
        self.seq_len_41 = self.seq
        # RBP positional modality is absent: all zeros -> anchor is zero
        self.rbp_pos = torch.zeros((len(rows), 30, 6, 7), dtype=torch.float32)
        self.rbp = torch.zeros((len(rows), 0), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "seq": self.seq[idx],
            "seq_len_41": self.seq_len_41[idx],
            "paired_flags": self.paired_flags[idx],
            "pair_partner": self.pair_partner[idx],
            "pair_weights": self.pair_weights[idx],
            "struct": self.struct[idx],
            "rbp": self.rbp[idx],
            "rbp_pos": self.rbp_pos[idx],
            "label": torch.as_tensor(self.labels[idx], dtype=torch.long),
            "site_id": self.site_ids[idx],
            "mod_type": self.mod_types[idx],
        }


@dataclass
class MouseBundle:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader
    class_names: List[str]
    rbp_pos_shape: Tuple[int, int, int]
    test_cluster_ids: List[str]
    original_modules: Tuple
    counts: Dict[str, int]
    evaluate_fn: object = None


def build_mouse_loaders(batch_size: int = 256, seed: int = 42, max_rows: int = None) -> MouseBundle:
    v4, base = _load_original()
    rows = _read_bed_rows()
    if max_rows:
        # stratified sub-sampling so every class (including rare ones) is kept
        rng = np.random.default_rng(seed)
        picked: List[Dict[str, object]] = []
        by_cls = {cls: [i for i, r in enumerate(rows) if r["mod_type"] == cls]
                  for cls in MOUSE_CLASSES}
        quota = max(1, max_rows // len(MOUSE_CLASSES))
        for cls in MOUSE_CLASSES:
            pool = by_cls[cls]
            take = min(len(pool), quota)
            if take:
                picked += [rows[i] for i in rng.choice(pool, size=take, replace=False)]
        rows = picked
    fold_rows(rows)
    train_rows, valid_rows, test_rows = _stratified_split(rows, seed=seed)

    # struct normalisation stats are computed on the training split only
    train_scalar = []
    for r in train_rows:
        scalars = structure_scalars(r["sequence"], r["dot_bracket"], r["mfe"])
        train_scalar.append([scalars[k] for k in (
            "center_paired", "central_11nt_paired_fraction",
            "central_21nt_paired_fraction", "paired_fraction_window",
            "MFE_per_nt", "loop_span_around_center")])
    _, stats = base.normalize_matrix(np.asarray(train_scalar, dtype=np.float32))

    train_ds = MouseDataset(train_rows, stats)
    valid_ds = MouseDataset(valid_rows, stats)
    test_ds = MouseDataset(test_rows, stats)

    common = dict(batch_size=batch_size, collate_fn=v4.collate_batch_v4, num_workers=0)
    counts = {cls: sum(1 for r in rows if r["mod_type"] == cls) for cls in MOUSE_CLASSES}
    from .metrics_util import evaluate_generic
    eval_fn = lambda p, l: evaluate_generic(p, l, list(MOUSE_CLASSES))
    return MouseBundle(
        train_loader=DataLoader(train_ds, shuffle=True, **common),
        valid_loader=DataLoader(valid_ds, shuffle=False, **common),
        test_loader=DataLoader(test_ds, shuffle=False, **common),
        class_names=list(MOUSE_CLASSES),
        rbp_pos_shape=(30, 6, 7),
        test_cluster_ids=[""] * len(test_rows),
        original_modules=(v4, base),
        counts=counts,
        evaluate_fn=eval_fn,
    )
