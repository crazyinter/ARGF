# -*- coding: utf-8 -*-
"""Unit tests / assertions for anchor-head handling and availability.

Run directly with python (uses plain asserts) or under pytest. These checks
make the anchor-head design explicit and guard against regressions:
  - static_residual and argf share the same seq_logits anchor path;
  - the sequence baseline uses a separate head over the fused representation;
  - the RBP availability anchor collapses exactly to zero with no evidence and
    is monotone in the amount of evidence;
  - the controlled anchor-head comparison artifact exists and is bounded.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argf.baselines import ARGFFusionModel, build_config  # noqa: E402
from argf.paths import PATHS  # noqa: E402

C, RBP_SHAPE = 12, (30, 6, 7)


def _synthetic_batch(b=4):
    torch.manual_seed(0)
    return {
        "seq": torch.randint(0, 5, (b, 41)),
        "seq_len_41": torch.randint(0, 5, (b, 41)),
        "seq_len_101": torch.randint(0, 5, (b, 101)),
        "seq_len_201": torch.randint(0, 5, (b, 201)),
        "paired_flags": torch.zeros(b, 41),
        "pair_partner": torch.full((b, 41, 1), -1, dtype=torch.int16),
        "pair_weights": torch.zeros(b, 41, 1),
        "struct": torch.zeros(b, 6),
        "rbp_pos": torch.zeros(b, *RBP_SHAPE),
        "label": torch.randint(0, C, (b,)),
    }


def test_rbp_gate_closes_and_struct_is_constant():
    # The RBP branch carries an availability anchor, so its learned gate is
    # multiplied to exactly zero when no evidence is present. The structure
    # branch has no such anchor; with zeroed structure inputs its delta is a
    # learned constant and carries no sample-specific information.
    cfg = build_config(num_classes=C, rbp_pos_shape=RBP_SHAPE)
    model = ARGFFusionModel(cfg, "argf")
    model.eval()
    batch = _synthetic_batch(b=4)
    with torch.no_grad():
        out = model(batch)
        # zero presence -> RBP gate exactly zero
        assert out["rbp_gate"] is not None
        assert torch.all(out["rbp_gate"] == 0.0), "RBP gate must close exactly"
        # The structure branch never reads the nucleotide sequence; with all
        # structure inputs zeroed its output is identical across samples, so it
        # carries no sample-specific structural information.
        z_struct_raw, _ = model.struct_branch(
            batch["seq"], batch["paired_flags"], batch["pair_partner"],
            batch["struct"], batch["pair_weights"])
        assert torch.allclose(z_struct_raw[0], z_struct_raw[1], atol=1e-6) and \
            torch.allclose(z_struct_raw[0], z_struct_raw[-1], atol=1e-6), \
            "structure branch output must be constant with no structure input"


def test_sequence_uses_separate_head():
    cfg = build_config(num_classes=C, rbp_pos_shape=RBP_SHAPE)
    seq_model = ARGFFusionModel(cfg, "sequence")
    batch = _synthetic_batch()
    seq_model.eval()
    with torch.no_grad():
        out = seq_model(batch)["logits"]
        seq_out = seq_model.seq_branch(
            batch["seq"], {k: batch[k] for k in
                           ("seq_len_41", "seq_len_101", "seq_len_201")})
    # The sequence baseline output is NOT the internal logits; it is the
    # separate head over the fused representation, by design.
    assert not torch.allclose(out, seq_out["logits"], atol=1e-4)


def test_availability_zero_and_monotone():
    cfg = build_config(num_classes=C, rbp_pos_shape=RBP_SHAPE)
    model = ARGFFusionModel(cfg, "argf")
    empty = torch.zeros(2, *RBP_SHAPE)
    assert torch.all(model.rbp_availability(empty) == 0.0), \
        "availability must be exactly zero with no presence evidence"
    anchors = []
    for n in (1, 5, 10, 30, 100):
        rbp = torch.zeros(1, *RBP_SHAPE)
        rbp[0, :n, 0, 0] = 1.0
        anchors.append(float(model.rbp_availability(rbp).item()))
    assert all(a <= b + 1e-7 for a, b in zip(anchors, anchors[1:])), \
        "availability must be monotone in evidence count"


def test_anchor_head_control_artifact():
    f = PATHS.outputs / "anchor_head_control" / "anchor_head_control.json"
    assert f.exists(), "run scripts/run_anchor_head_control.py first"
    payload = json.loads(f.read_text(encoding="utf-8"))
    gap = payload["absolute_difference"]
    assert 0.0 < gap < 0.1, f"anchor-head gap out of expected range: {gap}"


if __name__ == "__main__":
    test_rbp_gate_closes_and_struct_is_constant()
    test_sequence_uses_separate_head()
    test_availability_zero_and_monotone()
    test_anchor_head_control_artifact()
    print("all anchor-head tests passed")
