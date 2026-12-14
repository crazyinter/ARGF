# -*- coding: utf-8 -*-
"""E2: gate mechanism validation.

E2a authenticity response (real vs shuffled gates, with a paired test),
E2b gate-to-gain Spearman correlation using the full residual contribution
(so the correlation is not a constant-multiple artefact),
E2d gate calibration (reliability bins and ECE).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from argf.data_builder import build_dataloaders
from argf.runner import train_and_evaluate
from argf.metrics_util import predict_loader, _device
from argf.paths import PATHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
        shuffled = build_dataloaders(
            batch_size=64, max_rows=6000, seed=42,
            shuffle_structure=True, shuffle_rbp_bins=True,
        )
        epochs = 2
    else:
        bundle = build_dataloaders(batch_size=256, seed=42)
        shuffled = build_dataloaders(
            batch_size=256, seed=42,
            shuffle_structure=True, shuffle_rbp_bins=True,
        )
        epochs = 50

    train_and_evaluate(bundle, "argf", epochs=epochs,
                       patience=99 if args.smoke else 8, seed=42, tag="e2/argf")
    from argf.baselines import ARGFFusionModel, build_config
    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    net = ARGFFusionModel(cfg, "argf").to(_device())
    net.load_state_dict(torch.load(PATHS.outputs / "e2" / "argf" / "model.pt", map_location=_device()))
    net.eval()

    # ---- E2a: real vs shuffled gate distributions ----
    real = predict_loader(net, bundle.test_loader, collect_gates=True)
    shuf = predict_loader(net, shuffled.test_loader, collect_gates=True)

    def paired_test(a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        try:
            stat, p = wilcoxon(a, b)
            return float(p)
        except ValueError:
            return None

    e2a = {
        "struct_gate_real_mean": float(np.nanmean(real["struct_gate"])),
        "struct_gate_shuffled_mean": float(np.nanmean(shuf["struct_gate"])),
        "struct_paired_p": paired_test(real["struct_gate"], shuf["struct_gate"]),
        "rbp_gate_real_mean": float(np.nanmean(real["rbp_gate"])),
        "rbp_gate_shuffled_mean": float(np.nanmean(shuf["rbp_gate"])),
        "rbp_paired_p": paired_test(real["rbp_gate"], shuf["rbp_gate"]),
    }

    # ---- E2b: gate vs contribution on the true class ----
    # Two correlations are reported. The gated contribution contains the gate
    # as a multiplicative factor, so its correlation is partly structural; the
    # raw (ungated) head delta is independent of the gate and is the stricter
    # test of whether the gate predicts where the modality is intrinsically
    # useful.
    labels = real["labels"]
    n = labels.size
    idx = np.arange(n)
    sg = real["struct_gate"][idx, labels]
    rg = real["rbp_gate"][idx, labels]
    gated_s = real["struct_contribution"][idx, labels]
    gated_r = real["rbp_contribution"][idx, labels]
    raw_s = real["struct_raw_delta"][idx, labels]
    raw_r = real["rbp_raw_delta"][idx, labels]

    def rho(a, b):
        r = spearmanr(a, b).statistic
        return float(r) if not np.isnan(r) else None

    e2b = {
        "struct_gate_gated_contribution_spearman": rho(sg, gated_s),
        "rbp_gate_gated_contribution_spearman": rho(rg, gated_r),
        "struct_gate_raw_delta_spearman": rho(sg, raw_s),
        "rbp_gate_raw_delta_spearman": rho(rg, raw_r),
    }

    # ---- E2d: gate calibration (reliability bins and ECE) ----
    def calibration(gate, gain, n_bins=10):
        gate, gain = gate.reshape(-1), gain.reshape(-1)
        assert gate.shape == gain.shape
        edges = np.linspace(0, 1, n_bins + 1)
        bins, ece = [], 0.0
        for i in range(n_bins):
            m = (gate >= edges[i]) & (gate < edges[i + 1])
            if m.sum() == 0:
                continue
            conf = gate[m].mean()
            acc = (gain[m] > 0).mean()
            ece += m.sum() / gate.size * abs(acc - conf)
            bins.append({"bin": i, "confidence": float(conf),
                         "positive_gain_fraction": float(acc), "count": int(m.sum())})
        return {"bins": bins, "ece": float(ece)}

    e2d = {
        "structure": calibration(sg, gated_s),
        "rbp": calibration(rg, gated_r),
    }

    out = PATHS.outputs / "e2"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"E2a_authenticity": e2a, "E2b_gate_gain_correlation": e2b, "E2d_calibration": e2d}
    (out / "e2_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E2 DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
