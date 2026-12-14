# -*- coding: utf-8 -*-
"""E4: generalisation / robustness matrix (framework-level, no new data).

E4a sensor-subset drift: train with all 30 RBP channels, then score test
samples while keeping only k RBP channels (k = 30, 20, 10, 5, 0). ARGF is
compared against static residual and late fusion, and the RBP gate response to
missing channels is recorded.

E4b train/test modality shift: a fully trained model is scored with the RBP or
the structure channel fully removed at test time.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from argf.data_builder import build_dataloaders
from argf.baselines import ARGFFusionModel, build_config
from argf.metrics_util import _device, macro_aupr_fn
from argf.paths import PATHS

MODELS = [
    ("B2_late", "late"),
    ("B3_static_residual", "static_residual"),
    ("B6_argf", "argf"),
]
KEEP_K = [30, 20, 10, 5, 0]


def _load_or_train(bundle, label, strategy, epochs, smoke):
    model_path = PATHS.outputs / "e1" / label / "model.pt"
    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    net = ARGFFusionModel(cfg, strategy).to(_device())
    if model_path.exists():
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    else:
        from argf.runner import train_and_evaluate
        train_and_evaluate(bundle, strategy, epochs=epochs,
                           patience=99 if smoke else 8, seed=42, tag=f"e1/{label}")
        net.load_state_dict(torch.load(model_path, map_location=_device()))
    net.eval()
    return net, cfg


def predict_masked(net, loader, keep_k=None, drop_struct=False, rbp_noise=0.0,
                   seq_mask_windows=None, collect_gates=False):
    device = _device()
    net.eval()
    probs, labels, r_gates = [], [], []
    with torch.no_grad():
        for batch in loader:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if keep_k is not None:
                rbp = b["rbp_pos"].clone()
                if keep_k < rbp.shape[1]:
                    rbp[:, keep_k:, :, :] = 0.0
                b["rbp_pos"] = rbp
            if rbp_noise > 0:
                # add noise only to non-presence channels; keep channel 0 (the
                # presence input to rbp_availability) exactly unchanged so the
                # availability anchor/mask is fixed and only content is tested
                rbp = b["rbp_pos"].clone()
                noise = torch.randn_like(rbp) * rbp_noise
                noise[..., 0] = 0.0
                b["rbp_pos"] = rbp + noise
            if drop_struct:
                # fully remove every structure input: node flags, base-pair
                # graph (partner=-1 disables pair edges via partner>=0), pair
                # weights and the six scalar descriptors
                b["paired_flags"] = torch.zeros_like(b["paired_flags"])
                b["pair_partner"] = torch.full_like(b["pair_partner"], -1)
                b["pair_weights"] = torch.zeros_like(b["pair_weights"])
                b["struct"] = torch.zeros_like(b["struct"])
            if seq_mask_windows:
                # mask the center of the requested multi-length windows; when
                # the 41-nt window is masked also mask the primary "seq" tensor
                keys = []
                for w in seq_mask_windows:
                    keys.append(f"seq_len_{w}")
                    if str(w) == "41":
                        keys.append("seq")
                for key in keys:
                    if key in b:
                        t = b[key].clone()
                        t[:, t.shape[1] // 2] = 0
                        b[key] = t
            out = net(b)
            probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
            labels.append(b["label"].cpu().numpy())
            if collect_gates and out.get("rbp_gate") is not None:
                r_gates.append(out["rbp_gate"].cpu().numpy())
    result = {"probs": np.concatenate(probs), "labels": np.concatenate(labels)}
    if collect_gates and r_gates:
        result["rbp_gate"] = np.concatenate(r_gates)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    if args.smoke:
        bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
        epochs, keep_k = 2, [30, 10, 0]
    else:
        max_rows = args.max_rows
        bundle = build_dataloaders(batch_size=256, max_rows=max_rows, seed=42)
        epochs = args.epochs if args.epochs is not None else 50
        keep_k = KEEP_K

    nets = {label: _load_or_train(bundle, label, strategy, epochs, args.smoke)
            for label, strategy in MODELS}

    # ---- E4a: sensor subset drift ----
    e4a = {}
    gate_vs_k = {}
    for label, _ in MODELS:
        net, _ = nets[label]
        row = {}
        for k in keep_k:
            pred = predict_masked(net, bundle.test_loader, keep_k=k,
                                  collect_gates=(label == "B6_argf"))
            m = macro_aupr_fn(pred["labels"], pred["probs"])
            row[f"keep_{k}"] = m["macro_AUPR"]
            if label == "B6_argf":
                gate_vs_k[f"keep_{k}"] = float(np.nanmean(pred["rbp_gate"]))
        e4a[label] = row
    e4a["B6_argf_rbp_gate_mean"] = gate_vs_k

    # ---- E4b: full modality removal at test ----
    e4b = {}
    for label, _ in MODELS:
        net, _ = nets[label]
        base = predict_masked(net, bundle.test_loader)
        no_rbp = predict_masked(net, bundle.test_loader, keep_k=0)
        no_struct = predict_masked(net, bundle.test_loader, drop_struct=True)
        e4b[label] = {
            "full": macro_aupr_fn(base["labels"], base["probs"])["macro_AUPR"],
            "no_rbp": macro_aupr_fn(no_rbp["labels"], no_rbp["probs"])["macro_AUPR"],
            "no_structure": macro_aupr_fn(no_struct["labels"], no_struct["probs"])["macro_AUPR"],
        }

    # ---- E4c: cross label-space (12 -> 6), reuse E3 if available ----
    e3_path = PATHS.outputs / "e3" / "e3_summary.json"
    if e3_path.exists():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        e4c = {label: e3["external_results"][label]["macro_AUPR"]
               for label, _ in MODELS if label in e3["external_results"]}
    else:
        e4c = {"note": "run E3 first for the 12->6 external label-space result"}

    # ---- E4d: input corruption robustness ----
    # RBP noise perturbs only non-presence channels (availability fixed); the
    # center token is masked across all three windows and each window alone.
    e4d = {}
    for label, _ in MODELS:
        net, _ = nets[label]
        is_argf = label == "B6_argf"
        base = predict_masked(net, bundle.test_loader, collect_gates=is_argf)
        noisy = predict_masked(net, bundle.test_loader, rbp_noise=0.2,
                               collect_gates=is_argf)
        mask_all = predict_masked(net, bundle.test_loader,
                                  seq_mask_windows=["41", "101", "201"])
        mask_41 = predict_masked(net, bundle.test_loader, seq_mask_windows=["41"])
        mask_101 = predict_masked(net, bundle.test_loader, seq_mask_windows=["101"])
        mask_201 = predict_masked(net, bundle.test_loader, seq_mask_windows=["201"])
        row = {
            "clean": macro_aupr_fn(base["labels"], base["probs"])["macro_AUPR"],
            "rbp_noise_nonpresence": macro_aupr_fn(noisy["labels"], noisy["probs"])["macro_AUPR"],
            "seq_mask_all_windows": macro_aupr_fn(mask_all["labels"], mask_all["probs"])["macro_AUPR"],
            "seq_mask_41_only": macro_aupr_fn(mask_41["labels"], mask_41["probs"])["macro_AUPR"],
            "seq_mask_101_only": macro_aupr_fn(mask_101["labels"], mask_101["probs"])["macro_AUPR"],
            "seq_mask_201_only": macro_aupr_fn(mask_201["labels"], mask_201["probs"])["macro_AUPR"],
        }
        if is_argf:
            row["gate_diagnostics"] = {
                "mean_rbp_gate_clean": float(np.nanmean(base["rbp_gate"])),
                "mean_rbp_gate_under_noise": float(np.nanmean(noisy["rbp_gate"])),
                "note": "presence channel unchanged; availability anchor fixed",
            }
        e4d[label] = row

    out = PATHS.outputs / "e4"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "E4a_sensor_subset_drift": e4a,
        "E4b_modality_removal": e4b,
        "E4c_cross_label_space_12to6": e4c,
        "E4d_input_corruption_robustness": e4d,
    }
    (out / "e4_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("E4 DONE:", json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
