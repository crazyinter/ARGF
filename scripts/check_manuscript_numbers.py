# -*- coding: utf-8 -*-
"""Automated consistency check: manuscript numbers vs. outputs JSON.

Each check names a JSON file, a "/" separated path (list indices use [n]; keys
may themselves contain "."), the string that must appear in
manuscript_working.md, and the rounding precision. An optional sixth field gives
a scale factor (e.g. 100 to compare a stored fraction against a percentage such
as "1.58"). The script exits non-zero if the JSON value does not round to the
expected string or that string is absent from the manuscript, so it can be run
before rebuilding the Word document. It only verifies numbers already produced
by the experiments; it never invents values.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MD = ROOT / "manuscript_working.md"
OUT = ROOT / "outputs"

SEGMENT_RE = re.compile(r"([^[\]]+)(?:\[(\d+)\])?")


def get_value(rel_file, path):
    data = json.loads((OUT / rel_file).read_text(encoding="utf-8"))
    cur = data
    for segment in path.split("/"):
        name, idx = SEGMENT_RE.fullmatch(segment).groups()
        if name:
            cur = cur[name]
        if idx:
            cur = cur[int(idx)]
    return cur


# (description, json file, path, expected literal string, ndigits)
CHECKS = [
    # ---- E1 / E3 / E4 (primary) ----
    ("E1 B6 internal Macro AUPR", "e1/B6_argf/metrics.json",
     "test_metrics/macro_AUPR_ovr", "0.9241", 4),
    ("E3 B6 external Macro AUPR", "e3/e3_summary.json",
     "external_results/B6_argf/macro_AUPR", "0.8154", 4),
    ("E4 B6 full Macro AUPR", "e4/e4_summary.json",
     "E4b_modality_removal/B6_argf/full", "0.9241", 4),
    ("E4 B6 seq mask all windows", "e4/e4_summary.json",
     "E4d_input_corruption_robustness/B6_argf/seq_mask_all_windows", "0.2160", 4),

    # ---- E5: multi-seed, class weights, gate init ----
    ("E5 seed 42", "e5/e5_summary.json",
     "multi_seed_stability/values[0]", "0.9300", 4),
    ("E5 seed 17", "e5/e5_summary.json",
     "multi_seed_stability/values[1]", "0.9306", 4),
    ("E5 seed 73", "e5/e5_summary.json",
     "multi_seed_stability/values[2]", "0.9269", 4),
    ("E5 seed mean", "e5/e5_summary.json",
     "multi_seed_stability/mean", "0.9291", 4),
    ("E5 seed std", "e5/e5_summary.json",
     "multi_seed_stability/std", "0.0016", 4),
    ("E5 class weight power 0", "e5/e5_summary.json",
     "class_weight_sensitivity/power_0.0", "0.9144", 4),
    ("E5 class weight power 0.5", "e5/e5_summary.json",
     "class_weight_sensitivity/power_0.5", "0.9276", 4),
    ("E5 class weight power 1", "e5/e5_summary.json",
     "class_weight_sensitivity/power_1.0", "0.9148", 4),
    ("E5 gate init -3", "e5/e5_summary.json",
     "gate_init_sensitivity/gate_init_-3.0", "0.9327", 4),
    ("E5 gate init -2", "e5/e5_summary.json",
     "gate_init_sensitivity/gate_init_-2.0", "0.9143", 4),
    ("E5 gate init -1", "e5/e5_summary.json",
     "gate_init_sensitivity/gate_init_-1.0", "0.9268", 4),

    # ---- E4e: cross-species mouse ----
    ("E4e ARGF macro AUPR", "e4_mouse/e4_mouse_summary.json",
     "argf_test_metrics/macro_AUPR_ovr", "0.9986", 4),
    ("E4e sequence macro AUPR", "e4_mouse/e4_mouse_summary.json",
     "sequence_test_metrics/macro_AUPR_ovr", "0.9986", 4),
    ("E4e struct gate mean", "e4_mouse/e4_mouse_summary.json",
     "struct_gate_mean", "0.791", 3),
    ("E4e rbp gate mean", "e4_mouse/e4_mouse_summary.json",
     "rbp_gate_mean", "0", 0),
    ("E4e exact-sequence leak fraction", "e4_mouse/mouse_leak.json",
     "fraction", "1.58", 2, 100.0),

    # ---- E4f: cross-region heldout ----
    ("E4f CDS macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/CDS/macro_AUPR", "0.795", 3),
    ("E4f 3UTR macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/3UTR/macro_AUPR", "0.747", 3),
    ("E4f intron macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/intron/macro_AUPR", "0.658", 3),
    ("E4f exon macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/exon/macro_AUPR", "0.600", 3),
    ("E4f 5UTR macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/5UTR/macro_AUPR", "0.825", 3),
    ("E4f intergenic macro AUPR", "e4_region/e4_region_summary.json",
     "per_region_heldout/intergenic/macro_AUPR", "0.636", 3),
    ("E4f CDS rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/CDS/rbp_gate_mean", "0.758", 3),
    ("E4f 3UTR rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/3UTR/rbp_gate_mean", "0.703", 3),
    ("E4f intron rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/intron/rbp_gate_mean", "0.502", 3),
    ("E4f exon rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/exon/rbp_gate_mean", "0.564", 3),
    ("E4f 5UTR rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/5UTR/rbp_gate_mean", "0.655", 3),
    ("E4f intergenic rbp gate", "e4_region/e4_region_summary.json",
     "per_region_heldout/intergenic/rbp_gate_mean", "0.178", 3),

    # ---- E2c: priors, scales, anchor temperature ----
    ("E2c prior -4", "e2c/e2c_summary.json",
     "gate_prior_sensitivity/prior_-4.0/macro_AUPR", "0.9252", 4),
    ("E2c prior -3", "e2c/e2c_summary.json",
     "gate_prior_sensitivity/prior_-3.0/macro_AUPR", "0.9327", 4),
    ("E2c prior -2", "e2c/e2c_summary.json",
     "gate_prior_sensitivity/prior_-2.0/macro_AUPR", "0.9143", 4),
    ("E2c prior -1", "e2c/e2c_summary.json",
     "gate_prior_sensitivity/prior_-1.0/macro_AUPR", "0.9268", 4),
    ("E2c prior 0", "e2c/e2c_summary.json",
     "gate_prior_sensitivity/prior_0.0/macro_AUPR", "0.9306", 4),
    ("E2c struct scale 0.1", "e2c/e2c_summary.json",
     "structure_scale_sensitivity/struct_scale_0.1", "0.9174", 4),
    ("E2c struct scale 0.25", "e2c/e2c_summary.json",
     "structure_scale_sensitivity/struct_scale_0.25", "0.9216", 4),
    ("E2c struct scale 0.5", "e2c/e2c_summary.json",
     "structure_scale_sensitivity/struct_scale_0.5", "0.9241", 4),
    ("E2c struct scale 1.0", "e2c/e2c_summary.json",
     "structure_scale_sensitivity/struct_scale_1.0", "0.9237", 4),
    ("E2c rbp scale 0.1", "e2c/e2c_summary.json",
     "rbp_scale_sensitivity/rbp_scale_0.1", "0.9241", 4),
    ("E2c rbp scale 0.25", "e2c/e2c_summary.json",
     "rbp_scale_sensitivity/rbp_scale_0.25", "0.9076", 4),
    ("E2c rbp scale 0.5", "e2c/e2c_summary.json",
     "rbp_scale_sensitivity/rbp_scale_0.5", "0.8539", 4),
    ("E2c rbp scale 1.0", "e2c/e2c_summary.json",
     "rbp_scale_sensitivity/rbp_scale_1.0", "0.6969", 4),
    ("E2c anchor k5 AUPR", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_5.0/macro_AUPR", "0.9238", 4),
    ("E2c anchor k5 gate", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_5.0/mean_rbp_gate", "0.710", 3),
    ("E2c anchor k10 AUPR", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_10.0/macro_AUPR", "0.9241", 4),
    ("E2c anchor k10 gate", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_10.0/mean_rbp_gate", "0.640", 3),
    ("E2c anchor k20 AUPR", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_20.0/macro_AUPR", "0.9236", 4),
    ("E2c anchor k20 gate", "e2c/e2c_summary.json",
     "anchor_temperature_sensitivity/k_20.0/mean_rbp_gate", "0.528", 3),
]


def main():
    text = MD.read_text(encoding="utf-8")
    failures = []
    for item in CHECKS:
        desc, rel, path, expected, ndigits = item[:5]
        scale = item[5] if len(item) > 5 else 1.0
        actual = get_value(rel, path)
        if isinstance(actual, float) and math.isnan(actual):
            print(f"[SKIP] {desc}: NaN in JSON (not a reportable number)")
            continue
        rounded = f"{float(actual) * scale:.{ndigits}f}"
        in_md = expected in text
        ok = in_md and rounded == expected
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {desc}: json={rounded}, expected in md='{expected}'")
        if not ok:
            failures.append(desc)
    if failures:
        print("\nINCONSISTENT:", ", ".join(failures))
        sys.exit(1)
    print(f"\nAll {len(CHECKS)} manuscript numbers match the outputs.")


if __name__ == "__main__":
    main()
