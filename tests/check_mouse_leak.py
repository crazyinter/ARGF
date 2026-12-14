# -*- coding: utf-8 -*-
"""Check whether the mouse site-level random split leaks near-duplicate sequences."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argf.crossdomain_data import _read_bed_rows, _stratified_split, MOUSE_CLASSES

rows = _read_bed_rows()
tr, va, te = _stratified_split(rows, seed=42)

all_seqs = [r["sequence"] for r in rows]
tr_seqs = set(r["sequence"] for r in tr)
te_seqs = [r["sequence"] for r in te]

n_total = len(all_seqs)
n_unique = len(set(all_seqs))
n_te = len(te_seqs)
n_te_in_tr = sum(1 for s in te_seqs if s in tr_seqs)

print(f"total sites: {n_total}")
print(f"unique 41-nt sequences: {n_unique} ({n_unique/n_total:.4f})")
print(f"test sites: {n_te}")
print(f"test sites whose exact sequence also appears in train: {n_te_in_tr} "
      f"({n_te_in_tr/n_te:.4f})")

# per-class duplicate picture
for cls in MOUSE_CLASSES:
    cs = [r["sequence"] for r in rows if r["mod_type"] == cls]
    print(f"{cls:7s} n={len(cs):7d} unique={len(set(cs)):7d} "
          f"unique_frac={len(set(cs))/len(cs):.4f}")

# persist so the manuscript-number check can verify the 1.58% figure
import json  # noqa: E402

out_dir = Path(__file__).resolve().parent.parent / "outputs" / "e4_mouse"
out_dir.mkdir(parents=True, exist_ok=True)
leak = {
    "test_sites": n_te,
    "test_exact_in_train": n_te_in_tr,
    "fraction": n_te_in_tr / n_te,
}
(out_dir / "mouse_leak.json").write_text(
    json.dumps(leak, indent=2), encoding="utf-8")
print("saved", out_dir / "mouse_leak.json")
