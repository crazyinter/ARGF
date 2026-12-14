# -*- coding: utf-8 -*-
"""Leakage audit (computation only, no retraining).

1. Verify 41-nt CD-HIT clusters never cross the train/valid/test partitions.
2. Quantify exact 101/201-nt sequence overlap across partitions (the long
   windows read by the model extend beyond the 41-nt clustering unit).
3. Quantify cross-region cluster overlap between the CDS training sites and
   each region's held-out test sites (E4f protocol).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argf.paths import PATHS

TRAIN_REGION = "CDS"


def main():
    import csv
    rows = []
    with PATHS.master.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append({
                "split": r["split_cdhit80_cluster"],
                "cluster": r["cdhit80_cluster_id"],
                "region": r["region_type"],
                "chr": r["chr"],
                "strand": r["strand"],
                "start": int(r["start"]),
                "s41": r["sequence_41nt"],
                "s101": r["sequence_101nt"],
                "s201": r["sequence_201nt"],
            })
    n = len(rows)
    by_split = defaultdict(int)
    for r in rows:
        by_split[r["split"]] += 1

    # ---- Part 1: 41-nt cluster isolation ----
    cluster_splits = defaultdict(set)
    for r in rows:
        cluster_splits[r["cluster"]].add(r["split"])
    multi_split_clusters = [c for c, s in cluster_splits.items() if len(s) > 1]
    part1 = {
        "n_clusters": len(cluster_splits),
        "clusters_crossing_partitions": len(multi_split_clusters),
        "isolated": len(multi_split_clusters) == 0,
    }

    # ---- Part 2: exact long-window sequence overlap across partitions ----
    train_seq = {w: set() for w in ("s41", "s101", "s201")}
    for r in rows:
        if r["split"] == "train":
            for w in train_seq:
                train_seq[w].add(r[w])
    overlap = {}
    for target in ("valid", "test"):
        entry = {}
        for w in ("s41", "s101", "s201"):
            sub = [r for r in rows if r["split"] == target]
            hits = sum(1 for r in sub if r[w] in train_seq[w])
            entry[w] = {"n": len(sub), "exact_match_in_train": hits,
                        "fraction": hits / len(sub) if sub else 0.0}
        overlap[target] = entry

    # ---- Part 3: cross-region cluster overlap (E4f) ----
    cds_train_clusters = {r["cluster"] for r in rows
                          if r["region"] == TRAIN_REGION and r["split"] == "train"}
    region_overlap = {}
    for region in ["CDS", "3UTR", "intron", "exon", "5UTR", "intergenic"]:
        sub = [r for r in rows if r["region"] == region and r["split"] == "test"]
        if not sub:
            continue
        ov = sum(1 for r in sub if r["cluster"] in cds_train_clusters)
        region_overlap[region] = {
            "n_test": len(sub),
            "clusters_shared_with_CDS_train": ov,
            "fraction": ov / len(sub),
        }
    # how many clusters span multiple regions at all
    cluster_regions = defaultdict(set)
    for r in rows:
        cluster_regions[r["cluster"]].add(r["region"])
    multi_region_clusters = sum(1 for s in cluster_regions.values() if len(s) > 1)

    # ---- Part 4: physical window overlap across partitions ----
    # The 41-nt clustering does not control the flanking context of the 101/201
    # windows. Two sites in different clusters can still have physically
    # overlapping windows on the same chromosome/strand. Report the fraction of
    # test/valid sites with a train neighbour within each window radius.
    from bisect import bisect_left, bisect_right
    train_coords = defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            train_coords[(r["chr"], r["strand"])].append(r["start"])
    for key in train_coords:
        train_coords[key].sort()
    radii = {"r20_41nt": 20, "r50_101nt": 50, "r100_201nt": 100}
    physical = {}
    for target in ("valid", "test"):
        sub = [r for r in rows if r["split"] == target]
        entry = {}
        for name, d in radii.items():
            count = 0
            for r in sub:
                coords = train_coords.get((r["chr"], r["strand"]))
                if coords:
                    lo = bisect_left(coords, r["start"] - d)
                    hi = bisect_right(coords, r["start"] + d)
                    if hi > lo:
                        count += 1
            entry[name] = {"n": len(sub), "sites_with_train_neighbour": count,
                           "fraction": count / len(sub) if sub else 0.0}
        physical[target] = entry

    payload = {
        "total_sites": n,
        "split_counts": dict(by_split),
        "part1_41nt_cluster_isolation": part1,
        "part2_exact_long_window_overlap": overlap,
        "part3_cross_region_cluster_overlap": region_overlap,
        "part3_clusters_spanning_multiple_regions": multi_region_clusters,
        "part3_total_clusters": len(cluster_regions),
        "part4_physical_window_overlap": physical,
    }
    out = PATHS.outputs / "leakage_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "leakage_audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
