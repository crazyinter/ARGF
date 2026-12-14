# -*- coding: utf-8 -*-
"""E4f: cross-region generalisation on the human RMBase data.

A model is trained and validated within one genomic region (default CDS) and
then scored on held-out test sites from every region (CDS, 3UTR, intron,
exon, 5UTR, intergenic). This tests whether the learned reliability-gated
fusion transfers across the strong covariate shift between genomic regions,
rather than overfitting the region it was trained on.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data_builder import _load_original
from .paths import PATHS

REGIONS = ["CDS", "3UTR", "intron", "exon", "5UTR", "intergenic"]


@dataclass
class RegionBundle:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader  # held-out sites within the training region
    region_test_loaders: Dict[str, DataLoader]
    class_names: List[str]
    rbp_pos_shape: Tuple[int, int, int]
    test_cluster_ids: List[str]
    original_modules: Tuple
    region_counts: Dict[str, Dict[str, int]]


def build_region_bundle(
    train_region: str = "CDS",
    batch_size: int = 256,
    seed: int = 42,
    max_rows: Optional[int] = None,
) -> RegionBundle:
    v4, base = _load_original()
    base.set_seed(seed)

    all_rows = base.read_tsv(PATHS.master)
    class_names = base.infer_class_names(all_rows, "")
    base.configure_classes(class_names)

    if max_rows:
        import random
        random.Random(seed).shuffle(all_rows)
        all_rows = all_rows[:max_rows]

    fold_by_id = base.load_rnafold(PATHS.rnafold)

    def in_region(rows, region):
        return [r for r in rows if r.get("region_type") == region]

    train_pool = in_region(all_rows, train_region)
    tr, va, te = base.split_rows(train_pool, "split_cdhit80_cluster")

    # precompute every region's held-out rows so the RBP memmap can include
    # their site ids (otherwise cross-region test sites get a zeroed RBP input)
    region_te_rows: Dict[str, List] = {}
    for region in REGIONS:
        pool = in_region(all_rows, region)
        _, _, region_te = base.split_rows(pool, "split_cdhit80_cluster")
        region_te_rows[region] = region_te

    needed_ids = {r["site_id"] for r in tr}
    needed_ids |= {r["site_id"] for r in va}
    for region_te in region_te_rows.values():
        needed_ids |= {r["site_id"] for r in region_te}
    rbp_pos_by_id, rbp_pos_shape, _ = v4.load_rbp_positional_features(
        str(PATHS.rbp_memmap), needed_ids)

    multi_columns = ("sequence_41nt", "sequence_101nt", "sequence_201nt")
    multi_lengths = (41, 101, 201)
    dataset_cls = v4.RMBaseFusionMultiLengthPositionalDataset
    common = dict(
        fold_by_id=fold_by_id, input_length=41, disable_pair_edges=True,
        seed=seed, multi_length_columns=multi_columns,
        multi_length_lengths=multi_lengths, rbp_pos_by_id=rbp_pos_by_id,
        rbp_pos_shape=rbp_pos_shape,
    )

    train_ds = dataset_cls(tr, **common)
    valid_ds = dataset_cls(va, struct_stats=train_ds.struct_stats,
                           rbp_stats=train_ds.rbp_stats, **common)
    test_ds = dataset_cls(te, struct_stats=train_ds.struct_stats,
                          rbp_stats=train_ds.rbp_stats, **common)

    def make_loader(rows):
        ds = dataset_cls(rows, struct_stats=train_ds.struct_stats,
                         rbp_stats=train_ds.rbp_stats, **common)
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          collate_fn=v4.collate_batch_v4, num_workers=0)

    region_test_loaders = {}
    region_counts: Dict[str, Dict[str, int]] = {}
    for region in REGIONS:
        pool = in_region(all_rows, region)
        region_te = region_te_rows[region]
        if region_te:
            region_test_loaders[region] = make_loader(region_te)
        region_counts[region] = {
            "total": len(pool),
            "test": len(region_te),
        }

    common_loader = dict(batch_size=batch_size, collate_fn=v4.collate_batch_v4, num_workers=0)
    return RegionBundle(
        train_loader=DataLoader(train_ds, shuffle=True, **common_loader),
        valid_loader=DataLoader(valid_ds, shuffle=False, **common_loader),
        test_loader=DataLoader(test_ds, shuffle=False, **common_loader),
        region_test_loaders=region_test_loaders,
        class_names=list(class_names),
        rbp_pos_shape=tuple(rbp_pos_shape),
        test_cluster_ids=[r.get("cdhit80_cluster_id", "") for r in te],
        original_modules=(v4, base),
        region_counts=region_counts,
    )
