# -*- coding: utf-8 -*-
"""Build the original RMBase datasets/dataloaders against local paths.

The original, verified code is reused unchanged; this module only wires local
paths and exposes a parameterised builder for the different experiments.
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .paths import PATHS


def _load_original():
    src = str(PATHS.original_src)
    if src not in sys.path:
        sys.path.insert(0, src)
    import train_motif_struct_fusion_v4 as v4
    import train_paired_gat_rbp_fusion as base
    return v4, base


@dataclass
class DataBundle:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader
    class_names: List[str]
    rbp_pos_shape: Tuple[int, int, int]
    test_site_ids: List[str]
    test_cluster_ids: List[str]
    original_modules: Tuple


def build_dataloaders(
    batch_size: int = 256,
    use_structure: bool = True,
    use_rbp: bool = True,
    shuffle_structure: bool = False,
    shuffle_rbp: bool = False,
    shuffle_rbp_bins: bool = False,
    disable_pair_edges: bool = True,
    seed: int = 42,
    max_rows: Optional[int] = None,
) -> DataBundle:
    v4, base = _load_original()
    base.set_seed(seed)

    rows = base.read_tsv(PATHS.master)
    # explicit 12-class order inferred from the data (class_index 0..11)
    class_names = base.infer_class_names(rows, "")
    base.configure_classes(class_names)

    import random
    if max_rows:
        random.Random(seed).shuffle(rows)
        rows = rows[:max_rows]
    site_filter = {r["site_id"] for r in rows} if max_rows else None

    if use_structure:
        fold_by_id = base.load_rnafold(PATHS.rnafold)
        if max_rows:
            rows = [r for r in rows if r["site_id"] in fold_by_id]
    else:
        fold_by_id = v4.EmptyStructureFeatures()

    train_rows, valid_rows, test_rows = base.split_rows(rows, "split_cdhit80_cluster")

    if use_rbp:
        rbp_pos_by_id, rbp_pos_shape, _ = v4.load_rbp_positional_features(
            str(PATHS.rbp_memmap), site_filter
        )
    else:
        rbp_pos_by_id, rbp_pos_shape = {}, (0, 0, 0)

    multi_columns = ("sequence_41nt", "sequence_101nt", "sequence_201nt")
    multi_lengths = (41, 101, 201)
    dataset_cls = (
        v4.RMBaseFusionMultiLengthPositionalDataset
        if use_rbp
        else v4.RMBaseFusionMultiLengthDataset
    )

    common = dict(
        fold_by_id=fold_by_id,
        input_length=41,
        shuffle_structure=shuffle_structure,
        shuffle_rbp=shuffle_rbp,
        disable_pair_edges=disable_pair_edges,
        seed=seed,
        multi_length_columns=multi_columns,
        multi_length_lengths=multi_lengths,
    )
    if use_rbp:
        common.update(
            rbp_pos_by_id=rbp_pos_by_id,
            rbp_pos_shape=rbp_pos_shape,
            shuffle_rbp_bins=shuffle_rbp_bins,
        )

    train_ds = dataset_cls(train_rows, **common)
    valid_ds = dataset_cls(
        valid_rows, struct_stats=train_ds.struct_stats, rbp_stats=train_ds.rbp_stats, **common
    )
    test_ds = dataset_cls(
        test_rows, struct_stats=train_ds.struct_stats, rbp_stats=train_ds.rbp_stats, **common
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=v4.collate_batch_v4, num_workers=0
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, collate_fn=v4.collate_batch_v4, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=v4.collate_batch_v4, num_workers=0
    )

    test_site_ids = [r["site_id"] for r in test_rows]
    test_cluster_ids = [r.get("cdhit80_cluster_id", "") for r in test_rows]

    return DataBundle(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        class_names=list(class_names),
        rbp_pos_shape=tuple(rbp_pos_shape),
        test_site_ids=test_site_ids,
        test_cluster_ids=test_cluster_ids,
        original_modules=(v4, base),
    )
