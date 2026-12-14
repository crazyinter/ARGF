# -*- coding: utf-8 -*-
"""Cluster bootstrap and Benjamini-Hochberg FDR.

The resampling unit is the CD-HIT cluster (never the individual site), matching
the manuscript protocol. Metrics are recomputed on each resampled cluster set
rather than approximated from per-site contributions.

Parallelism uses chunked tasks: the resampling draws are generated up front from
a single seeded generator, then split into a small number of chunks. Each worker
receives the shared label/score arrays once and runs the draws in its chunk
serially, avoiding the cost of re-pickling the large arrays for every draw.
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Number of worker processes for the resampling loop. Conservative default so
# the GPU and other processes keep some headroom on a 32-core workstation.
N_JOBS = 16


def bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p-value backwards
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def _cluster_index(cluster_ids: Sequence) -> Tuple[np.ndarray, List[np.ndarray]]:
    cluster_ids = np.asarray(cluster_ids)
    unique, inverse = np.unique(cluster_ids, return_inverse=True)
    members = [np.where(inverse == j)[0] for j in range(unique.size)]
    return unique, members


def _all_picks(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    """All cluster draws as a single array, shape [n_boot, n_clusters]."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_boot, n_clusters))


def _chunk_edges(n_boot: int, n_chunks: int) -> List[Tuple[int, int]]:
    edges = np.linspace(0, n_boot, n_chunks + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks)]


def _paired_chunk(args):
    """Run the paired draws in one chunk: metric differences (A - B)."""
    picks, members, labels, scores_a, scores_b, metric_fn = args
    rows = []
    for picked in picks:
        idx = np.concatenate([members[j] for j in picked])
        ma = metric_fn(labels[idx], scores_a[idx])
        mb = metric_fn(labels[idx], scores_b[idx])
        rows.append({k: float(ma[k] - mb[k]) for k in ma})
    return rows


def _single_chunk(args):
    """Run the single-model draws in one chunk."""
    picks, members, labels, scores, metric_fn = args
    rows = []
    for picked in picks:
        idx = np.concatenate([members[j] for j in picked])
        rows.append({k: float(v)
                     for k, v in metric_fn(labels[idx], scores[idx]).items()})
    return rows


def _flatten(chunked_rows):
    out = []
    for rows in chunked_rows:
        out.extend(rows)
    return out


def _summarize_deltas(boot_rows: List[Dict[str, float]], n_boot: int):
    keys = list(boot_rows[0].keys())
    deltas = {k: np.asarray([r[k] for r in boot_rows]) for k in keys}
    summary: Dict[str, object] = {}
    for k, d in deltas.items():
        # two-sided empirical sign-tail p: (2*opposite+1)/(B+1)
        opposite = min(np.sum(d <= 0), np.sum(d >= 0))
        p = (2 * opposite + 1) / (n_boot + 1)
        summary[k] = {
            "mean_delta": float(d.mean()),
            "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)),
            "p_value": float(min(p, 1.0)),
        }
    return summary, deltas


def paired_cluster_bootstrap(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: Sequence,
    metric_fn: Callable[[np.ndarray, np.ndarray], Dict[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
    n_jobs: Optional[int] = None,
) -> Dict[str, object]:
    """Paired cluster bootstrap for the difference (A - B).

    The same resampled clusters are used for both models.
    """
    from joblib import Parallel, delayed

    labels = np.asarray(labels)
    _, members = _cluster_index(cluster_ids)
    n_clusters = len(members)
    n_workers = N_JOBS if n_jobs is None else n_jobs
    n_workers = min(n_workers, n_boot)

    picks = _all_picks(n_clusters, n_boot, seed)
    tasks = []
    for start, end in _chunk_edges(n_boot, n_workers):
        tasks.append((picks[start:end], members, labels,
                      scores_a, scores_b, metric_fn))

    chunked = Parallel(n_jobs=n_workers, backend="loky")(
        delayed(_paired_chunk)(t) for t in tasks)
    boot_rows = _flatten(chunked)

    summary, deltas = _summarize_deltas(boot_rows, n_boot)
    return {"n_clusters": n_clusters, "n_boot": n_boot,
            "summary": summary, "deltas": deltas}


def cluster_bootstrap_metric(
    labels: np.ndarray,
    scores: np.ndarray,
    cluster_ids: Sequence,
    metric_fn: Callable[[np.ndarray, np.ndarray], Dict[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
    n_jobs: Optional[int] = None,
) -> Dict[str, object]:
    """Cluster bootstrap confidence intervals for a single model."""
    from joblib import Parallel, delayed

    labels = np.asarray(labels)
    _, members = _cluster_index(cluster_ids)
    n_clusters = len(members)
    n_workers = N_JOBS if n_jobs is None else n_jobs
    n_workers = min(n_workers, n_boot)

    picks = _all_picks(n_clusters, n_boot, seed)
    tasks = []
    for start, end in _chunk_edges(n_boot, n_workers):
        tasks.append((picks[start:end], members, labels, scores, metric_fn))

    chunked = Parallel(n_jobs=n_workers, backend="loky")(
        delayed(_single_chunk)(t) for t in tasks)
    rows = _flatten(chunked)

    keys = list(rows[0].keys())
    out: Dict[str, object] = {"n_clusters": n_clusters, "n_boot": n_boot,
                              "summary": {}}
    for k in keys:
        vals = np.asarray([r[k] for r in rows])
        out["summary"][k] = {
            "mean": float(vals.mean()),
            "ci_low": float(np.quantile(vals, 0.025)),
            "ci_high": float(np.quantile(vals, 0.975)),
        }
    return out
