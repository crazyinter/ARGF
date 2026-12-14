# ARGF — Adaptive Reliability-Gated Fusion

Reproducible code for the paper *Adaptive Reliability-Gated Fusion of
Heterogeneous Biological Evidence for RNA Modification-Type Classification*,
targeting a methodology-oriented information-fusion venue.

ARGF is a residual fusion framework: a strong, always-available **anchor**
modality (here, RNA sequence) forms the prediction base, and each auxiliary
modality is added through a separate residual channel. The channel weight is
an interaction-driven, sample- and class-specific gate. A learned gate is
multiplied by a deterministic, parameter-free **evidence-availability anchor**
so that the gate closes *exactly* when the modality has no usable evidence.

The method claim is deliberately narrow and verifiable. The anchor guarantees
correct behaviour for **evidence availability** (missing sensors, absent
channels). It does **not** detect present-but-corrupted or shuffled evidence,
and it does not estimate causal or aleatoric uncertainty. Those cases are
tested separately and reported as empirical results.

## Repository layout

```
argf_project/
  argf/                     # package
    paths.py                # local data/output paths (edit ASSETS if relocated)
    data_builder.py         # internal RMBase dataloaders (reuses original code)
    baselines.py            # ARGF main model and the E1 fusion strategies
    external_data.py        # NaRMBench external loader
    crossdomain_data.py     # mouse (mm10) cross-species build
    region_data.py          # held-out genomic-region build
    metrics_util.py         # metrics, generic evaluation, gate/gain collection
    stats.py                # cluster bootstrap, paired tests, BH-FDR
    runner.py               # train/evaluate loop with caching and early stop
    references.py           # bibliography used by the manuscript
  scripts/
    convert_rbp_to_memmap.py
    run_e1.py ... run_e6.py # one script per experiment
    run_e2c.py, run_e4_mouse.py, run_e4_region.py
    run_pipeline.py
  tests/                    # 4 smoke / consistency / leakage checks
  cache/rbp_memmap/         # converted RBP memmap (built once)
  outputs/                  # real per-experiment JSON results
  figures/                  # manuscript figures (PNG/PDF)
```

The original verified implementation and the raw datasets are **not** copied
here; they are referenced read-only through `argf/paths.py`.

## Environment

Install the pinned dependencies (use a CUDA-matched torch wheel for GPU):

```
python -m pip install -r requirements.txt
```

- Python 3.13, PyTorch 2.14 with CUDA, NumPy, SciPy, scikit-learn, pandas
- ViennaRNA (pip wheel; `import RNA`) for local RNA folding
- GPU used in development: RTX 4090 (24 GB). The model is small (~12.5 MB);
  training is partly CPU/Python bound.

DataLoader workers were tested on Windows: `num_workers > 0` is much slower
here because spawn re-pickles the large in-memory feature dictionaries. The
loaders therefore keep `num_workers = 0`.

## Data preparation

1. Place the original code and datasets at the locations referenced by
   `argf/paths.py` (or adjust `ASSETS` / `FROZEN` / `NARM` there).
2. Convert the large positional RBP table once:

```
python scripts/convert_rbp_to_memmap.py
```

This produces `cache/rbp_memmap/values.npy` with shape
`[1,082,044, 30, 6, 7]` and aligned `site_ids.txt`. The 1,082,044 site
identifiers intersect the master table exactly.

## Running the experiments

Every training step is cached, so re-running resumes rather than repeats.
All fusion strategies share the same cluster split, encoder family, training
budget and hyperparameter search effort.

```
python scripts/run_e1.py            # fusion-rule comparison (7 strategies)
python scripts/run_e2.py            # gate mechanism: response, gain, calibration
python scripts/run_e3.py            # external NaRMBench validation + drift
python scripts/run_e4.py            # sensor/modality/corruption/label-space
python scripts/run_e4_mouse.py      # cross-species (mouse)
python scripts/run_e4_region.py     # held-out genomic regions
python scripts/run_e6.py            # published single-task tools reference
python scripts/run_e5.py            # multi-seed and sensitivity (heaviest)
```

`run_pipeline.py` waits for E1 and then runs the remaining stages in
dependency order, streaming everything to `logs/pipeline_master.log`.

Add `--smoke` where supported for a fast two-epoch correctness check; the
full runs use no such flag and write real numbers.

## Outputs and statistics

- Each experiment writes a self-describing `*_summary.json` and, where
  relevant, frozen predictions and a saved `model.pt`.
- Paired comparisons use **2,000 cluster bootstrap** resamples (unit = CD-HIT
  80% cluster, not individual sites), 95% intervals, and Benjamini–Hochberg
  FDR. Primary seed is 42; 17 and 73 quantify variability.
- No result is hard-coded. Tables in the manuscript are filled only from the
  JSON files in `outputs/`; if a planned contrast is null or tied, the paper
  uses the pre-specified downgraded wording rather than a positive claim.

## Reproducibility discipline

Baselines differ only in the fusion rule; encoders, optimizer, schedule,
epoch budget, early stopping and batch size are identical. Pre-specified
decision rules and failure narratives are part of the experiment design, so
results are not selected after the fact. Compute budget, GPU time and exact
seeds should be reported with the final submission.

## Quick smoke check and tests

A fast end-to-end correctness check runs on a small in-memory subset:

```
python scripts/run_e6.py --smoke          # two-epoch pipeline sanity check
python tests/test_anchor_head_consistency.py   # anchor/availability assertions
```

Before rebuilding the manuscript, verify that every number in the working draft
matches the produced JSON (the script exits non-zero on any mismatch):

```
python scripts/check_manuscript_numbers.py
```

## Released weights

The lightweight code package excludes binary checkpoints. A separate weights
package (`ARGF_trained_weights.zip`) releases all 21 checkpoints referenced by
the manuscript, with `checksums.json` giving the SHA-256 and byte size of each
`model.pt`. It contains weights and checksums only, not the datasets, source
code or runtime; loading a checkpoint still requires the code package, the
external data and a compatible environment. Load a checkpoint with
`ARGFFusionModel.load_state_dict(torch.load(path))` and verify integrity against
the manifest.
