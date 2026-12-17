# Learning Collective Dynamics with Differentiable Gaussian Representations

The arXiv experiments use the model in `backend/oransim/research/dgd/` and the drivers in `backend/scripts/dgd/`. Run commands from the repository root after installing `.[research,dev]` as described in the [experiment index](../README.md).

## Frozen tables and Retail forecasts

```bash
python3 backend/scripts/dgd/build_tables.py
python3 backend/scripts/dgd/plot_results.py
```

The commands read the frozen arXiv results and write tables and Figure 2 to `outputs/dgd/tables/` and `outputs/dgd/figures/`.

## Experiment index

| Location | Producing script | Saved output |
|---|---|---|
| Table 2 | `backend/scripts/dgd/main_experiments/summarize.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/main/paired-intervals.tsv`, `results/arxiv/main/selections.tsv` |
| Table 3 | `backend/scripts/dgd/model_experiments/run.py`, `backend/scripts/dgd/dimension_scan/run_dimension_scan.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/scores/`, `results/arxiv/dimensions/scores/` |
| Table 4 | `backend/scripts/dgd/model_experiments/run.py`, `backend/scripts/dgd/recurrence_split/run.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/main/paired-intervals.tsv`, `results/arxiv/training/metrics.tsv`, `results/arxiv/training/paired-intervals.tsv`, `results/arxiv/controlled-split/summary.json` |
| Section 4.2 | `backend/scripts/dgd/main_experiments/summarize.py`, `backend/scripts/dgd/model_experiments/statistics.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/bucket-intervals.tsv`, `results/arxiv/training/paired-intervals.tsv` |
| Section 4.3 | `backend/scripts/dgd/main_experiments/diagnostics.py`, `backend/scripts/dgd/dimension_scan/summarize_dimension_scan.py`, `backend/scripts/dgd/model_experiments/statistics.py` | `results/arxiv/main/sensitivity.tsv`, `results/arxiv/main/paired-intervals.tsv`, `results/arxiv/dimensions/summary.json`, `results/arxiv/training/bucket-intervals.tsv` |
| Section 4.3; Appendix K | `backend/scripts/dgd/d2_replication/run_replication.py`, `backend/scripts/dgd/d2_replication/summarize_replication.py`, `backend/scripts/dgd/model_diagnostics/b6_summary.py` | `results/arxiv/replication/summary.json`, `results/arxiv/replication/scores/`, `results/arxiv/diagnostics/b6-window-summary.tsv`, `results/arxiv/diagnostics/b6-gaussian-mean-shifts.tsv` |
| Section 4.4 | `backend/scripts/dgd/model_experiments/variants.py`, `backend/scripts/dgd/recurrence_split/run.py` | `results/arxiv/training/metrics.tsv`, `results/arxiv/training/paired-intervals.tsv`, `results/arxiv/controlled-split/summary.json`, `results/arxiv/controlled-split/paired-intervals.json`, `results/arxiv/main/metrics.tsv`, `results/arxiv/main/controlled-settings.json` |
| Table D2 | `backend/scripts/dgd/main_experiments/controlled.py`, `backend/scripts/dgd/recurrence_split/run.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/controlled-split/summary.json` |
| Table D3 and Section 4.5 | `backend/scripts/dgd/main_experiments/controlled.py`, `backend/scripts/dgd/main_experiments/summarize.py` | `results/arxiv/main/controlled-summary.tsv`, `results/arxiv/main/metrics.tsv` |
| Appendix A.4 | `backend/scripts/dgd/main_experiments/diagnostics.py` | `results/arxiv/main/sensitivity.tsv`, `results/arxiv/main/metrics.tsv` |
| Appendix B.2 | `backend/scripts/dgd/model_diagnostics/b3.py`, `backend/scripts/dgd/model_diagnostics/b6_summary.py` | `results/arxiv/diagnostics/b3-clipping.tsv`, `results/arxiv/diagnostics/b3-tilting.tsv`, `results/arxiv/diagnostics/b6-window-summary.tsv` |
| Appendix C.4; Table C1 | `backend/scripts/dgd/model_diagnostics/b4.py` | `results/arxiv/diagnostics/b4-local-summary.tsv`, `results/arxiv/diagnostics/b4-recursion.tsv`, `results/arxiv/diagnostics/b4-recursion-constants.json` |
| Appendix D.1; Table D1 | `backend/scripts/dgd/evaluate_population_readiness.py`, `backend/scripts/dgd/evaluate_retail_aggregation.py` | `results/arxiv/data/windows.json`, `results/arxiv/data/retail-counts.json` |
| Table E1 | `backend/scripts/dgd/main_experiments/common.py` | `results/arxiv/main/history-selections/retail_2010.json`, `results/arxiv/main/history-selections/retail_2011.json` |
| Table E2 | `backend/scripts/dgd/main_experiments/summarize.py` | `results/arxiv/main/metrics.tsv` |
| Appendix F | `backend/scripts/dgd/check_population_aggregation_theory.py`, `backend/scripts/dgd/summarize_population_readiness.py`, `backend/scripts/dgd/summarize_retail_aggregation.py` | `results/arxiv/numerical/aggregation.json`, `results/arxiv/numerical/tilting.json`, `results/arxiv/numerical/kuairand-quadrature.json`, `results/arxiv/numerical/retail-quadrature.json` |
| Appendix H; Figure 2 | `backend/scripts/dgd/plot_results.py` | `results/arxiv/figures/experiment-data.json` |
| Table J1 | `backend/scripts/dgd/main_experiments/summarize.py`, `backend/scripts/dgd/model_experiments/run.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/metrics.tsv` |
| Table J2 | `backend/scripts/dgd/main_experiments/summarize.py`, `backend/scripts/dgd/model_experiments/run.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/metrics.tsv` |
| Table J3 | `backend/scripts/dgd/main_experiments/summarize.py`, `backend/scripts/dgd/model_experiments/seasonal.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/metrics.tsv` |
| Table J4 | `backend/scripts/dgd/main_experiments/summarize.py`, `backend/scripts/dgd/model_experiments/run.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/metrics.tsv` |
| Table J5 | `backend/scripts/dgd/model_experiments/run.py`, `backend/scripts/dgd/model_experiments/summarize_results.py` | `results/arxiv/training/metrics.tsv`, `results/arxiv/training/bucket-intervals.tsv` |
| Table J6 | `backend/scripts/dgd/main_experiments/summarize.py` | `results/arxiv/main/metrics.tsv`, `results/arxiv/training/metrics.tsv` |
| Table J7 | `backend/scripts/dgd/model_experiments/run.py`, `backend/scripts/dgd/model_experiments/summarize_results.py` | `results/arxiv/training/metrics.tsv`, `results/arxiv/training/paired-intervals.tsv` |
| Table K1 | `backend/scripts/dgd/model_experiments/run.py`, `backend/scripts/dgd/dimension_scan/summarize_dimension_scan.py` | `results/arxiv/training/metrics.tsv`, `results/arxiv/dimensions/summary.json` |
| Appendix L | `backend/scripts/dgd/model_diagnostics/b2.py`, `backend/scripts/dgd/model_diagnostics/b2_d2.py`, `backend/scripts/dgd/model_diagnostics/b7_train.py`, `backend/scripts/dgd/model_diagnostics/b7_score.py` | `results/arxiv/diagnostics/b2-summary.tsv`, `results/arxiv/diagnostics/b2-d2/summary.tsv`, `results/arxiv/diagnostics/b7/recovery.tsv`, `results/arxiv/diagnostics/b7/summary.tsv`, `results/arxiv/diagnostics/b7/feedback-hessian.tsv` |
| Appendix M | `backend/scripts/dgd/model_experiments/dispersion_profile.py`, `backend/scripts/dgd/model_experiments/dispersion_profile_extended.py`, `backend/scripts/dgd/model_experiments/dispersion_refit.py` | `results/arxiv/training/metrics.tsv`, `results/arxiv/training/dispersion-learning.json`, `results/arxiv/training/A5-dispersion-profile/`, `results/arxiv/training/A5-dispersion-profile-extended/` |
| Table N1 | `backend/scripts/dgd/main_experiments/diagnostics.py`, `backend/scripts/dgd/model_diagnostics/b5.py` | `results/arxiv/main/resources.tsv`, `results/arxiv/diagnostics/b5-scaling.tsv` |
| Table N2 | `backend/scripts/dgd/main_experiments/diagnostics.py` | `results/arxiv/main/resources.tsv` |

## Public data

Download [KuaiRand-Pure](https://zenodo.org/records/10439422). Extract the three logs and the user and video feature CSVs under `data/kuairand/KuaiRand-Pure/data/`. Download the [UCI Online Retail II workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii) to `data/retail/online_retail_II.xlsx` and concatenate its two sheets into `data/retail/raw.parquet`.

```bash
python3 - <<'PYDATA'
from pathlib import Path
import pandas as pd

retail = Path("data/retail")
sheets = pd.read_excel(retail / "online_retail_II.xlsx", sheet_name=None)
frame = pd.concat(sheets.values(), ignore_index=True)
for column in ("Invoice", "StockCode", "Description", "Country"):
    frame[column] = frame[column].astype("string")
frame.to_parquet(retail / "raw.parquet", index=False)
PYDATA
```

## Retraining and diagnostics

The main run fits ten seeds (20260915–20260924). The added user buckets and Retail cutoffs use the first three seeds. The matched discrete dimension-two replication in the added buckets uses five seeds. These commands prepare counts from the public datasets, refit the models, then score the selected fits and run the diagnostics. The outputs and checkpoints go under `outputs/dgd/`.

```bash
export PYTHONPATH="$PWD/backend:$PWD/backend/scripts/dgd"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```bash
set -euo pipefail
python3 backend/scripts/dgd/evaluate_population_readiness.py
python3 backend/scripts/dgd/evaluate_retail_aggregation.py
python3 backend/scripts/dgd/run_main_experiments.py --phase all
python3 -m model_experiments.preflight
python3 -m model_experiments.run A1 fit
python3 -m model_experiments.reuse
python3 -m model_experiments.run A1 score
python3 -m model_experiments.run A6-separated fit
python3 -m model_experiments.run A6-separated score
python3 -m model_experiments.run A4 fit
python3 -m model_experiments.run A4-discrete fit
python3 -m model_experiments.prepare_metadata a4-family
python3 -m model_experiments.run A4 score
python3 -m model_experiments.run A4-discrete score
python3 -m model_experiments.prepare_metadata a4-manifest
python3 backend/scripts/dgd/dimension_scan/run_dimension_scan.py fit
python3 backend/scripts/dgd/dimension_scan/run_dimension_scan.py score
python3 -m model_experiments.run A4-sobol64 fit
python3 -m model_experiments.run A4-sobol64 score
python3 -m model_experiments.run A5 fit
python3 -m model_experiments.run A5 score
python3 -m model_experiments.prepare_metadata a5-profile
python3 -m model_experiments.dispersion_profile
python3 -m model_experiments.prepare_metadata a5b-profile
python3 -m model_experiments.dispersion_profile_extended
python3 -m model_experiments.prepare_metadata a5b-refit
python3 -m model_experiments.dispersion_refit fit
python3 -m model_experiments.dispersion_refit score
python3 -m model_experiments.run A3 fit
python3 -m model_experiments.histories A3 fit
python3 -m model_experiments.run A3 score
python3 -m model_experiments.histories A3 score
python3 -m model_experiments.run A7 fit
python3 -m model_experiments.histories A7 fit
python3 -m model_experiments.run A7 score
python3 -m model_experiments.histories A7 score
python3 -m model_experiments.histories A6-seasonal fit
python3 -m model_experiments.histories A6-seasonal score
python3 -m model_experiments.summarize_results
python3 backend/scripts/dgd/dimension_scan/summarize_dimension_scan.py
python3 backend/scripts/dgd/d2_replication/run_replication.py fit
python3 backend/scripts/dgd/d2_replication/run_replication.py score
python3 backend/scripts/dgd/d2_replication/summarize_replication.py
python3 backend/scripts/dgd/recurrence_split/run.py fit
python3 backend/scripts/dgd/recurrence_split/run.py score
python3 backend/scripts/dgd/recurrence_split/run.py summarize
```

```bash
for analysis in b2 b3 b4 b5; do
  python3 "backend/scripts/dgd/model_diagnostics/${analysis}.py"
done
python3 backend/scripts/dgd/model_diagnostics/b6.py
python3 backend/scripts/dgd/model_diagnostics/b6_summary.py
python3 backend/scripts/dgd/model_diagnostics/b2_d2.py
python3 backend/scripts/dgd/model_diagnostics/b7_train.py
python3 backend/scripts/dgd/model_diagnostics/b7_score.py
python3 backend/scripts/dgd/model_diagnostics/b7_refine.py
python3 backend/scripts/dgd/model_diagnostics/b7_summary.py
```

```bash
python3 backend/scripts/dgd/train_differentiable_market.py --event-history --epochs 300 \
  --variants joint_gaussian --out outputs/dgd/results/event-fits --private outputs/dgd/runtime/event-fits
python3 backend/scripts/dgd/check_population_aggregation_theory.py --audit-event-fits
python3 backend/scripts/dgd/summarize_population_readiness.py
python3 backend/scripts/dgd/summarize_retail_aggregation.py
```

## September benchmark replay

The checkpoint replay below uses the September three-seed release. The arXiv tables use the frozen ten-seed and follow-up results indexed above.

Four windows are included: KuaiRand standard recommendation and randomized exposure, and Online Retail II 2010 and 2011. Inputs contain daily cohort/campaign counts, joint binary-pattern counts and features; raw customer, creator and transaction records are omitted. Gaussian/GRU snapshots are JSON parameters with training-end state. DeepAR `.pt` files contain tensor state dictionaries and are loaded with `weights_only=True`.

```bash
python3 backend/scripts/evaluate_population_behavior.py \
  --out outputs/gaussian_population/behavior \
  --cache outputs/gaussian_population/behavior-cache
python3 backend/scripts/evaluate_population_count_baselines.py \
  --out outputs/gaussian_population/count-baselines
```

The behavior replay restores the published checkpoints, selects history baselines using validation data, and scores the held-out windows. It reads the DeepAR selection metadata from `results/external-baselines-2026-09-16/selections.json`. Compare the replay's `results.json` with `results/behavior-evaluation-2026-09-16/results.json`.

The frozen seeds are 20260915, 20260916 and 20260917. One-, three- and seven-day forecasts score the endpoint day. KuaiRand user hash bucket 1 supplies the aggregate benchmark; bucket 0 belongs to the earlier development experiments. Calendar dates overlap, so the later bucket is a population-sample replication. Joint NLL and Brier scores describe observed joint marks; conditional-rate and end-to-end count metrics use different exposure weights, as specified by each protocol JSON.
