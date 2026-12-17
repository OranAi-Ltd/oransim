# OranSim pre-launch evaluation

Use the repository-root installation in the [experiment index](../README.md). Commands below run from the repository root. Check [dataset terms](../DATA_LICENSES.md) before downloading public inputs.

| Paper location | Driver in `backend/scripts/` | Frozen results |
| --- | --- | --- |
| `5.2, Tables 2–3, Figure 2, Appendix B.1–B.6 | `run_oransim_campaign_case_study.py`, `draw_campaign_results.py`, `run_oransim_mechanism_ablation.py` | [Campaign comparisons](results/campaign/), [mechanism contrasts](results/mechanisms/) |
| Appendices A.1, A.3, B.6–B.8, Tables A.2–A.5 and B.5–B.9 | `run_oransim_mechanism_ablation.py`, `analyze_oransim_mechanism_results.py`, `run_oransim_simulator_baselines.py`, `compare_oransim_timing.py` | [Controlled rollouts](results/mechanisms/), [simpler models](results/simulator-baselines/), [KuaiRand response](results/kuairand-response/); the RedNote profile and timing references are private |
| Appendix A.3, Table A.3 | `kuairand_response/run.py` | [Response models and calibration](results/kuairand-response/) |
| `5.3 and Appendix D.1, Table D.1 | `run_oransim_ope_split_validation.py`, `run_oransim_kuairand_pool_diagnostic.py` | [Chronological policy evaluation and pool diagnostics](results/ope/) |
| `5.3 and Appendix D.3, Table D.2, Figure D.1 | `prepare_x5.py`, `run_x5_budget_case_study.py` | [X5 audience ranking](results/x5/) |
| `5.4 and Appendix E, Table 4, Table E.1, Figure E.1 | `gen_synthetic_data.py`, `run_public_counterfactual_audit.py` | [Paired counterfactual audit](results/public_cf/) |
| Appendix F.1, Table F.1 | `run_oransim_output_snapshot.py` | [Synthetic scenarios and predictions](results/snapshot/) |
| `5.1 and Appendix C, Table 1 and Tables C.1–C.6 | See private-data experiments below | Reported in the paper; no results released |
| `5.5 and Appendix G, Tables 5 and G.1 | `evaluate_oransim_paid_campaign.py` | [Paid campaign aggregates](results/paid-campaign/) |

## Controlled campaign and simpler models

```bash
export PYTHONPATH=backend
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 backend/scripts/run_oransim_campaign_case_study.py
python3 backend/scripts/draw_campaign_results.py
python3 backend/scripts/run_oransim_mechanism_ablation.py
python3 backend/scripts/analyze_oransim_mechanism_results.py
python3 backend/scripts/run_oransim_simulator_baselines.py --mechanisms outputs/prelaunch/mechanisms
python3 backend/scripts/run_oransim_output_snapshot.py
```

The campaign runner generates the synthetic population and rollouts, then applies the decision rule using the frozen note predictions in [note_predictions.json](results/campaign/note_predictions.json). The original note predictions use private-corpus calibration and the training text encoder. The Appendix F snapshot uses deterministic text hashes and the released numeric v3.1 weights. To recompute the simpler models from the frozen rollout, omit `--mechanisms`.

## KuaiRand response and logged policy evaluation

Download [KuaiRand-Pure](https://zenodo.org/records/10439422) and point `KUAI` to its extracted CSV directory. Obtain the [Open Bandit Dataset](https://github.com/st-tech/zr-obp) and point `OBD` to the directory containing `random/all/all.csv` and `bts/all/all.csv` with their respective `item_context.csv` files.

```bash
KUAI=data/kuairand/KuaiRand-Pure/data
OBD=data/open_bandit/obd
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 backend/scripts/kuairand_response/run.py --data "$KUAI"
python3 backend/scripts/run_oransim_ope_split_validation.py --kuairand "$KUAI" --obd "$OBD"
python3 backend/scripts/run_oransim_kuairand_pool_diagnostic.py --data "$KUAI"
```

The response table uses `user_80_20` for `M0_prime`, `M1` and `M2`. Table D.1 uses the `strict_temporal` rows in the policy evaluation. The files in [protocols/](results/protocols/) record the earlier logged-policy runs.

## X5 and paired counterfactuals

Download [X5 RetailHero](https://www.uplift-modeling.com/en/latest/api/datasets/fetch_x5.html) into `data/x5/raw/`. Install the optional causal estimators and run the ranking and paired experiments.

```bash
python3 -m pip install -e '.[research,causal-research]'
python3 backend/scripts/prepare_x5.py --raw-dir data/x5/raw
python3 backend/scripts/run_x5_budget_case_study.py --seeds 42 137 256 \
  --out-dir outputs/prelaunch/x5
python3 backend/scripts/gen_synthetic_data.py --what scenarios \
  --out outputs/prelaunch/synthetic --n-kols 1000 --n-scenarios 20000 --seed 2027
python3 backend/scripts/run_public_counterfactual_audit.py \
  --data outputs/prelaunch/synthetic/scenarios_v0_1.jsonl \
  --out-dir outputs/prelaunch/public_cf
```

The paired tables use the feature-substitution LightGBM rows and their cohort summaries. The X5 curve reports incremental responses per 10,000 customers reached.

## Private-data experiments

Reproducing RedNote predictor training and holdout evaluation requires the 39,000-snapshot and 12,154-note private corpora. The observed population marginals and accumulation curves come from private creator-profile records and note snapshots; their results, like those of the predictor experiments, are reported in the paper only. Given observed daily medians, `compare_oransim_timing.py --observed CURVES.json` compares them with the frozen rollout. Re-running the paid campaign test requires private ad reports, calibration inputs and per-creative predictions. With prepared and trusted evaluation tables, `evaluate_oransim_paid_campaign.py --input DIRECTORY --out OUTPUT.json` recomputes the aggregate metrics and creative-bootstrap intervals.
