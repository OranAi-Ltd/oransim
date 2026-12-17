# Research experiments

The website (`frontend/` and `index.html`) and the Quickstart API run the demo edition with synthetic data and a demo LightGBM model. The paper experiments use `backend/scripts/` and the research modules in `backend/oransim/`. Each study guide links to its reproduction commands and frozen results.

| Paper | Experiment guide |
| --- | --- |
| [OranSim: Simulating Consumer Response to Social Media Campaigns Before Launch](https://arxiv.org/abs/2609.28388) | [OranSim pre-launch evaluation](prelaunch/README.md) |
| *Learning Collective Dynamics with Differentiable Gaussian Representations* | [Differentiable Gaussian Dynamics](gaussian_population/README.md) |

Install the research dependencies from the repository root and verify the artifact manifest.

```bash
python3 -m pip install -e '.[research,dev]'
python3 backend/scripts/verify_research_artifacts.py
PYTHONPATH=backend OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/research -q
```

Frozen results are under each study's `results/` directory. Reproduction commands write to the ignored `outputs/` directory. The released model snapshots and aggregate inputs for the September DGD benchmark remain available in `models/gaussian_population/`. The [XHS outcome model card](../models/xhs_outcome/README.md) describes the prepared-feature interface for the released LightGBM weights.

RedNote corpora, the internal snapshot warehouse and the paid TikTok campaign reports are private. Results on the RedNote data are reported in the papers only; the paid-campaign test is released as aggregate errors. See [dataset and artifact attribution](DATA_LICENSES.md) for the public sources and licenses.
