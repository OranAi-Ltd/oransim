"""Selection isolation and multistep replay checks for main baseline adapters."""

import sys
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "backend/scripts/dgd"
sys.path.insert(0, str(SCRIPTS))
from main_experiments import baselines


def fixture():
    # Deliberately noncanonical cells exercise consistent sorting during scoring.
    rows = []
    for day in range(12):
        rows.append(
            dict(
                date=(date(2026, 1, 1) + timedelta(days=day)).isoformat(),
                batch=dict(
                    campaign=[0, 0],
                    group=[1, 0],
                    features=[[day % 7, 0.3], [day % 7, -0.2]],
                    population=[30.0, 20.0],
                    effort=[1.0, 1.0],
                ),
                patterns=[[4 + day % 3, 1, 2, 1], [3, 2, 1, 1 + day % 2]],
            )
        )
    return SimpleNamespace(
        key="kuairand/tiny", raw=dict(train=rows[:3], validation=rows[3:5], test=rows[5:])
    )


def test_candidate_selection_and_normalization_do_not_use_test(tmp_path):
    torch.set_num_threads(1)
    data = fixture()
    policy = dict(epochs=4, warmup_epochs=1, patience=2, min_delta=1e-7, clip=10.0)
    job = dict(key=data.key, model="deepar_joint", seed=17, widths=[2, 3], lrs=[0.003, 0.01])
    reference, adapted = baselines.ar.tensorize(data.raw), baselines._selection_tensors(data.raw)
    for split in ("train", "validation"):
        assert reference[split]["dates"] == adapted[split]["dates"]
        for key in ("x", "y"):
            torch.testing.assert_close(reference[split][key], adapted[split][key], rtol=0, atol=0)
    selected = baselines.fit_baseline(job, data, policy, tmp_path / "original.pt")
    changed = deepcopy(data)
    del changed.raw["test"]
    second = baselines.fit_baseline(job, changed, policy, tmp_path / "changed.pt")
    assert len(selected["candidates"]) == 4
    for first, other in zip(selected["candidates"], second["candidates"], strict=False):
        for key in ("width", "lr", "validation", "selected_epoch", "epochs_run", "trace"):
            assert first[key] == other[key]
    state = torch.load(tmp_path / "original.pt", weights_only=True)
    other_state = torch.load(tmp_path / "changed.pt", weights_only=True)
    for key in state:
        torch.testing.assert_close(state[key], other_state[key], rtol=0, atol=0)
    x = baselines.ar.tensorize(data.raw)["train"]["x"]
    torch.testing.assert_close(state["center"], x.mean((0, 1)))
    best = min(selected["candidates"], key=lambda candidate: candidate["validation"])
    assert (selected["width"], selected["lr"]) == (best["width"], best["lr"])
    model = baselines._model(baselines.ar.tensorize(data.raw), selected["width"], True)
    model.load_state_dict(state)
    with torch.no_grad():
        tensors = baselines.ar.tensorize(data.raw)
        _, recurrent, previous = baselines.ar.objective(model, tensors["train"])
        validation, _, _ = baselines.ar.objective(model, tensors["validation"], recurrent, previous)
    np.testing.assert_allclose(float(validation), selected["validation"], rtol=0, atol=1e-12)
    assert (tmp_path / "original.pt").stat().st_mode & 0o777 == 0o600


def test_replay_preserves_origin_information_and_horizon_alignment(tmp_path, monkeypatch):
    from main_experiments import common

    torch.set_num_threads(1)
    data = fixture()
    policy = dict(epochs=2, warmup_epochs=1, patience=2, min_delta=1e-7, clip=10.0)
    job = dict(key=data.key, model="deepar_joint", seed=11, widths=[2], lrs=[0.01])
    checkpoint = tmp_path / "chosen.pt"
    selected = baselines.fit_baseline(job, data, policy, checkpoint)

    def collect(data, y, q, arrivals, indices, horizon):
        np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
        expected = baselines.ar.tensorize(data.raw)["test"]["y"][
            np.asarray(indices) + horizon - 1
        ].numpy()
        np.testing.assert_array_equal(y, expected)
        return dict(q=q, arrivals=arrivals, indices=indices)

    monkeypatch.setattr(common, "pack_predictions", collect)
    original = baselines.score_baseline(job, data, selected, checkpoint)["horizons"]
    one_day = baselines.score_baseline({**job, "horizons": [1]}, data, selected, checkpoint)[
        "horizons"
    ]
    assert set(one_day) == {"1"}
    np.testing.assert_array_equal(one_day["1"]["q"], original["1"]["q"])
    np.testing.assert_array_equal(one_day["1"]["arrivals"], original["1"]["arrivals"])
    changed = deepcopy(data)
    changed.raw["test"][0]["patterns"] = (
        np.asarray(changed.raw["test"][0]["patterns"]) * 10
    ).tolist()
    perturbed = baselines.score_baseline(job, changed, selected, checkpoint)["horizons"]
    assert [len(original[str(h)]["indices"]) for h in (1, 3, 7)] == [7, 5, 1]
    for horizon in ("1", "3", "7"):
        np.testing.assert_array_equal(original[horizon]["q"][0], perturbed[horizon]["q"][0])
        np.testing.assert_array_equal(
            original[horizon]["arrivals"][0], perturbed[horizon]["arrivals"][0]
        )
    assert not np.array_equal(original["1"]["arrivals"][1], perturbed["1"]["arrivals"][1])
