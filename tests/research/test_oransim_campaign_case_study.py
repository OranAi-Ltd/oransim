from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "backend" / "scripts" / "run_oransim_campaign_case_study.py"
SPEC = importlib.util.spec_from_file_location("run_oransim_campaign_case_study", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def campaign_spec() -> dict:
    return json.loads(MODULE.DEFAULT_SPEC.read_text(encoding="utf-8"))


def test_single_factor_manifest_changes_only_target_field(campaign_spec: dict) -> None:
    manifest = MODULE.scenario_manifest(campaign_spec)["scenarios"]
    assert set(manifest["sc"]["changed_fields_from_s0"]) == {"creative_variant"}
    assert set(manifest["sb"]["changed_fields_from_s0"]) == {"budget_cny"}
    assert set(manifest["sk"]["changed_fields_from_s0"]) == {"kol_tier"}
    assert set(manifest["scb"]["changed_fields_from_s0"]) == {
        "creative_variant",
        "budget_cny",
    }


def test_empty_intervention_is_identity(campaign_spec: dict) -> None:
    configs = MODULE.scenario_configs(campaign_spec)
    assert configs["s0"] == campaign_spec["baseline"]


def test_seed_range_is_inclusive() -> None:
    assert MODULE.parse_seed_range("0:29") == list(range(30))
    assert MODULE.parse_seed_range("3,5") == [3, 5]
