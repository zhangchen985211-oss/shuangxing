"""Check the new generation namespace and one-draw gates without rendering."""

from collections import Counter

import pytest

import run_v4_fresh_dev_batch_cu_20261124 as generator
import v4_fresh_dev_cu as experiment


def test_cu_slots_bind_the_cu_batch_and_balanced_first_arm_order():
    contract = generator.contract()
    assert contract["batch_id"] == experiment.BATCH != generator.renderer.BATCH
    assert contract["namespace"] != generator.renderer.NAMESPACE
    assert contract["no_replacement"] and not contract["scoring_authorized"]
    assert len(contract["times_s"]) == 61
    assert Counter((x["n"], x["baseline_km"]) for x in contract["slots"]) == dict.fromkeys(experiment.STRATA, 8)
    assert contract["first_arms_in_slot_order"] == ["C", "U"] * 16


def test_scope_restores_frozen_renderer_after_error():
    old = {key: getattr(generator.renderer, key) for key in generator._RENDERER_FIELDS}
    key = bytes(32)
    old_seed = generator.renderer._seed(key, "base", 6, 0)
    with pytest.raises(RuntimeError, match="artificial interruption"):
        with generator._renderer_batch_binding():
            assert generator.renderer.BATCH == generator.BATCH
            assert generator.renderer.STAGE == generator.NEW_STAGE
            assert generator.renderer._seed(key, "base", 6, 0) != old_seed
            raise RuntimeError("artificial interruption")
    assert old == {key: getattr(generator.renderer, key) for key in generator._RENDERER_FIELDS}


def test_real_generation_requires_successful_experiment_preflight(monkeypatch):
    monkeypatch.setattr(experiment, "execution_contract", lambda: {"batch_id": experiment.BATCH})

    def unverified(_contract):
        raise ValueError("missing preflight")

    monkeypatch.setattr(experiment, "preflight_evidence", unverified)
    with pytest.raises(ValueError, match="missing preflight"):
        generator._experiment_registration()


def test_existing_stage_blocks_launch_before_random_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    stage = tmp_path / "data/v4_fresh_dev" / f".{generator.BATCH}.incomplete"
    stage.mkdir(parents=True)
    monkeypatch.setenv("STY", f"42.{generator.SCREEN}")
    monkeypatch.setattr(generator.sys, "executable", generator.catalog_audit.PYTHON)
    monkeypatch.setattr(generator, "_inputs", lambda *args, **kwargs: pytest.fail("must stop before registration"))
    with pytest.raises(ValueError, match="already exists"):
        generator._launch()
    assert stage.is_dir()
