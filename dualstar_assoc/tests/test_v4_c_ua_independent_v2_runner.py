import os

import pytest

import run_v4_c_ua_independent_replication_v2_20261130 as runner


def test_execution_contract_is_fresh_raw_pair_and_keeps_known_limitations(monkeypatch):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        monkeypatch.setenv(key, '1')
    if runner.sys.executable != runner.generation.PY:
        pytest.skip('Frozen experiment contract requires the registered shuangxing interpreter')
    exp = runner.execution_contract()
    assert exp['batch_id'] == runner.ID
    assert exp['namespace'] == runner.NAMESPACE
    assert exp['families'] == 32 and exp['tasks'] == 64
    assert exp['known_exclusion_families'] == 508
    assert exp['unknown_history_excluded'] is False
    assert exp['full_source_catalog_coverage'] is False
    assert exp['generation_contract'] == runner.generation.contract()
    assert exp['generation_source_sha256'][runner.GENERATION]
    assert exp['jobs'] == {arm: runner.parent.worker.job_config(arm) for arm in runner.ARMS}
    assert exp['scoring']['primary_contrast'] == ['C', 'UA']
    assert exp['scoring']['decisions']['pass'] == 'RETAIN_END_TO_END_UA_DEV_ONLY'
    assert exp['scoring']['decisions']['fail'] == 'STOP_END_TO_END_UA_REPLACEMENT'
    assert 'policy' not in exp and 'UA_G28' not in str(exp)
    assert not runner.DATA.exists() and not runner.STAGE.exists()


def test_protocol_registration_remains_explicitly_not_execution_ready():
    row = runner._protocol_record()
    assert row['execution_ready'] is False
    assert row['presampling_ready'] is False
    assert row['known_exclusion_families'] == 508
    assert row['full_source_catalog_coverage'] is False


def test_prediction_artifact_guard_blocks_generation_after_prediction_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'PRED', tmp_path / 'predictions')
    runner.PRED.mkdir()
    with pytest.raises(ValueError, match='exist before generation'):
        runner._no_prediction_artifacts()
