"""Preflight coverage for the versioned C/L-only development contract."""

from copy import deepcopy

import pytest

import v4_fresh_dev_cl as contract
from test_v4_fresh_dev_arms import synthetic_tracking
from test_v4_tracklets import CAMERA
import v4_fresh_dev_arms as four_arm


def _fixture(monkeypatch):
    batch, tracking = synthetic_tracking()
    admitted = lambda *_: (batch, {"admitted": True})
    results = {arm: {"tracking": deepcopy(tracking)} for arm in contract.ARMS}
    terminals = {arm: {"arm": arm, "status": "candidate"} for arm in contract.ARMS}
    return results, terminals, admitted


def test_configuration_is_strictly_two_arm_and_has_no_four_arm_eligibility():
    config = contract.configuration()
    assert config["primary_k2"]["arms"] == ["C", "L"]
    assert config["conditional_k3"]["arms"] == ["C", "L"]
    assert config["primary_k2"]["screening_comparisons"] == ["L_vs_C"]
    assert all("four" not in value for value in config["conditional_k3"]["eligibility"])


def test_complete_receipts_are_eligible(monkeypatch):
    results, terminals, admitted = _fixture(monkeypatch)
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (True, "complete")


def test_missing_arm_or_terminal_is_excluded(monkeypatch):
    results, terminals, admitted = _fixture(monkeypatch)
    results.pop("L")
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, "missing_validated_tracking")

    results, terminals, admitted = _fixture(monkeypatch)
    terminals.pop("L")
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, "missing_validated_tracking")


def test_wall_timeout_or_invalid_receipt_is_excluded(monkeypatch):
    results, terminals, admitted = _fixture(monkeypatch)
    terminals["C"]["status"] = "wall_timeout"
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, "missing_validated_tracking")

    results, terminals, admitted = _fixture(monkeypatch)
    terminals["L"]["arm"] = "J"
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, "missing_validated_tracking")


def test_tracking_mismatch_is_excluded(monkeypatch):
    results, terminals, admitted = _fixture(monkeypatch)
    results["L"]["tracking"]["opaque_id"] = "different"
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, "tracking_differs_between_arms")


def test_admission_failure_and_middle_gap_are_excluded(monkeypatch):
    results, terminals, admitted = _fixture(monkeypatch)
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=lambda *_: (None, {"admitted": False}),
        middle_document=four_arm.middle_document, terminals=terminals,
    ) == (False, "two_epoch_admission_failed")

    results, terminals, admitted = _fixture(monkeypatch)
    missing = {"A": {"track-0": [30]}, "B": {}}
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=lambda *_: (None, missing),
        terminals=terminals,
    ) == (False, "missing_middle_observations")


@pytest.mark.parametrize('sides', [('A',), ('B',), ('A', 'B')])
def test_real_middle_observation_gaps_exclude_the_same_public_roster(monkeypatch, sides):
    results, terminals, admitted = _fixture(monkeypatch)
    for result in results.values():
        for side in sides:
            result['tracking']['variants'][0]['tracking'][side]['tracks'][0]['observations'].pop(1)
    assert contract.three_epoch_eligibility(
        results, CAMERA, {}, admitted=admitted, middle_document=four_arm.middle_document,
        terminals=terminals,
    ) == (False, 'missing_middle_observations')


def test_execution_order_alternates_first_arm_by_cell_index():
    scenes = [
        {"opaque_id": "S0001", "index": 0},
        {"opaque_id": "S0002", "index": 1},
        {"opaque_id": "S0003", "index": 2},
        {"opaque_id": "S0004", "index": 3},
    ]
    assert contract.planned_execution_order(scenes) == [
        {"opaque_id": "S0001", "arm_order": ["C", "L"]},
        {"opaque_id": "S0002", "arm_order": ["L", "C"]},
        {"opaque_id": "S0003", "arm_order": ["C", "L"]},
        {"opaque_id": "S0004", "arm_order": ["L", "C"]},
    ]


def test_prediction_lock_is_restricted_to_c_and_l():
    lock = contract.prediction_lock(
        registration_sha256="reg",
        roster=["S0001"],
        scene_artifacts={arm: {"S0001": {"worker.log": "log", "terminal.json": "terminal"}}
                         for arm in contract.ARMS},
        shared_tracking_sha256={"S0001": "track"},
    )
    assert contract.verify_prediction_lock(lock, registration_sha256="reg", roster=["S0001"])
    bad = deepcopy(lock)
    bad["arms"] = ["C", "L", "J", "R"]
    with pytest.raises(ValueError, match="C/L"):
        contract.verify_prediction_lock(bad, registration_sha256="reg", roster=["S0001"])
    bad = deepcopy(lock)
    bad['scene_artifacts']['L']['S0001'].pop('terminal.json')
    with pytest.raises(ValueError, match='terminal'):
        contract.verify_prediction_lock(bad, registration_sha256='reg', roster=['S0001'])


def test_generator_uses_a_separate_batch_namespace_and_four_fixed_cells():
    import run_v4_fresh_dev_batch_cl_20261124 as generation
    import run_v4_fresh_dev_batch_20261123 as previous
    import run_v4_fresh_dev_cl_20261124 as runner

    assert generation.BATCH == runner.BATCH
    assert generation.BATCH != previous.BATCH
    assert generation.NAMESPACE != previous.NAMESPACE
    assert runner.RUN != runner.ROOT / 'runs' / generation.BATCH
    assert len(generation.SLOTS) == 32
    assert 2 * len(generation.TIMES) * len(generation.SLOTS) == 3904
    for n in (6, 8):
        for baseline in (.3, 3.):
            assert sum(slot[0] == n and slot[2] == baseline for slot in generation.SLOTS) == 8
    assert generation._seed(bytes(range(32)), 'base', 6, 0) != previous._seed(bytes(range(32)), 'base', 6, 0)


def test_generator_mounts_only_allowed_previous_metadata_readonly(monkeypatch, tmp_path):
    import run_v4_fresh_dev_batch_cl_20261124 as generation

    archive_root = tmp_path / generation.catalog_audit.SEALED_ROOT / 'bundle/private'
    previous_root = tmp_path / 'previous/private'
    for directory in (archive_root, previous_root):
        directory.mkdir(parents=True)
        for name in ('lineage.json', 'generation_qa.json'):
            file = directory / name
            file.write_text('{}')
            file.chmod(0o600)
    monkeypatch.setattr(generation, 'ROOT', tmp_path)
    monkeypatch.setattr(generation, 'FIRST_DATA', previous_root.parent)
    command = generation._command(tmp_path / 'snapshot', 'catalog')
    mounts = [(command[i + 1], command[i + 2])
              for i, argument in enumerate(command) if argument == '--ro-bind']
    previous = [(source, destination) for source, destination in mounts
                if destination.startswith('/previous_provenance/')]
    assert {destination for _, destination in previous} == {
        '/previous_provenance/lineage.json', '/previous_provenance/generation_qa.json'}
    assert not any('root_key' in argument or 'private_truth' in argument for argument in command)
    assert '--bind' not in command
    smoke = generation._command(tmp_path / 'snapshot', 'smoke')
    assert not any('provenance' in argument for argument in smoke)
