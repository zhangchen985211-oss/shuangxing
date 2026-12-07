"""Check recovery invariants independently of the systemd integration audit."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns

import pytest

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import load_cases, make_contract
from dualstar.utils import sha256_file, write_json
from dualstar.verify.f16_search_checkpoint import replay_journal, search_with_checkpoints


@pytest.fixture
def setup(tmp_path):
    root = Path(__file__).resolve().parents[2]
    case = load_cases(read_record(root / "configs/f16_artificial_search.json"))["exclusive_full"]
    start = monotonic_ns()
    session = {"case_contract": make_contract(case), "start_ns": start, "deadline_ns": start + 60 * 10**9}
    return tmp_path / "journal", case, session


class Interrupted(Exception):
    pass


def interrupt_at(stage, ordinal):
    def hook(actual_stage, actual_ordinal):
        if (actual_stage, actual_ordinal) == (stage, ordinal):
            raise Interrupted
    return hook


def test_pre_receipt_ignores_uncommitted_identity_proof(setup):
    journal, case, session = setup
    with pytest.raises(Interrupted):
        search_with_checkpoints(*setup, hook=interrupt_at("before_receipt", 16))
    assert read_record(journal / "0016.json")["summary"]["identity"] == "excluded"
    committed = replay_journal(*setup)
    assert committed.ordinal == 15
    assert committed.artifact["summary"]["identity"] == "unresolved"
    assert committed.artifact["summary"]["competition"]["forbidden_edge_upper"] == [2, 2]
    result = search_with_checkpoints(*setup, head=committed.receipt_sha256)
    assert result["counts"] == [0, 8, 8] and result["resumed_from"] == 15


def test_missing_committed_tail_cannot_reset_progress(setup):
    journal, case, session = setup
    with pytest.raises(Interrupted):
        search_with_checkpoints(*setup, hook=interrupt_at("after_receipt", 9))
    head = replay_journal(*setup).receipt_sha256
    (journal / "0009.ready.json").unlink()
    with pytest.raises(ValueError, match="rolled back"):
        search_with_checkpoints(*setup, head=head)


def test_historic_snapshot_change_breaks_chain(setup):
    journal, case, session = setup
    with pytest.raises(Interrupted):
        search_with_checkpoints(*setup, hook=interrupt_at("after_receipt", 3))
    path = journal / "0002.json"
    value = read_record(path)
    value["summary"]["lower"] = 99
    write_json(path, value)
    with pytest.raises(ValueError, match="hash changed"):
        replay_journal(*setup)


def test_rehashed_current_snapshot_cannot_publish_forged_exclusion(setup):
    journal, case, session = setup
    with pytest.raises(Interrupted):
        search_with_checkpoints(*setup, hook=interrupt_at("after_receipt", 15))
    path, ready = journal / "0015.json", journal / "0015.ready.json"
    artifact, receipt = read_record(path), read_record(ready)
    artifact["summary"]["identity"] = "excluded"
    artifact["summary"]["competition"]["upper"] = 1
    write_json(path, artifact)
    write_json(ready, {**receipt, "artifact_sha256": sha256_file(path)})
    with pytest.raises(ValueError, match="disagrees with independent replay"):
        replay_journal(*setup)


@pytest.mark.parametrize("change", ("budget", "deadline"))
def test_resume_rejects_changed_contract_or_absolute_deadline(setup, change):
    journal, case, session = setup
    with pytest.raises(Interrupted):
        search_with_checkpoints(*setup, hook=interrupt_at("after_receipt", 1))
    if change == "budget":
        modified = replace(case, cell_budget=7)
        with pytest.raises(ValueError, match="budget changed"):
            search_with_checkpoints(journal, modified, session)
    else:
        modified = deepcopy(session)
        modified["deadline_ns"] += 1_000_000_000
        with pytest.raises(ValueError, match="hash changed"):
            search_with_checkpoints(journal, case, modified)


def test_expired_deadline_cannot_start_new_work(setup):
    journal, case, session = setup
    with pytest.raises(TimeoutError, match="deadline already elapsed"):
        search_with_checkpoints(journal, case, {**session, "deadline_ns": monotonic_ns() - 1})
    assert not journal.exists()
