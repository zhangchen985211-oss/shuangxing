"""Artificial nested F16 coverage, proof and recovery regressions."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic_ns

import pytest

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import sha256_file
from f16_bound_search_20261121 import run_bound_search
from f16_bound_search_contract_20261121 import load_bound_cases
from f16_bound_search_replay_20261121 import Replay, replay_bound_artifact, replay_evidence


@pytest.fixture(scope="module")
def trials():
    return load_bound_cases()


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, trials):
    root = tmp_path_factory.mktemp("nested")
    results = {}
    for name, trial in trials.items():
        run_bound_search(root / name, trial, deadline_ns=monotonic_ns()+60*10**9)
        value = read_record(root / name / "search.json")
        replay_bound_artifact(trial, value)
        results[name] = value
    return results


def test_full_cover_and_nontrivial_inner_order(artifacts, trials):
    name = "single_epoch_bound_queue"
    value = artifacts[name]
    summary = value["summary"]
    assert summary["interval"] == [1, 2] and summary["identity"] == "not_applicable"
    assert summary["counts"]["rotate"] and summary["counts"]["sphere"]
    assert summary["local_verified_exclusions"] > 0
    assert summary["queue_observations"]["inner_displaced_tie"] > 0
    assert summary["unprobed_product_leaves"] > 0
    volumes = []
    for r, cell in summary["frontier"].items():
        volume = Fraction(1)
        for lo, hi in zip(cell["rotation_lower"], cell["rotation_upper"], strict=True):
            volume *= Fraction(*hi)-Fraction(*lo)
        volumes.append(volume)
        assert not any(other != r and other.startswith(r) for other in summary["frontier"])
        # A full prefix cover separately in each of the eight octants.
        for i in range(8):
            keys = [t for t in cell["sphere_frontier"] if t.split("/")[0] == f"T{i}"]
            assert sum(Fraction(1, 4**t.count("/")) for t in keys) == 1
            assert all(not any(k != t and k.startswith(t + "/") for k in keys) for t in keys)
        assert cell["upper"] == max(t["upper"] for t in cell["sphere_frontier"].values())
    assert sum(volumes) == 8
    before = 2
    after = 0
    for event in value["evidence"]["events"]:
        q = event["selection"]
        current = max(q["active_rotation_upper"].values())
        assert before >= current
        before = current
        after += event["action"][0] == "rotate"
    assert after == len(summary["frontier"])-1 and not summary["confirmed_match"]


def test_outer_priority_wins_over_tie_break_on_control_graph(trials):
    # Policy unit control, not an empirical wedge exclusion. Real proofs are
    # checked separately by test_full_cover_and_nontrivial_inner_order.
    state = Replay(trials["single_epoch_bound_queue"])
    state._bisect_rotation("R")
    left = state.active["R0"].sphere
    for t, leaf in left.items():
        left[t] = replace(leaf, deleted=frozenset({(0, 0), (0, 1)}))
    action, _ = state.next()
    q = state.selection(action)
    assert action == ["rotate", "R1", None] and q["active_rotation_upper"] == {"R0": 1, "R1": 2}
    state.step({"action": action, "selection": q})
    assert state.bound_order["outer_displaced_tie"] == 1


def test_unprobed_roots_keep_complete_graph(artifacts):
    s = artifacts["single_epoch_early_cutoff"]["summary"]
    frontier = s["frontier"]["R"]["sphere_frontier"]
    assert s["interval"] == [1, 2] and s["logical_stop"] == "probe_budget"
    assert [k for k, row in frontier.items() if not row["checked"]] == ["T0", "T1"]
    assert all(frontier[k]["upper"] == 2 and not frontier[k]["deleted_edges"] for k in ("T0", "T1"))


@pytest.mark.parametrize("name", ["single_epoch_axis_grid", "all_epoch_ambiguous"])
def test_full_cardinality_can_still_be_ambiguous(artifacts, name):
    s = artifacts[name]["summary"]
    assert s["interval"] == [2, 2] and s["identity"] == "ambiguous"
    assert s["competition"]["alternative"]["mapping"] != s["mapping"]
    assert s["competition"]["upper"] == 2
    assert s["axis_control_excluded_edges"] == []


def test_every_root_required_for_all_epoch_exclusive_control(artifacts):
    a, b = [artifacts[key]["summary"] for key in ("all_epoch_exclusive_cutoff", "all_epoch_exclusive_full")]
    assert a["interval"] == b["interval"] == [2, 2]
    assert a["mapping"] == b["mapping"] == [[0, 0], [1, 1]]
    assert a["identity"] == "unresolved" and a["competition"]["forbidden_edge_upper"] == [2, 2]
    assert b["identity"] == "excluded" and b["competition"]["forbidden_edge_upper"] == [1, 1]
    assert not b["confirmed_match"] and b["axis_control_excluded_edges"] == [[0, 1]]


@pytest.mark.parametrize("mutate, error", [
    ("schedule", "reconstructed queue"), ("scores", "queue view changed"),
    ("proof", "no conservative separation proof"), ("omit_branch", "summary differs"),
    ("summary", "summary differs"), ("budget", "contract changed"),
])
def test_replay_rejects_tampering(artifacts, trials, mutate, error):
    name = "single_epoch_bound_queue"
    value = deepcopy(artifacts[name]); events = value["evidence"]["events"]
    if mutate == "schedule":
        events[0]["action"][-1] = "T0"
    elif mutate == "scores":
        events[0]["selection"]["selected_inner_upper"]["T0"] = 1
    elif mutate == "proof":
        proof = next(p for x in events if "bound" in x for p in x["bound"]["exclusions"])
        proof["normal_a"] = [[-a, b] for a, b in proof["normal_a"]]
    elif mutate == "omit_branch":
        value["summary"]["frontier"].pop(next(iter(value["summary"]["frontier"])))
    elif mutate == "summary":
        value["summary"]["interval"][1] = 1
    else:
        value["evidence"]["contract"]["probes"] = 8
    with pytest.raises(ValueError, match=error):
        replay_bound_artifact(trials[name], value)


@pytest.mark.parametrize("stage, committed", [("before_commit", 7), ("after_commit", 8)])
def test_resume_atomic_commit_and_same_budget(tmp_path, artifacts, trials, stage, committed):
    class Interrupted(Exception):
        pass

    def hook(actual, ordinal):
        if actual == stage and ordinal == 8:
            raise Interrupted

    name = "all_epoch_exclusive_full"
    trial = trials[name]; deadline = monotonic_ns()+60*10**9
    with pytest.raises(Interrupted):
        run_bound_search(tmp_path / "stop", trial, deadline_ns=deadline, hook=hook)
    base = tmp_path / "stop"; checkpoint = base / "checkpoint.json"
    assert not (base / "search.json").exists()
    state = replay_evidence(trial, read_record(checkpoint)["evidence"])
    assert state.summary()["counts"]["probe"] == committed
    if committed == 7:
        assert state.summary()["identity"] == "unresolved"
    head = sha256_file(checkpoint)
    with pytest.raises(ValueError, match="deadline changed"):
        run_bound_search(base, trial, deadline_ns=deadline+1, head=head)
    with pytest.raises(ValueError, match="rolled back"):
        run_bound_search(base, trial, deadline_ns=deadline, head="0"*64)
    r = run_bound_search(base, trial, deadline_ns=deadline, head=head)
    assert r["resumed_from"] == committed and r["events"] == 8
    assert read_record(base / "search.json") == artifacts[name]


def test_wall_reserve_retains_full_coverage_without_work(tmp_path, trials):
    now = monotonic_ns()
    t = trials["single_epoch_bound_queue"]
    with pytest.raises(TimeoutError, match="deadline elapsed"):
        run_bound_search(tmp_path / "expired", t, deadline_ns=now-1)
    assert not (tmp_path / "expired").exists()
    r = run_bound_search(tmp_path / "reserved", t, deadline_ns=now+5*10**9, work_until_ns=now-1)
    assert r["stop"] == "work_cutoff" and r["events"] == 0
    assert r["summary"]["interval"] == [0, 2] and r["summary"]["product_frontier_count"] == 8


def test_replay_has_no_numerical_proposer_imports():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    import_paths = [str(root / "dualstar_assoc"), str(root / "reports")]
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(import_paths + ([inherited] if inherited else []))
    subprocess.run([sys.executable, "-c", "import f16_bound_search_replay_20261121, sys\n"
                    "assert not {'numpy','scipy','f16_bound_search_20261121'} & sys.modules.keys()\n"
                    "assert not any(k.startswith('dualstar.baselines') for k in sys.modules)"],
                   check=True, env=env)
