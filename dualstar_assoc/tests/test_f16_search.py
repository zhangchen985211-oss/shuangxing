"""End-to-end checks and counterexamples for the artificial F16 search."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_search_replay import _axis_exclusions, replay_artifact
from dualstar.f16_search_contract import load_cases
from dualstar.verify.f16_search_session import run_search_session


FIXTURE = Path(__file__).resolve().parents[2] / "configs/f16_artificial_search.json"


@pytest.fixture(scope="module")
def cases():
    return load_cases(read_record(FIXTURE))


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, cases):
    output = tmp_path_factory.mktemp("f16_search")
    for name, case in cases.items():
        run_search_session(output / name, case)
    return {name: read_record(output / name / "search.json") for name in cases}


def test_budget_cutoff_keeps_unbounded_regions(cases, artifacts):
    name = "budget_cutoff"
    case, artifact = cases[name], artifacts[name]
    summary = replay_artifact(case, artifact)
    assert (summary["lower"], summary["upper"]) == (1, 2)
    assert summary["cells_checked"] == 6 and summary["cells_unchecked"] == 50
    checked = [row["upper"] for row in summary["frontier"].values() if row["bounded"]]
    assert min(checked) < 2
    assert all(row["upper"] == 2 for row in summary["frontier"].values() if not row["bounded"])


def test_sampled_rotation_child_improves_the_witnessed_lower_bound(artifacts):
    roots, refined = (artifacts[name] for name in ("rotation_roots_only", "rotation_child"))
    assert roots["evidence"]["coverage"] == refined["evidence"]["coverage"]
    assert roots["evidence"]["poses"] == refined["evidence"]["poses"][:8]
    assert roots["summary"]["lower"] == 1
    assert refined["summary"]["lower"] == refined["summary"]["upper"] == 2
    assert refined["summary"]["pose_cell"] == "R07/1"


def test_two_witnessed_full_mappings_with_zero_cardinality_gap(artifacts):
    result = artifacts["ambiguous_full"]["summary"]
    assert result["cardinality_gap"] == 0 and result["identity"] == "ambiguous"
    assert result["state"] == "candidate_match"
    assert {tuple(map(tuple, row)) for row in (result["mapping"], result["competition"]["alternative"]["mapping"])} == {
        ((0, 0), (1, 1)), ((0, 1), (1, 0)),
    }


def test_one_unknown_root_prevents_exclusion_of_other_full_mappings(artifacts):
    cutoff, complete = (artifacts[name]["summary"] for name in ("exclusive_cutoff", "exclusive_full"))
    assert cutoff["mapping"] == complete["mapping"] == [[0, 0], [1, 1]]
    assert cutoff["cardinality_gap"] == complete["cardinality_gap"] == 0
    assert cutoff["competition"]["forbidden_edge_upper"] == [2, 2] and cutoff["identity"] == "unresolved"
    assert complete["competition"]["forbidden_edge_upper"] == [1, 1] and complete["identity"] == "excluded"
    assert complete["state"] == "candidate_match"


def test_axis_certificate_requires_shared_pose_all_pairs_and_small_threshold(cases):
    case = cases["exclusive_full"]
    assert _axis_exclusions(case, {(0, 1)}) == {(0, 1)}
    for weaker in (replace(case, bearing_a=case.bearing_a[:-1], bearing_b=case.bearing_b[:-1]),
                   replace(case, mode="first_epoch"), replace(case, epsilon_rad=0.24)):
        assert _axis_exclusions(weaker, {(0, 1)}) == set()


@pytest.mark.parametrize("mutation,error", [
    ("root", "coverage"), ("cell_record", "search budget"), ("normal", "separation proof"),
    ("point", "point witness"), ("extra_epoch", "epoch/edge proof"), ("summary", "disagrees"),
])
def test_independent_replay_rejects_inconsistent_evidence(mutation, error, cases, artifacts):
    name = "budget_cutoff"
    artifact = deepcopy(artifacts[name])
    evidence = artifact["evidence"]
    if mutation == "root":
        evidence["coverage"]["frontier_ids"].remove("R00")
    elif mutation == "cell_record":
        evidence["cells"].pop()
    elif mutation == "normal":
        proof = next(proof for row in evidence["cells"] for proof in row["exclusions"])
        proof["normal_a"] = [[-a, b] for a, b in proof["normal_a"]]
    elif mutation in {"point", "extra_epoch"}:
        proof = next(proof for row in evidence["poses"] for proof in row["witnesses"])
        if mutation == "point":
            proof["point_a"] = [[-a, b] for a, b in proof["point_a"]]
        else:
            proof["key"][0] = 1
    else:
        artifact["summary"]["upper"] = 1
    with pytest.raises(ValueError, match=error):
        replay_artifact(cases[name], artifact)


def test_independent_replay_rejects_a_fabricated_competition_exclusion(cases, artifacts):
    name = "exclusive_cutoff"
    artifact = deepcopy(artifacts[name])
    artifact["summary"]["competition"].update(upper=1, forbidden_edge_upper=[1, 1])
    artifact["summary"]["identity"] = "excluded"
    with pytest.raises(ValueError, match="disagrees"):
        replay_artifact(cases[name], artifact)


def test_changed_input_or_budget_cannot_reuse_artifact(cases, artifacts):
    name = "exclusive_full"
    for case in (replace(cases[name], epsilon_rad=0.03), replace(cases[name], cell_budget=7)):
        with pytest.raises(ValueError, match="input, budget or source"):
            replay_artifact(case, artifacts[name])


@pytest.mark.parametrize("module,forbidden", [
    ("dualstar.baselines.f16_search", ("dualstar.evaluation", "dualstar.verify")),
    ("dualstar.evaluation.f16_search_replay", ("dualstar.baselines", "scipy", "numpy")),
])
def test_solver_and_replay_remain_independent(module, forbidden):
    subprocess.run([sys.executable, "-c", f"import {module}, sys\n"
                    f"assert not any(name.startswith({forbidden!r}) for name in sys.modules)"], check=True)
