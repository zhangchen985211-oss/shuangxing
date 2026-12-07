"""Exercise the adapted v3 contract using only artificial observations."""

from copy import deepcopy
from fractions import Fraction
from itertools import permutations
import json
from math import hypot
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

import pytest

from dualstar.baselines.f16_adaptation import propose_obstruction
from dualstar.baselines.f16_search import _cell_center, partition
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_public_adaptation_replay import replay_adapted_artifact, replay_adapted_public
from dualstar.f16_adaptation_contract import load_comparison
from dualstar.f16_public_adaptation_contract import (
    FIT_IDS, adaptation_contract, adaptation_schedule, exact_rays,
)
from dualstar.f16_public_contract import PublicPolicy, anchor_baseline, load_public_case
from dualstar.f16_search_contract import vector_record
from dualstar.utils import sha256_file
from dualstar.verify.f16_public_adaptation_session import run_adapted_session


ROOT = Path(__file__).resolve().parents[2]
SCENE = "a1234567890bcdef"
POLICY = PublicPolicy(3, 0, 14, 1, 60, 12)


@pytest.fixture(scope="module")
def public_cases(tmp_path_factory):
    artificial = load_comparison(read_record(ROOT / "configs/f16_artificial_adaptation_v1.json"))
    cases = {}
    for name, source in artificial.items():
        path = tmp_path_factory.mktemp(name) / f"{SCENE}.jsonl"
        rows = []
        for camera, side, offset in (("A", source.bearing_a, 10), ("B", source.bearing_b, 20)):
            for k, epoch in enumerate(side):
                for i, ray in enumerate(epoch):
                    rows.append({"epoch": k, "camera": camera, "tracklet": offset + 17 * i,
                                 "bearing": [v / hypot(*ray) for v in ray], "sigma_rad": 1e-5,
                                 "frame_time_s": k * 0.2})
        path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf-8")
        case, batch = load_public_case(path, SCENE, "all_epochs", POLICY)
        cases[name] = case, batch, source
    return cases


def _evidence(case, pose=None):
    coverage = partition(case.policy)
    pose_ids, cell_ids = adaptation_schedule(case, coverage)
    nodes, midpoints = coverage["nodes"], coverage["midpoints"]
    poses = []
    for key in pose_ids:
        if key.startswith("anchor-"):
            q, b = (1, 0, 0, 0), anchor_baseline(case, int(key[-1]))
        elif key in nodes:
            q, _, vertices = _cell_center(nodes[key], midpoints)
            b = tuple(map(sum, zip(*vertices, strict=True)))
        else:
            poses.append(pose if key == FIT_IDS[0] and pose is not None else {"cell_id": key, "unavailable": True})
            continue
        poses.append({"cell_id": key, "quaternion_wxyz": vector_record(q), "baseline_a": vector_record(b),
                      "witnesses": []})
    cells = [{"cell_id": key, "quaternion_wxyz": vector_record(_cell_center(nodes[key], midpoints)[0]),
              "exclusions": []} for key in cell_ids]
    return {"contract": adaptation_contract(case), "coverage": coverage, "poses": poses, "cells": cells,
            "fit_attempts": 120, "obstructions": []}


@pytest.fixture(scope="module")
def obstructions(public_cases):
    case, _, _ = public_cases["partial_only"]
    exact = exact_rays(case)
    return [propose_obstruction(exact, mapping) for mapping in permutations(range(5))]


def test_exact_obstructions_on_binary64_data_never_drop_unvisited_mappings(public_cases, obstructions):
    case, _, _ = public_cases["partial_only"]
    exact = exact_rays(case)
    assert exact.bearing_a[0][0][0] == Fraction.from_float(case.bearing_a[0][0][0])
    assert all(record["certificate"] is not None for record in obstructions)
    evidence = _evidence(case)
    prefix = replay_adapted_public(case, {**evidence, "obstructions": obstructions[:12]})
    assert prefix["interval"] == [0, 5]
    assert prefix["obstruction_exclusions"] == 12 and prefix["retained_full_mappings"] == 108
    assert not prefix["logical_budget_complete"]
    full = replay_adapted_public(case, {**evidence, "obstructions": obstructions})
    assert full["interval"] == [0, 4] and full["state"] == "undetermined"
    assert full["unchecked_cells"] == 7 and full["logical_budget_complete"]
    assert all(row["upper"] == 4 for row in full["frontier"].values())


@pytest.mark.parametrize(("problem", "error"), [
    ("inverse", "inverse disagrees"), ("mapping", "canonical mapping prefix"),
    ("stage", "skips a stage"), ("overrun", "exceeds its budget"),
])
def test_replay_rejects_invalid_obstruction_prefix(public_cases, obstructions, problem, error):
    case, _, _ = public_cases["partial_only"]
    evidence = _evidence(case)
    proof = deepcopy(obstructions[0])
    evidence["obstructions"] = [proof]
    if problem == "inverse":
        proof["certificate"]["inverse"][0][0] = [123, 1]
    elif problem == "mapping":
        proof["mapping"] = obstructions[1]["mapping"]
    elif problem == "stage":
        evidence["cells"].clear()
    else:
        evidence["obstructions"] = [*obstructions, proof]
    with pytest.raises(ValueError, match=error):
        replay_adapted_public(case, evidence)


def test_fitted_pose_requires_all_epochs_and_checks_competition(public_cases):
    case, _, source = public_cases["rotated_full"]
    pose = {"cell_id": FIT_IDS[0], "quaternion_wxyz": vector_record((3, 1, 1, 1)),
            "baseline_a": vector_record((4, -2, 3)),
            "witnesses": [{"key": [k, i, j], "point_a": vector_record(source.bearing_a[k][i])}
                          for k in case.epochs for i, j in enumerate((2, 4, 0, 3, 1))]}
    evidence = _evidence(case, pose)
    unresolved = replay_adapted_public(case, evidence)
    assert unresolved["interval"] == [5, 5] and unresolved["identity"] == "unresolved"
    assert unresolved["mapping"] == case.opaque_pairs(enumerate((2, 4, 0, 3, 1)))
    evidence["obstructions"] = [propose_obstruction(exact_rays(case), m) for m in permutations(range(5))]
    result = replay_adapted_public(case, evidence)
    assert result["competition"]["upper"] == 4 and result["identity"] == "excluded"
    assert result["state"] == "candidate_match" and result["retained_full_mappings"] == 1
    pose["witnesses"] = pose["witnesses"][:5]
    assert replay_adapted_public(case, evidence)["interval"] == [0, 5]


def test_search_and_prefix_replay(public_cases, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_f16_public_adaptation import STAGES, checked_artifacts

    case, batch, _ = public_cases["partial_only"]
    path, rows = tmp_path / "search", []
    now = monotonic_ns()
    result = run_adapted_session(path, case, batch, now + 60 * 10**9, now + 48 * 10**9,
                                 lambda **row: rows.append(row))
    assert result["logical_budget_complete"]
    summaries = checked_artifacts(tmp_path, case, rows)
    assert tuple(summaries) == STAGES
    assert summaries["cells"]["interval"][1] == 5 and summaries["final"]["interval"][1] == 4
    assert checked_artifacts(tmp_path, case, rows[:-1])["cells"]["interval"][1] == 5
    artifact_path = path / "final.json"
    artifact = read_record(artifact_path)
    artifact["summary"]["interval"][1] = 3
    with pytest.raises(ValueError, match="summary differs"):
        replay_adapted_artifact(case, artifact)
    artifact["evidence"]["cells"].clear()
    artifact["evidence"]["obstructions"].clear()
    artifact["summary"] = replay_adapted_public(case, artifact["evidence"])
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    rows[-1]["sha256"] = sha256_file(artifact_path)
    with pytest.raises(ValueError, match="rewrites verified search evidence"):
        checked_artifacts(tmp_path, case, rows)


def test_replay_imports_no_solver():
    subprocess.run([sys.executable, "-c", "import dualstar.evaluation.f16_public_adaptation_replay, sys\n"
                    "assert not any(s.startswith(('dualstar.baselines', 'dualstar.verify', 'scipy')) "
                    "for s in sys.modules)"], check=True)
