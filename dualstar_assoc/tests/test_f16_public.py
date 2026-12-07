"""Contract and replay checks with artificial v3-shaped public input."""

from copy import deepcopy
import json
from math import hypot
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

import pytest

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_public_replay import replay_artifact, replay_public
from dualstar.f16_public_contract import PublicPolicy, load_public_case
from dualstar.schema import InputError
from dualstar.utils import sha256_file
from dualstar.verify.f16_public_session import run_public_session


SCENE = "a1234567890bcdef"
IDS = {"A": (14, 203, 482, 901, 5003, 19603, 50122),
       "B": (31, 468, 565, 1001, 2810, 7891, 52991)}
POLICY = PublicPolicy(3, 0, 1, 1, 60, 12)


def public_rows():
    rows = []
    for k in (0, 1):
        for side, ids in IDS.items():
            for i, tracklet in enumerate(ids):
                x = i / 30
                direction = (1, 0, x) if side == "A" else ((x, 1, 0) if k == 0 else (x, 0, 1))
                norm = hypot(*direction)
                rows.append({"epoch": k, "camera": side, "tracklet": tracklet,
                             "bearing": [v / norm * (1 + 1e-10) for v in direction],
                             "sigma_rad": 1e-5, "frame_time_s": k * 0.2})
    return list(reversed(rows))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def scene_path(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    write_rows(path, public_rows())
    return path


@pytest.fixture
def pilot(tmp_path, scene_path):
    results = {}
    for mode in ("first_epoch", "all_epochs"):
        case, batch = load_public_case(scene_path, SCENE, mode, POLICY)
        folder = tmp_path / mode
        folder.mkdir()
        checkpoints = []
        end = monotonic_ns() + 60 * 10**9
        run_public_session(folder / "search", case, batch, end, end - 12 * 10**9,
                           lambda **row: checkpoints.append(row))
        results[mode] = case, folder, checkpoints, read_record(folder / "search/final.json")
    return results


def test_reader_keeps_all_opaque_tracks_and_normalized_binary64_values(scene_path):
    case, batch = load_public_case(scene_path, SCENE, "all_epochs", POLICY)
    assert case.shape == (7, 7)
    assert case.ids_a == IDS["A"] and case.ids_b == IDS["B"]
    assert case.bearing_a[0][4] == tuple(batch.bearing_a[0, 4].tolist())
    assert case.bearing_a[0][4][2] != 0
    assert case.normalized_rows == 28
    assert case.source_epochs == case.epochs == (0, 1)
    assert case.epsilon_rad == 3 * 1e-5
    assert case.input_sha256 == sha256_file(scene_path)


@pytest.mark.parametrize("problem, reason", [("missing", "MISSING_OBSERVATION"), ("sigma", "SIGMA_POLICY_MISMATCH")])
def test_reader_rejects_partial_or_nonuniform_public_inputs(scene_path, problem, reason):
    rows = public_rows()
    if problem == "missing":
        rows.pop()
    else:
        rows[0]["sigma_rad"] *= 2
    write_rows(scene_path, rows)
    with pytest.raises(InputError, match=reason):
        load_public_case(scene_path, SCENE, "first_epoch", POLICY)


def test_edge_needs_a_witness_in_every_epoch_at_the_same_pose(pilot):
    first, _, _, first_artifact = pilot["first_epoch"]
    multi, _, _, multi_artifact = pilot["all_epochs"]
    first_summary = replay_artifact(first, first_artifact)
    multi_summary = replay_artifact(multi, multi_artifact)
    edge = [IDS["A"][0], IDS["B"][0]]
    assert first.epochs == (0,) and multi.epochs == (0, 1)
    assert edge in first_summary["witnessed_edges_by_pose"]["anchor-0"]
    assert edge not in multi_summary["witnessed_edges_by_pose"]["anchor-0"]
    assert multi_summary["interval"][0] < first_summary["interval"][0]


def test_unchecked_regions_keep_the_full_public_graph(pilot):
    case, _, _, artifact = pilot["first_epoch"]
    result = replay_artifact(case, artifact)
    assert result["logical_budget_complete"]
    assert result["coverage"]["root_count"] == 8
    assert result["unchecked_cells"] == 7
    assert result["interval"][1] == 7
    assert all(row["upper"] == 7 for row in result["frontier"].values() if not row["checked"])


@pytest.mark.parametrize("change, error", [("epoch", "epoch/edge"), ("pose", "registered pose"),
                                           ("frontier", "full-domain partition"), ("bound", "differs")])
def test_replay_rejects_changed_epoch_pose_coverage_or_bound(pilot, change, error):
    case, _, _, original = pilot["first_epoch"]
    artifact = deepcopy(original)
    evidence = artifact["evidence"]
    if change == "epoch":
        evidence["poses"][0]["witnesses"][0]["key"][0] = 1
    elif change == "pose":
        evidence["poses"][0]["baseline_a"][0] = [0, 1]
    elif change == "frontier":
        evidence["coverage"]["frontier_ids"].pop()
    else:
        artifact["summary"]["interval"][1] = 6
    with pytest.raises(ValueError, match=error):
        replay_artifact(case, artifact)


def test_rehashed_result_cannot_rewrite_an_earlier_valid_checkpoint(pilot, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from f16_public_worker import checked_artifacts

    case, folder, rows, original = pilot["first_epoch"]
    assert list(checked_artifacts(folder, case, rows)) == ["initial", "anchors", "poses", "final"]
    path = folder / "search/final.json"
    artifact = deepcopy(original)
    artifact["evidence"]["poses"][0]["witnesses"] = []
    artifact["summary"] = replay_public(case, artifact["evidence"])
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError, match="digest changed"):
        checked_artifacts(folder, case, rows)
    rows = [*rows[:-1], {**rows[-1], "sha256": sha256_file(path)}]
    with pytest.raises(ValueError, match="rewrites an earlier search prefix"):
        checked_artifacts(folder, case, rows)


def test_public_replay_imports_no_proposer():
    subprocess.run([sys.executable, "-c", "import dualstar.evaluation.f16_public_replay, sys\n"
                    "assert not any(s.startswith(('dualstar.baselines', 'dualstar.verify', 'scipy')) "
                    "for s in sys.modules)"], check=True)
