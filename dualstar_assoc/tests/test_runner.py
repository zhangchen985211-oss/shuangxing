from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from dualstar.config import load_config
from dualstar.examples import create_artificial_example
from dualstar.runner import run_g0_batch
from dualstar.utils import sha256_file
from dualstar.verification import verify_candidate


ROOT = Path(__file__).resolve().parents[2]


def _config(tmp_path, **budget):
    example = create_artificial_example(tmp_path / "example")
    raw = yaml.safe_load((ROOT / "configs/v3_dev.yaml").read_text())
    raw["input"]["public_root"] = example["public_root"]
    raw["input"]["tasks_csv"] = example["tasks"]
    raw["budget"].update({"wall_time_s": 2., "verify_reserve_s": .5, **budget})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path, project_root=tmp_path), Path(example["public_root"]) / "solver_input/artificial_permuted.jsonl"


def test_cli_help_is_usable():
    completed = subprocess.run([sys.executable, "-m", "dualstar.cli", "--help"], text=True, capture_output=True)
    assert completed.returncode == 0
    assert "run-g0" in completed.stdout and "run-epoch-vote" in completed.stdout and "score" in completed.stdout


def test_replay_checks_pose_cost_and_explicit_id_mapping(tmp_path):
    _, scene = _config(tmp_path)
    pose = json.loads((tmp_path / "example/eval/known_pose.json").read_text())
    result = {"pose": {"R": pose["R"], "t": pose["t"]},
              "predicted_mapping": pose["predicted_mapping"], "input_hash": sha256_file(scene), "J": 0.}
    verified = verify_candidate(scene, result, v_floor=1e-24, normalization_tolerance=1e-8)
    assert verified["J"] < 1e-20 and verified["depth_min"] > 0
    assert verified["identity_certified"] is False


def test_replay_rejects_wrong_cost_or_input_hash(tmp_path):
    _, scene = _config(tmp_path)
    known = json.loads((tmp_path / "example/eval/known_pose.json").read_text())
    result = {"pose": {"R": known["R"], "t": known["t"]},
              "predicted_mapping": known["predicted_mapping"], "input_hash": sha256_file(scene), "J": 1.}
    with pytest.raises(ValueError, match="numerical replay"):
        verify_candidate(scene, result, v_floor=1e-24, normalization_tolerance=1e-8)
    result["input_hash"] = "wrong"
    with pytest.raises(ValueError, match="Input hash changed"):
        verify_candidate(scene, result, v_floor=1e-24, normalization_tolerance=1e-8)


def test_resource_terminal_and_resume_keep_the_task_denominator(tmp_path):
    config, scene = _config(tmp_path, max_rss_mib=1)
    output = tmp_path / "run"
    summary = run_g0_batch(config, output)
    assert summary["task_count"] == summary["result_count"] == 1
    assert summary["reason_counts"] == {"MEMORY_LIMIT": 1}
    assert summary["state_counts"] == {"undetermined": 1}
    before = (output / "predictions.jsonl").read_bytes()
    run_g0_batch(config, output, resume=True)
    assert (output / "predictions.jsonl").read_bytes() == before
    scene.write_text(scene.read_text() + "\n")
    with pytest.raises(ValueError, match="Resume rejected"):
        run_g0_batch(config, output, resume=True)


def test_invalid_and_missing_public_inputs_are_terminal_scenes(tmp_path):
    config, scene = _config(tmp_path)
    scene.write_text("bad json\n")
    summary = run_g0_batch(config, tmp_path / "invalid")
    assert summary["result_count"] == 1
    assert summary["reason_counts"] == {"INPUT_INVALID": 1}
    scene.unlink()
    summary = run_g0_batch(config, tmp_path / "missing")
    assert summary["result_count"] == 1
    assert summary["reason_counts"] == {"INPUT_MISSING": 1}


def test_versioned_wide_beam_reaches_solver_as_beam_with_512_candidates(tmp_path, monkeypatch):
    import time
    from dualstar.baselines import g0
    from dualstar.runner import _worker

    config, scene = _config(tmp_path)
    raw = dict(config.raw)
    raw["method"] = "g0-beam512-dev-v1"
    raw["baseline"] = {"beam_width": 512}
    seen = []

    def fake_solve(batch, **kwargs):
        seen.append(kwargs)
        return {"state": "undetermined", "reason_codes": []}

    monkeypatch.setattr(g0, "solve_g0", fake_solve)

    class Connection:
        def send(self, result):
            self.result = result

        def close(self):
            pass

    connection = Connection()
    _worker(connection, str(scene), "artificial_permuted", raw, time.monotonic()+5)
    assert seen[0]["mode"] == "beam"
    assert seen[0]["beam_width"] == 512
    assert connection.result["state"] == "undetermined"
