"""Independent evaluator ranking cross-checks and label-access restrictions."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dualstar.baselines.g0 import _ranking_score
from dualstar.utils import sha256_file
from test_geometry import make_synthetic_batch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/diagnose_g0_beam.py"
spec = importlib.util.spec_from_file_location("diagnose_g0_beam", SCRIPT)
diagnose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnose)


@pytest.mark.parametrize("view", ["forward", "negative_z", "near_zero_z"])
@pytest.mark.parametrize("v_floor", [1e-24, 1e4])
def test_independent_tangent_projector_ranking_matches_frozen_solver(view, v_floor):
    batch, _, _, _ = make_synthetic_batch(k=3, view=view)
    rng = np.random.default_rng(20261117)
    noise = rng.normal(scale=1e-4, size=batch.bearing_b.shape)
    noisy = batch.bearing_b + noise
    noisy /= np.linalg.norm(noisy, axis=-1, keepdims=True)
    batch = replace(batch, bearing_b=noisy)
    for _ in range(12):
        mapping = tuple(int(x) for x in rng.permutation(batch.n_b))
        expected, _ = _ranking_score(batch, mapping, v_floor)
        actual = diagnose.independent_ranking(batch, mapping, v_floor)
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("changed_prediction", [False, True])
def test_diagnostic_rejects_test_split_and_changed_prediction_before_output(tmp_path, changed_prediction):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "run_meta.json").write_text("{}")
    prediction = run / "predictions.jsonl"
    prediction.write_text('{"scene_id":"s"}\n')
    (run / "eval/summary.json").write_text(json.dumps({"prediction_sha256": sha256_file(prediction)}))
    (run / "eval/per_scene_scored.jsonl").write_text(json.dumps({"scene_id": "s", "scoring_status": "scored"}) + "\n")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("opaque_id,split\ns,test_id\n")
    if changed_prediction:
        prediction.write_text(prediction.read_text() + "\n")
    output = tmp_path / "output"
    result = subprocess.run([
        sys.executable, str(SCRIPT), "--runs", str(run), "--manifest", str(manifest),
        "--public-root", str(tmp_path / "public"), "--output", str(output),
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert ("Prediction changed after scoring" if changed_prediction else "restricted to dev scenes") in result.stderr
    assert not output.exists()
