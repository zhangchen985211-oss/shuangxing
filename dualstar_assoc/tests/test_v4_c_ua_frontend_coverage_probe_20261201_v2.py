import ast
from collections import Counter
from pathlib import Path

import run_v4_c_ua_frontend_coverage_probe_20261201_v2 as runner
import v4_c_ua_frontend_coverage_probe_worker_20261201_v2 as worker


def test_registered_jobs_are_public_frontend_only():
    jobs = runner._job_configs()
    assert set(jobs) == {"C", "UA"}
    for name, job in jobs.items():
        assert job["frontend"] == name
        assert job["release_authorized"] is False
        assert job["role"] == "engineering_coverage_probe_only"
        assert not ({"solver", "truth", "evaluation", "score", "prediction"} & set(job))
    assert jobs["C"]["frontend_doublefit"] is None
    assert jobs["UA"]["frontend_doublefit"]["rule"] == "frozen_20261124_full_window_two_psf"
    for key in ("exposures", "tracking", "adapter", "admission"):
        assert jobs["C"][key] == jobs["UA"][key]


def test_public_roster_is_full_fixed_48_and_hash_verified():
    roster, _, inputs, scenes = runner._public_inputs()
    assert len(roster) == 48
    assert len(inputs) == 48 * 3
    assert len(scenes) == 48
    counts = Counter((row["n"], row["baseline_km"]) for row in roster)
    assert counts == Counter({(6, 0.3): 12, (6, 3.0): 12, (8, 0.3): 12, (8, 3.0): 12})


def test_coverage_conditions_are_engineering_only_and_paired():
    roster, _, _, scenes = runner._public_inputs()
    reg = {"roster": [row["opaque_id"] for row in roster],
           "scenes": scenes,
           "strata_counts": {f"n={n},baseline_km={baseline}": 12
                             for n in (6, 8) for baseline in (0.3, 3.0)}}
    summaries = {}
    for row in roster:
        sid = row["opaque_id"]
        summaries[sid] = {
            "C": {"arrays": {"same_input": True}, "tracking_sha256": "a" * 64,
                  "admitted": True, "admission_sha256": "1" * 64},
            "UA": {"arrays": {"same_input": True}, "tracking_sha256": "a" * 64,
                   "admitted": True, "admission_sha256": "1" * 64},
        }
    # Fixed synthetic receipts exercise both the primary and secondary rule.
    summaries["S8878"]["UA"].update(tracking_sha256="b" * 64, admission_sha256="2" * 64)
    summaries["S6762"]["C"].update(admitted=False, admission_sha256="3" * 64)
    summaries["S6762"]["UA"].update(tracking_sha256="c" * 64, admission_sha256="4" * 64)
    result = runner._aggregate(reg, summaries)
    assert result["primary_engineering_condition_scenes"] == ["S8878"]
    assert result["secondary_engineering_condition_scenes"] == ["S8878", "S6762"]
    assert result["truth_opened"] is False
    assert result["scoring_performed"] is False
    assert result["solver_invoked"] is False
    assert result["independent_validation"] is False


def test_worker_has_no_solver_dispatch_callsite():
    tree = ast.parse(Path(worker.__file__).read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else None)
            if name in {"solve", "solve_affine", "score", "evaluate"}:
                calls.append(name)
    assert calls == []
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any("g0_v4_rank" in name or "v4_affine_trial_worker" in name for name in imports)


def test_forbidden_prediction_or_truth_fields_are_rejected():
    worker._forbidden_output_keys({"ok": {"admitted": True}})
    for key in ("truth", "evaluation", "prediction", "score"):
        try:
            worker._forbidden_output_keys({key: None})
        except ValueError:
            continue
        raise AssertionError(f"Forbidden field was accepted: {key}")
