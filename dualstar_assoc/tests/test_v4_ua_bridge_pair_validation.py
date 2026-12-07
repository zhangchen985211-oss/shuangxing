"""Synthetic contract tests for the UA/UAB receipt verifier."""

from copy import deepcopy
from hashlib import sha256
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT / "scripts")
import sys

if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

import v4_ua_bridge_pair_validation as validation
from dualstar.io.v4_candidate import canonical_json


SID = "S0123"
ARRAYS = {"A": "a" * 64, "B": "b" * 64}
SOURCE = {"opaque_id": SID, "frames": [], "windows": [], "variants": []}
SOURCE_HASH = sha256(canonical_json(SOURCE)).hexdigest()


def _result(*, arm="UA", applied=False, effective=None, prediction=None, randomness=None,
            arrays=None, frontend_refit=None, admission_before_bridge=None):
    source = deepcopy(SOURCE)
    tracking = deepcopy(effective) if effective is not None else deepcopy(source)
    if applied and effective is None:
        tracking["derived_view"] = True
    audit = {
        "state": "applied" if applied else ("control" if arm == "UA" else "no_link"),
        "source_tracking_sha256": SOURCE_HASH,
        "effective_tracking_sha256": sha256(canonical_json(tracking)).hexdigest(),
    }
    if applied:
        audit["derived_tracking_sha256"] = audit["effective_tracking_sha256"]
    else:
        audit["derived_tracking_sha256"] = None
    return {
        "opaque_id": SID,
        "arm": arm,
        "arrays": deepcopy(arrays if arrays is not None else ARRAYS),
        "frontend_refit": deepcopy(frontend_refit if frontend_refit is not None else {"frames": [], "baseline_frames": []}),
        "source_tracking": source if applied else None,
        "tracking": tracking,
        "admission_before_bridge": deepcopy(admission_before_bridge if admission_before_bridge is not None else {"admitted": False}),
        "admission": {"admitted": False},
        "bridge_audit": audit,
        "prediction": deepcopy(prediction),
        "randomness": deepcopy(randomness),
    }


def _paired(a, b, *, statuses=("refused", "refused")):
    return {arm: {SID: validation.CheckedReceipt({"status": status}, result, status)}
            for arm, status, result in zip(validation.ARMS, statuses, (a, b), strict=True)}


def test_module_parses_and_compiles_without_import_side_effects():
    source = (ROOT / "scripts/v4_ua_bridge_pair_validation.py").read_text(encoding="utf-8")
    ast.parse(source)
    compile(source, "scripts/v4_ua_bridge_pair_validation.py", "exec")


def test_resource_and_phase_timings_require_frozen_fields_and_finite_seconds():
    resources = {
        "address_space_limits": [validation.MEMORY_BYTES] * 2,
        "file_size_limits": [validation.FILE_BYTES] * 2,
        "library_threads": [1],
        "opencv_threads": 1,
        "versions": {"python": "synthetic"},
        "worker_peak_rss_kib": 1,
    }
    phases = dict.fromkeys(validation._PHASES.split(), 0.25)
    validation._check_resources(resources, phases, resources["versions"])

    invalid = dict(phases, solver=float("nan"))
    with pytest.raises(ValueError, match="phase timing"):
        validation._check_resources(resources, invalid, resources["versions"])

    invalid = dict(resources, file_size_limits=[0, 0])
    with pytest.raises(ValueError, match="resource receipt"):
        validation._check_resources(invalid, phases, resources["versions"])


def test_pairing_returns_common_original_tracking_hash_and_rejects_raw_difference():
    left, right = _result(), _result(arm="UAB")
    receipts = _paired(left, right)

    assert validation.paired_receipts(receipts, [SID]) == {SID: SOURCE_HASH}

    changed = deepcopy(right)
    changed["tracking"]["frames"].append({"synthetic": "different raw input"})
    changed["bridge_audit"]["source_tracking_sha256"] = sha256(
        canonical_json(changed["tracking"])
    ).hexdigest()
    with pytest.raises(ValueError, match="original inputs differ"):
        validation.paired_receipts(_paired(left, changed), [SID])


def test_applied_bridge_allows_effective_view_and_downstream_receipts_to_change():
    prediction_a = {"state": "undetermined", "elapsed_s": 1.0}
    prediction_b = {"state": "candidate_only", "elapsed_s": 2.0}
    left = _result(prediction=prediction_a, randomness={"actual_input_sha256": "1" * 64})
    derived = deepcopy(SOURCE)
    derived["variants"] = [{"synthetic_bridge": True}]
    right = _result(arm="UAB", applied=True, effective=derived, prediction=prediction_b,
                    randomness={"actual_input_sha256": "2" * 64})
    right["admission"] = {"admitted": True, "synthetic": True}

    statuses = ("undetermined", "candidate")
    assert validation.paired_receipts(_paired(left, right, statuses=statuses), [SID]) == {SID: SOURCE_HASH}

    right["frontend_refit"]["frames"].append({"synthetic": "changed original refit"})
    with pytest.raises(ValueError, match="original inputs differ"):
        validation.paired_receipts(_paired(left, right, statuses=statuses), [SID])


def test_unbridged_timing_differences_are_ignored_but_prediction_and_rng_must_match():
    base = {
        "input_hash": "x" * 64,
        "state": "candidate_only",
        "elapsed_s": 1.0,
        "diagnostics": {
            "rank_wall_s": 0.1,
            "affine_shortlist": {"wall_s": 0.2, "selection": "same"},
            "uniform_refit": {"baseline_solver_s": 0.3, "refit_s": 0.4, "state": "complete"},
        },
    }
    slower = deepcopy(base)
    slower["elapsed_s"] = 9.0
    slower["diagnostics"]["rank_wall_s"] = 4.0
    slower["diagnostics"]["affine_shortlist"]["wall_s"] = 5.0
    slower["diagnostics"]["uniform_refit"].update(baseline_solver_s=6.0, refit_s=7.0)
    randomness = {"receipt": {"seed_anchor_sha256": "c" * 64}, "pose_seed_calls": [], "pose_seed_call_count": 0}
    left = _result(prediction=base, randomness=randomness)
    right = _result(arm="UAB", prediction=slower, randomness=randomness)

    statuses = ("candidate", "candidate")
    assert validation.paired_receipts(_paired(left, right, statuses=statuses), [SID]) == {SID: SOURCE_HASH}

    right["prediction"]["input_hash"] = "y" * 64
    with pytest.raises(ValueError, match="predictions or actual randomness"):
        validation.paired_receipts(_paired(left, right, statuses=statuses), [SID])

    right = _result(arm="UAB", prediction=slower,
                    randomness={"receipt": {"seed_anchor_sha256": "d" * 64},
                                "pose_seed_calls": [], "pose_seed_call_count": 0})
    with pytest.raises(ValueError, match="predictions or actual randomness"):
        validation.paired_receipts(_paired(left, right, statuses=statuses), [SID])


def test_prediction_timing_filter_omits_only_registered_timing_paths():
    prediction = {
        "elapsed_s": 2,
        "state": "candidate_only",
        "diagnostics": {
            "rank_wall_s": 1,
            "affine_shortlist": {"wall_s": 3, "selection": "replaced"},
            "uniform_refit": {"baseline_solver_s": 4, "refit_s": 5, "state": "complete"},
            "mappings_completed": 32,
        },
    }

    assert validation._without_prediction_timing(prediction) == {
        "state": "candidate_only",
        "diagnostics": {
            "affine_shortlist": {"selection": "replaced"},
            "uniform_refit": {"state": "complete"},
            "mappings_completed": 32,
        },
    }


def test_null_worker_failure_receipts_return_no_tracking_anchor():
    for status in ("worker_error", "wall_timeout"):
        receipts = {
            "UA": {SID: validation.CheckedReceipt({"status": status}, None, None)},
            "UAB": {SID: validation.CheckedReceipt({"status": "worker_error"}, None, None)},
        }
        assert validation.paired_receipts(receipts, [SID]) == {SID: None}


@pytest.mark.parametrize(("outer", "replay", "has_result"), [
    ("solver_timeout", None, False), ("solver_timeout", "undetermined", True),
    ("candidate", "undetermined", True), ("undetermined", "candidate", True),
    ("refused", None, True), ("refused", "worker_error", True),
    ("worker_error", "refused", True), ("wall_timeout", "wall_timeout", True),
])
def test_pairing_does_not_accept_an_unreplayed_or_conflicting_terminal(outer, replay, has_result):
    right = _result(arm="UAB")
    rows = _paired(_result(), right)
    rows["UAB"][SID] = validation.CheckedReceipt({"status": outer}, right if has_result else None, replay)
    with pytest.raises(ValueError, match="terminal receipt: UAB/S0123"):
        validation.paired_receipts(rows, [SID])


def test_validated_solver_timeout_keeps_its_pair_anchor():
    rows = _paired(_result(), _result(arm="UAB"), statuses=("solver_timeout", "solver_timeout"))
    assert validation.paired_receipts(rows, [SID]) == {SID: SOURCE_HASH}


def _validation_fixture(monkeypatch, *, admitted, failure=None, state="candidate", applied=False):
    job = {"arm": "UA", "solver": {"method": "synthetic"}, "exposures": {}}
    windows = [{"pairs": validation.PAIRS}]
    source = {"opaque_id": SID, "frames": [], "windows": windows, "variants": []}
    effective = deepcopy(source)
    effective["frames"] = []
    if applied:
        effective["variants"] = [{"synthetic_bridge": True}]
    tracked_source = source if applied else effective
    before = {"admitted": False}
    after = {"admitted": admitted}
    audit = {
        "state": "applied" if applied else "control",
        "source_tracking_sha256": SOURCE_HASH,
        "derived_tracking_sha256": "d" * 64 if applied else None,
        "effective_tracking_sha256": "d" * 64 if applied else SOURCE_HASH,
        "links": [{"synthetic": True}] if applied else [],
    }
    batch = None if not admitted else SimpleNamespace(input_hash="e" * 64)
    sequence = SimpleNamespace(
        camera=SimpleNamespace(width=512, height=512),
        a=SimpleNamespace(timestamps_s=SimpleNamespace(tolist=lambda: list(validation.TIMESTAMPS))),
        b=SimpleNamespace(timestamps_s=SimpleNamespace(tolist=lambda: list(validation.TIMESTAMPS))),
    )
    calls = []

    monkeypatch.setattr(validation, "sequence_id", lambda value: value)
    monkeypatch.setattr(validation, "job_config", lambda arm: job)
    monkeypatch.setattr(validation, "load", lambda path: job if path.name == "UA_job.json" else {"host_namespaces": {"user": "host"}})
    monkeypatch.setattr(validation, "digest", lambda path: "job-sha")
    monkeypatch.setattr(validation, "_check_isolation", lambda *_: None)
    monkeypatch.setattr(validation, "_check_resources", lambda *_: None)
    monkeypatch.setattr(validation, "read_public_sequence", lambda public, sid: sequence)
    monkeypatch.setattr(validation, "pair_windows", lambda *_: windows)
    monkeypatch.setattr(validation, "public_arrays", lambda _: ARRAYS)
    monkeypatch.setattr(validation, "_check_frames", lambda *_: None)

    def replay(frames, got_windows, got_job):
        calls.append(frames)
        assert frames is tracked_source["frames"]
        assert got_windows is windows
        assert got_job is job
        return tracked_source["variants"]

    monkeypatch.setattr(validation, "track_windows", replay)
    def prepare(original, *_args):
        assert original is tracked_source
        return effective, batch, before, after, audit

    monkeypatch.setattr(validation, "prepare_effective_tracking", prepare)
    if failure is not None:
        prediction = randomness = None
    else:
        prediction = {"synthetic": "prediction"} if admitted else None
        randomness = {"synthetic": "rng"} if admitted else None
        monkeypatch.setattr(validation, "_validate_prediction", lambda *_: state)

    result = {
        "opaque_id": SID,
        "arm": "UA",
        "job_sha256": "job-sha",
        "isolation": {},
        "arrays": ARRAYS,
        "resources": {},
        "phase_s": dict.fromkeys(validation._PHASES.split(), 0.1),
        "source_tracking": source if applied else None,
        "tracking": effective,
        "admission_before_bridge": before,
        "admission": after,
        "bridge_audit": audit,
        "prediction": prediction,
        "randomness": randomness,
        "frontend_refit": {},
        "failure": failure,
        "output_policy": "candidate_only",
    }
    reg = {"jobs": {"UA": job}, "runtime": {}}
    scene = {"pairs": validation.PAIRS, "arrays": ARRAYS}
    status = validation.validate_result(Path("synthetic-run"), SID, result, scene, reg, "UA",
                                        public=Path("synthetic-public"), app=("scripts/synthetic.py",))
    return status, calls


def test_validate_result_only_replays_tracker_on_raw_source_view(monkeypatch):
    status, calls = _validation_fixture(monkeypatch, admitted=False, applied=True)

    assert status == "refused"
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("admitted", "failure", "state", "expected"),
    [
        (False, None, "candidate", "refused"),
        (True, "WORKER_ERROR", "candidate", "worker_error"),
        (True, None, "candidate", "candidate"),
        (True, None, "undetermined", "undetermined"),
        (True, None, "solver_timeout", "solver_timeout"),
    ],
)
def test_validate_result_maps_runner_and_solver_terminal_states(monkeypatch, admitted, failure, state, expected):
    actual, _ = _validation_fixture(monkeypatch, admitted=admitted, failure=failure, state=state)
    assert actual == expected


def test_candidate_validation_binds_prediction_to_actual_input_hash():
    prediction = {
        "scene_id": SID,
        "input_hash": "0" * 64,
        "method": "synthetic",
        "objective_version": validation.objective.VERSION,
        "confirmation_policy": "candidate_only",
        "state": "candidate_only",
        "reason_codes": [],
        "predicted_mapping": [],
        "J": None,
        "q": None,
        "pose": None,
        "top2_gap": None,
        "elapsed_s": 0.0,
        "diagnostics": {},
    }
    batch = SimpleNamespace(scene_id=SID, input_hash="f" * 64, ids_a=[], ids_b=[])
    job = {"solver": {"method": "synthetic"}}

    with pytest.raises(ValueError, match="actual input hash"):
        validation._validate_prediction(prediction, None, batch, job, 1.0)


def test_isolation_checks_app_allowlist_and_rejects_path_traversal():
    app = ("scripts/worker.py",)
    ro = {"/", "/config.json", "/runtime", "/usr", "/lib", "/lib64", f"/input/{SID}",
          *(f"/app/{path}" for path in app)}
    rw = {"/dev", "/proc", "/tmp", "/output"}
    host = {name: f"host-{name}" for name in validation.NAMESPACES}
    worker = {name: f"worker-{name}" for name in validation.NAMESPACES}
    mounts = [[path, "ro"] for path in sorted(ro)] + [[path, "rw"] for path in sorted(rw)]
    isolation = {
        "backend": "bwrap_unshare_all",
        "namespaces": worker,
        "read_only": dict.fromkeys(validation.READ_ONLY, True),
        "writable": {"/output": True, "/tmp": True},
        "unavailable": dict.fromkeys(("/home/DATA", "/eval", f"/input/{SID}/evaluation_only"), True),
        "mounts": mounts,
        "thread_environment": dict.fromkeys(validation.THREAD_ENV, "1"),
    }

    validation._check_isolation(SID, isolation, host, app)
    with pytest.raises(ValueError, match="allowlist"):
        validation._check_isolation(SID, isolation, host, ("../outside.py",))
