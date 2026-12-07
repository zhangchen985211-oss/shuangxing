"""Capture Gate B.1 receipts using source-only, in-memory synthetic fixtures.

This replay does not load any dataset, run registration, or evaluate on train.
The test-side fixture and verifier are outside the solver's public interface.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import monotonic

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from dualstar.baselines.v4_partial_unknown import solve_partial_unknown_synthetic


ROOT = Path(__file__).resolve().parents[1]
SPEC = "docs/审查附件/v4部分匹配未知位姿人工验收规格_v1.0.md"
SPEC_SHA = "2581603c7baf7e10f1d6241f9790d6e73d4526045607b1629145fa3b2155828c"
TESTS = "dualstar_assoc/tests"
FIXTURE = f"{TESTS}/test_v4_partial_unknown.py"
SOURCES = (
    SPEC, FIXTURE, "scripts/audit_v4_partial_unknown_synthetic.py",
    *(f"dualstar_assoc/dualstar/{p}" for p in (
        "baselines/v4_partial_unknown.py", "baselines/v4_partial_fixed.py", "geometry/essential.py",
        "geometry/objective_v2.py", "geometry/refinement.py", "search/assignment.py", "search/partial_assignment.py",
    )),
)


def _sha_file(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _cases(f):
    for name, kwargs in (("rectangle_4x5", {}), ("rectangle_5x4", {"reverse": True}),
                         ("same_pose_identity_tie", {"duplicate": True})):
        a, b, edges, R, t = f.positive_case(**kwargs)
        yield name, a, b, edges, (R, t)
    a, b = f.competing_pose_case()
    yield "different_pose_identity_tie", a, b, None, None
    a, b, edges = f.extension_case()
    yield "rectangle_5x6_budget_cut_with_extension", a, b, edges, (f.R, f.T)
    a, b, _, _, _ = f.positive_case()
    a[5], a[90] = a[5][:1], a[90][:1]
    yield "missing_tracks_support_m4", a, b, None, None
    points = np.stack((f.P[0], f.P[0]))
    yield ("repeated_epochs", f._points_to_tracks(points, f.IDS_A, "a"),
           f._points_to_tracks(points @ f.R.T + f.T, f.IDS_B, "b"), None, None)


def _replay(f, name, a, b, expected, truth_pose):
    # This digest is of the solver-facing inputs, not of synthetic truth.
    public = {"exposures": [asdict(p) for p in f.EXPOSURES],
              **{side: {i: [asdict(r) for r in rows] for i, rows in tracks.items()}
                 for side, tracks in (("a", a), ("b", b))}}
    start = monotonic()
    prediction = solve_partial_unknown_synthetic(f.EXPOSURES, a, b)
    solver_seconds = monotonic() - start
    verification = {"witnesses_checked": len(prediction["candidates"])}
    checked = [f.verify_witness(a, b, row) for row in prediction["candidates"]]
    if expected is not None:
        edges, R_hat, t_hat = checked[0]
        expected_r, expected_t = truth_pose
        verification.update(expected_mapping_present=expected in [item[0] for item in checked],
                            expected_mapping_rank1=edges == expected,
                            rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(R_hat @ expected_r.T).magnitude())),
                            translation_direction_error_deg=float(np.rad2deg(np.arccos(np.clip(t_hat @ expected_t, -1, 1)))))
    return {"case": name, "public_sha256": sha256(_canonical(public)).hexdigest(), "solver_seconds": solver_seconds,
            "prediction_sha256": sha256(_canonical(prediction)).hexdigest(), "prediction": prediction,
            "evaluation_only": verification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON receipt path (never overwrites)")
    args = parser.parse_args()
    if _sha_file(SPEC) != SPEC_SHA:
        raise ValueError("Gate B.1 acceptance specification changed")
    sys.path.insert(0, str(ROOT / TESTS))
    import test_v4_partial_unknown as fixture

    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        rows = [_replay(fixture, *case) for case in _cases(fixture)]
    report = {"date": "2026-11-20", "scope": "synthetic_only_no_training_or_confirmation",
              "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                          "scipy": scipy.__version__, "opencv": cv2.__version__},
              "artifact_sha256": {p: _sha_file(p) for p in SOURCES}, "cases": rows}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    for row in rows:
        pred = row["prediction"]
        print(f"{row['case']}: {pred['state']}/{pred['termination']}; "
              f"{pred['seeds_completed']}/{pred['seeds_total']} seeds; {row['solver_seconds']:.3f}s; "
              f"{row['evaluation_only']}")


if __name__ == "__main__":
    main()
