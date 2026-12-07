#!/usr/bin/env python3
"""Verify the two replays of nominal-a without importing the generator."""

from __future__ import annotations

import argparse
from copy import deepcopy
import errno
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
GENERATOR = ROOT / "scripts/generate_v3_rebuild_v1_smoke.py"
sys.path.insert(0, str(PACKAGE))

from dualstar.evaluation.metrics import ScoringError, score_mapping, score_prediction_file
from dualstar.io.v3_reader import read_scene
from dualstar.schema import InputError
from dualstar.utils import read_tasks, sha256_file, write_json


VERSION, FAMILY, SEED = "v3_rebuild_v1", "nominal-a", "f4a2d6f87653a6b1c3ea88749ad27b10"
SIGMA = 0.0002
LABELS = ("noise-A", "noise-B", "permute-A", "permute-B", "row-order", "opaque")
FIELDS = {"epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"}
BASES = {"A": (17, 46, 71, 108, 149), "B": (1023, 1041, 1079, 1093, 1129)}
# Independent fixture ledger: one (start, velocity) pair per physical object.
KINEMATICS = (
    ((-.82, -.45, 4.8), (.16, .10, .05)), ((.42, -.88, 6.2), (-.11, .19, -.07)),
    ((1.08, .61, 7.5), (.04, -.13, -.10)), ((-.56, 1.08, 8.8), (.22, .04, .12)),
    ((.67, -.13, 5.7), (-.07, -.21, .03)),
)
READER_FILES = ("__init__.py", "schema.py", "utils.py", "io/__init__.py", "io/v3_reader.py")

# Staged into a separate read-only mount; no generator, evaluator code or truth.
WORKER = '''
import errno
import json
from pathlib import Path
import sys
from dualstar.io.v3_reader import read_public_meta, read_scene
from dualstar.utils import read_tasks

root = Path('/input')
[opaque] = read_tasks(root / 'tasks.csv')
meta = read_public_meta(root / 'solver_input/_meta.json')
batch = read_scene(root / 'solver_input' / (opaque + '.jsonl'))
batch.require_core()
for path in ('/private/manifest.json', '/input/private/manifest.json',
             '/private/secret_truth/' + opaque + '.npz', '/home/DATA'):
    try:
        Path(path).stat()
    except FileNotFoundError:
        continue
    raise RuntimeError('unexpected non-public path in namespace')
try:
    with (root / 'tasks.csv').open('r+b'):
        pass
except OSError as exc:
    if exc.errno != errno.EROFS:
        raise
else:
    raise RuntimeError('read-only public mount did not reject update-open')
if any(key.startswith('dualstar.evaluation') for key in sys.modules):
    raise RuntimeError('unexpected evaluator import')
print(json.dumps({'meta': meta, 'input_hash': batch.input_hash, 'K': batch.k,
                  'N_A': batch.n_a, 'N_B': batch.n_b, 'core_reasons': batch.core_reasons(),
                  'public_is_read_only': True, 'private_not_mounted': True}))
'''


def require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def inventory(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        require(not path.is_symlink(), f"Symlink in fixture: {name}")
        if not path.is_dir():
            require(path.is_file() and path.stat().st_nlink == 1, f"Non-regular fixture file: {name}")
            result[name] = sha256_file(path)
    return result


def inv_noise(ideal: np.ndarray, actual: np.ndarray) -> tuple[float, np.ndarray]:
    cross = np.cross(ideal, actual)
    sin_angle = math.hypot(*cross)
    angle = math.atan2(sin_angle, float(ideal @ actual))
    if sin_angle == 0.0:
        return angle, np.zeros(2)
    axis1 = np.array([1., 0., 0.]) - ideal[0] * ideal
    axis1 /= math.hypot(*axis1)
    axis2 = np.cross(ideal, axis1)
    tangent = np.cross(cross, ideal) * (angle / sin_angle)
    return angle, np.array([tangent @ axis1, tangent @ axis2])


def isolated_reader(public: Path, output: Path, expected_hash: str) -> dict:
    bwrap = shutil.which("bwrap")
    require(bwrap is not None, "Bubblewrap is required; no unisolated substitute")
    staged = output / "reader_code"
    staged.mkdir()
    for name in READER_FILES:
        target = staged / "dualstar" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE / "dualstar" / name, target)
    args = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv"]
    for system_dir in ("/usr", "/lib", "/lib64"):
        if Path(system_dir).is_dir():
            args.extend(["--ro-bind", system_dir, system_dir])
    args += ["--ro-bind", sys.prefix, "/runtime", "--ro-bind", str(staged), "/app",
             "--ro-bind", str(public), "/input", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--remount-ro", "/", "--chdir", "/app", "--setenv", "PYTHONPATH", "/app",
             "--setenv", "PYTHONNOUSERSITE", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
             "/runtime/bin/python", "-B", "-c", WORKER]
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    require(result.returncode == 0, f"Isolated reader exited {result.returncode}: {result.stderr.strip()}")
    receipt = json.loads(result.stdout)
    require(receipt == {"meta": {"schema_version": "v3.2", "fov_half_deg": 20., "window_s": 1.},
                        "input_hash": expected_hash, "K": 2, "N_A": 5, "N_B": 5, "core_reasons": [],
                        "public_is_read_only": True, "private_not_mounted": True}, "Public reader receipt mismatch")
    return {"backend": "bubblewrap_unshare_all", "exit_code": result.returncode, **receipt,
            "reader_source_sha256": {name: sha256_file(staged / "dualstar" / name) for name in READER_FILES}}


def geometry_and_layout(root: Path, hashes: dict[str, str]) -> tuple[dict, str, list, list]:
    # Compute seed domains in this process; do not trust the generator manifest.
    domains = {label: hashlib.sha256("|".join((VERSION, SEED, FAMILY, label)).encode()).digest() for label in LABELS}

    def rng(label: str) -> np.random.Generator:
        return np.random.default_rng(int.from_bytes(domains[label][:16], "big"))

    opaque = domains["opaque"][:8].hex()
    scene_name = f"public/solver_input/{opaque}.jsonl"
    truth_name = f"private/secret_truth/{opaque}.npz"
    names = {"public/tasks.csv", "public/solver_input/_meta.json", scene_name,
             "private/geometry.npz", "private/manifest.json", truth_name}
    require(set(hashes) == names, "Fixture file allowlist mismatch")
    expected_dirs = {"public", "public/solver_input", "private", "private/secret_truth"}
    require({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()} == expected_dirs,
            "Fixture directory allowlist mismatch")
    require((root / "public/tasks.csv").read_text() == f"opaque_id\n{opaque}\n", "Task metadata leak or wrong ID")
    meta = json.loads((root / "public/solver_input/_meta.json").read_text())
    require(meta == {"schema_version": "v3.2", "fov_half_deg": 20., "window_s": 1., "note": ""}, "Public meta mismatch")
    registered = json.loads((root / "private/manifest.json").read_text())
    require((registered["resource_version"], registered["role"], registered["parent_family"], registered["opaque_id"])
            == (VERSION, "artificial_smoke", FAMILY, opaque), "Wrong private registration")
    require(registered["seed_lineage"]["seed"] == SEED and registered["seed_lineage"]["domain_sha256"] ==
            {key: value.hex() for key, value in domains.items()}, "Seed lineage mismatch")
    require(registered["files_sha256"] == {key: hashes[key] for key in names - {"private/manifest.json"}},
            "Private content digests disagree with fixture")
    require(registered["generator_sha256"] == sha256_file(GENERATOR) and registered["runtime"] ==
            {"executable": sys.executable, "python": sys.version.split()[0], "numpy": np.__version__}, "Runtime/source drift")

    permutations = {cam: rng(f"permute-{cam}").permutation(5).tolist() for cam in BASES}
    ids = {cam: [base[i] for i in permutations[cam]] for cam, base in BASES.items()}
    require(permutations["A"] != permutations["B"] and set(ids["A"]).isdisjoint(ids["B"]), "Non-anonymous IDs")
    by_target = dict(zip(ids["A"], ids["B"]))
    correct_pairs = [[a, by_target[a]] for a in BASES["A"]]
    canonical_truth = [BASES["B"].index(b) for _, b in correct_pairs]
    require(canonical_truth != list(range(5)), "Fixture degenerates to trivial canonical matching")
    with np.load(root / truth_name, allow_pickle=False) as truth:
        require(truth.files == ["true_rows_solver"] and truth["true_rows_solver"].dtype.kind == "i" and
                truth["true_rows_solver"].tolist() == canonical_truth, "Canonical truth permutation mismatch")

    center = np.array([.35, -.04, .02])
    c, s = math.cos(.08), math.sin(.08)

    def rotate(x: np.ndarray) -> np.ndarray:
        return np.array([c*x[0] + s*x[2], x[1], -s*x[0] + c*x[2]])

    rotation = np.column_stack([rotate(axis) for axis in np.eye(3)])
    t = rotate(-center)
    t_unit = t / math.hypot(*t)
    geometry = {cam: np.empty((2, 5, 3)) for cam in ids}
    expected_offsets = {cam: SIGMA * rng(f"noise-{cam}").standard_normal((2, 5, 2)) for cam in ids}
    for epoch, (target, (start, v)) in itertools.product(range(2), enumerate(KINEMATICS)):
        point = np.asarray(start) + epoch * np.asarray(v)
        geometry["A"][epoch, target] = point
        geometry["B"][epoch, target] = rotate(point - center)
    fixture = {"times_s": [0., 1.], "sigma_rad": SIGMA, "fov_half_deg": 20., "yaw_rad": .08,
               "C_B": center.tolist(), "X0": [list(x) for x, _ in KINEMATICS], "V": [list(v) for _, v in KINEMATICS],
               "R_AB": rotation.tolist(), "tracklet_by_target": ids}
    recorded_fixture = dict(registered["fixture"])
    recorded_t = recorded_fixture.pop("t_AB")
    require(recorded_fixture == fixture and np.allclose(recorded_t, t, rtol=0, atol=1e-14), "Geometry registration mismatch")
    expected_geometry = {"C_B": center, "R_AB": rotation, "V": fixture["V"], "X_A_true": geometry["A"],
                         "X_B_true": geometry["B"], "noise_A_tangent": expected_offsets["A"],
                         "noise_B_tangent": expected_offsets["B"]}
    with np.load(root / "private/geometry.npz", allow_pickle=False) as private_geometry:
        require(set(private_geometry.files) == expected_geometry.keys(), "Private geometry schema mismatch")
        for name, expected in expected_geometry.items():
            actual = private_geometry[name]
            require(actual.shape == np.shape(expected) and np.allclose(actual, expected, atol=1e-14, rtol=0),
                    f"Private geometry mismatch: {name}")

    rows = [json.loads(line) for line in (root / scene_name).read_text().splitlines()]
    layout = [(cam, k, target) for cam in ("A", "B") for k in range(2) for target in range(5)]
    layout_order = rng("row-order").permutation(len(layout)).tolist()
    require(len(rows) == len(layout) and layout_order != list(range(len(layout))), "Output count/order mismatch")
    min_z, min_ray_z, max_fov, max_norm, max_noise, max_noise_error = math.inf, math.inf, 0., 0., 0., 0.
    for row, row_index in zip(rows, layout_order):
        cam, epoch, target = layout[row_index]
        require(set(row) == FIELDS, "Public field allowlist violation")
        require((row["camera"], row["epoch"], row["tracklet"], row["frame_time_s"], row["sigma_rad"])
                == (cam, epoch, ids[cam][target], float(epoch), SIGMA), "Time, ID or row shuffle mismatch")
        bearing = np.array(row["bearing"], dtype=float)
        point = geometry[cam][epoch, target]
        min_z = min(min_z, point[2])
        min_ray_z = min(min_ray_z, bearing[2])
        ideal = point / math.hypot(*point)
        max_fov = max(max_fov, *(math.degrees(math.atan2(math.hypot(*v[:2]), v[2])) for v in (ideal, bearing)))
        max_norm = max(max_norm, abs(math.hypot(*bearing) - 1.))
        angle, offset = inv_noise(ideal, bearing)
        expected = expected_offsets[cam][epoch, target]
        max_noise = max(max_noise, angle)
        max_noise_error = max(max_noise_error, abs(angle - math.hypot(*expected)), math.hypot(*(offset - expected)))
    require(min_z > 0 and min_ray_z > 0 and max_fov < 20. and max_norm <= 1e-12, "Depth/FOV/unit bearing check failed")
    require(0 < max_noise and max_noise_error <= 1e-12, "Noise replay check failed")
    a, b = (geometry[cam] / np.linalg.norm(geometry[cam], axis=2, keepdims=True) for cam in ("A", "B"))
    epipolar = max(abs(float(v @ np.cross(t_unit, rotate(u)))) for u, v in zip(a.reshape(-1, 3), b.reshape(-1, 3)))
    require(epipolar <= 1e-12, "Noiseless epipolar check failed")
    return ({"observations": len(rows), "min_camera_z": float(min_z), "max_view_angle_deg": max_fov,
             "max_unit_norm_error": max_norm, "max_noiseless_epipolar_residual": epipolar,
             "max_angle_noise_rad": max_noise, "max_noise_replay_error_rad": max_noise_error}, opaque, rows, correct_pairs)


def verify_negative_and_score(root: Path, output: Path, opaque: str, rows: list, pairs: list) -> tuple[dict, dict]:
    checks = {}
    for mode, expected in (("unexpected_field", "INPUT_INVALID"), ("wrong_exposure", "TIME_NOT_ALIGNED"),
                           ("nonunit_bearing", "INPUT_INVALID")):
        changed = deepcopy(rows)
        if mode == "unexpected_field":
            changed[0]["unexpected"] = 1
        elif mode == "wrong_exposure":
            next(row for row in changed if row["camera"] == "B" and row["epoch"] == 1)["frame_time_s"] += .25
        else:
            changed[0]["bearing"] = [2 * v for v in changed[0]["bearing"]]
        path = output / f"{mode}.jsonl"
        path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in changed), encoding="utf-8")
        try:
            read_scene(path).require_core()
        except InputError as exc:
            require(exc.reason == expected, f"Wrong rejection reason for {mode}")
            checks[mode] = expected
        else:
            raise ValueError(f"Reader admitted {mode}")

    public = root / "public"
    private_output = output / "private_scoring"
    private_output.mkdir(mode=0o700)
    input_hash = sha256_file(public / f"solver_input/{opaque}.jsonl")
    swapped = deepcopy(pairs)
    swapped[0][1], swapped[1][1] = swapped[1][1], swapped[0][1]
    scores = {}
    for case, mapping, expected in (("known_correct", pairs, (1, 5, 0, 0)), ("swap_two_B", swapped, (0, 3, 2, 2))):
        prediction = {"scene_id": opaque, "state": "candidate_match", "confirmation_policy": "candidate_only",
                      "predicted_mapping": list(reversed(mapping)), "input_hash": input_hash}
        path = private_output / f"{case}.jsonl"
        path.write_text(json.dumps(prediction, allow_nan=False) + "\n", encoding="utf-8")
        result = score_prediction_file(path, public, root / "private", private_output / case,
                                       expected_ids=read_tasks(public / "tasks.csv"))
        keys = ("exact_correct", "tp", "fp", "fn")
        receipt = result["summary"]
        require((receipt["S"], receipt["A"], receipt["W"]) == (1, 0, 0) and
                tuple(receipt[key] for key in keys) == expected, f"Score control failed: {case}")
        scores[case] = {key: receipt[key] for key in keys}
        if case == "known_correct":
            try:
                score_mapping(prediction, list(BASES["A"]), list(BASES["B"]), [pair[1] for pair in pairs])
            except ScoringError as exc:
                require("out-of-range B row" in str(exc), "Wrong reason for invalid truth indexing")
                checks["truth_tracklet_id_instead_of_solver_row"] = "REJECTED"
            else:
                raise ValueError("Scorer silently treated explicit B IDs as solver rows")

    before = inventory(root)
    result = subprocess.run([sys.executable, "-B", str(GENERATOR), "--output", str(root)],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    require(result.returncode == 2 and "File exists" in result.stderr and inventory(root) == before,
            "Non-empty output root did not fail without a write")
    checks["existing_nonempty_output_root"] = "REJECTED_UNCHANGED"
    return checks, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    primary, replay, output = (path.resolve() for path in (args.primary, args.replay, args.output))
    require(all(not a.is_relative_to(b) for a, b in itertools.permutations((primary, replay, output), 2)),
            "Use disjoint fixture, replay and verifier output roots")
    output.mkdir(mode=0o700, exist_ok=False)
    hashes = inventory(primary)
    require(hashes == inventory(replay), "Fixture digest mismatch after replay")
    metrics, opaque, rows, pairs = geometry_and_layout(primary, hashes)
    reader = isolated_reader(primary / "public", output, hashes[f"public/solver_input/{opaque}.jsonl"])
    checks, scores = verify_negative_and_score(primary, output, opaque, rows, pairs)
    require(inventory(primary) == inventory(replay) == hashes, "Fixture changed after verification")
    report = {"status": "PASS_ARTIFICIAL_SMOKE", "resource_version": VERSION, "scene_count": 1,
              "scope": "exactly one artificial parent fixture; no solver performance, no research split access",
              "generator_sha256": sha256_file(GENERATOR), "verifier_sha256": sha256_file(Path(__file__)),
              "same_environment_replay": {"files_matched": len(hashes), "sha256": hashes,
                                          "public_files": sum(key.startswith("public/") for key in hashes)},
              "geometry": metrics, "isolated_public_reader": reader, "negative_controls": checks,
              "injected_fixture_mapping_scores": scores}
    write_json(output / "verification.json", report)
    print(json.dumps({key: report[key] for key in ("status", "scene_count", "negative_controls")}), flush=True)


if __name__ == "__main__":
    main()
