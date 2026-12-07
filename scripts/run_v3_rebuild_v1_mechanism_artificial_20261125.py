#!/usr/bin/env python3
"""Pre-register, run and checkpoint the v3_rebuild_v1 artificial mechanism gate."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from generate_v3_rebuild_v1_smoke import observed_ray

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
sys.path.insert(0, str(PACKAGE))

from dualstar.evaluation.exact_candidate_replay import propose_quaternion, replay_candidate
from dualstar.geometry.refinement import refine_pose
from dualstar.geometry.objective import observations_for_mapping
from dualstar.io.v3_reader import read_scene

VERSION = "v3_rebuild_v1"
ROLE = "artificial_smoke"
SEED = "c47eba9700eb4c459134e8f4acd81496b"
FAMILIES = ("nominal", "informative", "lowinfo")
TIMES = (0., .5, 1.)
SIGMA = 1e-4
FOV_HALF_DEG = 20.
N = 5
CS = {"A": (17, 46, 71, 108, 149), "B": (1023, 1041, 1079, 1093, 1129)}
SOLVER = {"mode": "beam", "seed": 2026112503, "budget_s": 30., "beam_width": 4,
          "five_point_subsets": 1, "max_nfev": 60, "v_floor": 1e-24}
REPLAY = {"v_floor": SOLVER["v_floor"], "depth_margin": 1e-9, "parallax_sine_floor": 1e-10,
          "sqrt_bits": 192, "retry_sqrt_bits": 384}
REPLAY_TOL = 1e-8
INFORMATIVE_J_MIN = 100.
LOCAL_NFEV = 100
WORKER_TIMEOUT = 45
EXPECTED_FAULTS = {
    "truncate": ("CANDIDATE_TRUNCATION", "EVIDENCE_INSUFFICIENT"),
    "refine_fail": ("REFINEMENT_OR_SELECTION_FAILURE", "EVIDENCE_INSUFFICIENT"),
    "select_wrong": ("REFINEMENT_OR_SELECTION_FAILURE", "COMPETING_FEASIBLE_EXPLANATION"),
    "no_witness_no_bound": ("CORRECT_SELECTION", "EVIDENCE_INSUFFICIENT"),
    "no_witness_zero_bound": ("CORRECT_SELECTION", "EVIDENCE_INSUFFICIENT"),
}

# This Python program receives no case, generator, truth or witness path. Only
# the public directory, solver runtime and solver sources are mounted below.
PUBLIC_WORKER = r'''
import csv
import errno
import json
from pathlib import Path
import sys
import cv2
from dualstar.baselines.g0 import solve_g0
from dualstar.io.v3_reader import read_scene

cv2.setNumThreads(1)
public = Path('/input')
tasks = list(csv.reader((public / 'tasks.csv').read_text().splitlines()))
if len(tasks) != 2 or tasks[0] != ['opaque_id'] or len(tasks[1]) != 1:
    raise ValueError('invalid task list')
opaque, = tasks[1]
if len(opaque) != 16 or any(c not in '0123456789abcdef' for c in opaque):
    raise ValueError('invalid opaque id')
relative_scene = f'solver_input/{opaque}.jsonl'
expected = {'tasks.csv', 'solver_input/_meta.json', relative_scene}
if {str(p.relative_to(public)) for p in public.rglob('*') if p.is_file()} != expected:
    raise ValueError('invalid mount payload')
if any(Path(p).exists() for p in ('/input/private', '/private', '/home', '/app/scripts')):
    raise RuntimeError('private or project tree is visible')
try:
    (public / 'write_probe').touch()
except OSError as exc:
    if exc.errno != errno.EROFS:
        raise
else:
    raise RuntimeError('public payload is writable')
batch = read_scene(public / relative_scene)
batch.require_core()
print(json.dumps({'scene_id': opaque, 'input_sha256': batch.input_hash,
                  'N': batch.n_a, 'K': batch.k, 'core_reasons': batch.core_reasons(),
                  'isolation': {'public_read_only': True, 'private_not_mounted': True},
                  'solver': solve_g0(batch, **json.loads(sys.argv[1]))}, allow_nan=False))
'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def load(path):
    return json.loads(path.read_bytes())


def atomic_store(path, value):
    """Publish a single checkpoint or verify the previous one; never overwrite it."""
    raw = encode(value)
    if path.exists():
        require(not path.is_symlink() and path.read_bytes() == raw, f"checkpoint drift: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def parameters(family):
    if family == "nominal":
        start = np.array([[-.82, -.45, 4.8], [.42, -.88, 6.2], [1.08, .61, 7.5],
                          [-.56, 1.08, 8.8], [.67, -.13, 5.7]])
        end = start + np.array([[.16, .10, .05], [-.11, .19, -.07], [.04, -.13, -.10],
                                [.22, .04, .12], [-.07, -.21, .03]])
        c, s = math.cos(.08), math.sin(.08)
        r = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        return start, end, r, np.array([.35, -.04, .02])
    require(family in FAMILIES, f"unknown family: {family}")
    p0, q0 = np.array([.25, .4, 5.]), np.array([-.35, .8, 7.])
    start = np.array([p0, 1.7*p0, [-1.1, .5, 6.], [.8, -.9, 8.], [-.6, -.7, 5.5]])
    kappa_end = .65 if family == "informative" else 1.7
    end = np.array([q0, kappa_end*q0, [.7, -.4, 6.8], [-.9, 1., 7.2], [1.2, .2, 9.]])
    return start, end, np.eye(3), np.array([.35, 0., 0.])


def domain(family, label):
    return digest(f"{VERSION}|{SEED}|{family}|{label}".encode())


def rng(family, label):
    return np.random.Generator(np.random.PCG64(int(domain(family, label)[:32], 16)))


def family_observations(family):
    """Generate 0/.5/1 s once; the K=2 view below has no new draws."""
    start, end, rotation, center = parameters(family)
    ids = {cam: rng(family, f"permute-{cam}").permutation(base).tolist() for cam, base in CS.items()}
    xyz_a = np.asarray([(1.-time)*start + time*end for time in TIMES])
    xyz = {"A": xyz_a, "B": (xyz_a - center) @ rotation.T}
    rows = []
    domains = [f"noise-{cam}-{part}" for cam in CS for part in ("endpoints", "middle")]
    for cam in CS:
        noise = np.zeros((3, N, 2))
        if family == "nominal":
            noise[[0, 2]] = rng(family, f"noise-{cam}-endpoints").normal(0., SIGMA, (2, N, 2))
            noise[1] = rng(family, f"noise-{cam}-middle").normal(0., SIGMA, (N, 2))
        for epoch, time in enumerate(TIMES):
            for target in range(N):
                # The two ideal A directions coincide in these cells. Serialize them identically,
                # without using roundoff from scaled coordinates as spurious identity evidence.
                coincident = cam == "A" and target == 1 and family != "nominal" and (epoch != 1 or family == "lowinfo")
                point = xyz[cam][epoch, 0 if coincident else target]
                rows.append({"epoch": epoch, "camera": cam, "tracklet": ids[cam][target],
                             "bearing": observed_ray(point, noise[epoch, target]),
                             "sigma_rad": SIGMA, "frame_time_s": time})
    private = {
        "family": family, "tracklet_ids_by_target": ids, "start": start.tolist(), "end": end.tolist(),
        "R": rotation.tolist(), "center_B_in_A": center.tolist(), "t": (-rotation @ center).tolist(),
        "noise_model": "isotropic_tangent_gaussian" if family == "nominal" else "exact_fixture_no_draw_sigma_for_objective",
        "noise_domains_sha256": {key: domain(family, key) for key in domains} if family == "nominal" else {},
    }
    return rows, private


def opaque_for(family, k):
    return domain(family, f"opaque-k{k}")[:16]


def generate_family(root, family):
    rows, private = family_observations(family)
    with tempfile.TemporaryDirectory(prefix=f".{family}.", dir=root) as temp:
        staged = Path(temp) / family
        for k, chosen in [(2, (0, 2)), (3, (0, 1, 2))]:
            case = staged / f"k{k}"
            public = case / "public/solver_input"
            public.mkdir(parents=True)
            (case / "private").mkdir(mode=0o700)
            opaque = opaque_for(family, k)
            selected = [dict(row, epoch=chosen.index(row["epoch"])) for row in rows if row["epoch"] in chosen]
            shuffled = rng(family, f"row-order-k{k}").permutation(len(selected))
            (public / f"{opaque}.jsonl").write_bytes(b"".join(encode(selected[i]) for i in shuffled))
            (public / "_meta.json").write_bytes(encode({"schema_version": "v3.2", "fov_half_deg": FOV_HALF_DEG,
                                                       "window_s": 1., "note": ""}))
            (case / "public/tasks.csv").write_text(f"opaque_id\n{opaque}\n", encoding="utf-8")
            atomic_store(case / "private/truth_pose.json", dict(private, K=k, opaque_id=opaque))
        os.replace(staged, root / family)


def source_hashes(directory):
    return {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob("*.py"))}


def registration():
    return {"schema_version": "v3-rebuild-artificial-mechanism-registration-v1",
            "resource_version": VERSION, "role": ROLE, "purpose": "mechanism_diagnostic_only",
            "seed": SEED, "seed_derivation": "SHA256(version|seed|family|label), PCG64 first 128 bits",
            "cases": [{"family": family, "K": k, "opaque": opaque_for(family, k)} for family in FAMILIES for k in (2, 3)],
            "pose_assumptions": "synchronous full-shared; common pose per window; linear fixture motion",
            "N": N, "times_s": [0., .5, 1.], "sigma_rad": SIGMA, "fov_half_deg": FOV_HALF_DEG,
            "anonymous_solver": SOLVER, "worker_wall_timeout_s": WORKER_TIMEOUT, "threads": 1,
            "fixed_replay": REPLAY, "exact_replay_J_tolerance": REPLAY_TOL,
            "informative_swap_J_lower_min_fixed_and_local": INFORMATIVE_J_MIN, "local_refit_max_nfev": LOCAL_NFEV,
            "expected_fault_statuses": {name: list(labels) for name, labels in EXPECTED_FAULTS.items()},
            "frozen_sources": {"supervisor": sha(Path(__file__)), "sphere_noise_helper": sha(Path(observed_ray.__code__.co_filename)),
                               "solver_worker": digest(PUBLIC_WORKER.encode()), "package_py": source_hashes(PACKAGE / "dualstar")},
            "runtime": {"executable": sys.executable, "python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": importlib.metadata.version("scipy"), "opencv": importlib.metadata.version("opencv-python-headless")},
            "formal_data_allowed": False}


def public_files(case, opaque):
    public = case / "public"
    scene = public / f"solver_input/{opaque}.jsonl"
    files = (public / "tasks.csv", public / "solver_input/_meta.json", scene)
    require({p for p in public.rglob("*") if not p.is_dir()} == set(files)
            and all(not p.is_symlink() for p in public.rglob("*")) and not public.is_symlink()
            and all(p.is_file() and p.stat().st_nlink == 1 for p in files), "unexpected public payload")
    require(list(csv.reader(files[0].read_text().splitlines())) == [["opaque_id"], [opaque]]
            and load(files[1]) == {"schema_version": "v3.2", "fov_half_deg": FOV_HALF_DEG, "window_s": 1., "note": ""},
            "public metadata mismatch")
    return scene, {p.relative_to(public).as_posix(): sha(p) for p in files}


def endpoint_check(root, family):
    def rows(k):
        scene, _ = public_files(root / family / f"k{k}", opaque_for(family, k))
        records = [json.loads(line) for line in scene.read_text().splitlines()]
        by_key = {(row["frame_time_s"], row["camera"], row["tracklet"]): row for row in records}
        require(len(by_key) == len(records) == 2*N*k, "missing or duplicate timestamp/camera/tracklet")
        epoch = {0.: 0, 1.: 1} if k == 2 else {0.: 0, .5: 1, 1.: 2}
        require(all(row["epoch"] == epoch[row["frame_time_s"]] for row in records), "epoch/time drift")
        return {key: {field: value for field, value in row.items() if field != "epoch"} for key, row in by_key.items()}

    a, b = rows(2), rows(3)
    end = {key: value for key, value in b.items() if key[0] in (0., 1.)}
    middle = {key[1:] for key in b if key[0] == .5}
    require(a == end and {key[1:] for key in a if key[0] == 0.} == middle == {key[1:] for key in a if key[0] == 1.},
            f"not a same-observation endpoint pair: {family}")
    return {"shared_endpoint_rows": len(end), "additional_middle_rows": len(middle), "all_non_epoch_fields_equal": True}


def public_command(case):
    bwrap = shutil.which("bwrap")
    require(bwrap is not None, "Bubblewrap required; do not use an unisolated fallback")
    command = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv"]
    for path in ("/usr", "/lib", "/lib64"):
        if Path(path).is_dir():
            command += ["--ro-bind", path, path]
    command += ["--ro-bind", sys.prefix, "/runtime", "--dir", "/app",
                "--ro-bind", str(PACKAGE / "dualstar"), "/app/dualstar",
                "--ro-bind", str(case / "public"), "/input", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--remount-ro", "/", "--chdir", "/app", "--setenv", "PYTHONPATH", "/app", "--setenv", "PYTHONNOUSERSITE", "1"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        command += ["--setenv", key, "1"]
    return command + ["/runtime/bin/python", "-B", "-c", PUBLIC_WORKER, encode(SOLVER).decode()]


def lock_prediction(case, opaque, k, reg_hash):
    lock_path = case / "prediction_lock.json"
    scene, hashes = public_files(case, opaque)
    if lock_path.exists():
        locked = load(lock_path)
        payload = locked["payload"]
    else:
        process = subprocess.run(public_command(case), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                 timeout=WORKER_TIMEOUT)
        require(process.returncode == 0 and not process.stderr.strip(),
                f"public worker exited {process.returncode}: {process.stderr.strip()}")
        payload = json.loads(process.stdout)
    solver = payload["solver"]
    diag = solver["diagnostics"]
    require((payload["scene_id"], payload["input_sha256"], payload["K"], payload["N"], payload["core_reasons"])
            == (opaque, hashes[f"solver_input/{scene.name}"], k, N, [])
            and payload["isolation"] == {"private_not_mounted": True, "public_read_only": True}, "public worker receipt mismatch")
    require(solver["method"] == "g0-beam" and solver["scene_id"] == opaque and solver["objective_version"] == "objective_v1"
            and solver["confirmation_policy"] == "candidate_only" and solver["state"] in {"candidate_match", "undetermined"}
            and diag["completion_state"] == "beam_complete" and not diag["timed_out"]
            and diag["mappings_ranked"] == math.factorial(N)
            and len(diag["mapping_fit"]) == diag["mappings_completed"] == SOLVER["beam_width"], "public budget or completeness drift")
    require(public_files(case, opaque)[1] == hashes, "public files changed while solving")
    atomic_store(lock_path, {"registration_sha256": reg_hash, "public_sha256": hashes, "payload": payload,
                             "payload_sha256": digest(encode(payload)), "isolation_backend": "bubblewrap_unshare_all"})
    return lock_path


def classify_pipeline(truth, shortlist, fits, chosen, *, shortlist_complete):
    if not shortlist_complete:
        return "PIPELINE_EVIDENCE_INSUFFICIENT", "shortlist_not_closed"
    if truth not in shortlist:
        return "CANDIDATE_TRUNCATION", "true_mapping_not_shortlisted"
    if not fits.get(truth, False):
        return "REFINEMENT_OR_SELECTION_FAILURE", "true_mapping_has_no_feasible_returned_fit"
    if chosen != truth:
        return "REFINEMENT_OR_SELECTION_FAILURE", "true_feasible_fit_not_selected"
    return "CORRECT_SELECTION", "true_mapping_selected"


def classify_geometry(truth, competitor, replays, *, lower_bound):
    """Only positive evidence for two distinct feasible points is sufficient here.

    This gate has no competition-domain closed exclusion verifier and must not
    produce a unique/confirmed status regardless of the numeric lower bound.
    """
    good = {tuple(row["mapping_columns"]) for row in replays
            if row["status"] == "passed" and row["feasible_upper_bound_proved"] is True
            and row["J_interval"]["float_upper"] is not None and row["J_interval"]["float_upper"] <= REPLAY_TOL}
    if truth != competitor and {truth, competitor} <= good:
        status = "COMPETING_FEASIBLE_EXPLANATION"
    else:
        status = "EVIDENCE_INSUFFICIENT"
    return {"status": status, "excluded": False, "lower_bound": lower_bound,
            "comparison_scope": "registered truth/one swap only; fixed pose and one local refit per mapping"}


def mapping_ids(batch, columns):
    require(len(columns) == batch.n_a and sorted(columns) == list(range(batch.n_b)), "invalid bijection")
    return [[int(a), int(batch.tracklet_ids_b[j])] for a, j in zip(batch.tracklet_ids_a, columns)]


def replay_point(scene, batch, columns, rotation, translation):
    return replay_candidate(scene, mapping_ids(batch, columns), propose_quaternion(rotation.tolist()), translation.tolist(),
                            **REPLAY, expected_input_sha256=batch.input_hash)


def private_measure(case, family, k, pred_lock):
    opaque = opaque_for(family, k)
    scene, hashes = public_files(case, opaque)
    locked = load(pred_lock)
    require(locked["public_sha256"] == hashes and locked["payload_sha256"] == digest(encode(locked["payload"])), "unbound prediction")
    batch = read_scene(scene)
    batch.require_core()
    truth_path = case / "private/truth_pose.json"
    private = load(truth_path)
    require((private["family"], private["K"], private["opaque_id"]) == (family, k, opaque), "truth file binding failed")
    ids = private["tracklet_ids_by_target"]
    a_ids, b_ids = list(map(int, batch.tracklet_ids_a)), list(map(int, batch.tracklet_ids_b))
    require(sorted(ids["A"]) == a_ids and sorted(ids["B"]) == b_ids and not set(a_ids) & set(b_ids), "ID mismatch")
    a0, a1 = [a_ids.index(target) for target in ids["A"][:2]]
    truth = tuple(b_ids.index(ids["B"][ids["A"].index(a)]) for a in a_ids)
    require(truth != tuple(range(N)), "fixture unexpectedly exposes sorted-order truth")
    swapped = list(truth)
    swapped[a0], swapped[a1] = swapped[a1], swapped[a0]
    swap = tuple(swapped)
    public_rows = [json.loads(line) for line in scene.read_text().splitlines()]
    directions = {(row["epoch"], row["camera"], row["tracklet"]): (row["bearing"], row["sigma_rad"]) for row in public_rows}
    same_a_ray = [directions[ep, "A", ids["A"][0]] == directions[ep, "A", ids["A"][1]] for ep in range(k)]
    same_b_ray = [directions[ep, "B", ids["B"][0]] == directions[ep, "B", ids["B"][1]] for ep in range(k)]
    expected_same_a = {"nominal": [False]*k, "informative": [True, False, True] if k == 3 else [True, True],
                       "lowinfo": [True]*k}
    require(same_a_ray == expected_same_a[family] and not any(same_b_ray), "ray-symmetry fixture mismatch")
    rays = np.concatenate((batch.bearing_a.reshape(-1, 3), batch.bearing_b.reshape(-1, 3)))
    max_angle = float(np.max(np.degrees(np.arccos(np.clip(rays[:, 2], -1., 1.)))))
    require(max_angle < FOV_HALF_DEG, "artificial field of view violated")
    rotation, translation = np.array(private["R"]), np.array(private["t"])
    witnesses = {}
    for name, columns in (("truth", truth), ("swap", swap)):
        fixed = replay_point(scene, batch, columns, rotation, translation)
        local = refine_pose(observations_for_mapping(batch, columns), rotation, translation, v_floor=REPLAY["v_floor"],
                            max_nfev=LOCAL_NFEV, source="private_control_common_pose")
        local_replay = replay_point(scene, batch, columns, local.rotation, local.translation)
        witnesses[name] = {"fixed": fixed, "local": local_replay,
                           "local_solver": {"success": bool(local.success), "nfev": int(local.nfev), "message": local.message,
                                            "J_float": local.objective.J if local.objective else None}}
    require(witnesses["truth"]["fixed"]["positive_depth_proved"], "true fixed pose failed depth replay")
    evidence = classify_geometry(truth, swap, [row for w in witnesses.values() for row in (w["fixed"], w["local"])],
                                 lower_bound=0.)  # objective_v1 is a sum of squares; no tighter bound was attempted.
    if family != "nominal":
        true_fixed, swap_fixed = (witnesses[label]["fixed"] for label in ("truth", "swap"))
        require(true_fixed["J_interval"]["float_upper"] <= REPLAY_TOL, "noiseless true witness above tolerance")
        if family == "lowinfo" or k == 2:
            require(evidence["status"] == "COMPETING_FEASIBLE_EXPLANATION"
                    and swap_fixed["positive_depth_proved"] and swap_fixed["J_interval"]["float_upper"] <= REPLAY_TOL
                    and true_fixed["J_interval"] == swap_fixed["J_interval"], "fixed swap witness did not replay")
        else:
            require(evidence["status"] == "EVIDENCE_INSUFFICIENT" and all(
                witnesses["swap"][key]["J_interval"]["float_lower"] > INFORMATIVE_J_MIN for key in ("fixed", "local")),
                "informative middle did not separate these fixed/local points")
    solver = locked["payload"]["solver"]
    fit_rows = solver["diagnostics"]["mapping_fit"]
    shortlist = [tuple(row["mapping_columns"]) for row in fit_rows]
    require(len(set(shortlist)) == len(shortlist), "duplicate shortlisted mapping")
    for mapping in shortlist:
        mapping_ids(batch, mapping)
    fits = {tuple(row["mapping_columns"]): any(fit["feasible"] and fit["J"] is not None for fit in row["fit_attempts"])
            for row in fit_rows}
    predicted = solver["predicted_mapping"]
    choice = tuple(b_ids.index(pair[1]) for pair in predicted) if predicted else None
    require(choice is None or (choice in shortlist and fits[choice] and predicted == mapping_ids(batch, choice)),
            "prediction not among fitted shortlist")
    stage, reason = classify_pipeline(truth, shortlist, fits, choice, shortlist_complete=True)
    return {"status": "PASS_ARTIFICIAL_CASE", "family": family, "K": k, "input_sha256": batch.input_hash,
            "prediction_lock_sha256": sha(pred_lock), "truth_pose_sha256": sha(truth_path),
            "max_off_axis_deg": max_angle, "same_a_ray_by_epoch": same_a_ray,
            "serialized_observation_symmetry_all_epochs": all(same_a_ray), "noise_model": private["noise_model"],
            "noise_domains_sha256": private["noise_domains_sha256"], "truth": list(truth), "swap": list(swap),
            "witnesses": witnesses, "geometric_evidence": evidence,
            "anonymous_pipeline": {"stage": stage, "reason": reason, "truth_in_shortlist": truth in shortlist,
                                   "true_fit_feasible": fits.get(truth), "predicted_mapping": predicted,
                                   "elapsed_s": solver["elapsed_s"]}}


def fault_controls(root, measurements):
    nominal = measurements["nominal/k2"]
    ambig = measurements["informative/k2"]
    t, s = tuple(nominal["truth"]), tuple(nominal["swap"])
    at, alt = tuple(ambig["truth"]), tuple(ambig["swap"])
    # Post-lock counterfactual records, not mutations to the real candidate list.
    records = {
        "truncate": (t, s, [s], {s: True}, s, [], None),
        "refine_fail": (t, s, [t], {t: False}, None, [], None),
        "select_wrong": (at, alt, [at, alt], {at: True, alt: True}, alt,
                         [ambig["witnesses"][key]["fixed"] for key in ("truth", "swap")], None),
        "no_witness_no_bound": (t, s, [t], {t: True}, t, [], None),
        "no_witness_zero_bound": (t, s, [t], {t: True}, t, [], 0.),
    }
    summary = {}
    for key, (truth, swap, shortlist, fits, chosen, replays, bound) in records.items():
        stage, reason = classify_pipeline(truth, shortlist, fits, chosen, shortlist_complete=True)
        evidence = classify_geometry(truth, swap, replays, lower_bound=bound)
        require((stage, evidence["status"]) == EXPECTED_FAULTS[key], f"fault control failed: {key}")
        summary[key] = {"injected": True, "algorithm_stage": stage, "reason": reason,
                        "shortlist": shortlist, "fits": [[mapping, fits[mapping]] for mapping in shortlist],
                        "chosen": chosen, "geometric_evidence": evidence, "replayed_points": len(replays)}
    scene, _ = public_files(root / "informative/k2", opaque_for("informative", 2))
    point = ambig["witnesses"]["swap"]["fixed"]
    q, translation = (point["pose_raw_binary64"][key] for key in ("q_bar", "t_bar"))
    negative = replay_candidate(scene, point["mapping_ids"], q, [-v for v in translation], **REPLAY,
                                expected_input_sha256=point["input_sha256"])
    require(negative["status"] == "failed_positive_depth" and not negative["feasible_upper_bound_proved"],
            "reversed-depth pose was not rejected")
    wrong_hash = ("0" if point["input_sha256"][0] != "0" else "1") + point["input_sha256"][1:]
    try:
        replay_candidate(scene, point["mapping_ids"], q, translation, **REPLAY, expected_input_sha256=wrong_hash)
    except ValueError as exc:
        require("hash differs" in str(exc), "wrong hash negative control failed for an unrelated reason")
    else:
        raise ValueError("wrong input hash accepted")
    return summary, {"reversed_depth": negative["status"], "wrong_input_hash": "REJECTED"}


def execute(root):
    registration_path = root / "registration.json"
    atomic_store(registration_path, registration())  # before fixture generation or any solver call
    reg_hash = sha(registration_path)
    for family in FAMILIES:
        if not (root / family).exists():
            generate_family(root, family)
    endpoint = {family: endpoint_check(root, family) for family in FAMILIES}
    pred_locks = {}
    for family in FAMILIES:
        for k in (2, 3):
            case = root / family / f"k{k}"
            existing = (case / "prediction_lock.json").exists()
            require(not (case / "case_verification.json").exists() or existing, "scoring exists without a prediction lock")
            pred_locks[family, k] = lock_prediction(case, opaque_for(family, k), k, reg_hash)
            print(f"{family}/k{k}: {'reused' if existing else 'locked'} anonymous prediction", flush=True)
    measurements, case_sha = {}, {}
    # No evaluator uses private truth until all six anonymous predictions are locked.
    for (family, k), pred_lock in pred_locks.items():
        name = f"{family}/k{k}"
        case = root / name
        result_path = case / "case_verification.json"
        if result_path.exists():
            result = load(result_path)
            require(result["status"] == "PASS_ARTIFICIAL_CASE" and result["family"] == family and result["K"] == k
                    and result["prediction_lock_sha256"] == sha(pred_lock)
                    and result["truth_pose_sha256"] == sha(case / "private/truth_pose.json"), "stale case receipt")
            print(f"{name}: reused case verification", flush=True)
        else:
            result = private_measure(case, family, k, pred_lock)
            atomic_store(result_path, result)
            print(f"{name}: verified {result['geometric_evidence']['status']}", flush=True)
        measurements[name], case_sha[name] = result, sha(result_path)
    faults, negatives = fault_controls(root, measurements)
    atomic_store(root / "fault_controls.json", {"post_lock_faults": faults, "replay_negative_controls": negatives})
    result = {"status": "PASS_ARTIFICIAL_MECHANISM_GATE", "resource_version": VERSION, "role": ROLE,
              "registration_sha256": reg_hash, "case_sha256": case_sha, "case_count": len(case_sha),
              "endpoint_reuse": endpoint, "fault_controls_sha256": sha(root / "fault_controls.json"),
              "formal_data_accessed": False, "dev_generated": False, "continuous_exclusion_claimed": False,
              "cases": {name: {"anonymous_pipeline": row["anonymous_pipeline"], "geometry": row["geometric_evidence"],
                               "serialized_observation_symmetry_all_epochs": row["serialized_observation_symmetry_all_epochs"],
                               "points": {mapping: {kind: {"J": w[kind]["J_interval"]["float_upper"],
                                                            "positive_depth": w[kind]["positive_depth_proved"]}
                                                    for kind in ("fixed", "local")} for mapping, w in row["witnesses"].items()}}
                        for name, row in measurements.items()}}
    atomic_store(root / "verification.json", result)
    print(f"{result['status']} verification_sha256={sha(root / 'verification.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.run_root.resolve()
    require(root.parent == (ROOT / "runs").resolve() and not args.run_root.is_symlink(), "use a new direct child of runs/")
    if args.resume:
        require((root / "registration.json").is_file() and not (root / "registration.json").is_symlink(),
                "no existing registration to resume")
    else:
        root.mkdir(mode=0o700)  # fail closed if the name was already used
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(root)


if __name__ == "__main__":
    main()
