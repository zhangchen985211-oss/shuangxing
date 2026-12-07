"""Freeze and run the whole-mapping diagnostic on three archived Dev inputs."""

from datetime import datetime
from fractions import Fraction
from itertools import permutations
import math
import os
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

from geometry_dev_gap_protocol_20261121 import (
    FLAGS, LIMITS, PLAN, RUN_ID, SETTINGS, SHIFT_BITS, archive_catalogue, capsule,
    checked, fraction, read, replay_fixed, sha, write,
)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / RUN_ID
SNAPSHOT = ROOT / "reports" / "reproducibility" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
HELPER = "reports/exact_mapping_gap_20261121.py"
PRODUCER = "reports/audit_geometry_dev_gap_20261121.py"
VERIFIER = "reports/replay_geometry_dev_gap_20261121.py"
SPEC = "reports/几何全域界已用Dev对照规格_20261121.md"
LOCAL_SOURCES = (PRODUCER, VERIFIER, HELPER, SPEC, "reports/geometry_dev_gap_protocol_20261121.py",
                 "reports/test_geometry_dev_gap_20261121.py", "reports/run_geometry_dev_gap_20261121_screen.sh")
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
FIRST_ID = "20261121_geometry_identifiability_v1"
SWEEP_ID = "20261121_geometry_noise_sweep_v1"


def prepare():
    if any(path.exists() for path in (REG, RUN, SNAPSHOT)):
        raise FileExistsError("Run, registration or snapshot already exists")
    files, cases = archive_catalogue(ROOT)
    prior = {}
    for run_id in (FIRST_ID, SWEEP_ID):
        reg_path = f"reports/{run_id}_registration.json"
        receipt_path = f"runs/{run_id}/verification.json"
        if read(ROOT / receipt_path)["status"] != "PASS":
            raise ValueError(f"Prior diagnostic not verified: {run_id}")
        prior.update({name: sha(ROOT / name) for name in (reg_path, receipt_path)})
    first = read(ROOT / f"reports/{FIRST_ID}_registration.json")
    names = set(LOCAL_SOURCES) | {
        name for name in first["source_sha256"] if name.startswith("dualstar_assoc/dualstar/")
    }
    sources = {name: sha(ROOT / name) for name in sorted(names)}
    for name in names & first["source_sha256"].keys():
        if sources[name] != first["source_sha256"][name]:
            raise ValueError(f"A previously verified source has changed: {name}")
    registration = {
        "run_id": RUN_ID, "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "exploratory registered diagnostic; previously_used_dev only",
        "plan": {"version": "v1.32", "path": str(PLAN), "sha256": files[str(PLAN)]},
        "source_sha256": sources, "archive_sha256": files, "prior_diagnostic_sha256": prior,
        "cases": cases, "settings": SETTINGS, "flags": FLAGS, "limits": LIMITS,
        "shift_bits": SHIFT_BITS, "python": PYTHON, "thread_environment": THREAD_ENV,
        "selection": "minimum exact upper among the two archived verified final incumbents, baseline on ties",
        "rule": "for each non-incumbent permutation exact PD at quarter dyadic shift and at V*U/2; "
                "all threshold checks true means a strict whole-domain exclusion of all competitors",
        "pre_registration_exposure": {"scene_id": "3f07a7f2ce955a86", "permutations": 5039,
                                      "quarter_shift_pd_count": 5039, "wall_time_s_approx": 71.11,
                                      "purpose": "runtime feasibility; no threshold count or accuracy measured"},
    }
    # Copy only this manifest. Workers will not see the project or Dev indices.
    SNAPSHOT.mkdir(parents=True)
    for name, digest in (files | sources | prior).items():
        original = checked(ROOT, name, digest)
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    write(SNAPSHOT / "registration.json", registration)
    capsule(SNAPSHOT)
    RUN.mkdir()
    write(RUN / "registration.json", registration)
    write(REG, registration)
    print(f"Frozen {len(cases)} Dev scenes, {sum(math.factorial(c['n']) - 1 for c in cases)} competitors; "
          f"registration_sha256={sha(REG)}", flush=True)


def _gram_rows(public, case, upper):
    import numpy as np
    from dualstar.evaluation.exact_bound_replay import _read_raw_scene
    from dualstar.evaluation.exact_candidate_replay import _raw_vectors
    from dualstar.io.v3_reader import read_scene
    from exact_mapping_gap_20261121 import _gram_term, _permutation, _positive_shift

    scene = _read_raw_scene(public, sqrt_bits=SETTINGS["sqrt_bits"])
    approximate = read_scene(public)
    n, k = case["n"], case["k"]
    if (scene["n"], scene["k"], scene["input_sha256"], approximate.input_hash) != (
            n, k, case["input_sha256"], case["input_sha256"]):
        raise ValueError("Input hash/shape changed before Gram assembly")
    incumbent = _permutation(case["incumbent"]["mapping_columns"], n)
    raw = _raw_vectors(public, scene)
    variance = max(2*scene["sigma_a"][0][0]**2, Fraction(SETTINGS["v_floor"]))
    target = variance*upper/2
    scale = 1 << SHIFT_BITS
    exact_terms = [[[_gram_term(raw[e, "A", a], raw[e, "B", b]) for b in scene["ids_b"]]
                     for a in scene["ids_a"]] for e in range(k)]
    vector = (approximate.bearing_b[:, None, :, :, None] *
              approximate.bearing_a[:, :, None, None, :]).reshape(k, n, n, 9)
    float_terms = vector[..., :, None] * vector[..., None, :]
    records = []
    for mapping in permutations(range(n)):
        if mapping == incumbent:
            continue
        gram_approx = np.zeros((9, 9), dtype=np.float64)
        terms = []
        for e in range(k):
            for i, j in enumerate(mapping):
                gram_approx += float_terms[e, i, j]
                terms.append(exact_terms[e][i][j])
        eigen = float(np.linalg.eigvalsh(gram_approx)[0])
        numerator = max(0, math.floor(eigen*scale/4)) if math.isfinite(eigen) else 0
        if numerator > k*n*scale:
            raise ArithmeticError("Proposed shift exceeds the trace cap")
        shift = Fraction(numerator, scale)
        gram = [[sum((term[i][j] for term in terms), Fraction(0)) for j in range(i+1)] for i in range(9)]
        quarter_ok = shift > 0 and _positive_shift([gram], shift)
        lower = 2*shift/variance if quarter_ok else Fraction(0)
        direct_ok = _positive_shift([gram], target)
        if lower > upper and not direct_ok:
            raise ArithmeticError("Exact threshold decision must dominate the quarter bound")
        records.append({"mapping_columns": list(mapping), "shift_numerator": numerator,
                        "quarter_pd": quarter_ok, "lower_exact": str(lower), "threshold_pd": direct_ok})
        if len(records) % 1000 == 0:
            print(f"{case['scene_id']} producer {len(records)}/{math.factorial(n)-1}", flush=True)
    return variance, records


def _producer():
    root, out = Path.cwd(), Path("/out")
    registration = capsule(root)
    results = []
    for case in registration["cases"]:
        candidate = replay_fixed(root, case)
        upper = fraction(candidate["J_interval"]["upper"])
        variance, records = _gram_rows(root / case["public"], case, upper)
        minimum, weakest = min((Fraction(row["lower_exact"]), row["mapping_columns"]) for row in records)
        total = math.factorial(case["n"])-1
        if len(records) != total:
            raise ValueError("Incomplete competitor roster")
        quarter_count = sum(Fraction(row["lower_exact"]) > upper for row in records)
        direct_count = sum(row["threshold_pd"] for row in records)
        stats = {"scene_id": case["scene_id"], "input_sha256": case["input_sha256"],
                 "n": case["n"], "k": case["k"], "candidate_upper_exact": str(upper),
                 "min_depth_lower_exact": str(min(fraction(row[key]["lower"])
                     for row in candidate["depths"] for key in ("depth_a", "depth_b"))),
                 "old_lowers_exact": case["old_lowers_exact"], "variance_upper_exact": str(variance),
                 "quarter_min_lower_exact": str(minimum), "quarter_gap_lower_exact": str(minimum-upper),
                 "weakest_quarter_mapping": weakest, "quarter_excluded": quarter_count,
                 "threshold_excluded": direct_count, "competitors": total,
                 "strict_global_exclusion": direct_count == total}
        results.append({"summary": stats, "candidate": candidate, "roster": records})
        print(f"{case['scene_id']} U={float(upper):.9g} minL={float(minimum):.9g} "
              f"quarter={quarter_count}/{total} direct={direct_count}/{total}", flush=True)
    write(out / "analysis.json", {"status": "PASS", "registration_sha256": sha(root / "registration.json"),
                                  "flags": FLAGS, "cases": results})


def _batch(action):
    from dualstar.evaluation.process_supervisor import supervise

    registration = capsule(SNAPSHOT)
    if sha(RUN/"registration.json") != sha(REG) or sha(SNAPSHOT/"registration.json") != sha(REG):
        raise ValueError("Run and frozen registration disagree")
    env = Path(PYTHON).parents[1]
    output = RUN / action
    output.mkdir()
    entry = PRODUCER if action == "producer" else VERIFIER
    bootstrap = ("import runpy,sys; sys.path[:0] = ['/capsule/dualstar_assoc','/capsule/reports']; "
                 f"runpy.run_path('/capsule/{entry}',run_name='__main__')")
    command = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--clearenv"]
    for path in ("/usr", "/lib", "/lib64", "/etc/ld.so.cache", str(env)):
        command += ["--ro-bind", path, path]
    command += ["--ro-bind", str(SNAPSHOT), "/capsule", "--bind", str(output), "/out",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/capsule"]
    for key, value in (THREAD_ENV | {"PATH": str(env/"bin") + ":/usr/bin", "HOME": "/tmp"}).items():
        command += ["--setenv", key, value]
    if action == "verifier":
        manifest = read(RUN / "producer_manifest.json")
        for name, digest in manifest["artifacts"].items():
            checked(RUN, name, digest)
        command += ["--ro-bind", str(RUN/"producer"), "/produced"]
    command += [PYTHON, "-I", "-B", "-c", bootstrap]
    if action == "producer":
        command += ["worker"]
    monitor = RUN / f"{action}_monitor"
    receipt = supervise(command, monitor, cwd=ROOT, **registration["limits"])
    write(RUN / f"{action}_supervisor_receipt.json", receipt)
    if not receipt["worker_output_eligible_for_validation"]:
        raise RuntimeError(f"{action} worker ineligible: {receipt['reason']}; see {monitor}")
    artifact = output / ("analysis.json" if action == "producer" else "verification.json")
    report = read(artifact)
    if report["status"] != "PASS" or report["registration_sha256"] != sha(REG):
        raise ValueError(f"{action} did not pass or is not bound to registration")
    if action == "verifier" and report["analysis_sha256"] != sha(RUN / "producer" / "analysis.json"):
        raise ValueError("Verifier receipt does not bind the submitted analysis")
    names = [artifact, monitor/"terminal.json", RUN/f"{action}_supervisor_receipt.json"]
    write(RUN / f"{action}_manifest.json", {"status": "PASS", "registration_sha256": sha(REG),
          "artifacts": {str(path.relative_to(RUN)): sha(path) for path in names},
          "elapsed_s": receipt["elapsed_s"], "sampled_peak_rss_mib": receipt["sampled_peak_rss_mib"]})
    print(f"{action} PASS in {receipt['elapsed_s']:.2f}s; RSS peak {receipt['sampled_peak_rss_mib']:.1f} MiB",
          flush=True)


def main():
    command, = sys.argv[1:]
    if command == "worker":
        _producer()
        return
    if os.environ.get("STY") is None or sys.executable != PYTHON:
        raise RuntimeError("Use the existing shuangxing Python through the dedicated screen launcher")
    if command == "prepare":
        prepare()
    elif command in ("producer", "verifier"):
        _batch(command)
    else:
        raise ValueError(f"Unknown phase: {command}")


if __name__ == "__main__":
    main()
