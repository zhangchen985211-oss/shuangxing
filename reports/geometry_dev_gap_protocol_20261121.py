"""Shared provenance and fixed-candidate replay for the Dev Gram diagnostic."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path


RUN_ID = "20261121_geometry_dev_gap_v1"
OLD_ID = "20261121_tca_joint_dev_v1"
OLD = Path("runs") / OLD_ID
OLD_REG = Path("reports") / f"{OLD_ID}_registration.json"
OLD_AUDIT = OLD / "audit.json"
PLAN = Path("技术实施方案_从零实现_完整版_20261117.md")
ARMS = ("b0_b1_v1", "joint_b1_v2")
SCENES = {"061f0a8a68cf59d3": (5, 2), "3f07a7f2ce955a86": (7, 2),
          "6a5cd909e1b1bc3f": (6, 3)}
ARCHIVE_ANCHORS = {
    str(OLD_REG): "a99b88fe71351705bce8a618583ba81f58618e7d8d46715c839e54d116b104a8",
    str(OLD_AUDIT): "6691ccee56adc13cd2b3e782b067765e0f8353aff6782fd8a27d3a151b7535ea",
    str(PLAN): "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2",
}
SHIFT_BITS = 80
LIMITS = {"wall_time_s": 360., "max_rss_mib": 2048.}
SETTINGS = {"v_floor": 1e-24, "depth_margin": 1e-9, "parallax_sine_floor": 1e-10,
            "sqrt_bits": 192, "retry_sqrt_bits": 384}
FLAGS = dict.fromkeys(("truth_read", "accuracy_scored", "confirmed_match", "pruning",
                       "interval_certified", "coverage_closed", "pilot32_eligible",
                       "independent_heldout_claim"), False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def fraction(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def checked(root, relative, digest):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Not a capsule-relative path: {relative}")
    path = root / relative
    if sha(path) != digest:
        raise ValueError(f"File hash mismatch: {relative}")
    return path


def _signature(candidate):
    # Exclude old search bookkeeping such as the incumbent version/attempt ID.
    return {key: candidate[key] for key in (
        "status", "input_sha256", "n", "k", "mapping_columns", "mapping_ids",
        "pose_raw_binary64", "v_floor_binary64", "depth_margin_binary64",
        "parallax_sine_floor_binary64", "sqrt_bits", "retry_sqrt_bits", "J_interval",
        "feasible_upper_bound_proved", "positive_depth_proved", "objective_upper_bound_proved",
    )}


def _check_archive_candidate(candidate, scene_id, digest):
    n, k = SCENES[scene_id]
    if ((candidate["n"], candidate["k"], candidate["input_sha256"]) != (n, k, digest)
            or candidate["status"] != "passed"
            or any(candidate[key] is not True for key in ("feasible_upper_bound_proved",
                      "positive_depth_proved", "objective_upper_bound_proved", "replay_complete"))):
        raise ValueError(f"No compatible archived feasible point for {scene_id}")
    for key, value in SETTINGS.items():
        if candidate[key if key.endswith("bits") else f"{key}_binary64"] != value:
            raise ValueError(f"Archived settings disagree: {scene_id}/{key}")


def archive_catalogue(root):
    """Bind inputs to the prior registration and its exact terminal artifacts."""
    files = ARCHIVE_ANCHORS.copy()
    for name, digest in files.items():
        checked(root, name, digest)
    prior, audit = read(root / OLD_REG), read(root / OLD_AUDIT)
    roster = {row["case_id"]: row for row in audit["cases"]}
    expected = {f"{sid}/{arm}" for sid in SCENES for arm in ARMS}
    if (set(prior["scenes"]) != set(SCENES) or set(roster) != expected
            or len(audit["cases"]) != len(expected) or audit["status"] != "PASS"
            or audit["pilot32_eligible"] is not False or audit["positive_parent_ids"]):
        raise ValueError("The frozen source run does not match the paired Dev STOP roster")
    cases = []
    for scene_id, (n, k) in SCENES.items():
        info = prior["scenes"][scene_id]
        relative = OLD / "public" / f"{scene_id}.jsonl"
        digest = info["input_sha256"]
        if (prior["input_sha256"][info["prior_public_path"]] != digest
                or info["prior_status"] != "previously_used_dev"
                or str(relative.relative_to(OLD)) != info["path"]):
            raise ValueError(f"Unexpected archived public input provenance: {scene_id}")
        checked(root, relative, digest)
        files[str(relative)] = digest
        candidates, old_lowers = [], {}
        for arm in ARMS:
            case_id = f"{scene_id}/{arm}"
            row = roster[case_id]
            case_path = OLD / "cases" / case_id
            terminal_path = case_path / "terminal.json"
            terminal = read(checked(root, terminal_path, row["terminal_sha256"]))
            replay_key = "verification/verification.json"
            archived_metrics = row["metrics"]
            if (terminal["case_id"] != case_id or terminal["status"] != "passed"
                    or row["status"] != "passed" or terminal["metrics"] != archived_metrics
                    or terminal["artifact_sha256"] != row["artifact_sha256"]
                    or archived_metrics["global_gap_positive"] is not False):
                raise ValueError(f"Archived terminal mismatch: {case_id}")
            digest_replay = terminal["artifact_sha256"][replay_key]
            saved = read(checked(root, case_path / replay_key, digest_replay))["candidate_replay"]
            _check_archive_candidate(saved, scene_id, digest)
            if (saved["mapping_columns"] != archived_metrics["mapping_columns"]
                    or saved["J_interval"]["upper"] != archived_metrics["feasible_upper_exact"]):
                raise ValueError(f"Exact saved point differs from archived summary: {case_id}")
            files[str(terminal_path)] = row["terminal_sha256"]
            files[str(case_path / replay_key)] = digest_replay
            old_lowers[arm] = str(fraction(archived_metrics["minimum_competition_lower_exact"]))
            candidates.append((arm, _signature(saved)))
        if candidates[0][1] != candidates[1][1]:
            raise ValueError(f"The two arms no longer share their archival fixed point: {scene_id}")
        # Minimum exact U across the two saved, verified final incumbents; ARMS order breaks ties.
        selected_arm, incumbent = min(candidates, key=lambda item: fraction(item[1]["J_interval"]["upper"]))
        cases.append({"scene_id": scene_id, "n": n, "k": k, "public": str(relative),
                      "input_sha256": digest, "selected_arm": selected_arm,
                      "incumbent": incumbent, "old_lowers_exact": old_lowers})
    return files, cases


def capsule(root):
    registration = read(root / "registration.json")
    if (registration["run_id"] != RUN_ID or registration["flags"] != FLAGS
            or registration["settings"] != SETTINGS or registration["shift_bits"] != SHIFT_BITS
            or registration["limits"] != LIMITS):
        raise ValueError("Unexpected frozen registration")
    for section in ("source_sha256", "archive_sha256", "prior_diagnostic_sha256"):
        for name, digest in registration[section].items():
            checked(root, name, digest)
    files, cases = archive_catalogue(root)
    if files != registration["archive_sha256"] or cases != registration["cases"]:
        raise ValueError("The capsule does not reproduce the archived candidate selection")
    return registration


def replay_fixed(root, case):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    incumbent = case["incumbent"]
    replay = replay_candidate(root / case["public"], incumbent["mapping_ids"],
                             **incumbent["pose_raw_binary64"], **SETTINGS,
                             expected_input_sha256=case["input_sha256"])
    if _signature(replay) != incumbent:
        raise ValueError(f"Fresh exact candidate does not match the archive: {case['scene_id']}")
    return replay
