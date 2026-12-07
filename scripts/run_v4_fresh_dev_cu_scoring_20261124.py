"""Score and independently verify the locked fresh-development C/U batch.

This module owns the post-lock qualification, label-access authorization, and
truth-side scoring for the C/U experiment.  It intentionally does not import
the old C/L scorer or any pilot evaluation artifact.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from audit_v4_fresh_dev_arms_20261123 import fate as _audit_fate, target_mapping as _audit_target_mapping
from dualstar.io.v4_reader import _camera, read_public_sequence
from run_v4_fresh_dev_arms_scoring_20261123 import (
    _summary, _summary_core, score_terminal,
)
from v4_1_dev_evaluate import _camera_checks
from v4_1_full_dev_worker import admitted as _admit
from v4_1_g1_entry_qa import _truth
from v4_candidate_artifacts import digest, load, require, write
import v4_fresh_dev_arms as common_arms
from v4_cl_uniform_refit_pilot_scoring import screening as _pilot_screening

import run_v4_fresh_dev_cu_20261124 as runner
import v4_fresh_dev_cu as cl


SCREEN = "shuangxing_v4_fresh_dev_cu_score_20261124"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
ELIGIBILITY = "three_epoch_eligibility.json"
AUTHORIZATION = "score_authorization.json"
EVALUATION = "evaluation.json"
EVALUATION_LOCK = "evaluation_lock.json"
VERIFICATION_LOCK = "verification_lock.json"
CONTACT_ROOT = "label_access"
CELLS = tuple((n, baseline) for n in (6, 8) for baseline in (.3, 3.))
TIMEOUT_TERMINALS = ("solver_timeout", "wall_timeout")
BUDGET_REFIT_STATES = ("baseline_timeout", "deadline_exceeded")


def _lock_path():
    return runner.RUN / runner.LOCK


def _contract():
    return cl.configuration()


def _execution_path():
    return runner.RUN / runner.ORDER


def _execution(reg, lock):
    path = _execution_path()
    actual = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(actual == runner._layout(reg) and digest(path) == lock["execution_order_sha256"],
            "CU execution order differs from registration or lock")
    return actual


def _load_registration():
    reg = load(runner.REG)
    arms = tuple(getattr(cl, "ARMS", ()))
    require(arms == ("C", "U"), "CU scorer requires exactly C/U arms")
    require(set(reg.get("arms", ())) == set(arms)
            and set(reg.get("jobs", ())) == set(arms), "CU registration arms are incomplete")
    require(reg.get("scoring") == _contract(), "CU scoring contract changed")
    roster = reg.get("roster")
    scenes = reg.get("scenes")
    require(isinstance(roster, list) and len(roster) == len(set(roster)) == 32
            and isinstance(scenes, list)
            and [scene["opaque_id"] for scene in scenes] == roster,
            "CU registration must contain the complete 32-family roster")
    require(Counter((scene["n"], scene["baseline_km"]) for scene in scenes)
            == Counter({cell: 8 for cell in CELLS}),
            "CU registration must contain eight families in each design cell")
    return reg


def _load_prediction_lock(reg):
    lock = load(_lock_path())
    require(lock["registration_sha256"] == digest(runner.REG) and lock["roster"] == reg["roster"]
            and lock["arms"] == list(cl.ARMS) and lock["terminal_rows"] == 64 and lock["truth_opened"] is False
            and set(lock["scene_artifacts"]) == set(cl.ARMS)
            and all(set(lock["scene_artifacts"][arm]) == set(reg["roster"]) for arm in cl.ARMS),
            "CU prediction lock is not registration-bound and two-arm complete")
    return lock


def _receipts_by_scene(receipts, roster):
    arms = tuple(cl.ARMS)
    require(set(receipts) == set(arms), "CU public receipts have the wrong arm set")
    by_scene = {sid: {} for sid in roster}
    for arm in arms:
        require(set(receipts[arm]) == set(roster), f"CU public receipts are incomplete for {arm}")
        for sid in roster:
            item = receipts[arm][sid]
            require(isinstance(item, (tuple, list)) and len(item) == 2,
                    f"Malformed CU public receipt: {arm}/{sid}")
            terminal, result = item
            require(isinstance(terminal, dict) and terminal.get("arm") == arm
                    and terminal.get("opaque_id") == sid
                    and terminal.get("status") in cl.LOCK_TERMINAL_STATES,
                    f"Invalid CU public terminal: {arm}/{sid}")
            if result is None:
                require(terminal["status"] in ("wall_timeout", "worker_error"),
                        f"CU terminal has no verifiable result: {arm}/{sid}")
            by_scene[sid][arm] = (terminal, result)
    return by_scene


def _eligibility_for_scene(reg, sid, terminals, results):
    camera = _camera(Path(runner.PUBLIC) / sid / "algorithm_input" / "camera.json")
    config = reg["jobs"]["C"]
    eligible, reason = cl.three_epoch_eligibility(
        results, camera, config, admitted=_admit,
        middle_document=common_arms.middle_document, terminals=terminals,
    )
    require(type(eligible) is bool and isinstance(reason, str),
            "CU three-epoch eligibility returned an invalid result")
    require(eligible == (reason == "complete"), "CU eligibility reason is inconsistent")
    return eligible, reason


def _qualification(reg, by_scene, *, create):
    eligibility = {}
    for sid in reg["roster"]:
        pairs = by_scene[sid]
        terminals = {arm: pairs[arm][0] for arm in cl.ARMS}
        results = {arm: pairs[arm][1] for arm in cl.ARMS}
        _, eligibility[sid] = _eligibility_for_scene(reg, sid, terminals, results)
    document = {
        "kind": "fresh_dev_cu_public_three_epoch_eligibility_v1",
        "arms": list(cl.ARMS),
        "roster": list(reg["roster"]),
        "prediction_lock_sha256": digest(_lock_path()),
        "registration_sha256": digest(runner.REG),
        "source_sha256": reg.get("source_sha256"),
        "scoring_contract": reg["scoring"],
        "eligibility": eligibility,
        "conditional_roster": [sid for sid in reg["roster"] if eligibility[sid] == "complete"],
        "counts": dict(sorted(Counter(eligibility.values()).items())),
        "execution_order_sha256": digest(_execution_path()),
        "development_only": True,
    }
    path = Path(runner.RUN) / ELIGIBILITY
    if os.path.lexists(path):
        require(load(path) == document, "CU public eligibility lock differs")
        digest(path)
    else:
        require(create, "Missing CU public eligibility lock")
        runner.save(path, document)
    require(digest(_lock_path()) == document["prediction_lock_sha256"],
            "CU prediction lock changed while qualifying public receipts")
    return document


def _authorization(reg, eligibility):
    return {
        "kind": "fresh_dev_cu_score_authorization_v1",
        "purpose": "score_complete_locked_cu_development_predictions",
        "arms": list(cl.ARMS),
        "prediction_lock_sha256": eligibility["prediction_lock_sha256"],
        "registration_sha256": eligibility["registration_sha256"],
        "public_eligibility_sha256": digest(Path(runner.RUN) / ELIGIBILITY),
        "scoring_contract": reg["scoring"],
        "source_sha256": reg.get("source_sha256"),
        "predictions_recomputed": False,
        "truth_access": "generation_qa_and_64_new_batch_truth_archives_only",
        "development_only": True,
        "formal": False,
        "confirmed": False,
        "release_authorized": False,
    }


def prepare(*, create=True):
    """Lock public C/U qualification and authorize a later score-only read."""
    reg = _load_registration()
    lock = _load_prediction_lock(reg)
    lock_hash = digest(_lock_path())
    verified_reg, receipts = runner.verify(replay_public_worker=True)
    require(verified_reg == reg, "CU runner verification registration differs")
    require(digest(_lock_path()) == lock_hash, "CU prediction lock changed during verification")
    by_scene = _receipts_by_scene(receipts, reg["roster"])
    execution = _execution(reg, lock)
    eligibility = _qualification(reg, by_scene, create=create)
    authorization = _authorization(reg, eligibility)
    path = Path(runner.RUN) / AUTHORIZATION
    if path.exists():
        require(load(path) == authorization, "CU score authorization differs")
    else:
        require(create, "Missing CU score authorization")
        runner.save(path, authorization)
    return reg, receipts, eligibility, execution


def _check_bindings(authorization):
    require(digest(_lock_path()) == authorization["prediction_lock_sha256"]
            and digest(runner.REG) == authorization["registration_sha256"]
            and digest(Path(runner.RUN) / ELIGIBILITY) == authorization["public_eligibility_sha256"]
            and load(Path(runner.RUN) / AUTHORIZATION) == authorization,
            "CU prediction, qualification, or authorization binding changed")


def _contact_dir(pass_name):
    root = Path(runner.RUN) / CONTACT_ROOT
    path = root / pass_name
    require(root.resolve() == root and not root.is_symlink()
            and (not path.exists() or (path.resolve() == path and not path.is_symlink())),
            "CU label-access root is not an isolated directory")
    return path


def _contact(name, document, *, pass_name, record_contacts):
    root = _contact_dir(pass_name)
    path = root / name
    if record_contacts:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.exists():
            recorded = load(path)
            stamp = recorded.pop("recorded_at_unix_s", None)
            require(recorded == document and type(stamp) in (int, float)
                    and math.isfinite(stamp), "CU label contact differs")
        else:
            write(path, {**document, "recorded_at_unix_s": time.time()})
    else:
        require(path.is_file() and not path.is_symlink(), f"Missing CU label contact: {pass_name}/{name}")
        recorded = load(path)
        stamp = recorded.pop("recorded_at_unix_s", None)
        require(recorded == document and type(stamp) in (int, float)
                and math.isfinite(stamp), "CU label contact differs from frozen read")


def _contact_hashes(reg, pass_name):
    root = _contact_dir(pass_name)
    expected = {f"{ordinal:03}_{sid}.json" for ordinal, sid in enumerate(reg["roster"], 1)}
    expected.add("000_generation_qa.json")
    require(root.is_dir() and {p.name for p in root.iterdir()} == expected
            and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
            f"CU {pass_name} label contacts are incomplete")
    return {path.name: digest(path) for path in sorted(root.iterdir())}


def _evaluation_lock(reg):
    return {
        "prediction_lock_sha256": digest(_lock_path()),
        "registration_sha256": digest(runner.REG),
        "public_eligibility_sha256": digest(Path(runner.RUN) / ELIGIBILITY),
        "authorization_sha256": digest(Path(runner.RUN) / AUTHORIZATION),
        "contact_sha256": {"score": _contact_hashes(reg, "score")},
        "evaluation_sha256": digest(Path(runner.RUN) / EVALUATION),
        "source_sha256": reg.get("source_sha256"),
        "formal": False,
        "confirmed": False,
        "release_authorized": False,
    }


def _verification_lock(reg):
    return {
        "prediction_lock_sha256": digest(_lock_path()),
        "registration_sha256": digest(runner.REG),
        "public_eligibility_sha256": digest(Path(runner.RUN) / ELIGIBILITY),
        "authorization_sha256": digest(Path(runner.RUN) / AUTHORIZATION),
        "evaluation_lock_sha256": digest(Path(runner.RUN) / EVALUATION_LOCK),
        "evaluation_sha256": digest(Path(runner.RUN) / EVALUATION),
        "contact_sha256": {"score": _contact_hashes(reg, "score"),
                           "verify": _contact_hashes(reg, "verify")},
        "formal": False,
        "confirmed": False,
        "release_authorized": False,
    }


def _generation_paths():
    data = Path(runner.DATA)
    private = Path(getattr(runner, "PRIVATE", data / "private"))
    truth_root = Path(getattr(runner, "TRUTH_ROOT", data / "payload" / "private_truth"))
    qa_path = Path(getattr(runner, "GENERATION_QA", private / "generation_qa.json"))
    receipt_path = Path(runner.ROOT) / "runs" / runner.BATCH / "generation_receipt.json"
    return private, truth_root, qa_path, receipt_path


def _read_generation(reg, authorization, *, pass_name, record_contacts):
    private, truth_root, qa_path, receipt_path = _generation_paths()
    require(private.resolve() == private and private.is_dir() and not private.is_symlink(),
            "CU private generation directory is unavailable")
    require(truth_root.resolve() == truth_root and truth_root.is_dir() and not truth_root.is_symlink(),
            "CU private truth directory is unavailable")
    require(qa_path.is_file() and not qa_path.is_symlink(), "CU generation QA is unavailable")
    require(digest(receipt_path) == reg["generation_receipt_sha256"], "CU generation receipt hash differs")
    receipt = load(receipt_path)
    expected_qa = receipt["generation_qa_sha256"]
    require(receipt["batch_id"] == runner.BATCH and expected_qa == reg["generation_qa_sha256"],
            "CU generation QA commitment differs from the public registration")
    _check_bindings(authorization)
    _contact("000_generation_qa.json", {
        "purpose": "read_cu_development_generation_qa",
        "pass": pass_name,
        "prediction_lock_sha256": authorization["prediction_lock_sha256"],
        "registration_sha256": authorization["registration_sha256"],
        "public_eligibility_sha256": authorization["public_eligibility_sha256"],
        "generation_qa_sha256": expected_qa,
    }, pass_name=pass_name, record_contacts=record_contacts)
    require(digest(qa_path) == expected_qa, "CU generation QA changed before read")
    generation = load(qa_path)
    require(digest(qa_path) == expected_qa, "CU generation QA changed while reading")
    payload_files = generation["payload_files"]
    expected_truth = {f"private_truth/{sid}/{side}_truth.npz"
                      for sid in reg["roster"] for side in ("A", "B")}
    require(generation["registration_sha256"] == reg["generation_registration_sha256"]
            and generation["anonymous_manifest_sha256"] == reg["public_manifest_sha256"]
            and {name for name in payload_files if name.startswith("private_truth/")} == expected_truth,
            "CU generation QA truth roster differs")
    return generation, expected_qa


def _read_truth(sid, n, sequence, files):
    cameras, local_ids = {}, {}
    for side, local_start in (("A", 101), ("B", 201)):
        relative = f"private_truth/{sid}/{side}_truth.npz"
        path = Path(runner.DATA) / "payload" / relative
        require(path.is_file() and not path.is_symlink() and digest(path) == files[relative],
                "CU development truth archive changed")
        fields = _truth(path)
        exposure = getattr(sequence, side.lower())
        for name, shape in (("observer_velocity_m_s", (len(exposure.timestamps_s), 3)),
                            ("target_velocity_m_s", (len(exposure.timestamps_s), n, 3))):
            require(fields[name].shape == shape and fields[name].dtype == np.float64
                    and np.isfinite(fields[name]).all(), "CU truth velocity fields are invalid")
        cameras[side], local_ids[side] = _camera_checks(
            fields, exposure, sequence.camera, n, local_start)
        require(digest(path) == files[relative], "CU truth archive changed while reading")
    require(cameras["A"].target_ids == cameras["B"].target_ids
            and not set(local_ids["A"]) & set(local_ids["B"]),
            "CU truth identity rosters differ")
    return cameras


def _admitted_batch(result, camera, config):
    if result is None or result.get("tracking") is None:
        return None, None
    return _admit(result["tracking"], camera, config)


def _fate(score, terminal, result, batch):
    prediction = result.get("prediction") if result is not None else None
    mapping, scope = _audit_target_mapping(score, batch)
    return _audit_fate(terminal, prediction, mapping, scope=scope, scene_exact=score["scene_exact"]), scope


def _reason_stage(reason, config):
    reason = str(reason)
    protocol = config.get("protocol", {})
    for stage, reasons in zip(protocol.get("stage_order", ()), protocol.get("stage_reason_order", ())):
        if reason in reasons:
            return stage
    if reason.startswith(("TIME_", "INPUT_", "NO_COMPLETE_PAIRING")):
        return "input_or_time"
    if reason.startswith(("NO_COMPLETE_TRACKS", "MISSING_OBSERVATION", "TRACK_COUNT")):
        return "front_end"
    if reason == "N_UNSUPPORTED":
        return "admission"
    if reason.startswith(("WORKER_", "SOLVER_", "NO_FEASIBLE")):
        return "solver"
    return None


def failure_stage(score, terminal, result, camera, config, *, admitted=None):
    """Classify a frozen outcome without reading truth or rerunning a solver.

    ``admitted`` may be the already reconstructed CandidateBatch.  The helper
    never calls the admission or solver routines; ``camera`` is accepted to
    keep the public helper shape aligned with the registered scorer contract.
    """
    del camera
    terminal_status = terminal.get("status") if isinstance(terminal, dict) else terminal
    result = result if isinstance(result, dict) else None
    admission = result.get("admission") if result is not None else None
    prediction = result.get("prediction") if result is not None else None
    diagnostics = prediction.get("diagnostics", {}) if isinstance(prediction, dict) else {}
    fate, scope = _fate(score, terminal_status, result, admitted)

    stage = None
    failure_class = None
    reason = None
    failure = result.get("failure") if result is not None else None
    if failure:
        reason = failure
        stage = _reason_stage(failure, config)
        failure_class = "process" if failure == "WORKER_ERROR" else "other"
    if terminal_status in TIMEOUT_TERMINALS:
        stage, failure_class, reason = "solver", "timeout", terminal_status
    elif terminal_status == "worker_error":
        stage, failure_class, reason = "process", "process", failure or terminal_status
    elif score.get("window") == "NA":
        stage, failure_class, reason = "input_or_time", failure_class or "input_or_time", reason or "no_pair_window"
    elif result is None:
        stage, failure_class, reason = "process", "process", reason or "missing_result"
    elif admission is not None and not admission.get("admitted", False):
        reasons = admission.get("reasons") or ()
        reason = reason or (reasons[0] if reasons else "admission_rejected")
        stage = stage or _reason_stage(reason, config) or "admission"
        failure_class = failure_class or "admission"
    elif diagnostics.get("timed_out"):
        stage, failure_class, reason = "solver", "timeout", "prediction_timed_out"
    elif (diagnostics.get("uniform_refit") or {}).get("state") in BUDGET_REFIT_STATES:
        refit_state = diagnostics["uniform_refit"]["state"]
        stage, failure_class, reason = "solver", "budget", refit_state
    elif (diagnostics.get("refinement_errors") or 0) > 0 or (
            (diagnostics.get("uniform_refit") or {}).get("extra_refinement_errors") or 0) > 0:
        stage, failure_class, reason = "solver", "numeric", "refinement_error"
    elif terminal_status == "undetermined" or prediction is None:
        stage, failure_class, reason = "solver", "no_feasible_candidate", "no_feasible_candidate"
    elif not score.get("scene_exact", False):
        if scope in ("no_bijection_between_admitted_tracks", "not_admitted", "admitted_subset_only"):
            stage, failure_class, reason = "front_end", "matching", scope
        else:
            stage, failure_class, reason = "solver", fate["state"], fate["state"]

    return {"stage": stage, "failure_class": failure_class, "reason": reason,
            "mapping_scope": scope, "fate": fate}


def _row_metadata(scene, terminal, result, ordinal, position, score, camera, config):
    admission = result.get("admission") if result is not None else None
    prediction = result.get("prediction") if result is not None else None
    diagnostics = prediction.get("diagnostics", {}) if prediction is not None else {}
    counts = admission["complete_track_counts"] if admission is not None else None
    batch, replay_decision = _admitted_batch(result, camera, config)
    require(replay_decision == admission, "CU scoring-time public admission replay differs")
    admitted_n = len(batch.ids_a) if batch is not None else None
    return {
        "opaque_id": scene["opaque_id"],
        "n": scene["n"],
        "baseline_km": scene["baseline_km"],
        "terminal": terminal["status"],
        "admitted_n": admitted_n,
        "admission_reasons": admission.get("reasons") if admission is not None else None,
        "complete_track_counts": counts,
        "diagnostics": {
            "rank_wall_s": diagnostics.get("rank_wall_s"),
            "timed_out": diagnostics.get("timed_out"),
            "last_phase": diagnostics.get("last_phase"),
            "refinement_errors": diagnostics.get("refinement_errors"),
            "mappings_started": diagnostics.get("mappings_started"),
            "mappings_completed": diagnostics.get("mappings_completed"),
            "uniform_refit": ({name: diagnostics["uniform_refit"][name] for name in
                               ("state", "expected_starts", "extra_refinement_attempts", "extra_refinement_errors")}
                              if diagnostics.get("uniform_refit") else None),
        },
        "timing": {
            "phase_s": result.get("phase_s") if result is not None else None,
            "terminal_wall_s": terminal.get("process_wall_s"),
            "verified_commit_wall_s": terminal.get("verified_commit_wall_s"),
            "solver_elapsed_s": prediction.get("elapsed_s") if prediction is not None else None,
        },
        "execution_ordinal": ordinal,
        "arm_position": position,
        "failure_stage": failure_stage(score, terminal, result, camera, _contract(), admitted=batch),
    }


def _table(rows):
    summary = _summary(rows)
    summary["cells"] = {
        f"n{n}_baseline_{baseline:g}km": _summary_core(
            [row for row in rows if row["n"] == n and row["baseline_km"] == baseline])
        for n, baseline in CELLS
    }
    summary["admitted_n_counts"] = dict(sorted(Counter(
        str(row["admitted_n"]) if row["admitted_n"] is not None
        else "not_admitted_or_unavailable" for row in rows).items()))
    summary["failure_reason_counts"] = dict(sorted(Counter(
        row["failure_stage"]["reason"] or "unclassified" for row in rows if not row["score"]["scene_exact"]
    ).items()))
    for metric in ("verified_commit_wall_s", "terminal_wall_s"):
        times = [r["timing"][metric] for r in rows if r["timing"][metric] is not None]
        summary[metric] = {"count": len(times), "median_s": median(times) if times else None,
                           "max_s": max(times, default=None)}
    return summary


def _primary_comparison(rows, contract):
    uncertainty = cl.paired_uncertainty(rows)
    summary = _pilot_screening(rows)
    gate = contract["screening_gate"]
    require(summary["passed"] == (summary["scene_exact_difference"] >= gate["minimum_exact_scene_gain"]
                                  and len(summary["lost"]) <= gate["maximum_scene_losses"]
                                  and summary["fp_difference"] <= gate["maximum_fp_difference"]
                                  and len(summary["new_failures"])
                                  <= gate["maximum_new_timeout_numeric_or_process_failures"]),
            "CU primary gate differs from the frozen pilot gate")
    return {**summary, "families": uncertainty["families"], "paired_uncertainty": uncertainty,
            "participates_in_primary_gate": True}


def _descriptive_comparison(rows):
    comparison = _pilot_screening(rows)
    return {"families": len(rows["C"]), "gained": comparison["gained"], "lost": comparison["lost"],
            "scene_exact_difference": comparison["scene_exact_difference"], "fp_difference": comparison["fp_difference"],
            "passed": None, "participates_in_primary_gate": False}


def _evaluate(*, contact_pass, record_contacts):
    reg, raw_receipts, eligibility, execution = prepare(create=False)
    authorization = load(Path(runner.RUN) / AUTHORIZATION)
    _check_bindings(authorization)
    generation, generation_hash = _read_generation(
        reg, authorization, pass_name=contact_pass, record_contacts=record_contacts)
    payload_files = generation["payload_files"]
    rows = {arm: [] for arm in cl.ARMS}
    conditional_rows = {arm: [] for arm in cl.ARMS}
    ordinals = {(row["opaque_id"], row["arm"]): row["ordinal"] for row in execution}
    config = reg["jobs"]["C"]
    for ordinal, scene in enumerate(reg["scenes"], 1):
        sid = scene["opaque_id"]
        _check_bindings(authorization)
        terminals = {arm: raw_receipts[arm][sid][0] for arm in cl.ARMS}
        results = {arm: raw_receipts[arm][sid][1] for arm in cl.ARMS}
        sequence = read_public_sequence(runner.PUBLIC, sid)
        truth_hashes = {side: payload_files[f"private_truth/{sid}/{side}_truth.npz"]
                        for side in ("A", "B")}
        _contact(f"{ordinal:03}_{sid}.json", {
            "purpose": "score_locked_cu_development_predictions",
            "pass": contact_pass,
            "opaque_id": sid,
            "ordinal": ordinal,
            "prediction_lock_sha256": authorization["prediction_lock_sha256"],
            "registration_sha256": authorization["registration_sha256"],
            "public_eligibility_sha256": authorization["public_eligibility_sha256"],
            "truth_sha256": truth_hashes,
        }, pass_name=contact_pass, record_contacts=record_contacts)
        _check_bindings(authorization)
        truth = _read_truth(scene["opaque_id"], scene["n"], sequence, payload_files)
        camera = sequence.camera
        for arm in cl.ARMS:
            terminal, result = raw_receipts[arm][sid]
            score = score_terminal(
                terminal, result, truth,
                reg["scoring"]["primary_k2"]["selected_exposures"])
            position = ((ordinals[sid, arm] - 1) % 2) + 1
            row = _row_metadata(scene, terminal, result, ordinals[sid, arm], position,
                                score, camera, config)
            rows[arm].append({**row, "score": score})
            if eligibility["eligibility"][sid] == "complete":
                conditional_score = score_terminal(
                    terminal, result, truth,
                    reg["scoring"]["conditional_k3"]["selected_exposures"])
                conditional_meta = _row_metadata(scene, terminal, result, ordinals[sid, arm], position,
                                                 conditional_score, camera, config)
                conditional_rows[arm].append({**conditional_meta, "score": conditional_score})
    _check_bindings(authorization)
    primary_comparison = _primary_comparison(rows, reg["scoring"])
    conditional_comparison = _descriptive_comparison(conditional_rows)
    return {
        "kind": "fresh_dev_cu_evaluation_v1",
        "arms": list(cl.ARMS),
        "prediction_lock_sha256": authorization["prediction_lock_sha256"],
        "registration_sha256": authorization["registration_sha256"],
        "public_eligibility_sha256": authorization["public_eligibility_sha256"],
        "generation_qa_sha256": generation_hash,
        "scoring_contract": reg["scoring"],
        "primary": {arm: _table(rows[arm]) for arm in cl.ARMS},
        "primary_comparisons": {"U_vs_C": primary_comparison},
        "conditional_three_epoch": {arm: _table(conditional_rows[arm]) for arm in cl.ARMS},
        "conditional_comparisons": {"U_vs_C": conditional_comparison},
        "passed": primary_comparison["passed"],
        "formal": False,
        "confirmed": False,
        "combined_mechanism_screening": {
            "U_vs_C": {"primary_passed": primary_comparison["passed"],
                       "conditional_descriptive_only": True},
            "promotion_authorized": False,
        },
        "three_epoch_eligibility": eligibility["eligibility"],
        "three_epoch_eligibility_counts": eligibility["counts"],
        "execution_order": {"registered": reg["execution_order"],
                            "actual": execution,
                            "sha256": eligibility["execution_order_sha256"]},
        "rows": rows,
        "conditional_rows": conditional_rows,
        "inference_scope": reg["scoring"].get(
            "inference_scope", "descriptive_screening_only_no_population_claim"),
        "predictions_recomputed": False,
        "development_only": True,
        "release_authorized": False,
    }


def evaluate():
    """Score once, only after the complete public locks and authorization exist."""
    require(not any(os.path.lexists(runner.RUN / name)
                    for name in (EVALUATION, EVALUATION_LOCK, VERIFICATION_LOCK, CONTACT_ROOT)),
            "CU scoring or label access has already started")
    return _evaluate(contact_pass="score", record_contacts=True)


def score():
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN,
            "Use the dedicated CU scoring screen")
    document = evaluate()
    runner.save(Path(runner.RUN) / EVALUATION, document)
    reg = load(runner.REG)
    runner.save(Path(runner.RUN) / EVALUATION_LOCK, _evaluation_lock(reg))
    return document


def verify():
    reg = _load_registration()
    require(Path(runner.RUN, EVALUATION).is_file()
            and Path(runner.RUN, EVALUATION_LOCK).is_file(),
            "Missing CU evaluation or evaluation lock")
    expected_lock = load(Path(runner.RUN) / EVALUATION_LOCK)
    require(expected_lock == _evaluation_lock(reg), "CU evaluation lock differs")
    document = _evaluate(contact_pass="verify", record_contacts=True)
    require(load(Path(runner.RUN) / EVALUATION) == document,
            "CU independent scoring replay differs")
    path = Path(runner.RUN) / VERIFICATION_LOCK
    lock = _verification_lock(reg)
    if path.exists():
        require(load(path) == lock, "CU verification lock differs")
    else:
        runner.save(path, lock)
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "score", "verify"))
    step = parser.parse_args(argv).step
    require(sys.executable == PYTHON, "Use the shuangxing environment")
    if step == "prepare":
        _, _, eligibility, _ = prepare(create=True)
        print(f"CU public eligibility locked: {digest(Path(runner.RUN) / ELIGIBILITY)}", flush=True)
    elif step == "score":
        document = score()
        print(f"CU scoring written: {Path(runner.RUN) / EVALUATION}; passed={document['passed']}", flush=True)
    else:
        document = verify()
        print(f"CU scoring replay verified: {digest(Path(runner.RUN) / EVALUATION)}; passed={document['passed']}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
