"""Verify a frozen v4 prediction run, then open only its registered truth files."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import time
from zipfile import BadZipFile

import numpy as np

from dualstar.evaluation.v4_candidate_metrics import FIELDS, evaluation_configuration, score_scene, truth_camera
from v4_candidate_artifacts import (DATASET, LOCK_NAME, PROTOCOL, REG, RUN, TRACKING, TRACKING_REG,
                                    digest, load, require, verify_frozen, write)


def _truth(sid):
    sequence = DATASET / sid
    manifest_path = sequence / "complete.json"
    checksum = digest(manifest_path)
    manifest = load(manifest_path)
    require(manifest["sequence_id"] == sid, "Wrong truth completion manifest")
    cameras, hashes = {}, {"complete.json": checksum}
    for side in ("A", "B"):
        relative = f"evaluation_only/{side}_truth.npz"
        path = sequence / relative
        expected = manifest["files"][relative]
        require(path.resolve() == path and path.is_file(), f"Noncanonical truth path: {relative}")
        data = path.read_bytes()
        hashes[relative] = sha256(data).hexdigest()
        require(len(data) == expected["bytes"] and hashes[relative] == expected["sha256"], f"Truth artifact changed: {sid}/{relative}")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            cameras[side] = truth_camera({name: archive[name] for name in FIELDS})
    return cameras, hashes


def _preflight(reg_path, run_dir):
    reg, lock = verify_frozen(reg_path, run_dir)
    rules = load(PROTOCOL)
    require(rules == evaluation_configuration() and digest(PROTOCOL) == reg["eval_protocol_sha256"], "Evaluator protocol changed")
    design = load(TRACKING_REG)["roster"]
    require(reg["roster"] == sorted(design) and Counter(design.values()) == {6: 5, 8: 7}, "Unexpected evaluation roster")
    public_rows = []
    for sid in reg["roster"]:
        scene = run_dir / "scenes" / sid
        files = lock["scene_artifacts"][sid]
        term = load(scene / "terminal.json")
        raw = load(scene / "raw_view.json")
        track = load(TRACKING / "scenes" / sid / "payload/result.json")
        require(track["opaque_id"] == term["opaque_id"] == sid, "Frozen tracking or terminal scene differs")
        a = load(scene / "payload/admission.json") if "payload/admission.json" in files else None
        decision = a["decision"] if a else None
        pred = load(scene / "payload/prediction.json") if "payload/prediction.json" in files else None
        admitted = bool(decision and decision["admitted"])
        require(term["admitted"] == (admitted if decision is not None else None)
                and (not pred or admitted and pred["scene_id"] == sid and pred["input_hash"] == decision["raw_batch_sha256"]),
                "Frozen terminal and prediction disagree")
        [variant] = [v for v in track["variants"] if v["threshold"] == rules["f0_threshold"]]
        [window] = [w for w in track["windows"] if w["duration_s"] == 32. and w["k"] == rules["k"]]
        [handoff] = [w for w in variant["windows"] if w["k"] == rules["k"]]
        stage_reasons = rules["stage_reason_order"]
        reasons = set(decision["reasons"] if decision else raw["structural_reasons"])
        # Preserve real v4 timing decisions, not the old v3 raw handoff gate.
        if window["status"] == "no_complete_pairing":
            reasons.add("NO_COMPLETE_PAIRING")
        elif len(window["pairs"]) != rules["k"]:
            raise ValueError("Wrong frozen pairing length")
        pairs = window["pairs"] if window["status"] == "paired" and not reasons.intersection(stage_reasons[0][1:]) else []
        batch = raw["batch"]
        if batch is not None:
            require(batch["quality_flags"]["selected_exposures"] == window["pairs"], "Raw exposure pair differs from frozen F0")
        if admitted:
            require(bool(pairs) and decision["selected_exposures"] == pairs and batch is not None, "Admission used a different window")
        handoff_reasons = set(handoff["reasons"]) & set(stage_reasons[1])
        reasons.update(handoff_reasons)
        front_end = bool(batch is not None and pairs and not handoff_reasons and "INPUT_INVALID" not in reasons)
        if term["status"] != "complete":
            reasons.add(term["status"].upper())
            pred = None
        if pred is not None:
            reasons.update(pred["reason_codes"])
        ordering = [reason for stage in stage_reasons for reason in stage]
        ordered = [r for r in ordering if r in reasons] + sorted(reasons - set(ordering))
        frozen_ids = {c: set(batch[f"tracklet_ids_{c.lower()}"]) if batch is not None else set() for c in ("A", "B")}
        public_rows.append({"sid": sid, "design_n": design[sid], "frames": track["frames"],
                            "tracks": {c: tr["tracks"] for c, tr in variant["tracking"].items()},
                            "pairs": pairs, "admission": a, "admitted": admitted, "pred": pred, "frozen_ids": frozen_ids,
                            "front_end_handoff": front_end, "reasons": ordered, "terminal": term})
    return reg, public_rows


def _aggregate(rows):
    scored = [r for r in rows if r["window"] == "defined"]
    groups = {"all_registered": rows, "valid_pair_window": scored,
              "front_end_handoff": [r for r in rows if r["front_end_handoff"]],
              "admitted": [r for r in rows if r["admitted"]], "with_prediction": [r for r in rows if r["prediction_present"]]}
    groups.update({f"design_n{n}": [r for r in rows if r["design_n"] == n] for n in (6, 8)})
    return {"conditions": {name: {"scene_denominator": len(group), "scene_exact": sum(r["scene_exact"] for r in group)}
                           for name, group in groups.items()},
            "edges": {k: sum(r["edges"][k] for r in scored) for k in ("TP", "FP", "FN", "TP_hist")},
            "historical_common_count": sum(len(r["historical_common_ids"]) for r in scored),
            "losses": {k: sum(r["losses"][k] for r in scored) for k in ("front_end", "admission", "association_misses", "extra_edges")},
            "empty_common_windows": sum(r.get("empty_common_set", False) for r in rows),
            "undefined_common_windows": len(rows) - len(scored), "primary_reasons": dict(Counter(r["primary_reason"] or "none" for r in rows)),
            "association_terminal_states": dict(Counter(r["terminal"]["disposition"] for r in rows))}


def evaluate(reg_path, run_dir):
    """Fail closed for broken predictions/truth, preserving the registered denominator."""
    started = time.monotonic()
    roster = sorted(load(TRACKING_REG)["roster"])
    truth_access_started = False
    try:
        reg, public = _preflight(reg_path, run_dir)
        lock_sha = digest(run_dir / LOCK_NAME)
        parent_wall = {r["opaque_id"]: r["host_wall_seconds"] for r in load(TRACKING / "audit.json")["sequences"]}
        rows = []
        for case in public:
            sid, t0 = case["sid"], time.monotonic()
            truth_access_started = True
            truth, hashes = _truth(sid)
            pred, admission = case["pred"], case["admission"]
            score = score_scene(frames=case["frames"], tracks=case["tracks"], selected_exposures=case["pairs"], truth=truth,
                                threshold=reg["configuration"]["admission"]["f0_threshold"], admitted=case["admitted"],
                                prediction=pred, frozen_ids=case["frozen_ids"])
            timings = {"parent_front_end_worker_wall_s": parent_wall[sid], "front_end_rerun": False,
                       "receipt_reuse_load_s": admission["public_receipt_load_s"] if admission else None,
                       "admission_s": admission["admission_s"] if admission else None,
                       "solver_s": pred["elapsed_s"] if pred is not None else None,
                       "evaluation_s_including_truth_load": time.monotonic() - t0}
            rows.append({"opaque_id": sid, "design_n": case["design_n"], "reasons": case["reasons"],
                         "primary_reason": next(iter(case["reasons"]), None), "terminal": case["terminal"],
                         "front_end_handoff": case["front_end_handoff"], "selected_exposures": case["pairs"],
                         "truth_sha256": hashes, "timing": timings, **score})
        require(digest(run_dir / LOCK_NAME) == lock_sha, "Prediction lock changed during evaluation")
        verify_frozen(reg_path, run_dir)
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        return {"status": "invalid", "detail": str(exc), "truth_access_started": truth_access_started,
                "sequence_denominator": len(roster), "sequences": [{"opaque_id": sid, "scene_exact": None} for sid in roster],
                "elapsed_s": time.monotonic() - started}
    return {"status": "scored_train_only_development", "sequence_denominator": len(roster), "truth_access_started": True,
            "prediction_lock_sha256": lock_sha, "eval_protocol_sha256": reg["eval_protocol_sha256"],
            "cold_e2e_validated": False, "summary": _aggregate(rows), "sequences": rows, "elapsed_s": time.monotonic() - started}


if __name__ == "__main__":
    output = RUN / "evaluation.json"
    require(not output.exists(), "Evaluation receipt already exists")
    result = evaluate(REG, RUN)
    write(output, result)
    print(result["status"], result.get("summary", result.get("detail")))
    raise SystemExit(result["status"] == "invalid")
