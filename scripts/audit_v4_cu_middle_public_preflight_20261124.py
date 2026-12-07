"""Check actual 60 s track observations for a future shortlist experiment, without reranking."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import audit_v4_cu_epoch_balance_20261124 as coverage
import v4_fresh_dev_arms as arms
from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import check_hashes, digest, require

ROOT = coverage.ROOT
OUT = ROOT / "runs/20261124_v4_cu_middle_public_preflight_v1"
PARENT_SHA = "20e8a75445a1ec530b1f84c88dc5dc525f1fddf38cb881a4a7dfa975a9376284"
PRIOR = {
    "pilot": ("20261124_v4_fresh_dev_cl_arms_v1", "d9660bc8c0fd694d14ece1db666a4fdef776c3ea19bc5b6b21711548800d0ed6"),
    "fresh": ("20261124_v4_fresh_dev_cu_arms_v1", "8569f10c324b24a0d90b4b1e2c0091e619f35ba900f89f2abe976856c0087598"),
}


def _compute():
    reg = coverage.locked(coverage.OUT / "registration.json", PARENT_SHA)
    require(reg == coverage._registration(), "Parent coverage input registration changed")
    check_hashes(ROOT, reg["source_sha256"])
    jobs, sources = {}, {}
    full_lock = coverage.locked(coverage.handoff.full.OUT / "predictions_frozen.json", reg["full_window_public_lock_sha256"])
    for key, binding in reg["original_public_bindings"].items():
        run = ROOT / "runs" / binding["run_id"]
        public = ROOT / "data/v4_fresh_dev" / binding["data_id"] / "payload/anonymous_stage"
        job = coverage.locked(ROOT / "reports" / f"{run.name}_registration.json", binding["registration_sha256"])
        preds = coverage.locked(run / "predictions_frozen.json", binding["prediction_lock_sha256"])
        manifest = coverage.locked(run / "public_manifest.json", binding["public_manifest_sha256"])
        previous, sha = PRIOR[key]
        prior = coverage.locked(ROOT / "runs" / previous / "three_epoch_eligibility.json", sha)
        require(prior["development_only"] and prior["roster"] == binding["roster"], "Prior mid-exposure roster changed")
        jobs[key] = prior
        sources[key] = run, public, job, None, preds, manifest
    rows = {}
    for group, key, sid, batch, _ in coverage._public_inputs(reg):
        run, public, _, _, preds, manifest = sources[key]
        name = f"{group}/{key}/{sid}"
        middle = None
        missing = None
        if batch is not None:
            rel = f"{sid}/algorithm_input/camera.json"
            check_hashes(public, {rel: manifest["files"][rel]})
            camera = coverage._camera(public / rel)
            if group == coverage.ORIGINAL:
                path = run / "C" / sid / "payload/result.json"
                tracking = coverage.locked(path, preds["scene_artifacts"]["C"][sid]["payload/result.json"])["tracking"]
            else:
                case = coverage.handoff._case(sources[key], key, sid, full_lock)
                require(case["batch"].input_hash == batch.input_hash, "Handoff midpoint input differs")
                tracking = case["tracking"]
            middle, missing = arms.middle_document(batch, tracking, camera)
        state = ("complete" if middle is not None else "missing_middle_observations" if batch is not None
                 else "two_epoch_admission_failed")
        if group == coverage.ORIGINAL:
            require(state == jobs[key]["eligibility"][sid], f"Original middle eligibility differs: {name}")
        rows[name] = {"state": state, "k2_input_sha256": batch.input_hash if batch else None,
                      "actual_n": len(batch.ids_a) if batch else None, "missing_track_ids": missing,
                      "k3_middle_document_sha256": sha256(canonical_json(middle)).hexdigest() if middle else None}
    require(len(rows) == 68, "Incomplete public track roster")
    groups = (f"{coverage.ORIGINAL}/pilot", f"{coverage.ORIGINAL}/fresh", f"{coverage.HANDOFF}/pilot",
              f"{coverage.HANDOFF}/fresh")
    summary = {key: dict(Counter(row["state"] for name, row in rows.items() if name.startswith(key + "/")))
               for key in groups}
    names = (Path(__file__).resolve(), Path(arms.__file__).resolve(), Path(arms.joint.__file__).resolve())
    return {"scope": "observed_middle_exposure_provenance_only", "middle_frame": 30, "middle_time_s": 60.,
            "endpoint_exposures_unchanged": [44, 76], "original_eligibility_equal_to_prior": True,
            "raw_images_opened": False, "private_truth_read": False, "formal_assets_accessed": False,
            "rankings_run": 0, "association_solver_runs": 0, "new_dev_parents": 0,
            "parent_registration_sha256": PARENT_SHA, "prior_eligibility": {k: list(v) for k, v in PRIOR.items()},
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in names},
            "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    mode = parser.parse_args().mode
    require(sys.executable == coverage.original.PYTHON, "Use the existing shuangxing environment")
    report = _compute()
    path = OUT / "preflight.json"
    OUT.mkdir(mode=0o700, exist_ok=True)
    if mode == "run":
        coverage._save_atomic(path, report)
    else:
        require(coverage.load(path) == report, "Public middle-exposure preflight differs on replay")
        coverage._save_atomic(OUT / "verification.json", {"preflight_sha256": digest(path),
                              "replayed_rows": len(report["rows"]), "exact_replay": True})
    print(f"MIDDLE_PUBLIC_PREFLIGHT_{mode.upper()} sha256={digest(path)} {report['summary']}", flush=True)


if __name__ == "__main__":
    main()
