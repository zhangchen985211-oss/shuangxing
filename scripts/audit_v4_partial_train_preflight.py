"""Capture isolated synthetic-only B.2 replay evidence, then seal it with tests."""

import argparse
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import run_v4_partial_train as r
from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import digest, load, require, write


def replay(output):
    sys.path.insert(0, str(r.ROOT / "dualstar_assoc/tests"))
    from test_v4_partial_train_pipeline import SID, fixture, setup_single

    records = []
    with TemporaryDirectory(prefix="v4-partial-preflight-") as temp:
        for name in ("rectangle", "masked_rectangle", "unsupported"):
            view, expected = fixture(name)
            runs = []
            for i in range(2):
                root = Path(temp) / f"{name}-{i}"
                root.mkdir()
                reg_path, run, reg, job, host, graph_sha = setup_single(root, view)
                scene = run / "scenes" / SID
                term = r.run_one(SID, scene, canonical_json(view), job, host, expected_admission_sha=graph_sha)
                require(term["status"] == "complete" and term["isolation_verified"] and term["resource_verified"]
                        and not term["solver_timed_out"] and term["validation_error"] is None, f"Synthetic worker failed: {name}: {term}")
                r.freeze(reg_path, run, reg)
                r.verify_run(reg_path, run)
                adm = load(scene / "payload/admission.json")
                path = scene / "payload/prediction.json"
                pred = load(path) if path.exists() else None
                require((pred["predicted_mapping"] if pred else []) == expected and bool(pred) == bool(expected),
                        f"Synthetic prediction differs: {name}")
                runs.append({"decision": adm["decision"], "address_space_rlimit": adm["address_space_rlimit"],
                             # Loader enumeration order is not a resource difference.
                             "thread_pools": sorted(adm["thread_pools"], key=lambda row: (row["api"], row["version"])),
                             "opencv_threads": adm["opencv_threads"],
                             "prediction": {k: v for k, v in pred.items() if k not in {"solver_s", "peak_rss_kib"}} if pred else None,
                             "terminal": {k: v for k, v in term.items() if not k.endswith("_s") and k != "host_wall_seconds"}})
            require(runs[0] == runs[1], f"Synthetic replay differs: {name}")
            records.append({"case": name, "public_sha256": job["selected_raw_view_sha256"], "repeats": 2,
                            "expected_mapping_evaluation_only": expected, **runs[0]})
    write(output, {"status": "SYNTHETIC_REPLAY_PASSED", "all_isolated": True, "exact_replay_without_timing_or_rss": True,
                   "scope": "synthetic_only_no_dataset_or_old_labels_loaded", "cases": records,
                   "source_sha256": r.preflight_sources(), "runtime_versions": r.runtime_versions(), "configuration": r.settings()})
    print("SYNTHETIC_REPLAY_PASSED", len(records), "cases; two isolated processes per case")


def seal():
    audit = load(r.ROOT / r.PREFLIGHT_AUDIT)
    require(audit["status"] == "SYNTHETIC_REPLAY_PASSED" and audit["source_sha256"] == r.preflight_sources()
            and audit["runtime_versions"] == r.runtime_versions() and audit["configuration"] == r.settings(), "Synthetic replay is stale")
    counts = {}
    for name, rel, minimum in zip(("focused", "full"), r.PREFLIGHT_LOGS, (36, 1005), strict=True):
        text = (r.ROOT / rel).read_text(encoding="utf-8")
        summary = text.splitlines()[-1].strip()
        passed = re.fullmatch(r"(\d+) passed in .+", summary)
        require(passed is not None and int(passed[1]) >= minimum, f"Missing passing test results: {rel}")
        counts[name] = int(passed[1])
    doc = {"status": "B2_SYNTHETIC_PIPELINE_PASSED", "scope": "synthetic_and_code_only_no_train_solver",
           "source_sha256": r.preflight_sources(), "runtime_versions": r.runtime_versions(), "configuration": r.settings(),
           "evidence_sha256": {rel: digest(r.ROOT / rel) for rel in (r.PREFLIGHT_AUDIT, *r.PREFLIGHT_LOGS)},
           "test_counts": counts}
    require(not r.REG.exists() and not r.RUN.exists(), "Preflight must be sealed before registration and any train solve")
    require(not r.PREFLIGHT.exists() and not r.CONFIG.exists(), "Preflight already sealed")
    write(r.CONFIG, r.settings())
    write(r.PREFLIGHT, doc)
    print(doc["status"], counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("replay", "seal"))
    parser.add_argument("--output", type=Path, help="New synthetic replay receipt path")
    args = parser.parse_args()
    if args.step == "replay":
        replay(args.output or r.ROOT / r.PREFLIGHT_AUDIT)
    else:
        require(args.output is None, "No custom certification path")
        seal()


if __name__ == "__main__":
    main()
