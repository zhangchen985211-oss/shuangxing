"""Check whether fixed one-swap neighbors improve used-dev rank-32 coverage."""

import argparse
import fcntl
import os
from pathlib import Path
import resource
import sys
import time

import audit_v4_cu_shortlist_rank_coverage_20261124 as rank_audit
from run_v4_cl_uniform_refit_20261124 import _save_atomic, _same_ordered_costs
from threadpoolctl import threadpool_info
from v4_candidate_artifacts import digest, load, require

ROOT = rank_audit.ROOT
OUT = ROOT / "runs/20261124_v4_cu_swap_neighbor_coverage_v1"
SCREEN = "shuangxing_v4_cu_swap_neighbor_coverage_20261124"
PROTECTED = 28
WIDTH = 32
VERIFY_SHA = "30512d9ed4b67489b09f7d4633f5ec404c10307fc95f384f35e0b8ebecbfc073"
ANALYSIS_SHA = "9e780dffa6a2ee276fb26a9e5d9975160bc426b4a35ec2d9fa3a5591617eee6f"


def _verified_ranks():
    verified = rank_audit._locked_json(rank_audit.OUT / "verification.json", VERIFY_SHA)
    analysis = rank_audit._locked_json(rank_audit.OUT / "analysis.json", ANALYSIS_SHA)
    original = rank_audit._locked_json(rank_audit.OUT / "registration.json", verified["registration_sha256"])
    require(verified["analysis_sha256"] == ANALYSIS_SHA and verified["replayed_rankings"] == 52
            and analysis["registration_sha256"] == verified["registration_sha256"]
            and verified["all_frozen_top32_replayed"] is True, "Rank replay is not verified")
    indexed = {}
    for row in analysis["cases"]:
        case = f"{row['batch']}/{row['opaque_id']}"
        path = rank_audit.OUT / "cases" / row["batch"] / f"{row['opaque_id']}.json"
        require(rank_audit._locked_json(path, verified["case_sha256"][case]) == row,
                f"Rank case differs from frozen verification: {case}")
        indexed[case] = row
    require(len(indexed) == len(analysis["cases"]) == 64 and set(indexed) == set(verified["case_sha256"]),
            "Unexpected rank replay roster")
    return verified, original, indexed


def _select(ranked):
    """Select a fixed shortlist using only the public proxy ranking."""
    original = [mapping for _, mapping in ranked[:WIDTH]]
    prefix = original[:PROTECTED]
    used = set(original)
    neighbors = {}
    for parent in prefix:
        for i in range(len(parent)):
            for j in range(i + 1, len(parent)):
                mapping = list(parent)
                mapping[i], mapping[j] = mapping[j], mapping[i]
                candidate = tuple(mapping)
                if candidate not in used:
                    neighbors.setdefault(candidate, set()).add(parent)
    promoted = [mapping for _, mapping in ranked[WIDTH:] if mapping in neighbors][:WIDTH - PROTECTED]
    selected = prefix + promoted + original[PROTECTED:WIDTH - len(promoted)]
    require(len(selected) == WIDTH and len(set(selected)) == WIDTH, "Invalid fixed-width neighbor shortlist")
    return selected, promoted, neighbors


def _swap_distance(left, right):
    order = {label: i for i, label in enumerate(right)}
    unseen = set(range(len(left)))
    cycles = 0
    while unseen:
        i = min(unseen)
        cycles += 1
        while i in unseen:
            unseen.remove(i)
            i = order[left[i]]
    return len(left) - cycles


def _neighbor_result(row, ranking_input):
    batch, correct, baseline_beam, _ = ranking_input
    ranked = sorted(rank_audit.rank._rankings(batch, "norm_r2", time.monotonic() + 30.0))
    positions = {mapping: i for i, (_, mapping) in enumerate(ranked, 1)}
    require(len(positions) == len(ranked) == row["rank"]["permutations_ranked"]
            and positions[correct] == row["rank"]["true_mapping_rank"]
            and list(correct) == row["rank"]["true_mapping_columns"], "Exhaustive rank differs from frozen replay")
    require(_same_ordered_costs(baseline_beam,
                                [{"mapping_columns": list(mapping), "rank_J": cost}
                                 for cost, mapping in ranked[:WIDTH]], "rank_J"), "Original top32 changed")
    selected, promoted, neighbors = _select(ranked)
    reference_rank = positions[correct]
    position = selected.index(correct) + 1 if correct in selected else None
    original_position = reference_rank if reference_rank <= WIDTH else None
    return {
        "batch": row["batch"], "opaque_id": row["opaque_id"], "actual_n": row["actual_n"],
        "mapping_scope": row["mapping_scope"], "scene_exact": row["scene_exact"],
        "correct_mapping_rank": reference_rank,
        "minimum_swaps_to_original_top32": min(_swap_distance(correct, p) for _, p in ranked[:WIDTH]),
        "original_position": original_position,
        "neighbor_position": position,
        "gained": original_position is None and position is not None,
        "lost": original_position is not None and position is None,
        "saved_U_scene_exact": row["scene_exact"]["U"],
        "shortlist_original_ranks": [positions[p] for p in selected],
        "selected_neighbor_ranks": [positions[p] for p in promoted],
        "selected_neighbor_parent_counts": [len(neighbors[p]) for p in promoted],
        "neighbor_candidates_available": len(neighbors),
    }


def _prepare():
    verified, original, indexed = _verified_ranks()
    opened = {key: rank_audit._open_batch(key) for key in rank_audit.BATCHES}
    inputs = {key: binding for key, (_, binding) in opened.items()}
    require(inputs == original["inputs"], "Frozen C/U inputs differ from the rank registration")
    registration = {
        "kind": OUT.name,
        "scope": "post_lock_used_synthetic_dev_shortlist_coverage_diagnostic",
        "rank_analysis_sha256": ANALYSIS_SHA,
        "rank_verification_sha256": VERIFY_SHA,
        "inputs": inputs,
        "gate": {"fresh_net_coverage_gain_at_least": 1, "pilot_coverage_must_not_decrease": True,
                 "no_saved_U_exact_mapping_removed": True},
        "selection": {"original_order": "norm_r2 exhaustive ranking", "protected_prefix": PROTECTED,
                      "fill_slots": WIDTH - PROTECTED,
                      "neighbor": "all unique single pair swaps from protected mappings outside original top32",
                      "neighbor_order": "norm_r2 proxy J ascending then mapping columns",
                      "fallback": "original ranks 29 to 32 fill any shortage"},
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in
                          (Path(__file__).resolve(), Path(rank_audit.__file__).resolve())},
        "cases": {name: {"rank_case_sha256": verified["case_sha256"][name],
                         "rank": indexed[name].get("rank", {}).get("true_mapping_rank"),
                         "scope": indexed[name]["mapping_scope"]}
                  for name in sorted(indexed)},
        "raw_images_opened": False, "truth_archives_opened": False, "formal_assets_accessed": False,
        "predictions_recomputed": False, "poses_refitted": False, "screen": SCREEN,
    }
    return registration, opened, indexed


def _summary(results):
    measured = [row for row in results.values() if row["mapping_scope"] == "full_common_set"]
    by_batch = {}
    for key in rank_audit.BATCHES:
        group = [r for r in measured if r["batch"] == key]
        saved_u_exact = [r for r in group if r["saved_U_scene_exact"]]
        by_batch[key] = {
            "full_common_ranked": len(group),
            "original_correct_mappings_in_top32": sum(r["original_position"] is not None for r in group),
            "neighbor_correct_mappings_in_top32": sum(r["neighbor_position"] is not None for r in group),
            "gained_cases": [r["opaque_id"] for r in group if r["gained"]],
            "lost_cases": [r["opaque_id"] for r in group if r["lost"]],
            "saved_U_exact_cases": len(saved_u_exact),
            "saved_U_exact_cases_lost": [r["opaque_id"] for r in saved_u_exact if r["lost"]],
            "outside_cases_swap_distance": {r["opaque_id"]: r["minimum_swaps_to_original_top32"]
                                            for r in group if r["original_position"] is None},
        }
    reasons = []
    for key, row in by_batch.items():
        if len(row["gained_cases"]) - len(row["lost_cases"]) < (1 if key == "fresh" else 0):
            reasons.append(f"{key}_insufficient_coverage")
        if row["saved_U_exact_cases_lost"]:
            reasons.append(f"{key}_saved_U_exact_mapping_removed")
    return {"families": len(results), "full_common_ranked": len(measured), "batches": by_batch,
            "gate_passed": not reasons, "stop_reasons": reasons}


def _compute(mode, opened, indexed, reg_sha):
    results = {}
    hashes = {}
    for key, (source, binding) in opened.items():
        for index, sid in enumerate(binding["roster"]):
            name = f"{key}/{sid}"
            row, inputs = rank_audit._scene_input(key, index, source)
            require(all(indexed[name][field] == value for field, value in row.items()),
                    f"Input differs from ranked receipt: {name}")
            if inputs is None:
                results[name] = {"batch": key, "opaque_id": sid, "mapping_scope": row["mapping_scope"],
                                 "scene_exact": row["scene_exact"], "correct_mapping_rank": None,
                                 "original_position": None, "neighbor_position": None,
                                 "gained": False, "lost": False, "saved_U_scene_exact": row["scene_exact"]["U"]}
                continue
            path = OUT / "cases" / key / f"{sid}.json"
            header = {"registration_sha256": reg_sha, "case": name, "input_hash": row["input_hash"]}
            if mode == "verify" or path.is_file():
                saved = load(path)
                require(all(saved[k] == value for k, value in header.items()), f"Checkpoint differs: {name}")
                result = saved["result"]
                if mode == "verify":
                    require(result == _neighbor_result(indexed[name], inputs), f"Neighbor replay differs: {name}")
            else:
                result = _neighbor_result(indexed[name], inputs)
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _save_atomic(path, {**header, "result": result})
            results[name] = result
            hashes[name] = digest(path)
            if mode == "run":
                print(f"CASE {name} rank={result['correct_mapping_rank']} "
                      f"old={result['original_position']} new={result['neighbor_position']} "
                      f"gain={result['gained']} loss={result['lost']}", flush=True)
    require(len(results) == 64 and len(hashes) == 52, "Incomplete shortlist replay")
    return results, hashes


def audit(mode):
    require(sys.executable == rank_audit.PYTHON, "Use the existing shuangxing environment")
    if mode != "prepare":
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN, "Use the registered screen")
        pools = threadpool_info()
        require(resource.getrlimit(resource.RLIMIT_AS) == (rank_audit.MEMORY,) * 2 and pools
                and all(pool["num_threads"] == 1 for pool in pools), "Use 2 GiB and one thread")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration, opened, indexed = _prepare()
        reg_path = OUT / "registration.json"
        if mode == "prepare":
            _save_atomic(reg_path, registration)
            print(f"CU_SWAP_NEIGHBOR_PREPARED families={len(indexed)} sha256={digest(reg_path)}", flush=True)
            return
        require(load(reg_path) == registration, "Neighbor registration changed")
        reg_sha = digest(reg_path)
        results, hashes = _compute(mode, opened, indexed, reg_sha)
        summary = _summary(results)
        analysis = {"registration_sha256": reg_sha,
                    "scope": registration["scope"],
                    "raw_images_opened": False, "truth_archives_opened": False,
                    "formal_assets_accessed": False, "predictions_recomputed": False,
                    "poses_refitted": False, "summary": summary, "cases": results}
        path = OUT / "analysis.json"
        if mode == "run":
            _save_atomic(path, analysis)
        else:
            require(load(path) == analysis, "Neighbor aggregate differs on replay")
            _save_atomic(OUT / "verification.json", {"registration_sha256": reg_sha,
                                                      "analysis_sha256": digest(path),
                                                      "case_sha256": hashes,
                                                      "replayed_families": len(results),
                                                      "all_cases_replayed": True})
        print(f"CU_SWAP_NEIGHBOR_{'VERIFIED' if mode == 'verify' else 'COMPLETE'} "
              f"families={len(results)} gate={summary['gate_passed']} sha256={digest(path)}",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    audit(parser.parse_args().mode)
