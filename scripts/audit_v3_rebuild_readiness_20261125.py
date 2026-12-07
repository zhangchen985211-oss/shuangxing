#!/usr/bin/env python3
"""Read-only readiness audit for a new, independent geometry dataset version.

The audit inspects metadata and source text only. It does not open scene NPZ
payloads, parse per-scene observation rows, run project solvers, execute the
archived generator, or write into either existing dataset.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_V2 = ROOT / "dataset_v2"
DATA_V3 = ROOT / "dataset_v3"
SOLVER = ROOT / "dualstar_assoc"
V4 = ROOT / "双星视觉目标匹配方案" / "交付" / "双星研究数据集_v4"
REPORT_JSON = ROOT / "reports" / "v3_rebuild_readiness_20261125.json"
REPORT_MD = ROOT / "reports" / "v3独立重建就绪度审计_20261125.md"
ARCHIVE_AUDIT_JSON = ROOT / "reports" / "v3_archive_source_audit_20261125.json"
PUBLIC_FIELDS = ("epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s")
SUFFIX_BY_KIND = {"solver_input": ".jsonl", "secret_truth": ".npz"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_functions(paths: list[Path]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in paths:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        found[str(path.relative_to(ROOT))] = sorted(set(names))
    return found


def check_archive_receipt(receipt: dict, freeze: dict, freeze_path: Path, freeze_sha: str) -> tuple[dict, list[tuple[str, str]]]:
    """Recheck the recorded member digests against this freeze, not the tar bytes."""
    inventory = defaultdict(set)
    frozen_entries = []
    for key in ("source_sha256", "label_repair_sha256"):
        for name, digest in freeze[key].items():
            inventory[name].add(digest)
            frozen_entries.append((name, digest))
    entries = receipt["entries"]
    candidate_count = sum(map(len, entries.values()))
    found = set()
    candidate_flags_match = True
    for name, candidates in entries.items():
        for item in candidates:
            digest = item["sha256"]
            matches = digest in inventory.get(name, ())
            candidate_flags_match &= (
                item["matches_freeze"] is matches
                and Path(item["archive_path"]).name == name
                and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
            )
            if matches:
                found.add((name, digest))
    archive_path = ROOT / "双星视觉目标匹配方案.tar"
    return {
        "freeze_sha_matches_archive_audit": (
            (ROOT / receipt["freeze_file"]).resolve() == freeze_path
            and receipt["freeze_sha256"] == freeze_sha
        ),
        "archive_path_and_size_match": (
            (ROOT / receipt["archive"]).resolve() == archive_path
            and archive_path.is_file()
            and archive_path.stat().st_size == receipt["archive_size_bytes"]
        ),
        "archive_inventory_counts_match_freeze": (
            receipt["source_entry_count"] == len(freeze["source_sha256"])
            and receipt["label_repair_entry_count"] == len(freeze["label_repair_sha256"])
            and set(entries) == set(inventory)
        ),
        "archive_match_count_is_internally_consistent": (
            candidate_flags_match
            and receipt["matched_frozen_entry_count"] == len({name for name, _ in found})
            and receipt["candidate_member_count"] == candidate_count
            and candidate_count <= receipt["regular_member_count"] <= receipt["archive_member_count"]
        ),
        "archive_scan_was_read_only": receipt["read_only_no_extraction_no_code_execution"] is True,
    }, [entry for entry in frozen_entries if entry in found]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_JSON.parent)
    parser.add_argument("--archive-receipt", type=Path, default=ARCHIVE_AUDIT_JSON)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if any(path == output_dir or path in output_dir.parents for path in (DATA_V2, DATA_V3, V4.parent.parent)):
        parser.error("Reports must be written outside the frozen datasets and teacher materials")
    report_json, report_md = output_dir / REPORT_JSON.name, output_dir / REPORT_MD.name
    archive_receipt = args.archive_receipt.resolve()
    freeze_path = DATA_V2 / "configs" / "freeze.json"
    freeze_raw = freeze_path.read_bytes()
    freeze = json.loads(freeze_raw)
    current_freeze_sha = hashlib.sha256(freeze_raw).hexdigest()
    archive_raw = archive_receipt.read_bytes()
    archive_audit = json.loads(archive_raw)
    scene_index = read_csv(DATA_V3 / "scene_index.csv")
    split_rows = read_csv(DATA_V2 / "configs" / "split_manifest.csv")
    hash_rows = read_csv(DATA_V3 / "configs" / "file_hashes.csv")

    index_ids = [row["opaque_id"] for row in scene_index]
    source_ids = [row["source_scene_id"] for row in scene_index]
    split_ids = [row["scene_id"] for row in split_rows]
    hash_paths = [row["path"] for row in hash_rows]
    public_names = {path.name.removesuffix(".jsonl") for path in (DATA_V3 / "solver_input").glob("*.jsonl")}
    truth_names = {path.name.removesuffix(".npz") for path in (DATA_V3 / "secret_truth").glob("*.npz")}
    index_name_set = set(index_ids)
    source_name_set = set(source_ids)
    split_name_set = set(split_ids)

    hash_missing: list[str] = []
    hash_size_mismatch: list[str] = []
    hash_bad_rows: list[str] = []
    hash_roles: Counter[tuple[str, str]] = Counter()
    hash_kind_counts: Counter[str] = Counter()
    for row in hash_rows:
        opaque_id, kind, path_str = (row[key] for key in ("opaque_id", "kind", "path"))
        hash_kind_counts[kind] += 1
        if (kind not in SUFFIX_BY_KIND or opaque_id not in index_name_set
                or not re.fullmatch(r"[0-9a-f]{16}", opaque_id)
                or path_str != f"{kind}/{opaque_id}{SUFFIX_BY_KIND[kind]}"
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or not re.fullmatch(r"[1-9][0-9]*", row["bytes"])):
            hash_bad_rows.append(path_str)
            continue
        hash_roles[opaque_id, kind] += 1
        candidate = DATA_V3 / path_str
        if not candidate.is_file() or candidate.is_symlink():
            hash_missing.append(path_str)
        elif candidate.stat().st_size != int(row["bytes"]):
            hash_size_mismatch.append(path_str)

    split_counts = Counter(row["split"] for row in split_rows)
    family_counts = Counter(row["scene_family"] for row in split_rows)
    parent_splits: dict[str, set[str]] = defaultdict(set)
    for row in split_rows:
        parent_splits[row["parent_scene_id"]].add(row["split"])
    parents_across_splits = sum(len(splits) != 1 for splits in parent_splits.values())
    split_configs = {row["scene_id"]: row["config_id"] for row in split_rows}

    expected_v2_generator_files = [
        ROOT / "proto" / "scenegen.py",
        ROOT / "proto" / "certifier.py",
        ROOT / "proto" / "export_v3_split.py",
    ]
    frozen_source_inventory = freeze["source_sha256"]
    frozen_label_repair_inventory = freeze["label_repair_sha256"]

    solver_sources = [
        SOLVER / "dualstar" / "io" / "v3_reader.py",
        SOLVER / "dualstar" / "schema.py",
        SOLVER / "dualstar" / "geometry" / "essential.py",
        SOLVER / "dualstar" / "geometry" / "objective.py",
        SOLVER / "dualstar" / "geometry" / "refinement.py",
        SOLVER / "dualstar" / "baselines" / "g0.py",
        SOLVER / "dualstar" / "search" / "assignment.py",
        SOLVER / "dualstar" / "search" / "b0.py",
        SOLVER / "dualstar" / "search" / "b1.py",
    ]
    v4_sources = [
        V4 / "src" / "design.py",
        V4 / "src" / "generate.py",
        V4 / "src" / "orbit_core.py",
        V4 / "src" / "legacy_geometry.py",
        V4 / "src" / "validate.py",
    ]
    required_docs = [
        DATA_V2 / "README.md",
        DATA_V2 / "DATASHEET.md",
        DATA_V2 / "configs" / "scenario_catalog.yaml",
        DATA_V2 / "configs" / "split_manifest.csv",
        DATA_V2 / "schema" / "sample.schema.json",
        DATA_V2 / "schema" / "label.schema.json",
        DATA_V3 / "README.md",
        V4 / "docs" / "数据卡与论文记录.md",
        V4 / "docs" / "模型方程与参数来源.md",
        V4 / "docs" / "真值字段与坐标约定.md",
        V4 / "configs" / "manifest.json",
        V4 / "configs" / "schema.json",
        V4 / "configs" / "splits.json",
    ]

    manifest_path = V4 / "configs" / "manifest.json"
    v4_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    v4_sequences = v4_manifest.get("sequences", [])
    v4_family_count = len({entry.get("family_id") for entry in v4_sequences})
    v4_profile_count = len({entry.get("profile_index") for entry in v4_sequences})

    v2_readme = (DATA_V2 / "README.md").read_text(encoding="utf-8")
    v3_readme = (DATA_V3 / "README.md").read_text(encoding="utf-8")
    freeze_text = freeze_raw.decode("utf-8")
    v2_generation_commands = sorted(set(re.findall(r"proto/[A-Za-z0-9_./-]+\.py", v2_readme)))
    reader_ast = ast.parse(solver_sources[0].read_text(encoding="utf-8"))
    key_constants = [
        ast.literal_eval(node.value.args[0]) for node in reader_ast.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "SCENE_KEYS"
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "frozenset" and len(node.value.args) == 1
    ]
    input_contract = {
        "scene_keys_from_v3_readme": list(PUBLIC_FIELDS),
        "scene_keys_enforced_by_current_reader": key_constants == [set(PUBLIC_FIELDS)],
        "secret_truth_split_documented": "secret_truth" in v3_readme,
        "independent_tracklet_permutation_documented": "随机置换" in v3_readme,
        "v3_schema_versions_documented": [
            version for version in ("v3.0", "v3.1", "v3.2") if version in v3_readme
        ],
    }

    archive_expected_entries = len(frozen_source_inventory) + len(frozen_label_repair_inventory)
    archive_checks, archive_matches = check_archive_receipt(archive_audit, freeze, freeze_path, current_freeze_sha)
    artifact_paths = {
        path: ROOT / path if path.startswith("dataset_v3/") else DATA_V2 / path for path in (
            "splits/split_manifest.csv", "configs/scenario_catalog.yaml", "schema/sample.schema.json",
            "schema/label.schema.json", "dataset_v3/scene_index.csv", "dataset_v3/configs/file_hashes.csv",
            "dataset_v3/README.md", "dataset_v3/solver_input/_meta.json",
        )
    }
    metadata_digests = {path: sha256_file(file) for path, file in artifact_paths.items()}
    metadata_digests["configs/split_manifest.csv"] = sha256_file(DATA_V2 / "configs" / "split_manifest.csv")
    metadata_mismatches = [
        path for path, digest in metadata_digests.items()
        if digest != freeze["artifact_sha256"].get("splits/split_manifest.csv" if path == "configs/split_manifest.csv" else path)
    ]
    checks = {
        **archive_checks,
        "frozen_metadata_hashes_match": not metadata_mismatches,
        "scene_index_matches_documented_total": (
            len(scene_index) == len(split_rows) == freeze.get("scenes") == len(index_ids)
        ),
        "scene_and_split_ids_are_unique_and_joined": (
            len(index_ids) == len(index_name_set)
            and len(source_ids) == len(source_name_set)
            and len(split_ids) == len(split_name_set)
            and source_name_set == split_name_set
            and all(split_configs.get(row["source_scene_id"]) == row["source_config_id"] for row in scene_index)
        ),
        "parent_ids_do_not_cross_splits": "" not in parent_splits and not parents_across_splits,
        "public_truth_names_match_scene_index": (
            index_name_set == public_names == truth_names
        ),
        "file_hash_manifest_metadata_is_complete": (
            len(hash_rows) == len(set(hash_paths)) == len(hash_roles) == 2 * len(index_ids)
            and not hash_bad_rows
            and not hash_missing
            and not hash_size_mismatch
        ),
        "toy_design_dependencies_present": (
            all(path.is_file() for path in required_docs + solver_sources)
            and input_contract["scene_keys_enforced_by_current_reader"]
            and input_contract["secret_truth_split_documented"]
            and input_contract["independent_tracklet_permutation_documented"]
        ),
    }
    validation_errors = [name for name, passed in checks.items() if not passed]
    audit_status = "PASS_METADATA_AUDIT" if not validation_errors else "FAIL_METADATA_AUDIT"
    source_paths_present = {str(path.relative_to(ROOT)): path.is_file() for path in expected_v2_generator_files}
    source_status = (
        "UNVERIFIED_RECEIPT" if not all(archive_checks.values()) else
        "SOURCE_EVIDENCE_REVIEW_REQUIRED" if archive_matches or any(source_paths_present.values()) else
        "BLOCKED_ORIGINAL_GENERATOR_SOURCE_NOT_AVAILABLE"
    )

    report = {
        "audit_date": "2026-11-25",
        "audit_type": "read-only readiness, metadata and source-text inspection",
        "audit_status": audit_status,
        "audit_validation": {
            "checks": checks,
            "errors": validation_errors,
            "archive_audit_receipt": str(archive_receipt.relative_to(ROOT) if archive_receipt.is_relative_to(ROOT) else archive_receipt),
            "archive_audit_receipt_sha256": hashlib.sha256(archive_raw).hexdigest(),
            "frozen_metadata_sha256": metadata_digests,
            "frozen_metadata_mismatches": metadata_mismatches,
        },
        "workspace": str(ROOT),
        "project_goal_context": {
            "primary_problem": "unknown-correspondence geometry for two monocular bearing-track sets",
            "paper_scope": "synchronous short window, approximately fixed relative pose, full sharing, N=5-8 and K=2-3",
            "dataset_v2_v3_relationship": "v3 is the isolated solver/evaluator export of v2, not a new independent dataset",
            "image_dataset_v4_relationship": "separate teacher-provided synthetic image resource",
        },
        "data_access_boundary": {
            "opened_scene_npz_payloads": False,
            "parsed_per_scene_solver_observations": False,
            "opened_secret_truth_payloads": False,
            "executed_historical_or_v4_generator": False,
            "executed_solver_or_evaluator": False,
            "writes_to_existing_datasets": False,
            "hashes_recomputed_for_scene_payloads": False,
            "archive_bytes_rescanned": False,
        },
        "historical_v3_inventory": {
            "v2_dataset_version": freeze.get("dataset_version"),
            "v3_dataset_version": freeze.get("v3_version"),
            "freeze_file_sha256": current_freeze_sha,
            "freeze_seed0": freeze.get("generator_seed0"),
            "freeze_rng_derivation": freeze.get("rng_derivation"),
            "documented_total_scenes": freeze.get("scenes"),
            "scene_index_rows": len(scene_index),
            "v2_split_rows": len(split_rows),
            "parent_ids_crossing_splits": parents_across_splits,
            "split_counts_from_manifest": dict(sorted(split_counts.items())),
            "scene_family_counts_from_manifest": dict(sorted(family_counts.items())),
            "scene_index_duplicate_opaque_ids": len(index_ids) - len(index_name_set),
            "scene_index_duplicate_source_ids": len(source_ids) - len(source_name_set),
            "split_duplicate_scene_ids": len(split_ids) - len(split_name_set),
            "v3_index_to_v2_split_missing": sorted(source_name_set - split_name_set)[:20],
            "v3_index_to_v2_split_extra": sorted(split_name_set - source_name_set)[:20],
            "solver_input_file_count_including_meta": len(list((DATA_V3 / "solver_input").iterdir())),
            "solver_input_scene_file_count": len(public_names),
            "secret_truth_file_count_by_name_only": len(truth_names),
            "scene_index_to_solver_input_name_missing_count": len(index_name_set - public_names),
            "scene_index_to_solver_input_name_missing_examples": sorted(index_name_set - public_names)[:20],
            "solver_input_name_without_scene_index_count": len(public_names - index_name_set),
            "solver_input_name_without_scene_index_examples": sorted(public_names - index_name_set)[:20],
            "scene_index_to_secret_truth_name_missing_by_name_only_count": len(index_name_set - truth_names),
            "scene_index_to_secret_truth_name_missing_by_name_only_examples": sorted(index_name_set - truth_names)[:20],
            "secret_truth_name_without_scene_index_by_name_only_count": len(truth_names - index_name_set),
            "secret_truth_name_without_scene_index_by_name_only_examples": sorted(truth_names - index_name_set)[:20],
            "file_hash_manifest_rows": len(hash_rows),
            "malformed_file_hash_manifest_rows": len(hash_bad_rows),
            "file_hash_manifest_kind_counts": dict(sorted(hash_kind_counts.items())),
            "listed_files_missing_by_metadata_count": len(hash_missing),
            "listed_files_missing_by_metadata_examples": hash_missing[:30],
            "listed_file_size_mismatch_count": len(hash_size_mismatch),
            "listed_file_size_mismatch_examples": hash_size_mismatch[:30],
            "scene_hashes_recomputed": False,
        },
        "historical_source_availability": {
            "freeze_source_entry_count": len(frozen_source_inventory),
            "freeze_label_repair_entry_count": len(frozen_label_repair_inventory),
            "freeze_total_source_and_repair_entry_count": archive_expected_entries,
            "expected_original_generator_paths": source_paths_present,
            "reproduction_commands_referenced_by_v2_readme": v2_generation_commands,
            "archive_sha_match_count_from_prior_audit": len(archive_matches) if all(archive_checks.values()) else None,
            "archive_audit_receipt": {
                "archive_member_count": archive_audit["archive_member_count"],
                "regular_member_count": archive_audit["regular_member_count"],
                "candidate_member_count": archive_audit["candidate_member_count"],
                "read_only_no_extraction_no_code_execution": archive_audit[
                    "read_only_no_extraction_no_code_execution"
                ],
                "freeze_sha256_matches_current": checks["freeze_sha_matches_archive_audit"],
            },
            "exact_original_v3_generation_replay_status": source_status,
        },
        "new_independent_version_inputs": {
            "v2_readme_present": (DATA_V2 / "README.md").is_file(),
            "v2_datasheet_present": (DATA_V2 / "DATASHEET.md").is_file(),
            "scenario_catalog_present": (DATA_V2 / "configs" / "scenario_catalog.yaml").is_file(),
            "split_manifest_present": (DATA_V2 / "configs" / "split_manifest.csv").is_file(),
            "sample_schema_present": (DATA_V2 / "schema" / "sample.schema.json").is_file(),
            "label_schema_present": (DATA_V2 / "schema" / "label.schema.json").is_file(),
            "v3_public_contract": input_contract,
            "project_scope_configs_present": sorted(
                path.name for path in (ROOT / "configs").glob("v3_*.yaml")
            ),
            "solver_source_functions": source_functions(solver_sources),
            "required_design_and_model_docs_present": {
                str(path.relative_to(ROOT)): path.is_file() for path in required_docs
            },
            "v4_source_functions_static_inventory": source_functions(v4_sources),
            "v4_dataset_manifest": {
                "version": v4_manifest.get("version"),
                "sequence_count": len(v4_sequences),
                "family_count": v4_family_count,
                "profile_count": v4_profile_count,
                "release_inventory_present": (V4 / "reports" / "release_inventory.json").is_file(),
                "model_equations_doc_present": (V4 / "docs" / "模型方程与参数来源.md").is_file(),
                "coordinate_convention_doc_present": (V4 / "docs" / "真值字段与坐标约定.md").is_file(),
                "image_model_is_directly_equivalent_to_v2_bearing_scene_generator": False,
            },
            "existing_model_evidence": {
                "v2_readme_has_reproduction_section": "## 复现" in v2_readme,
                "v2_readme_has_generation_lineage": "generator_seed0" in freeze_text and "rng_derivation" in freeze_text,
                "v2_readme_has_physical_and_measurement_spec": any(
                    marker in v2_readme for marker in ("本质矩阵", "bearing", "noise", "噪声", "轨迹")
                ),
                "v3_schema_contract_is_usable_for_solver_input": input_contract["scene_keys_enforced_by_current_reader"],
                "v4_orbit_and_image_model_docs_present": all(
                    (V4 / "docs" / name).is_file()
                    for name in ("数据卡与论文记录.md", "模型方程与参数来源.md", "真值字段与坐标约定.md")
                ),
            },
        },
        "readiness_decision": {
            "continue_v4_local_tuning": False,
            "recover_exact_v3_v2_generated_dataset": False,
            "create_new_version_under_separate_root_and_manifest": not validation_errors,
            "independent_geometry_rebuild_readiness": (
                "CONDITIONAL_READY_FOR_DESIGN_AND_TOY_GENERATOR" if not validation_errors else "HOLD_FOR_METADATA_REVIEW"
            ),
            "conditions": [
                "Treat v2/v3 documentation and schemas as design evidence, not as proof that the historical generator has been reproduced.",
                "Define a new geometry-only generator and an independent seed/family registry before creating study samples.",
                "Keep algorithm input and evaluator truth separate, with opaque identities and independent tracklet permutations.",
                "Validate geometry, noise, timestamps, identity mapping, and deterministic replay against independently written checks.",
                "Do not merge the new version's metrics with historical v2/v3 results or the separate v4 image dataset.",
                "Do not open the frozen test split to tune parameters or claim an independent holdout from old v3.",
            ],
            "next_step": "Specify v3_rebuild_v1 scope, data model, seed lineage, split plan and toy invariants, then implement only the generator smoke prototype before full generation.",
        },
    }

    index = report["historical_v3_inventory"]
    sources = report["historical_source_availability"]
    readiness = report["readiness_decision"]
    source_statement = (
        "旧 v2/v3 生成器的冻结源码在当前本地材料中没有恢复；新工作不能称为旧数据的精确复现。"
        if source_status == "BLOCKED_ORIGINAL_GENERATOR_SOURCE_NOT_AVAILABLE" else
        "旧生成链的可用性仍待核对本地入口／归档回执及源文件，不能声称已经复现。"
    )
    md = [
        "# v3 独立重建就绪度审计",
        "",
        "> 审计日期：2026-11-25。此审计只检查清单、schema、配置和源码文本，不读取逐景观测或真值数组，也不执行旧生成器、求解器或评测器。",
        "",
        f"**机器交叉校验：{audit_status}；通过 {sum(checks.values())}/{len(checks)} 项。**",
        "",
        "## 审计结论",
        "",
        source_statement,
        (
            "现有资料足以进入新版本的设计及人工 toy，仅此而已。新版本须独立命名、独立登记、独立统计。"
            if not validation_errors else f"元数据门禁失败，暂停推进：{', '.join(validation_errors)}。"
        ),
        "",
        f"`dataset_v3` 目录有 {index['scene_index_rows']:,} 个场景索引行；v2 split manifest 有 {index['v2_split_rows']:,} 行。两边重复项分别为 opaque ID {index['scene_index_duplicate_opaque_ids']}、源场景 ID {index['scene_index_duplicate_source_ids']}、split 场景 ID {index['split_duplicate_scene_ids']}。源场景与 split 的缺项、多项分别为 {len(index['v3_index_to_v2_split_missing'])}、{len(index['v3_index_to_v2_split_extra'])}。公开输入、truth 文件名、索引和逐文件哈希表的数量及文件大小仅按元数据核对。",
        "",
        "## 对项目主线的判断",
        "",
        "项目背景把自建 v2/v3 定义为几何关联主线，把教师 v4 定义为另一套图像资源。v3 是 v2 的隔离导出，不能作为独立新增数据。最近的 v4 局部调参已收口，后续应转回几何研究。v2 冻结文件记录了 seed0 和逐格/逐场景随机数派生规则，但只有 seed 规则而没有生成器，不能重现旧样本字节或证明旧历史样本的生成接触链。",
        "",
        "现有求解器包含严格 v3 公共输入 reader、essential geometry、本项目目标函数、位姿精化、指派搜索和相应测试。dataset_v2 的 schema、scenario catalog、split manifest 与数据说明仍可作为设计约束。教师 v4 提供单独的轨道传播、投影、成像方程和可追溯 manifest，可借鉴物理建模及工程验证方式，但其原始模型是图像模拟，不能直接等同于几何-only v3 生成器。",
        "",
        "## 只读核查结果",
        "",
        f"- 冻结数据版本为 {index['v2_dataset_version']}，公开隔离版本为 {index['v3_dataset_version']}，冻结登记场景数为 {index['documented_total_scenes']:,}。",
        f"- split 计数为 `{json.dumps(index['split_counts_from_manifest'], ensure_ascii=False)}`，设计族计数共 {sum(index['scene_family_counts_from_manifest'].values()):,}。",
        f"- v3 逐文件哈希清单有 {index['file_hash_manifest_rows']:,} 行，其中 {json.dumps(index['file_hash_manifest_kind_counts'], ensure_ascii=False)}。本审计只比较存在性和字节数，未重算场景哈希。缺失文件 {index['listed_files_missing_by_metadata_count']}，字节数不符 {index['listed_file_size_mismatch_count']}。",
        f"- 只读元数据的 {len(metadata_digests)} 个 SHA-256（含 split 镜像）已与冻结登记对照；不符 {len(metadata_mismatches)}，按 split 清单重查父 ID 跨划分 {parents_across_splits}。未重算旧主层或 calibration 资格名册。",
        f"- 历史生成入口存在性：`{json.dumps(sources['expected_original_generator_paths'], ensure_ascii=False)}`。绑定原归档回执后，冻结源码及修复条目匹配：{sources['archive_sha_match_count_from_prior_audit'] if sources['archive_sha_match_count_from_prior_audit'] is not None else '未核实'}/{archive_expected_entries}；未重扫归档。",
        f"- v3 行级公开字段为 `{', '.join(input_contract['scene_keys_from_v3_readme'])}`；当前 reader 静态声明了对应 key-set 检查。文档列出版本 {', '.join(input_contract['v3_schema_versions_documented'])}。",
        f"- v4 manifest 记载 {report['new_independent_version_inputs']['v4_dataset_manifest']['sequence_count']} 序列、{v4_family_count} 个族、{v4_profile_count} 种 profile。其生成源码和模型文档存在，但属于独立图像数据资源。",
        "- 本次未读取 NPZ 的字段或数组值，未执行项目 Python 代码，未改变 dataset_v2 或 dataset_v3。",
        "",
        "## 方案复核与修正",
        "",
        "原方案中‘先审计独立重建就绪度，再决定重建范围’的顺序仍然合适。需要收紧措辞的是‘恢复或重建’：精确恢复旧 v3 原生成链目前没有依据，执行方向应明确为建立全新版本。此前的 17,200 条旧记录仍沿用既有 `unknown` 接触状态。这一状态和用户已经确认的导师交付及组内使用授权分别记录，不相互推导。",
        "",
        "几何重建不是立即扩展全量 17,200 场景。下一步先冻结新版本的任务范围、场景族、seed/family 谱系、输入/真值 schema、数据划分和独立验证规则，再实现一个很小的确定性 toy generator，验证视线投影、噪声、时间戳、随机置换、父场景隔离与复播。toy 门通过后再决定主批规模并生成新数据。",
        "",
        "## 下一步",
        "",
        f"**{readiness['next_step']}**" if not validation_errors else "**先排查未通过的只读核查项。**",
        "",
        "审计产物：`reports/v3_rebuild_readiness_20261125.json`、`reports/v3独立重建就绪度审计_20261125.md`。",
        "",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, contents in (
        (report_json, json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
        (report_md, "\n".join(md)),
    ):
        pending = path.with_name(f".{path.name}.tmp")
        pending.write_text(contents, encoding="utf-8")
        pending.replace(path)
    print(json.dumps({
        "status": audit_status,
        "scene_index_rows": index["scene_index_rows"],
        "split_rows": index["v2_split_rows"],
        "hash_manifest_rows": index["file_hash_manifest_rows"],
        "missing_files": len(hash_missing),
        "size_mismatches": len(hash_size_mismatch),
        "frozen_source_entries": len(frozen_source_inventory) + len(frozen_label_repair_inventory),
        "exact_old_generator_replay": sources["exact_original_v3_generation_replay_status"],
        "readiness": readiness["independent_geometry_rebuild_readiness"],
        "validation_errors": validation_errors,
        "json_report": str(report_json),
        "markdown_report": str(report_md),
    }, ensure_ascii=False, indent=2))
    if validation_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
