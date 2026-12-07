"""Strict serialization, hashes, and run output helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    def reject_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)


def prepare_output(path: Path) -> Path:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_tasks(path: Path) -> list[str]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["opaque_id"]:
            raise ValueError("Solver task CSV must contain only opaque_id")
        rows = list(reader)
        if any(set(row) != {"opaque_id"} for row in rows):
            raise ValueError("Every task row must contain exactly one opaque_id")
        ids = [row["opaque_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Task IDs must be nonempty and unique")
    for value in ids:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError(f"Invalid task ID: {value!r}")
    return ids


def local_time() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def source_manifest() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*.py"))}
