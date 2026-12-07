#!/usr/bin/env python3
"""Read-only audit of frozen v3 source files inside the supplied tar archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    stream = archive.extractfile(member)
    if stream is None:
        raise OSError(f"Cannot read regular tar member: {member.name}")

    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    expected: dict[str, set[str]] = {}
    for manifest_name in ("source_sha256", "label_repair_sha256"):
        for filename, digest in freeze[manifest_name].items():
            expected.setdefault(filename, set()).add(digest)

    matches: dict[str, list[dict[str, object]]] = {name: [] for name in expected}
    archive_member_count = 0
    regular_member_count = 0

    with tarfile.open(args.archive, mode="r:") as archive:
        for member in archive:
            archive_member_count += 1
            if not member.isfile():
                continue
            regular_member_count += 1
            filename = Path(member.name).name
            if filename not in expected:
                continue
            digest = sha256_member(archive, member)
            matches[filename].append(
                {
                    "archive_path": member.name,
                    "size_bytes": member.size,
                    "sha256": digest,
                    "matches_freeze": digest in expected[filename],
                }
            )

    result = {
        "archive": str(args.archive),
        "archive_size_bytes": args.archive.stat().st_size,
        "freeze_file": str(args.freeze),
        "freeze_sha256": hashlib.sha256(args.freeze.read_bytes()).hexdigest(),
        "source_entry_count": len(freeze["source_sha256"]),
        "label_repair_entry_count": len(freeze["label_repair_sha256"]),
        "archive_member_count": archive_member_count,
        "regular_member_count": regular_member_count,
        "candidate_member_count": sum(len(entries) for entries in matches.values()),
        "matched_frozen_entry_count": sum(
            any(entry["matches_freeze"] for entry in entries)
            for entries in matches.values()
        ),
        "entries": matches,
        "read_only_no_extraction_no_code_execution": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "entries"}, indent=2))


if __name__ == "__main__":
    main()
