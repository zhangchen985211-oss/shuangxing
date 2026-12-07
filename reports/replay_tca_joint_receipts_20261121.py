"""Recheck the two frozen TCA receipt sets in clean trees; never solve or score."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
STAGES = (("coverage", "verify_receipts"), ("dev", "verify"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Not a repository-relative file: {name!r}")
    return path


def copy_file(source: Path, target: Path, sha256: str | None = None) -> None:
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"Expected a regular archived file: {source}")
    if sha256 is not None and digest(source) != sha256:
        raise ValueError(f"Archived file digest mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError(f"Duplicate staged file: {target}")
    shutil.copyfile(source, target)


def replay(stage: str, action: str, clean: Path) -> dict:
    run_id = f"20261121_tca_joint_{stage}_v1"
    run_path = Path("runs") / run_id
    snapshot_path = Path("reports/reproducibility") / run_id
    registration_path = Path("reports") / f"{run_id}_registration.json"
    archive = ROOT / run_path
    snapshot = ROOT / snapshot_path
    registration_file = ROOT / registration_path
    registration_sha = digest(registration_file)
    copy_file(snapshot / "registration.json", clean / snapshot_path / "registration.json", registration_sha)
    copy_file(registration_file, clean / registration_path, registration_sha)
    reg = json.loads((clean / registration_path).read_text(encoding="utf-8"))
    if reg["run_id"] != run_id:
        raise ValueError(f"Wrong registration for {run_id}")

    for name, sha in reg["source_sha256"].items():
        rel = relative(name)
        copy_file(snapshot / rel, clean / rel, sha)
        if stage == "dev":  # The original dev verifier also checks the nested source snapshot.
            copy_file(snapshot / rel, clean / snapshot_path / rel, sha)

    # The dev run retained these already-used public inputs inside its run tree.
    # Recreate the verifier's registered paths using those copies, never the dataset root.
    public_copies = {}
    if stage == "dev":
        for row in reg["scenes"].values():
            rel = relative(row["path"])
            copy_file(archive / rel, clean / run_path / rel, row["input_sha256"])
            public_copies[row["prior_public_path"]] = archive / rel
    for name, sha in reg["input_sha256"].items():
        rel = relative(name)
        copy_file(public_copies.get(name, snapshot / rel), clean / rel, sha)

    stored = archive / "receipt_verification.json"
    saved = json.loads(stored.read_text(encoding="utf-8"))
    if saved["status"] != "PASS":
        raise ValueError(f"No passing recorded receipt verification for {run_id}")
    copy_file(archive / "audit.json", clean / run_path / "audit.json", saved["audit_sha256"])
    cases = archive / "cases"
    for path in sorted(cases.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in archived cases: {path}")
        if not path.is_dir():
            copy_file(path, clean / run_path / path.relative_to(archive))

    env = {**os.environ, "PYTHONPATH": str(clean / "dualstar_assoc"),
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, f"scripts/audit_tca_joint_{stage}.py", action],
                   cwd=clean, env=env, check=True, stdout=sys.stderr)
    actual = clean / run_path / "receipt_verification.json"
    if actual.read_bytes() != stored.read_bytes():
        raise ValueError(f"Restaged verification differs from its archived receipt: {run_id}")
    return {**saved, "run_id": run_id, "registration_sha256": registration_sha,
            "receipt_sha256": digest(actual), "source_files": len(reg["source_sha256"]),
            "registered_inputs": len(reg["input_sha256"])}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="tca-joint-receipts-") as directory:
        results = [replay(stage, action, Path(directory).resolve() / stage) for stage, action in STAGES]
    print(json.dumps({"status": "PASS", "scope": "receipt_recheck_only", "clean_trees": True,
                      "dataset_root_read": False, "python": sys.executable, "runs": results},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
