"""Integrity helpers shared by the launcher and the independent evaluator."""

from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261119_v4_candidate_g0_v1"
REG = ROOT / "reports/20261119_v4_candidate_g0_v1_registration.json"
ADAPTER = ROOT / "runs/20261119_v4_tracklets_v1"
TRACKING = ROOT / "runs/20261119_v4_f0_tracking_v1"
ADAPTER_REG = ROOT / "reports/20261119_v4_tracklets_v1_registration.json"
TRACKING_REG = ROOT / "reports/20261119_v4_f0_tracking_v1_registration.json"
CONFIG = ROOT / "configs/v4_candidate_g0_v1.json"
PROTOCOL = ROOT / "docs/审查附件/eval_protocol.yaml"
DATASET = ROOT / "双星视觉目标匹配方案/交付/双星研究数据集_v4/data"
SYNTH = ROOT / "reports/v4_candidate_synthetic_validation_20261119.json"
LOCK_NAME = "predictions_frozen.json"
RECEIPT_FILES = ("raw_view.json", "job.json", "worker.log", "terminal.json", "payload/admission.json", "payload/prediction.json",
                 "payload/admission.pending", "payload/prediction.pending")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    require(path.is_file() and path.resolve() == path, f"Invalid artifact path: {path}")
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    def pairs(items):
        values = dict(items)
        require(len(values) == len(items), "Duplicate JSON keys")
        return values

    def parse_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=parse_constant)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def check_hashes(root, files):
    for rel, expected in files.items():
        p = Path(rel)
        require(not p.is_absolute() and ".." not in p.parts and digest(root / p) == expected, f"Artifact hash mismatch: {p}")


def verify_frozen(reg_path, run):
    """Verify the full allowlisted public snapshot before the caller opens truth."""
    reg = load(reg_path)
    roster = reg["roster"]
    require(len(roster) == len(set(roster)) and all(re.fullmatch(r"S[0-9]{4}", sid) for sid in roster), "Invalid roster")
    lock = load(run / LOCK_NAME)
    require(lock["registration_sha256"] == digest(reg_path) and lock["roster"] == roster
            and set(lock["scene_artifacts"]) == set(roster), "Prediction lock differs from registration")
    require(set(p.name for p in (run / "scenes").iterdir()) == set(roster), "Frozen scene directories differ from roster")
    check_hashes(ROOT, reg["artifact_sha256"])
    for sid in roster:
        scene = run / "scenes" / sid
        files = lock["scene_artifacts"][sid]
        require(set(RECEIPT_FILES[:4]) <= set(files) <= set(RECEIPT_FILES), "Incomplete or unexpected frozen artifacts")
        require({str(p.relative_to(scene)) for p in scene.rglob("*") if p.is_file() or p.is_symlink()} == set(files),
                "Unexpected artifacts in frozen scene directory")
        check_hashes(scene, files)
        require(files["raw_view.json"] == reg["inputs"][sid]["selected_raw_view_sha256"], "Selected view changed")
        term = load(scene / "terminal.json")
        require(term["status"] in ("complete", "worker_error", "worker_timeout"), "Invalid terminal state")
        if "payload/prediction.json" in files:
            require("payload/admission.json" in files and load(scene / "payload/admission.json")["decision"]["admitted"] is True,
                    "Prediction without admission")
            prediction = load(scene / "payload/prediction.json")
            require(prediction["confirmation_policy"] == "candidate_only"
                    and prediction["state"] in ("candidate_only", "undetermined"), "Invalid confirmed or unsupported output")
    return reg, lock
