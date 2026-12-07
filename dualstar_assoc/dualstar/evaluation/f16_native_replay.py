"""Versioned replay entry point for native and historical F16 artifacts."""

from dualstar.evaluation.f16_native_epoch_replay import replay_native_epoch_artifact
from dualstar.evaluation.f16_native_legacy_replay import replay_legacy, replay_legacy_artifact
from dualstar.f16_native_contract import METHOD_ID, NATIVE_METHOD_ID, NativeEpochCase


def replay_native(case: NativeEpochCase, evidence: dict) -> dict:
    if not isinstance(case, NativeEpochCase):
        raise TypeError("Expected a first-epoch F16 case")
    method = evidence.get("contract", {}).get("method") if isinstance(evidence, dict) else None
    if method == NATIVE_METHOD_ID:
        return replay_native_epoch_artifact(case, {"evidence": evidence, "summary": evidence["summary"]})
    if method == METHOD_ID:
        return replay_legacy(case, evidence)
    raise ValueError("Unknown F16 native artifact method")


def replay_native_artifact(case: NativeEpochCase, artifact: dict) -> dict:
    if not isinstance(case, NativeEpochCase):
        raise TypeError("Expected a first-epoch F16 case")
    method = artifact.get("evidence", {}).get("contract", {}).get("method") if isinstance(artifact, dict) else None
    if method == NATIVE_METHOD_ID:
        return replay_native_epoch_artifact(case, artifact)
    if method == METHOD_ID:
        return replay_legacy_artifact(case, artifact)
    raise ValueError("Unknown F16 native artifact method")
