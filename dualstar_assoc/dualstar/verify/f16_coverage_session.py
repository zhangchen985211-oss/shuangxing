"""Use the independent checks at the artificial F16 coverage entry point."""

from pathlib import Path

from dualstar.baselines.f16_coverage import _run_coverage_session
from dualstar.evaluation.f16_coverage_replay import verify_checkpoint, verify_partition


def _checked_checkpoint(output: Path, contract: dict) -> dict:
    state, _ = verify_checkpoint(output, expected_contract=contract)
    return state


def _checked_partition(ledger: dict, contract: dict) -> tuple[dict, dict | None]:
    return verify_partition(ledger, expected_contract=contract)


def run_coverage_session(output: Path, **options) -> dict:
    """Advance an artificial ledger with mandatory replay on resume and publication."""
    return _run_coverage_session(output, check_checkpoint=_checked_checkpoint,
                                 check_partition=_checked_partition, **options)
