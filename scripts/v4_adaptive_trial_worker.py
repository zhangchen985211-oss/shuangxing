"""Development-only UA versus adaptive-UA worker.

Both arms use the same affine-UA front end and the same 43-second baseline
deadline.  UAC then spends only the remaining continuation budget on replaying
incomplete local fits.
"""

from contextlib import contextmanager
from unittest.mock import patch
import sys
import time

import v4_affine_trial_worker as affine
from dualstar.baselines import g0_v4 as g0
from dualstar.baselines import g0_v4_adaptive_continuation as adaptive
from v4_candidate_artifacts import require


ARMS = ("UA", "UAC")
ARM = "UAC"
METHOD = "g0-v4-affine-adaptive-continuation-v4"


def job_config(arm):
    require(arm in ARMS, "Unexpected adaptive continuation arm")
    if arm == "UA":
        job = affine.job_config("UA")
        solver = dict(job["solver"])
        solver.update(
            baseline_budget_s=adaptive.BASELINE_BUDGET_S,
            continuation_enabled=False,
            baseline_deadline_policy="scene_start_plus_43_seconds_capped_by_outer_deadline",
        )
        job.update(arm="UA", solver=solver)
        return job
    job = affine.job_config("UA")
    solver = adaptive.configuration()
    solver.update(
        method=METHOD,
        baseline_method=affine.METHOD,
        affine_selection=affine.RULE,
        candidate_pool="affine_shortlist_then_uniform_refit_v1",
        baseline_deadline_policy="scene_start_plus_43_seconds_capped_by_outer_deadline",
        continuation_enabled=True,
    )
    job.update(arm="UAC", solver=solver)
    return job


def _baseline_deadline(started, deadline):
    return min(float(deadline), started + adaptive.BASELINE_BUDGET_S)


def _pose_provenance(rotation, translation):
    return {"R": rotation.tolist(), "t": translation.tolist()}


@contextmanager
def _record_original_starts():
    """Attach the exact local chart origin without changing any numerical step."""
    original_pose_row = g0._pose_row
    original_refine = g0._refine

    def pose_row(rotation, translation, value, depth, source, *, nfev=0, success=True):
        row = original_pose_row(rotation, translation, value, depth, source, nfev=nfev, success=success)
        row["continuation_start_pose"] = _pose_provenance(rotation, translation)
        return row

    def refine(rotation, translation, observations, source, stop):
        row = original_refine(rotation, translation, observations, source, stop)
        if row is not None:
            row["continuation_start_pose"] = _pose_provenance(rotation, translation)
        return row

    with patch.object(g0, "_pose_row", pose_row), patch.object(g0, "_refine", refine):
        yield


def solve_baseline(batch, tracking, camera, deadline):
    started = time.monotonic()
    baseline_deadline = _baseline_deadline(started, deadline)
    with _record_original_starts():
        result = affine.solve_affine(batch, tracking, camera, baseline_deadline)
    result.setdefault("diagnostics", {})["baseline_deadline_offset_s"] = baseline_deadline - started
    return result, None


def solve_adaptive(batch, tracking, camera, deadline):
    started = time.monotonic()
    baseline_deadline = _baseline_deadline(started, deadline)
    with _record_original_starts():
        baseline = affine.solve_affine(batch, tracking, camera, baseline_deadline)
    result = adaptive.continue_result(
        baseline,
        batch,
        deadline=deadline,
        run_start=started,
        seed_input_hash=batch.input_hash,
    )
    result["method"] = METHOD
    result["diagnostics"].update(
        adaptive_method=adaptive.METHOD,
        baseline_deadline_offset_s=baseline_deadline - started,
        continuation_budget_s=adaptive.CONTINUATION_BUDGET_S,
    )
    return result, None


def solve_arm(arm, batch, tracking, camera, deadline):
    require(arm in ARMS, "Unknown adaptive continuation arm")
    return solve_baseline(batch, tracking, camera, deadline) if arm == "UA" else solve_adaptive(
        batch, tracking, camera, deadline
    )


def main():
    requested = sys.argv[-1]
    require(requested in ARMS, "Unknown adaptive continuation arm")
    full = affine.full
    # Retain the frozen arms and add these adapters: the original job builder
    # validates UF, while the full-window solve wrapper validates UA/UAC.
    allowed_arms = tuple(dict.fromkeys((*full.ARMS, *ARMS)))
    with patch.object(full, "ARMS", allowed_arms), \
            patch.object(full, "job_config", job_config), \
            patch.object(full.control, "solve_arm", lambda _arm, batch, tracking, camera, deadline:
                         solve_arm(requested, batch, tracking, camera, deadline)):
        full.main()


if __name__ == "__main__":
    main()
