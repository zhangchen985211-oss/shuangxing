"""Development-only UA/UAC/UAF workers for the infeasible-replay fallback trial."""

from copy import deepcopy
from unittest.mock import patch
import sys
import time

import v4_adaptive_trial_worker as adaptive_worker
from dualstar.baselines import g0_v4_adaptive_baseline_fallback as fallback
from v4_candidate_artifacts import require


affine = adaptive_worker.affine
adaptive = adaptive_worker.adaptive
ARMS = (*adaptive_worker.ARMS, "UAF")
ARM = "UAF"
METHOD = "g0-v4-affine-adaptive-continuation-baseline-fallback-v1"


def job_config(arm):
    require(arm in ARMS, "Unexpected fallback trial arm")
    if arm != "UAF":
        return adaptive_worker.job_config(arm)

    job = adaptive_worker.job_config("UAC")
    solver = fallback.configuration()
    solver.update(
        method=METHOD,
        baseline_method=adaptive_worker.affine.METHOD,
        affine_selection=adaptive_worker.affine.RULE,
        candidate_pool="affine_shortlist_then_uniform_refit_v1",
        baseline_deadline_policy="scene_start_plus_43_seconds_capped_by_outer_deadline",
        continuation_enabled=True,
    )
    job.update(arm="UAF", solver=solver)
    return job


def solve_fallback(batch, tracking, camera, deadline):
    started = time.monotonic()
    baseline_deadline = adaptive_worker._baseline_deadline(started, deadline)
    with adaptive_worker._record_original_starts():
        baseline = adaptive_worker.affine.solve_affine(
            batch, tracking, camera, baseline_deadline
        )
    result = adaptive_worker.adaptive.continue_result(
        baseline,
        batch,
        deadline=deadline,
        run_start=started,
        seed_input_hash=batch.input_hash,
    )
    result = fallback.retain_infeasible_replay_baselines(result, baseline, batch)
    # Preserve the exact rows that entered continuation for post-run auditing.
    # This is distinct from the affine module's internal refit provenance.
    result["diagnostics"]["continuation_baseline_candidates"] = deepcopy(
        baseline["diagnostics"]["candidates"]
    )
    result["method"] = METHOD
    diagnostics = result["diagnostics"]
    infeasible = sorted(
        tuple(trace["mapping_columns"])
        for trace in diagnostics["continuation_traces"]
        if trace.get("outcome") == "converged_infeasible"
    )
    diagnostics["continuation_infeasible_replay_mappings"] = [list(mapping) for mapping in infeasible]
    diagnostics["continuation_fallback_to_baseline"] = bool(
        diagnostics.get("continuation_fallback_mappings")
    )
    result["diagnostics"].update(
        adaptive_method=fallback.VERSION,
        baseline_deadline_offset_s=baseline_deadline - started,
        continuation_budget_s=adaptive_worker.adaptive.CONTINUATION_BUDGET_S,
    )
    return result, None


def solve_arm(arm, batch, tracking, camera, deadline):
    require(arm in ARMS, "Unknown fallback trial arm")
    if arm == "UAF":
        return solve_fallback(batch, tracking, camera, deadline)
    return adaptive_worker.solve_arm(arm, batch, tracking, camera, deadline)


def main():
    requested = sys.argv[-1]
    require(requested in ARMS, "Unknown fallback trial arm")
    full = adaptive_worker.affine.full
    allowed_arms = tuple(dict.fromkeys((*full.ARMS, *ARMS)))
    with patch.object(full, "ARMS", allowed_arms), \
            patch.object(full, "job_config", job_config), \
            patch.object(full.control, "solve_arm", lambda _arm, batch, tracking, camera, deadline:
                         solve_arm(requested, batch, tracking, camera, deadline)):
        full.main()


if __name__ == "__main__":
    main()
