"""User-label-free worker for the four-arm v4 development comparison."""

import math
import time

from dualstar.baselines import g0_v4_static_pose_dev as static
from dualstar.baselines import g0_v4_uniform_refit as uniform
import v4_fresh_dev_arm_worker as base

ARMS = ('C', 'S', 'U', 'SU')
METHOD = 'g0-v4-static-pose-uniform-local-refit-dev-v1'
_job, _solve = base.job_config, base.solve_arm


def combined_configuration():
    u, s = uniform.configuration(), static.configuration()
    return {**u, **s, 'method': METHOD, 'baseline_method': s['method']}


def job_config(arm):
    config = _job('C')
    if arm != 'C':
        solver = {'S': static.configuration, 'U': uniform.configuration, 'SU': combined_configuration}[arm]
        config.update(arm=arm, solver=solver())
    return config


def combined_solve(batch, *, deadline=None):
    """Apply the unchanged U allocation to the unchanged S shortlist and fits."""
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Expected a finite monotonic deadline')
    start = time.monotonic()
    stop = start + uniform.g0.BUDGET_S if deadline is None else min(start + uniform.g0.BUDGET_S, deadline)
    baseline = static.solve(batch, deadline=stop)
    refit_start = time.monotonic()
    diag = baseline['diagnostics']
    original, beam = diag['candidates'], diag['ranked_beam']
    extra = {'state': 'baseline_timeout' if diag['timed_out'] else 'no_baseline_pose',
             'baseline_candidates': original, 'baseline_solver_s': refit_start - start,
             'per_mapping': [], 'expected_starts': len(beam) * uniform.STARTS_PER_MAPPING}
    expanded = []
    if not diag['timed_out'] and original:
        try:
            expanded = uniform._expand(batch, beam, original, stop, extra)
            extra['state'] = 'complete'
        except uniform.g0.DeadlineExceeded:
            extra['state'] = 'deadline_exceeded'
    extra.update(extra_refinement_attempts=sum(row['starts'] for row in extra['per_mapping']),
                 extra_refinement_errors=sum(row['errors'] for row in extra['per_mapping']),
                 refit_s=time.monotonic() - refit_start)
    timed_out = extra['state'] in ('baseline_timeout', 'deadline_exceeded')
    best = expanded[0] if expanded else {}
    phase = (diag['last_phase'] if extra['state'] == 'baseline_timeout' else
             'uniform_refit' if extra['state'] == 'deadline_exceeded' else 'complete')
    return {**baseline, 'method': METHOD, 'state': 'candidate_only' if best else 'undetermined',
            'reason_codes': (['SOLVER_TIMEOUT'] if timed_out else []) + ([] if best else ['NO_FEASIBLE_CANDIDATE']),
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, best.get('mapping_columns', ()))],
            'J': best.get('J'), 'q': best.get('q'), 'pose': best.get('pose'),
            'top2_gap': expanded[1]['J'] - best['J'] if len(expanded) > 1 else None,
            'elapsed_s': time.monotonic() - start,
            'diagnostics': {**diag, 'timed_out': timed_out, 'last_phase': phase, 'candidates': expanded,
                            'feasible_mappings': len(expanded), 'uniform_refit': extra}}


def solve_arm(arm, batch, tracking, camera, deadline):
    if arm == 'C':
        return _solve(arm, batch, tracking, camera, deadline)
    solve = {'S': static.solve, 'U': uniform.solve, 'SU': combined_solve}[arm]
    return solve(batch, deadline=deadline), None


if __name__ == '__main__':
    base.job_config, base.solve_arm = job_config, solve_arm
    base.main()
