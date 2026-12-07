"""Anonymous public worker for the v4 append development comparison."""

from dualstar.baselines import g0_v4_static_pose_append as append
from dualstar.baselines import g0_v4_uniform_refit as uniform
import v4_fresh_dev_arm_worker as base

ARMS = ('C', 'U', 'M')
_job, _solve = base.job_config, base.solve_arm
_SOLVERS = {'U': uniform, 'M': append}


def job_config(arm):
    config = _job('C')
    if arm != 'C':
        config.update(arm=arm, solver=_SOLVERS[arm].configuration())
    return config


def solve_arm(arm, batch, tracking, camera, deadline):
    if arm == 'C':
        return _solve(arm, batch, tracking, camera, deadline)
    return _SOLVERS[arm].solve(batch, deadline=deadline), None


if __name__ == '__main__':
    base.job_config, base.solve_arm = job_config, solve_arm
    base.main()
