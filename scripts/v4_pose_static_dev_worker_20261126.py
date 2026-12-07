"""Reuse the frozen F0 worker in the isolated C/S development job only."""

import v4_fresh_dev_arm_worker as base
from dualstar.baselines import g0_v4_static_pose_dev as static

_job = base.job_config
_solve = base.solve_arm


def job_config(arm):
    if arm not in ('C', 'S'):
        raise ValueError('Only C/S is registered')
    config = _job('C')
    if arm == 'S':
        config.update(arm='S', solver=static.configuration())
    return config


def solve_arm(arm, batch, tracking, camera, deadline):
    if arm == 'C':
        return _solve(arm, batch, tracking, camera, deadline)
    if arm == 'S':
        return static.solve(batch, deadline=deadline), None
    raise ValueError('Only C/S is registered')


if __name__ == '__main__':
    base.job_config, base.solve_arm = job_config, solve_arm
    base.main()
