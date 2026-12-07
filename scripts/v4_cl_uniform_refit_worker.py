"""Run the frozen C front end with either the original or uniform-refit fit."""

import v4_fresh_dev_arm_worker as base
from dualstar.baselines import g0_v4_uniform_refit as uniform

_base_job_config = base.job_config
_base_solve_arm = base.solve_arm
ARMS = ("C", "U")


def job_config(arm):
    if arm not in ARMS:
        raise ValueError("Unknown uniform-refit pilot arm")
    job = _base_job_config("C")
    if arm == "U":
        job.update(arm=arm, solver=uniform.configuration())
    return job


def solve_arm(arm, batch, tracking, camera, deadline):
    if arm == "U":
        return uniform.solve(batch, deadline=deadline), None
    if arm == "C":
        return _base_solve_arm(arm, batch, tracking, camera, deadline)
    raise ValueError("Unknown uniform-refit pilot arm")


def main():
    # Reuse the old private-mount checks, front end, result schema, and atomic
    # output in this fresh worker process, leaving the frozen source alone.
    base.job_config, base.solve_arm = job_config, solve_arm
    try:
        base.main()
    finally:
        base.job_config, base.solve_arm = _base_job_config, _base_solve_arm


if __name__ == "__main__":
    main()
