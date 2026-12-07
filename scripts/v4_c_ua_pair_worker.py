"""Dispatch the frozen C and UA workers in one-scene cold processes."""

import sys

import v4_affine_trial_worker as affine
import v4_fresh_dev_arm_worker as baseline
from v4_candidate_artifacts import require


ARMS = ('C', 'UA')


def job_config(arm):
    require(arm in ARMS, 'Unknown C/UA development arm')
    return baseline.job_config(arm) if arm == 'C' else affine.job_config(arm)


if __name__ == '__main__':
    arm = sys.argv[-1]
    require(arm in ARMS, 'Unknown C/UA development arm')
    if arm == 'C':
        baseline.main()
    else:
        affine.main()
