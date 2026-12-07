"""Isolated full-frame UA solver worker with a selectable frozen tracker model."""

from pathlib import Path
import sys
from unittest.mock import patch

import v4_affine_trial_worker as affine
import v4_fullwindow_refit_worker_20261126 as full
import v4_f0_track_worker as frontend
from v4_candidate_artifacts import require
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker


def main():
    require(len(sys.argv) == 4, 'Expected scene, deadline, and tracker arm')
    sid, deadline, tracker_arm = sys.argv[1:]
    require(tracker_arm in ARMS, 'Unknown tracker arm')
    sid, deadline = sid, float(deadline)
    model = private_tracker(tracker_arm)
    original_job = affine.job_config
    original_solve = full.control.solve_arm
    original_arms = full.ARMS

    def job_config(arm):
        require(arm == 'UA', 'This replay only runs the fixed UA association solver')
        job = affine.job_config('UA')
        if tracker_arm == ARMS[1]:
            job['tracking_process_model'] = {
                'name': ARMS[1], 'reference_dt_s': 2.0,
                'spectral_density_rad2_s3': 3e-5 ** 2 * 2.0,
                'normalization': 'equal_velocity_process_variance_at_reference_cadence',
            }
        else:
            require(job == affine.job_config('UA'), 'Original UA job differs')
        return job

    def solve(_arm, batch, tracking, camera, stop):
        require(_arm == 'U', 'Frozen full-window solver handoff changed')
        return affine.solve_affine(batch, tracking, camera, stop), None

    sys.argv = [__file__, sid, str(deadline), 'UA']
    try:
        with patch.object(frontend, 'track_camera', model.track_camera), \
                patch.object(full, 'ARMS', tuple(dict.fromkeys((*original_arms, 'UA_WA')))), \
                patch.object(full, 'job_config', job_config), \
                patch.object(full.control, 'solve_arm', solve):
            full.main()
    finally:
        # These workers exit after each scene, but restore globals so an
        # in-process regression caller cannot observe a modified baseline.
        full.ARMS = original_arms
        affine.job_config = original_job


if __name__ == '__main__':
    main()
