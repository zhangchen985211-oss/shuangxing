"""Isolated full-image UA association worker for the locked tracker ablation."""

import sys
from unittest.mock import patch

import v4_affine_trial_worker as affine
import v4_fullwindow_refit_worker_20261126 as full
import v4_f0_track_worker as frontend
import v4_fresh_dev_arm_worker as base
from v4_candidate_artifacts import require
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker


def main():
    require(len(sys.argv) == 4, 'Expected scene, deadline, tracker arm')
    sid, deadline, model_name = sys.argv[1:]
    require(model_name in ARMS, 'Unknown tracker arm')
    model = private_tracker(model_name)
    original_job, original_solve, original_write = base.job_config, full.control.solve_arm, base.write
    original_arms = full.ARMS

    def job_config(arm):
        require(arm == 'UA', 'This comparison uses the frozen UA solver only')
        job = affine.job_config('UA')
        if model_name == ARMS[1]:
            job['arm'] = model_name
            job['tracking_process_model'] = {
                'name': model_name, 'reference_dt_s': 2.0,
                'spectral_density_rad2_s3': 3e-5 ** 2 * 2.0,
                'normalization': 'equal_velocity_process_variance_at_reference_cadence',
            }
        return job

    def solve(_arm, batch, tracking, camera, stop):
        require(_arm == 'U', 'Frozen UA association handoff changed')
        return affine.solve_affine(batch, tracking, camera, stop), None

    def tagged_write(path, result):
        original_write(path, {**result, 'arm': model_name})

    sys.argv = [__file__, sid, str(deadline), 'UA']
    try:
        with patch.object(frontend, 'track_camera', model.track_camera), \
                patch.object(frontend, 'track_windows', frontend.track_windows), \
                patch.object(full, 'ARMS', tuple(dict.fromkeys((*original_arms, 'UA')))), \
                patch.object(full, 'job_config', job_config), \
                patch.object(full.control, 'solve_arm', solve), \
                patch.object(base, 'write', tagged_write):
            full.main()
    finally:
        base.job_config = original_job
        full.control.solve_arm = original_solve
        base.write = original_write


if __name__ == '__main__':
    main()
