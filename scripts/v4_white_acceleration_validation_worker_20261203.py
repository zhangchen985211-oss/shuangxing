"""Cold-start UA/WA worker; only the tracker process covariance varies."""

import sys
from unittest.mock import patch

import v4_affine_trial_worker as affine
import v4_fullwindow_refit_worker_20261126 as full
import v4_f0_track_worker as frontend
import v4_fresh_dev_arm_worker as base
from v4_candidate_artifacts import require
from v4_motion_covariance_probe_20261203 import ARMS as MODELS, private_tracker


ARMS = ('UA', 'WA')


def job_config(arm):
    require(arm in ARMS, 'Unknown validation arm')
    job = affine.job_config('UA')
    job['arm'] = arm
    if arm == 'WA':
        job['tracking_process_model'] = {
            'name': MODELS[1], 'reference_dt_s': 2.0,
            'spectral_density_rad2_s3': 3e-5 ** 2 * 2.0,
            'normalization': 'equal_velocity_process_variance_at_reference_cadence',
        }
    return job


def main():
    require(len(sys.argv) == 4, 'Expected scene, deadline, UA/WA arm')
    sid, deadline, requested = sys.argv[1:]
    require(requested in ARMS, 'Unknown validation arm')
    model = private_tracker(MODELS[ARMS.index(requested)])
    original_argv, original_write = sys.argv[:], base.write

    def config(internal_arm):
        require(internal_arm == 'UA', 'Full-window preprocessing handoff changed')
        return job_config(requested)

    def solve(internal_arm, batch, tracking, camera, stop):
        require(internal_arm == 'U', 'UA solver handoff changed')
        return affine.solve_affine(batch, tracking, camera, stop), None

    def tagged_write(path, result):
        original_write(path, {**result, 'arm': requested})

    # UA activates the frozen full-window two-PSF preprocessing in both arms.
    sys.argv = [__file__, sid, deadline, 'UA']
    try:
        with patch.object(frontend, 'track_camera', model.track_camera), \
             patch.object(full, 'ARMS', (*full.ARMS, 'UA')), \
             patch.object(full, 'job_config', config), \
             patch.object(full.control, 'solve_arm', solve), \
             patch.object(base, 'write', tagged_write):
            full.main()
    finally:
        sys.argv = original_argv


if __name__ == '__main__':
    main()
