"""Cold-start U versus U with the frozen 17-frame two-PSF preprocessing."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

import v4_cl_uniform_refit_worker as control
import v4_fresh_dev_arm_worker as base
from v4_candidate_artifacts import digest, require
from v4_cu_f0_doublefit_full_tracking_worker_20261124 import FRAMES, digest_json, refit_frame
from v4_cu_f0_doublefit_worker_20261124 import SIDES, TOY_FILENAME, _fit_from_frozen_source


ARMS = ('U', 'UF')
FIT_SHA = '88e9d43488406727f732e479f0b52b135e5c1b5eba52dfb2e42a8d5daa3a3643'
FRAME_ROSTER = tuple((c, i, float(2*i)) for c in SIDES for i in FRAMES)


def job_config(arm):
    require(arm in ARMS, 'Unknown full-window development arm')
    job = control.job_config('U')
    if arm == 'UF':
        job.update(arm=arm, frontend_doublefit={'rule': 'frozen_20261124_full_window_two_psf',
                   'frames_each_camera': list(FRAMES), 'fit_source_sha256': FIT_SHA})
    return job


def fit_frames(sequence, original, model, deadline, *, clock=time.monotonic):
    """Return a full modified window or fail; never release a partial refit."""
    require(tuple((f['camera'], f['frame'], f['timestamp_s']) for f in original) == FRAME_ROSTER,
            'Unexpected full-window fit roster')
    inv_k = np.linalg.inv(sequence.camera.intrinsics)
    exposures = dict(zip(SIDES, (sequence.a, sequence.b), strict=True))
    completed, receipts = [], []
    for f in original:
        if clock() >= deadline:
            raise TimeoutError('Full-window front end exceeded scene deadline')
        sha = digest_json(f['peaks'])
        peaks, attempts = refit_frame(exposures[f['camera']].images[f['frame']], f['peaks'], inv_k, model)
        completed.append({**f, 'peaks': peaks})
        receipts.append({'camera': f['camera'], 'frame': f['frame'],
                         'baseline_peaks_sha256': sha, 'attempts': attempts})
    if clock() >= deadline:
        raise TimeoutError('Full-window front end exceeded scene deadline')
    return completed, receipts


def main():
    _, deadline, arm = sys.argv[1:]
    deadline = float(deadline)
    job, solve, localize, write = base.job_config, base.solve_arm, base.frontend.localize_continuous, base.write
    doublefit_s, receipt_rows, baseline_frames = 0., None, None

    def prepare(sequence, exposures, windows):
        nonlocal doublefit_s, receipt_rows, baseline_frames
        original = list(localize(sequence, exposures, windows))
        if arm == 'U':
            return original
        # Keep the timing field on frames handed to base.main: it removes the
        # field before hashing tracking. Only the separate audit copy is lean.
        baseline_frames = [{key: value for key, value in frame.items() if key != 'f0_elapsed_s'}
                           for frame in original]
        started = time.monotonic()
        path = Path(__file__).with_name(TOY_FILENAME)
        require(digest(path) == FIT_SHA, 'Frozen two-PSF fit source differs')
        model = SimpleNamespace(**_fit_from_frozen_source(path).__globals__)
        completed, receipt_rows = fit_frames(sequence, original, model, deadline)
        doublefit_s = time.monotonic() - started
        return completed

    def solve_u(requested, batch, tracking, camera, stop):
        require(requested in ARMS, 'Invalid U solver arm')
        return control.solve_arm('U', batch, tracking, camera, stop)

    def write_timed(path, result):
        # The audit fields live outside tracking. Tracking is hashed by the
        # unchanged admission adapter and binds the solver's normal seed input.
        write(path, {**result, 'frontend_refit': None if receipt_rows is None else {
                     'frames': receipt_rows, 'baseline_frames': baseline_frames},
                     'phase_s': {**result['phase_s'], 'doublefit': doublefit_s}})

    base.job_config, base.solve_arm, base.write = job_config, solve_u, write_timed
    base.frontend.localize_continuous = prepare
    try:
        base.main()
    finally:
        base.job_config, base.solve_arm, base.frontend.localize_continuous, base.write = job, solve, localize, write


if __name__ == '__main__':
    main()
