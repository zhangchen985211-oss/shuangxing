"""One public-only full-frame worker for a registered fresh-development arm."""

from pathlib import Path
import resource
import sys
import time

import cv2
from importlib.metadata import version
import numpy as np
from threadpoolctl import threadpool_info

import v4_fresh_dev_arms as arms
from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_1_dev_public_probe import public_arrays
from v4_1_full_dev_worker import (BUDGET_S, MEMORY_BYTES, PAIRS, SOLVER_RESERVE_S, TIMESTAMPS,
                                  admitted, job_config as baseline_job_config)
from v4_candidate_artifacts import digest, load, require, write
import v4_f0_track_worker as frontend
from v4_f0_worker import isolation_receipt, pair_windows

FILE_BYTES = 64 * 2**20


def job_config(arm):
    if arm not in arms.ARMS:
        raise ValueError('Unknown fresh development arm')
    config = baseline_job_config()
    config.update(arm=arm, solver=arms.configuration(arm), frontend_backend='f0_exact_reflect_median')
    return config


def solve_arm(arm, batch, tracking, camera, deadline):
    if arm == 'C':
        from dualstar.baselines.g0_v4_rank import solve
        return solve(batch, 'norm_r2', subsets=1, deadline=deadline), None
    if arm == 'L':
        return arms.solve_l(batch, deadline=deadline), None
    middle, missing = arms.middle_document(batch, tracking, camera)
    if middle is None:
        return None, {'missing': missing}
    bound = joint.attach_middle(batch, middle)
    if arm == 'J':
        prediction, _, _ = joint.solve(bound, deadline=deadline)
    elif arm == 'R':
        prediction = arms.solve_r(bound, deadline=deadline)
    else:
        raise ValueError('Unknown fresh development arm')
    return prediction, {'document': middle}


def main():
    start = time.monotonic()
    sid, stop, arm = sys.argv[1:]
    sid, stop = sequence_id(sid), float(stop)
    path = Path('/config.json')
    cfg = job_config(arm)
    require(0 < stop - start <= BUDGET_S and load(path) == cfg, 'Invalid fresh arm deadline or job')
    iso = isolation_receipt(sid)
    require(all(not Path(p).exists() for p in ('/legacy', '/evaluation_only', '/private_truth')),
            'Private inputs are mounted')
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    files = list(resource.getrlimit(resource.RLIMIT_FSIZE))
    pools = [p['num_threads'] for p in threadpool_info()]
    require(limits == [MEMORY_BYTES] * 2 and files == [FILE_BYTES] * 2 and set(pools) == {1}
            and cv2.getNumThreads() == 1, 'Fresh arm resource contract differs')
    seq = read_public_sequence(Path('/input'), sid)
    arrays = public_arrays(seq)
    windows = pair_windows(seq, cfg['exposures'])
    require(windows[0]['pairs'] == PAIRS and seq.camera.width == seq.camera.height == 512
            and all(e.timestamps_s.tolist() == TIMESTAMPS for e in (seq.a, seq.b)), 'Public exposure grid differs')
    decoded = time.monotonic()
    frontend.detect_frame = detect_frame
    frames = list(frontend.localize_continuous(seq, cfg['exposures'], windows))
    for frame in frames:
        frame.pop('f0_elapsed_s')
    tracking = {'opaque_id': sid, 'frames': frames, 'windows': windows,
                'variants': frontend.track_windows(frames, windows, cfg)}
    batch, decision = admitted(tracking, seq.camera, cfg)
    ready = time.monotonic()
    prediction, sidecar = (None, None)
    failure = None
    if batch is not None:
        try:
            prediction, sidecar = solve_arm(arm, batch, tracking, seq.camera, stop - SOLVER_RESERVE_S)
        except (MemoryError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            failure = 'WORKER_ERROR'
    solved = time.monotonic()
    pending = Path('/output/result.pending')
    write(pending, {'opaque_id': sid, 'arm': arm, 'job_sha256': digest(path), 'isolation': iso, 'arrays': arrays,
                    'resources': {'address_space_limits': limits, 'file_size_limits': files,
                                  'library_threads': pools, 'opencv_threads': cv2.getNumThreads(),
                                  'versions': {'python': sys.version.split()[0],
                                               **{name: version(name) for name in
                                                  ('numpy', 'scipy', 'Pillow', 'threadpoolctl',
                                                   'opencv-python-headless')}},
                                  'worker_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                    'phase_s': {'setup_read_pair_and_digest': decoded - start, 'frontend_admission': ready - decoded,
                                'solver': solved - ready},
                    'tracking': tracking, 'admission': decision, 'prediction': prediction,
                    'sidecar': sidecar, 'failure': failure})
    pending.rename(Path('/output/result.json'))


if __name__ == '__main__':
    main()
