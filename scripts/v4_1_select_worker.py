"""Cold F0-to-candidate worker. It receives one opaque input, not a role."""

from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.baselines.g0_v4_rank import solve
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_1_dev_public_probe import public_arrays
from v4_1_full_dev_worker import ARM, BUDGET_S, MEMORY_BYTES, PAIRS, SOLVER_RESERVE_S, TIMESTAMPS, admitted, job_config
from v4_candidate_artifacts import digest, load, require, write
import v4_f0_track_worker as frontend
from v4_f0_worker import isolation_receipt, pair_windows

FILE_BYTES = 64 * 2**20


def frozen_job():
    config = job_config()
    del config['role'], config['release_authorized']
    return config


def main():
    start = time.monotonic()
    sid, stop = sys.argv[1:]
    sid, stop = sequence_id(sid), float(stop)
    path = Path('/config.json')
    cfg = frozen_job()
    require(0 < stop - start <= BUDGET_S and load(path) == cfg, 'Invalid cold deadline or job')
    iso = isolation_receipt(sid)
    require(all(not Path(p).exists() for p in ('/legacy', '/evaluation_only', '/private_truth')),
            'Private inputs are mounted')
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    files = list(resource.getrlimit(resource.RLIMIT_FSIZE))
    pools = [p['num_threads'] for p in threadpool_info()]
    require(limits == [MEMORY_BYTES] * 2 and files == [FILE_BYTES] * 2 and set(pools) == {1}
            and cv2.getNumThreads() == 1, 'Cold worker resource contract differs')
    seq = read_public_sequence(Path('/input'), sid)
    arrays = public_arrays(seq)
    windows = pair_windows(seq, cfg['exposures'])
    require(windows[0]['pairs'] == PAIRS and seq.camera.width == seq.camera.height == 512
            and all(e.timestamps_s.tolist() == TIMESTAMPS for e in (seq.a, seq.b)), 'Public exposure grid differs')
    decoded = time.monotonic()
    # Match the already-audited process-local exact background replacement.
    frontend.detect_frame = detect_frame
    frames = list(frontend.localize_continuous(seq, cfg['exposures'], windows))
    for frame in frames:
        del frame['f0_elapsed_s']
    track = {'opaque_id': sid, 'frames': frames, 'windows': windows, 'variants': frontend.track_windows(frames, windows, cfg)}
    batch, decision = admitted(track, seq.camera, cfg)
    ready = time.monotonic()
    pred, failure = None, None
    if batch is not None:
        try:
            pred = solve(batch, ARM, subsets=1, deadline=stop - SOLVER_RESERVE_S)
        except (MemoryError, np.linalg.LinAlgError, FloatingPointError):
            # Classify only possible numerical/resource failures of the admitted solver.
            # A crash or malformed receipt elsewhere is not a valid algorithm outcome.
            failure = 'WORKER_ERROR'
    solved = time.monotonic()
    pending = Path('/output/result.pending')
    write(pending, {'opaque_id': sid, 'job_sha256': digest(path), 'isolation': iso, 'arrays': arrays,
                    'resources': {'address_space_limits': limits, 'file_size_limits': files,
                                  'library_threads': pools, 'opencv_threads': cv2.getNumThreads(),
                                  'worker_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                    'phase_s': {'setup_read_pair_and_digest': decoded - start, 'frontend_admission': ready - decoded,
                                'solver': solved - ready},
                    'tracking': track, 'admission': decision, 'prediction': pred, 'failure': failure})
    pending.rename(Path('/output/result.json'))


if __name__ == '__main__':
    main()
