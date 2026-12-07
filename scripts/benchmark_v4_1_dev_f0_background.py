"""Compare exact median backgrounds on the two frozen, already-used dev scenes.

No access to a formal batch, truth, predictions or scores. Component timing is
not an end-to-end G3 resource receipt. Does not change the frozen F0 config.
"""

from collections import Counter, defaultdict
from importlib.metadata import version
import os
from pathlib import Path
from statistics import median
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import median_filter
from threadpoolctl import threadpool_info

from dualstar.f0_background_exact import reflect_median
from dualstar.io.v4_reader import read_public_sequence
import run_v4_1_full_dev as dev
from run_v4_1_sealed_batch import dump
from v4_candidate_artifacts import ROOT, digest, require


ID = '20261120_v4_1_dev_f0_background_v1'
REG = ROOT / 'reports' / f'{ID}_registration.json'
OUT = ROOT / 'reports' / f'{ID}_receipt.json'
SCOPE = ['scripts/benchmark_v4_1_dev_f0_background.py', 'dualstar_assoc/dualstar/f0_background_exact.py',
         'dualstar_assoc/dualstar/f0.py', 'dualstar_assoc/tests/test_f0_background_exact.py']


def main():
    require(Path(sys.prefix).name == 'shuangxing' and '.shuangxing_v41_dev_f0_background_' in os.environ.get('STY', ''),
            'Use the dedicated dev-only screen and shuangxing environment')
    require(not REG.exists() and not OUT.exists(), 'Benchmark already registered or complete')
    cv2.setNumThreads(1)
    pools = [q['num_threads'] for q in threadpool_info()]
    require(cv2.getNumThreads() == 1 and pools and set(pools) == {1}, 'Expected one thread per loaded numerical library')
    reg = dev.require_registered()
    _, lock = dev.check_public(dev.RUN, reg)
    dump(REG, {'id': ID, 'scope': 'two_previously_used_dev_scenes_only', 'f0_median_window': 31,
               'frame_indices_each_camera': list(range(22, 39)), 'dev_public_lock_sha256': lock,
               'files_sha256': {p: digest(ROOT / p) for p in SCOPE}, 'thread_counts': pools,
               'opencv_threads': 1, 'runtime': {k: version(k) for k in ('numpy', 'scipy', 'opencv-python-headless')},
               'decision': 'must_match_every_background_bitwise_and_speedup_is_component_only'})
    by_backend = Counter()
    timings = defaultdict(list)

    def timed(name, f):
        start = time.monotonic()
        result = f()
        timings[name].append(time.monotonic() - start)
        return result

    for scene_idx, sid in enumerate(dev.roster(reg)):
        scene = read_public_sequence(dev.RUN / 'public', sid)
        for side, observations in enumerate((scene.a, scene.b)):
            for idx in range(22, 39):
                frame = observations.images[idx]
                ref = lambda: timed('scipy', lambda: median_filter(frame.astype(np.float32), size=31, mode='reflect'))
                new = lambda: timed('cv2_or_exact_fallback', lambda: reflect_median(frame))
                if (scene_idx + side + idx) % 2:
                    optimized, backend = new()
                    default = ref()
                else:
                    default = ref()
                    optimized, backend = new()
                require(default.dtype == optimized.dtype and np.array_equal(default, optimized), 'Nonexact median background; no adoption')
                by_backend[backend] += 1
        print(f'{scene_idx+1}/2 known development scenes: all backgrounds match', flush=True)
    require(sum(by_backend.values()) == 68, 'Benchmark coverage differs')
    totals = {k: sum(v) for k, v in timings.items()}
    avg = {k: median(v) for k, v in timings.items()}
    dump(OUT, {'status': 'DEV_MEDIAN_COMPONENT_EXACT_NO_METHOD_FREEZE', 'registration_sha256': digest(REG),
               'frames': sum(by_backend.values()), 'exact_frames': sum(by_backend.values()), 'backend_counts': dict(by_backend),
               'totals_s': totals, 'median_frame_s': avg, 'component_total_speed_ratio': totals['scipy']/totals['cv2_or_exact_fallback'],
               'screen': os.environ['STY'], 'scoring_authorized': False, 'release_authorized': False,
               'formal_payload_read': False, 'dev_truth_read': False, 'end_to_end_budget_validated': False})
    print(OUT.name, flush=True)


if __name__ == '__main__':
    main()
