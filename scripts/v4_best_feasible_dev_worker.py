"""Run one local-selection arm in the checked cached-geometry sandbox."""

import argparse
from pathlib import Path
import resource

import cv2
from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_best_feasible as variant, g0_v4_seed_trace as control
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from dualstar.io.v4_reader import sequence_id
from v4_candidate_artifacts import load, require
from v4_candidate_worker import commit, runtime_versions
from v4_f0_worker import file_sha256, isolation_receipt

ARMS = {control.ARM: control, variant.ARM: variant}
FILE_BYTES = 8 * 2**20
MEMORY_BYTES = 2**31


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sid', type=sequence_id)
    sid = parser.parse_args().sid
    source = Path('/input') / sid
    require({p.name for p in source.iterdir()} == {'raw_view.json'}, 'Unexpected isolated inputs')
    iso = isolation_receipt(sid)
    config, raw = Path('/config.json'), source / 'raw_view.json'
    job = load(config)
    require(set(job) == {'arm', 'solver', 'admission', 'runtime', 'tracking_sha256', 'raw_view_sha256'}, 'Unexpected job fields')
    method = ARMS[job['arm']]
    require(job['solver'] == method.configuration() and job['admission'] == admission_configuration()
            and job['runtime'] == runtime_versions() and file_sha256(raw) == job['raw_view_sha256'], 'Job or raw view changed')
    cv2.setNumThreads(1)
    pools = [p['num_threads'] for p in threadpool_info()]
    require(set(pools) == {1} and cv2.getNumThreads() == 1
            and resource.getrlimit(resource.RLIMIT_FSIZE) == (FILE_BYTES,) * 2
            and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY_BYTES,) * 2, 'Resource limits changed')
    batch, decision = admit_candidate(load(raw), scene_id=sid, tracking_sha256=job['tracking_sha256'])
    require(batch is not None, 'Cached admitted input unexpectedly refused')
    pred, costs, traces = method.solve(batch)
    commit('result', {'arm': job['arm'], 'version': method.VERSION, 'prediction': pred, 'rank_costs_lexicographic': costs,
                      'mapping_traces': traces, 'job_sha256': file_sha256(config), 'admission': decision, 'isolation': iso,
                      'resources': {'library_threads': pools, 'opencv_threads': cv2.getNumThreads(),
                                    'address_space_bytes': MEMORY_BYTES, 'file_size_bytes': FILE_BYTES,
                                    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})


if __name__ == '__main__':
    main()
