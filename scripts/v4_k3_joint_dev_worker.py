"""Isolated K=3 worker: one frozen K=2 view and its bound middle observations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource

import cv2
from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_k3_joint as method
from dualstar.io.v4_candidate import admit_candidate, admission_configuration, canonical_json
from dualstar.io.v4_reader import sequence_id
from v4_candidate_artifacts import load, require
from v4_candidate_worker import commit, runtime_versions
from v4_f0_worker import file_sha256, isolation_receipt
from v4_seed_trace_dev_worker import FILE_BYTES, MEMORY_BYTES


def job_for(raw, middle):
    return {'version': method.VERSION, 'solver': method.configuration(), 'admission': admission_configuration(),
            'runtime': runtime_versions(), 'tracking_sha256': json.loads(raw)['batch']['quality_flags']['tracking_result_sha256'],
            'raw_view_sha256': sha256(raw).hexdigest(), 'middle_sha256': sha256(middle).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sid', type=sequence_id)
    sid = parser.parse_args().sid
    root = Path('/input') / sid
    require({p.name for p in root.iterdir()} == {'raw_view.json', 'middle.json'}, 'Unexpected joint refit inputs')
    iso = isolation_receipt(sid)
    job_path = Path('/config.json')
    raw_path, middle_path = (root / name for name in ('raw_view.json', 'middle.json'))
    raw, middle = raw_path.read_bytes(), middle_path.read_bytes()
    job = load(job_path)
    require(job == job_for(raw, middle), 'Changed anonymous joint refit inputs or runtime')
    cv2.setNumThreads(1)
    pools = [p['num_threads'] for p in threadpool_info()]
    require(set(pools) == {1} and cv2.getNumThreads() == 1
            and resource.getrlimit(resource.RLIMIT_FSIZE) == (FILE_BYTES,) * 2
            and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY_BYTES,) * 2, 'Resource limits changed')
    batch, decision = admit_candidate(load(raw_path), scene_id=sid, tracking_sha256=job['tracking_sha256'])
    doc = load(middle_path)
    require(batch is not None and canonical_json(doc) == middle, 'Changed admission or middle serialization')
    joint = method.attach_middle(batch, doc)
    pred, costs, traces = method.solve(joint)
    commit('result', {'version': method.VERSION, 'prediction': pred, 'mapping_traces': traces,
                      'rank_costs_lexicographic': costs, 'admission': decision, 'isolation': iso,
                      'job_sha256': file_sha256(job_path), 'resources': {'library_threads': pools,
                          'opencv_threads': cv2.getNumThreads(), 'address_space_bytes': MEMORY_BYTES,
                          'file_size_bytes': FILE_BYTES, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})


if __name__ == '__main__':
    main()
