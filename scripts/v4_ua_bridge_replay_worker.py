"""Isolated UA solver replay on a sealed public tracking view, not a new image run."""

from pathlib import Path
import resource
import sys
import time

from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import _camera, sequence_id
from v4_1_full_dev_worker import admitted
from v4_affine_trial_worker import job_config, solve_affine
from v4_candidate_artifacts import check_hashes, digest, load, require, write
from v4_f0_worker import isolation_receipt


INPUT_FILES = ('camera.json', 'tracking.json')
PATHS_UNAVAILABLE = ('/private_truth', '/evaluation_only', '/legacy', '/home/DATA')


def main(sid, deadline):
    sid = sequence_id(sid)
    job = load(Path('/config.json'))
    source = Path('/input') / sid
    require(job['ua_job'] == job_config('UA') and set(job['input_sha256']) == set(INPUT_FILES)
            and {p.name for p in source.iterdir()} == set(INPUT_FILES), 'Unexpected solver replay inputs')
    check_hashes(source, job['input_sha256'])
    isolation = isolation_receipt(sid)
    require(all(not Path(p).exists() for p in PATHS_UNAVAILABLE), 'Nonpublic replay inputs are available')
    limits = {name: list(resource.getrlimit(key)) for name, key in
              (('as', resource.RLIMIT_AS), ('fsize', resource.RLIMIT_FSIZE))}
    threads = [pool['num_threads'] for pool in threadpool_info()]
    require(limits == {'as': [2**31] * 2, 'fsize': [64 * 2**20] * 2} and set(threads) == {1},
            'Replay solver resource contract differs')
    require(0. < float(deadline) - time.monotonic() <= job['ua_job']['outer_budget_s'], 'Invalid replay deadline')
    tracking = load(source / 'tracking.json')
    camera = _camera(source / 'camera.json')
    batch, decision = admitted(tracking, camera, job['ua_job'])
    require(batch is not None and tracking['opaque_id'] == sid, 'Expected unchanged public admission to pass')
    prediction = solve_affine(batch, tracking, camera, float(deadline))
    stage = Path('/output/result.pending')
    write(stage, {'job_sha256': digest(Path('/config.json')), 'isolation': isolation, 'limits': limits,
                  'library_threads': threads, 'worker_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'admission': decision, 'prediction': prediction})
    stage.rename(Path('/output/result.json'))


if __name__ == '__main__':
    main(*sys.argv[1:])
