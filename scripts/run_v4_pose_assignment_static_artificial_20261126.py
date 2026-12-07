#!/usr/bin/env python3
"""Fresh-seed artificial verification of the fixed 64-source pose shortlist."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_pose_assignment_iterative as proposal
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from dualstar.baselines.g0_v4_rank import _normalize, _rankings
from test_v4_rank_cov import synthetic
from v4_candidate_artifacts import ROOT, digest, load, require


OUT = ROOT / 'runs/20261126_v4_pose_assignment_static_artificial_v1'
SCREEN = 'shuangxing_v4_pose_static_confirm_20261126'
PY = '/home/ps/anaconda3/envs/shuangxing/bin/python'
MEMORY = 2**31
SEEDS = tuple(range(2026112664, 2026112728))
LIMIT_S = 60.
SOURCES = (
    'dualstar_assoc/dualstar/baselines/g0_v4_pose_assignment_iterative.py',
    'dualstar_assoc/dualstar/baselines/g0_v4_pose_assignment.py',
    'dualstar_assoc/dualstar/baselines/g0_v4_rank.py',
    'dualstar_assoc/dualstar/baselines/g0_v4.py',
    'dualstar_assoc/dualstar/geometry/essential.py',
    'dualstar_assoc/dualstar/geometry/objective_v2.py',
    'dualstar_assoc/dualstar/geometry/refinement.py',
    'dualstar_assoc/dualstar/io/v4_candidate.py',
    'dualstar_assoc/dualstar/search/assignment.py',
    'dualstar_assoc/tests/test_v4_rank_cov.py',
    'scripts/v4_candidate_artifacts.py',
    'scripts/run_v4_pose_assignment_static_artificial_20261126.py',
    'scripts/run_v4_pose_assignment_static_screen_20261126.sh',
)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def registration():
    return {'run_id': OUT.name, 'recorded_on_client_date': '2026-11-26',
            'scope': 'fresh artificial N=6 heteroscedastic bearing seeds only; no project or formal image data',
            'seeds': list(SEEDS), 'source_sha256': {p: digest(ROOT / p) for p in SOURCES},
            'control': 'norm_r2 original top-32 mapping shortlist',
            'single_variant': 'fixed pose assignment generated from original proxy top-64 mappings, 4 physical branches each; original fixed top-28 mappings protected',
            'assignment_cost': 'exact dyadic sum of two-epoch squared whitened residuals with positive depth at both endpoints',
            'candidate_generation_only': True, 'full_mapping_refinement': False, 'association_scoring': False,
            'proposal_mappings': 64, 'pose_branches_per_arm': proposal.POSE_BUDGET,
            'shortlist_width': proposal.WIDTH, 'protected_original_prefix': proposal.PROTECTED,
            'shared_per_case_deadline_s': LIMIT_S, 'address_space_bytes': MEMORY, 'native_threads': 1,
            'environment_python': PY, 'screen': SCREEN,
            'gate': {'at_least_one_rescue_over_control': True, 'zero_control_coverage_regressions': True,
                     'deterministic_replay_and_equal_work': True},
            'promotion': 'Passing permits a separately registered fresh v4 development pilot only. No production or formal test promotion.'}


def save_once(path, content):
    if path.is_file():
        require(path.read_bytes() == content, f'Existing artifact differs: {path.name}')
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def predict(registration_sha):
    rows, longest = [], 0.
    for seed in SEEDS:
        batch = replace(synthetic(seed)[0], exposures=ENDPOINTS)
        start = monotonic()
        ranked = sorted(_rankings(batch, 'norm_r2', start + LIMIT_S))
        a, ta = _normalize(batch.rays_a.bearing)
        b, tb = _normalize(batch.rays_b.bearing)
        pairs = proposal.fixed._all_pair_observations(batch)
        result = proposal._pool(batch, ranked, a, ta, b, tb, pairs, feedback=False, deadline=start + LIMIT_S)
        longest = max(longest, monotonic() - start)
        original = tuple(mapping for _, mapping in ranked[:proposal.WIDTH])
        require(result.expanded_mappings == tuple(mapping for _, mapping in ranked[:proposal.MAPPING_BUDGET])
                and result.feedback_mappings == result.feedback_outside_static_prefix == 0
                and len(result.proposed) == len(set(result.proposed)) == proposal.WIDTH
                and result.proposed[:proposal.PROTECTED] == original[:proposal.PROTECTED]
                and result.pose_evaluations == proposal.POSE_BUDGET
                and result.feasible_poses <= result.pose_evaluations,
                'Fixed proposal contract changed')
        rows.append({'seed': seed, 'original': original, 'proposed': result.proposed,
                     'pose_evaluations': result.pose_evaluations, 'feasible_poses': result.feasible_poses})
    print(f'cases={len(rows)} max_case_s={longest:.3f} peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}', flush=True)
    return {'registration_sha256': registration_sha, 'rows': rows, 'truth_passed_to_candidate_generator': False}


def score(rows, registration_sha, shortlist_sha):
    rescued = regressed = control_covered = variant_covered = 0
    for row in rows:
        truth = synthetic(row['seed'])[1]
        control = truth in row['original']
        variant = truth in row['proposed']
        control_covered += control
        variant_covered += variant
        rescued += variant and not control
        regressed += control and not variant
    reasons = []
    if rescued < 1:
        reasons.append('NO_CONTROL_FAILURE_RESCUED')
    if regressed:
        reasons.append('CONTROL_COVERAGE_LOST')
    require(variant_covered - control_covered == rescued - regressed, 'Paired coverage does not conserve')
    return {'registration_sha256': registration_sha, 'shortlists_sha256': shortlist_sha,
            'status': 'STOP_STATIC_POSE_ARTIFICIAL' if reasons else 'PASS_STATIC_POSE_ARTIFICIAL',
            'stop_reasons': reasons, 'artificial_cases': len(rows),
            'control_covered': control_covered, 'variant_covered': variant_covered,
            'rescued': rescued, 'regressed': regressed, 'net_gain': variant_covered-control_covered,
            'operation_counts_equal_across_cases': all(r['pose_evaluations'] == proposal.POSE_BUDGET for r in rows),
            'project_development_or_formal_inputs_opened': False, 'full_solver_or_score_runs': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict', 'replay', 'score', 'verify'))
    phase = parser.parse_args().phase
    require(sys.executable == PY, 'Use the existing shuangxing Python')
    if phase != 'prepare':
        require(os.environ.get('STY', '').partition('.')[2] == SCREEN, 'Use the registered screen')
        pools = threadpool_info()
        require(pools and all(pool['num_threads'] == 1 for pool in pools)
                and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY), 'Resource settings differ')
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / '.audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg_blob = encode(registration())
        reg_path = OUT / 'registration.json'
        reg_sha = hashlib.sha256(reg_blob).hexdigest()
        if phase == 'prepare':
            save_once(reg_path, reg_blob)
            print('PREPARED', reg_sha, flush=True)
            return
        require(reg_path.read_bytes() == reg_blob, 'Frozen registration or source hashes differ')
        frozen, replay, analysis = (OUT / name for name in ('shortlists_frozen.json', 'replay.json', 'analysis.json'))
        if phase == 'predict':
            save_once(frozen, encode(predict(reg_sha)))
            print('SHORTLISTS_LOCKED', digest(frozen), flush=True)
            return
        replay_doc = {'registration_sha256': reg_sha, 'shortlists_sha256': digest(frozen), 'replay_cases': len(SEEDS)}
        if phase == 'replay':
            require(frozen.read_bytes() == encode(predict(reg_sha)), 'Separate prediction replay differs')
            save_once(replay, encode(replay_doc))
            print('SHORTLISTS_REPLAYED', digest(replay), flush=True)
            return
        require(replay.read_bytes() == encode(replay_doc), 'Replay receipt missing or differs')
        locked = load(frozen)
        require(locked['registration_sha256'] == reg_sha, 'Lock belongs to another registration')
        result = score(locked['rows'], reg_sha, replay_doc['shortlists_sha256'])
        if phase == 'score':
            save_once(analysis, encode(result))
        else:
            require(analysis.read_bytes() == encode(result), 'Independent score replay differs')
            save_once(OUT / 'verification.json', encode({'score_replayed': True, 'analysis_sha256': digest(analysis),
                                                         'replay_sha256': digest(replay)}))
        print(result['status'], {k: result[k] for k in ('control_covered', 'variant_covered', 'rescued', 'regressed')}, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
