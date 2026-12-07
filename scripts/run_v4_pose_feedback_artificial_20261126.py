#!/usr/bin/env python3
"""Freeze and replay a paired, artificial-only shortlist coverage comparison."""

import argparse
from dataclasses import asdict, replace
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

from dualstar.baselines import g0_v4_pose_assignment_iterative as probe
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from test_v4_rank_cov import synthetic
from v4_candidate_artifacts import ROOT, digest, load, require


OUT = ROOT / 'runs/20261126_v4_pose_feedback_artificial_v1'
SCREEN = 'shuangxing_v4_pose_feedback_20261126'
PY = '/home/ps/anaconda3/envs/shuangxing/bin/python'
MEMORY = 2**31
SEEDS = tuple(range(2026112600, 2026112664))
LIMIT_S = 60.
SOURCES = (
    'dualstar_assoc/dualstar/baselines/g0_v4_pose_assignment_iterative.py',
    'dualstar_assoc/dualstar/baselines/g0_v4_pose_assignment.py',
    'dualstar_assoc/dualstar/baselines/g0_v4_rank.py',
    'dualstar_assoc/dualstar/baselines/g0_v4.py',
    'dualstar_assoc/dualstar/baselines/g0_v4_k3_joint.py',
    'dualstar_assoc/dualstar/geometry/essential.py',
    'dualstar_assoc/dualstar/geometry/objective_v2.py',
    'dualstar_assoc/dualstar/geometry/refinement.py',
    'dualstar_assoc/dualstar/io/v4_candidate.py',
    'dualstar_assoc/dualstar/search/assignment.py',
    'dualstar_assoc/tests/test_v4_rank_cov.py',
    'dualstar_assoc/tests/test_v4_pose_assignment.py',
    'dualstar_assoc/tests/test_v4_pose_assignment_iterative.py',
    'scripts/v4_k3_joint_artificial.py',
    'scripts/v4_candidate_artifacts.py',
    'scripts/run_v4_pose_feedback_artificial_20261126.py',
    'scripts/run_v4_pose_feedback_artificial_screen_20261126.sh',
)


def registration():
    return {'run_id': OUT.name, 'recorded_on_client_date': '2026-11-26',
            'scope': 'artificial N=6 heteroscedastic bearing stress only (not image or parent development data)',
            'seeds': list(SEEDS), 'source_sha256': {p: digest(ROOT / p) for p in SOURCES},
            'common_endpoints_s': [44, 76], 'primary_baseline': 'original norm_r2 top-32, unchanged',
            'static': 'start with top 16; fill later rounds by the original proxy rank only',
            'feedback': 'start with the same top 16; later rounds prioritize unseen assignments from the preceding round, then fill in proxy order',
            'proposal_order': 'minimum observed exact dyadic cost for feasible positive-depth assignment, then proxy rank cost, then lexicographic mapping',
            'cost': 'sum of squared whitened residuals at both endpoints; no final physical refinement',
            'pose_source': 'physical projection and four branches from shared two-epoch normalized rank-2 DLT fit',
            'depth_margin': probe.DEPTH_MARGIN, 'rounds': probe.ROUNDS, 'round_width': probe.ROUND_WIDTH,
            'poses_per_arm': probe.POSE_BUDGET, 'mappings_expanded_per_arm': probe.MAPPING_BUDGET,
            'output_width_each': probe.WIDTH, 'protected_original_prefix_each': probe.PROTECTED,
            'gate': {'feedback_rescues_at_least_1_vs_each_of_original_and_static': True,
                     'feedback_loses_no_coverage_vs_either': True,
                     'technical_checks_and_exact_replay_must_pass': True},
            'promotion': 'No production promotion. Pass permits preregistration of a separate fresh development pilot only.',
            'timeout_s_per_artificial_case_shared_by_both_arms': LIMIT_S, 'address_space_bytes': MEMORY,
            'native_threads': 1, 'environment_python': PY, 'screen': SCREEN}


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def save_once(path, blob):
    if path.is_file():
        require(path.read_bytes() == blob, f'Existing artifact differs: {path.name}')
        return
    # Caller holds the exclusive run directory lock.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _validate_pool(result):
    old = result.original
    require(len(set(old)) == len(old) == probe.WIDTH, 'Invalid original width')
    for arm in (result.static, result.feedback):
        require(len(arm.proposed) == len(set(arm.proposed)) == probe.WIDTH
                and arm.proposed[:probe.PROTECTED] == old[:probe.PROTECTED]
                and set(arm.novel_proposals).isdisjoint(old)
                and len(arm.expanded_mappings) == len(set(arm.expanded_mappings)) == probe.MAPPING_BUDGET
                and 0 <= arm.feasible_poses <= arm.pose_evaluations == probe.POSE_BUDGET,
                'Work/packing contract violated')
    require(result.static.expanded_mappings[:probe.WIDTH] == old
            and result.static.expanded_mappings[:probe.ROUND_WIDTH] == result.feedback.expanded_mappings[:probe.ROUND_WIDTH]
            and result.static.feedback_outside_static_prefix == result.static.feedback_mappings == 0,
            'Original proxy or shared first round changed')


def _predict(reg_sha):
    rows, slowest = [], 0.
    batch_start = monotonic()
    for seed in SEEDS:
        batch = replace(synthetic(seed)[0], exposures=ENDPOINTS)
        start = monotonic()
        result = probe.shortlists(batch, deadline=start + LIMIT_S)
        _validate_pool(result)
        slowest = max(slowest, monotonic() - start)
        rows.append({'seed': seed, **asdict(result)})
    print(f'cases={len(rows)} shared_stage_total_s={monotonic()-batch_start:.3f} '
          f'max_case_s={slowest:.3f} peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}', flush=True)
    return {'registration_sha256': reg_sha, 'rows': rows, 'truth_passed_to_proposer': False}


def _score(rows, reg_sha, lock_sha):
    require(tuple(row['seed'] for row in rows) == SEEDS, 'Locked roster differs')
    arms = ('original', 'static', 'feedback')
    counts = dict.fromkeys(arms, 0)
    outcomes = {name: {'rescues': 0, 'regressions': 0} for name in ('original', 'static')}
    outside_cases = expansions_outside = 0
    for row in rows:
        truth = list(synthetic(row['seed'])[1])
        covers = {arm: truth in (row[arm] if arm == 'original' else row[arm]['proposed']) for arm in arms}
        for arm in arms:
            counts[arm] += covers[arm]
        for arm, pair in outcomes.items():
            pair['rescues'] += covers['feedback'] and not covers[arm]
            pair['regressions'] += covers[arm] and not covers['feedback']
        outside = row['feedback']['feedback_outside_static_prefix']
        outside_cases += outside > 0
        expansions_outside += outside
    for arm, pair in outcomes.items():
        require(counts['feedback'] - counts[arm] == pair['rescues'] - pair['regressions'], 'Invalid paired counts')
    reasons = [f'{arm}:no_new_coverage' for arm, pair in outcomes.items() if not pair['rescues']]
    reasons += [f'{arm}:coverage_regressed' for arm, pair in outcomes.items() if pair['regressions']]
    return {'registration_sha256': reg_sha, 'shortlists_sha256': lock_sha,
            'status': 'STOP_ARTIFICIAL_POSE_FEEDBACK' if reasons else 'PASS_ARTIFICIAL_POSE_FEEDBACK',
            'stop_reasons': reasons, 'artificial_cases': len(rows), 'coverage': counts,
            'feedback_vs_each': outcomes, 'cases_feedback_expanded_outside_static_top_64': outside_cases,
            'expanded_feedback_mappings_outside_static_top_64': expansions_outside,
            'all_paired_operation_counts_equal': True, 'full_association_runs': 0,
            'project_development_images_or_truth_opened': False, 'formal_inputs_used': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict', 'replay', 'score', 'verify'))
    phase = parser.parse_args().phase
    require(sys.executable == PY, 'Use the existing shuangxing Python')
    if phase != 'prepare':
        require(os.environ.get('STY', '').partition('.')[2] == SCREEN, 'Use the registered screen')
        pools = threadpool_info()
        require(pools and all(p['num_threads'] == 1 for p in pools)
                and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY), 'Unexpected resource limits')
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / '.audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = encoded(registration())
        path = OUT / 'registration.json'
        reg_sha = hashlib.sha256(reg).hexdigest()
        if phase == 'prepare':
            save_once(path, reg)
            print('PREPARED', reg_sha, flush=True)
            return
        require(path.read_bytes() == reg, 'Frozen registration or source bytes changed')
        shortlists, replay, analysis = (OUT / x for x in ('shortlists_frozen.json', 'replay.json', 'analysis.json'))
        if phase == 'predict':
            save_once(shortlists, encoded(_predict(reg_sha)))
            print('SHORTLISTS_LOCKED', digest(shortlists), flush=True)
            return
        replay_result = {'registration_sha256': reg_sha, 'shortlists_sha256': digest(shortlists),
                         'byte_exact_separate_process_cases': len(SEEDS)}
        if phase == 'replay':
            require(shortlists.read_bytes() == encoded(_predict(reg_sha)), 'Shortlist replay mismatch')
            save_once(replay, encoded(replay_result))
            print('SHORTLISTS_REPLAYED', digest(replay), flush=True)
            return
        require(replay.read_bytes() == encoded(replay_result), 'Replay receipt missing or differs')
        frozen = load(shortlists)
        require(frozen['registration_sha256'] == reg_sha, 'Wrong lock registration')
        results = _score(frozen['rows'], reg_sha, replay_result['shortlists_sha256'])
        if phase == 'score':
            save_once(analysis, encoded(results))
        else:
            require(analysis.read_bytes() == encoded(results), 'Coverage verification mismatch')
            save_once(OUT / 'verification.json', encoded({**replay_result, 'analysis_sha256': digest(analysis),
                                                           'replay_sha256': digest(replay), 'score_replayed': True}))
        print(results['status'], results['coverage'], results['feedback_vs_each'], flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
