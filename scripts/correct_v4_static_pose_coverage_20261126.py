#!/usr/bin/env python3
"""Recompute artificial coverage on the original frozen JSON shortlists."""

import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import sys

import run_v4_pose_assignment_static_artificial_20261126 as original
from v4_candidate_artifacts import ROOT, digest, load, require


INPUTS = {
    'registration.json': '6f231e661439838ab9431383d8c24b377de2c802a1c21d5edd33b0d1142d28e6',
    'shortlists_frozen.json': 'd35f1f9d2304f42aa3ccd2d70f821e1e42f10f2bf669c4f76b31e72b4729ed59',
    'replay.json': 'ce601828729c2fc12eaf85a35ae563ae1f49dff2279d9a4e07974393b40844d0',
    'analysis.json': 'a8d115223b59e9145c20a6b19658060bd72c89849b34728b424e3d6079935c10',
    'verification.json': '44e22bd01e8a48c3ee85863be93da7a111dc2b207b4d7dcf1b93f7deaf0f2efe',
}
REGISTRATION = 'scoring_correction_registration_v2.json'
ANALYSIS = 'analysis_corrected_v2.json'
VERIFY = 'verification_corrected_v2.json'
N = 6


def normalize_pool(pool):
    result = []
    require(isinstance(pool, list), 'Expected a JSON shortlist')
    for mapping in pool:
        require(isinstance(mapping, list) and all(type(x) is int for x in mapping)
                and sorted(mapping) == list(range(N)), 'Invalid frozen mapping')
        result.append(tuple(mapping))
    require(len(result) == len(set(result)) == original.proposal.WIDTH, 'Invalid frozen shortlist width')
    return tuple(result)


def verify_inputs():
    for name, expected in INPUTS.items():
        require(digest(original.OUT / name) == expected, f'Frozen input changed: {name}')
    require(load(original.OUT / 'registration.json') == original.registration(),
            'Original configuration, generation sources or gate changed')


def recount(correction_sha, verification):
    frozen = load(original.OUT / 'shortlists_frozen.json')
    rows = frozen['rows']
    require(frozen['registration_sha256'] == INPUTS['registration.json']
            and tuple(row['seed'] for row in rows) == original.SEEDS, 'Wrong frozen roster')
    projected, paired = [], Counter()
    for row in rows:
        control = normalize_pool(row['original'])
        variant = normalize_pool(row['proposed'])
        require(control[:original.proposal.PROTECTED] == variant[:original.proposal.PROTECTED]
                and row['pose_evaluations'] == original.proposal.POSE_BUDGET, 'Frozen construction contract differs')
        projected.append({**row, 'original': control, 'proposed': variant})
        if verification:
            truth = original.synthetic(row['seed'])[1]
            # Independent cross-check uses column equality on the original JSON lists.
            a = any(all(left == right for left, right in zip(p, truth, strict=True)) for p in row['original'])
            b = any(all(left == right for left, right in zip(p, truth, strict=True)) for p in row['proposed'])
            paired[a, b] += 1
    summary = original.score(projected, INPUTS['registration.json'], INPUTS['shortlists_frozen.json'])
    if verification:
        expected = {'control_covered': paired[True, True] + paired[True, False],
                    'variant_covered': paired[True, True] + paired[False, True],
                    'rescued': paired[False, True], 'regressed': paired[True, False]}
        require(all(summary[key] == count for key, count in expected.items()), 'Independent coverage counts differ')
    return {**summary, 'scoring_correction_registration_sha256': correction_sha,
            'supersedes_invalid_analysis_sha256': INPUTS['analysis.json'],
            'shortlists_and_gate_reused': True, 'candidate_generation_runs': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'score', 'verify'))
    phase = parser.parse_args().phase
    require(sys.executable == original.PY, 'Use the existing shuangxing Python')
    verify_inputs()
    registration = original.OUT / REGISTRATION
    analysis = original.OUT / ANALYSIS
    lock = original.OUT / '.audit.lock'
    with lock.open('r') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = original.encode({
            'run_id': original.OUT.name, 'recorded_on_client_date': '2026-11-26',
            'scope': 'correct artificial coverage on original frozen shortlists',
            'defect': 'The original scorer tested tuple membership in JSON arrays containing lists.',
            'change': 'Validate and convert frozen vectors to tuples before the original counting function.',
            'independent_check': 'Compare every JSON mapping column with the generated artificial identity mapping.',
            'original_sha256': INPUTS, 'scorer_sha256': digest(Path(__file__).resolve()),
            'analysis_output': ANALYSIS, 'verification_output': VERIFY,
        })
        if phase == 'prepare':
            original.save_once(registration, spec)
            print('CORRECTION_PREPARED', digest(registration))
            return
        require(registration.read_bytes() == spec, 'Frozen correction registration differs')
        correction_sha = digest(registration)
        summary = recount(correction_sha, verification=phase == 'verify')
        blob = original.encode(summary)
        if phase == 'score':
            original.save_once(analysis, blob)
        else:
            require(analysis.read_bytes() == blob, 'Saved corrected counts differ')
            original.save_once(original.OUT / VERIFY, original.encode({
                'analysis_sha256': digest(analysis), 'registration_sha256': correction_sha,
                'independent_coordinate_comparison_cases': len(original.SEEDS), 'original_sha256': INPUTS,
            }))
        verify_inputs()
        print(summary['status'], {k: summary[k] for k in ('control_covered', 'variant_covered', 'rescued', 'regressed')})


if __name__ == '__main__':
    os.umask(0o077)
    main()
