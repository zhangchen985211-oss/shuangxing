"""Independently verify the fixed-scale internal-covariance confirmation."""

from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_confirmation_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_synthetic_v1'


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap(evaluation, plan):
    groups = plan['groups']
    by_group = {
        group: [row for row in evaluation['rows'] if row['group'] == group]
        for group in groups
    }
    if any(len(rows) != 8 for rows in by_group.values()):
        raise RuntimeError('Unexpected transition-group confirmation sample size')
    rng = random.Random(plan['seed'])
    differences = []
    for _ in range(plan['replicates']):
        sampled = [rng.choice(by_group[group]) for group in groups
                   for _ in range(len(by_group[group]))]
        estimates = {}
        for arm in ('refined', 'filter_only_scale_010'):
            tp = sum(row[arm]['association_counts']['TP'] for row in sampled)
            fn = sum(row[arm]['association_counts']['FN'] for row in sampled)
            estimates[arm] = tp / (tp + fn)
        differences.append(estimates['filter_only_scale_010'] - estimates['refined'])
    interval = [quantile(differences, 0.025), quantile(differences, 0.975)]
    point = evaluation['transition_group_totals']
    c = point['filter_only_scale_010']['association_counts']
    r = point['refined']['association_counts']
    estimate = c['TP'] / (c['TP'] + c['FN']) - r['TP'] / (r['TP'] + r['FN'])
    return {
        'kind': 'stratified_case_cluster_bootstrap_confirmation_v1',
        'estimand': plan['estimand'],
        'sampling_unit': plan['sampling_unit'],
        'groups': groups,
        'replicates': plan['replicates'],
        'seed': plan['seed'],
        'point_estimate': estimate,
        'confidence_interval_95_percentile': interval,
        'lower_bound_above_zero': interval[0] > 0,
    }


def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import run_v4_psf_internal_covariance_confirmation_20261204 as runner
    import v4_psf_internal_filter_covariance_confirmation_fixtures_20261204 as fixtures
    import verify_v4_psf_internal_covariance_screen_20261204 as independent

    runner.bind_screen()
    registration = json.loads((OUT / 'registration.json').read_bytes())
    if registration.get('study_role') != 'prospective_independent_confirmation_of_fixed_scale_010':
        raise RuntimeError('Study is not registered as an independent confirmation')
    if registration.get('confirmation_analysis') != runner.BOOTSTRAP:
        raise RuntimeError('Registered bootstrap analysis differs')
    parent_seeds = {case['seed'] for case in
                    __import__('v4_psf_internal_filter_covariance_fixtures_20261204').plan()}
    current_seeds = {case['seed'] for case in fixtures.plan()}
    if parent_seeds & current_seeds:
        raise RuntimeError('Confirmation reuses screened-cohort seeds')
    expected = registration['confirmation_of']
    if expected['parent_main_review_sha256'] != digest(PARENT / 'main_final_review.json'):
        raise RuntimeError('Parent review binding differs')
    if expected['confirmation_seed_overlap_with_screen'] is not False:
        raise RuntimeError('Seed independence was not registered')

    independent.OUT = OUT
    independent.PARENT = PARENT
    sys.modules['v4_psf_internal_filter_covariance_fixtures_20261204'] = fixtures
    independent.main()

    evaluation = json.loads((OUT / 'evaluation.json').read_bytes())
    stats = bootstrap(evaluation, runner.BOOTSTRAP)
    gates = json.loads((OUT / 'independent_review.json').read_bytes())
    stats['all_tracking_gates_passed'] = all(gates['tracking_gates'].values())
    stats['candidate_confirmation_passed'] = (
        stats['lower_bound_above_zero'] and stats['all_tracking_gates_passed'])
    stats['registration_sha256'] = digest(OUT / 'registration.json')
    stats['evaluation_sha256'] = digest(OUT / 'evaluation.json')
    stats_path = OUT / 'confirmation_statistics.json'
    with stats_path.open('xb') as stream:
        stream.write((json.dumps(stats, sort_keys=True, indent=2, ensure_ascii=False,
                                 allow_nan=False) + '\n').encode())
    gates['confirmation_statistics_sha256'] = digest(stats_path)
    gates['confirmation_statistics'] = stats
    review_path = OUT / 'independent_review.json'
    review_path.write_bytes((json.dumps(gates, sort_keys=True, indent=2,
                                        ensure_ascii=False, allow_nan=False) + '\n').encode())
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
