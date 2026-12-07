"""Lock one fixed, 32-slot shortlist rule before checking its post-hoc coverage."""

import argparse
from pathlib import Path
import math
import resource
import statistics
import time

from audit_v4_uf_shortlist_diversity_20261127 import (
    ANCHOR, NEAR_MAX, SCAN, WIDTH, FORMAL, FORMAL_SHA, ROOT, RUN_ID, mapping_distance,
)
from v4_candidate_artifacts import digest, load, require, write

DIAGNOSTIC = ROOT / 'reports/20261127_v4_uf_shortlist_diversity_diagnostic.json'
DIAGNOSTIC_SHA = 'c3e6ddd78efeb4d6b4fc8b96af46aeb97d0373c8423d68c9d295eaec41b79efa'
RANK_AUDIT = ROOT / 'reports/20261126_v4_uf_stratified_original_rank_replay.json'
RANK_AUDIT_SHA = '245c49dc90697f14bb526dc126e77292253ba4854d543512341043d3afef64cb'
SPEC = ROOT / 'docs/审查附件/v4固定32候选差异覆盖事后筛选规格_v0.1.md'
FAMILY_COUNT = 29
BASELINE_COVERED = 20
ADDRESS_SPACE = 2 * 2**30
WALL_S = 60
RULE = 'D24_64_min4_v1'


def select_ranks(ranked):
    """Use only sorted (cost, permutation) entries; return 1-based ranks."""
    require(len(ranked) == SCAN, f'Expected a ranked prefix of exactly {SCAN} entries')
    n = len(ranked[0][1])
    expected = set(range(n))
    require(n in (6, 8) and all(math.isfinite(cost) and cost >= 0 and len(m) == n
                               and set(m) == expected for cost, m in ranked), 'Invalid rank prefix')
    require(list(ranked) == sorted(ranked) and len({m for _, m in ranked}) == SCAN,
            'Rank prefix must be sorted and contain distinct bijections')

    chosen, deferred = list(range(ANCHOR)), []

    def is_distinct(index):
        return all(mapping_distance(ranked[index][1], ranked[i][1]) > NEAR_MAX for i in chosen)

    for index in range(ANCHOR, WIDTH):
        (chosen if is_distinct(index) else deferred).append(index)
    for index in range(WIDTH, SCAN):
        if len(chosen) == WIDTH:
            break
        if is_distinct(index):
            chosen.append(index)
    chosen.extend(deferred[:WIDTH - len(chosen)])
    require(len(set(chosen)) == len(chosen) == WIDTH, 'Fixed shortlist width violated')
    return [index + 1 for index in sorted(chosen)]


def _selection(ranking):
    selected, times = {}, []
    for row in ranking['rows']:
        start = time.monotonic()
        ranked = [(v['rank_J'], tuple(v['mapping_columns'])) for v in row['ranked_prefix_64']]
        chosen = select_ranks(ranked)
        elapsed = time.monotonic() - start
        require(elapsed <= WALL_S, 'Selection time limit exceeded')
        selected[row['opaque_id']] = chosen
        times.append(elapsed)
    require(len(selected) == FAMILY_COUNT, 'Wrong or duplicate diagnostic roster')
    return selected, times


def _public_ranking():
    require(digest(FORMAL) == FORMAL_SHA, 'Official test receipt changed')
    require(digest(DIAGNOSTIC) == DIAGNOSTIC_SHA, 'Public structure diagnostic changed')
    data = load(DIAGNOSTIC)
    require(data['batch_id'] == RUN_ID and data['full_batch_families'] == 48
            and data['original_prefixes_exactly_reproduced'] == data['diagnostic_families']
            == len(data['rows']) == FAMILY_COUNT, 'Public diagnostic denominator differs')
    return data


def _binding():
    return {'rule': RULE, 'spec_sha256': digest(SPEC), 'selector_sha256': digest(Path(__file__).resolve()),
            'diagnostic_sha256': DIAGNOSTIC_SHA, 'formal_test_receipt_sha256_only': FORMAL_SHA}


def lock_selection(out):
    ranking = _public_ranking()
    selected, times = _selection(ranking)
    require(digest(FORMAL) == FORMAL_SHA, 'Official test receipt changed during selection')
    write(out, {'kind': 'locked_pure_public_development_shortlists', **_binding(), 'n_families': FAMILY_COUNT,
                'width': WIDTH, 'original_ranks_only': True, 'earlier_truth_ranks_opened': False,
                'selected_ranks_by_scene': selected,
                'resource': {'threads': 1, 'address_space_limit_bytes': ADDRESS_SPACE,
                             'per_family_limit_s': WALL_S, 'median_selector_s': statistics.median(times),
                             'max_selector_s': max(times),
                             'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})


def check_coverage(lock_path, lock_sha, out):
    ranking = _public_ranking()
    require(digest(lock_path) == lock_sha, 'Shortlists must be locked before lookup')
    locked = load(lock_path)
    require(all(locked[k] == v for k, v in _binding().items()), 'Selection lock binding differs')
    selected, _ = _selection(ranking)
    require(locked['selected_ranks_by_scene'] == selected and locked['earlier_truth_ranks_opened'] is False,
            'Selected ranks differ from public-only replay')

    # Only now read the previously derived ranks. No label/identity files are needed.
    require(digest(RANK_AUDIT) == RANK_AUDIT_SHA, 'Previously derived truth ranks have changed')
    old = load(RANK_AUDIT)
    require(all(old[k] == ranking[k] for k in ('batch_id', 'prediction_lock_sha256', 'evaluation_sha256',
                                             'public_manifest_sha256', 'formal_test_receipt_sha256_only')),
            'Previously derived truth ranks refer to different predictions')
    source = {r['opaque_id']: r for r in ranking['rows']}
    require(set(source) == {r['opaque_id'] for r in old['rows']}
            and len(old['rows']) == FAMILY_COUNT, 'Rank lookup and public selection do not share a roster')
    prefix = set(range(1, WIDTH + 1))
    rows = []
    for rank_row in old['rows']:
        sid, truth_rank = rank_row['opaque_id'], rank_row['truth_rank']
        orig = source[sid]
        require(old['scene_input_sha256'][sid] == {'raw_batch_sha256': orig['input_sha256'],
                                                   'camera_json_sha256': orig['camera_json_sha256'],
                                                   'result_sha256': orig['result_json_sha256']}
                and rank_row['n'] == orig['n'] and 1 <= truth_rank <= orig['mappings_ranked'],
                f'Rank lookup and input binding differ: {sid}')
        if truth_rank <= SCAN:
            require(orig['ranked_prefix_64'][truth_rank - 1]['rank_J'] == rank_row['truth_rank_J'],
                    f'Same-rank scores differ: {sid}')
        new = set(selected[sid])
        rows.append({'opaque_id': sid, 'n': orig['n'], 'truth_rank': truth_rank,
                     'original_fate': rank_row['fate'], 'original_covered': truth_rank in prefix,
                     'selected_covered': truth_rank in new, 'removed_ranks': sorted(prefix - new),
                     'added_ranks': sorted(new - prefix)})

    original_count = sum(r['original_covered'] for r in rows)
    selected_count = sum(r['selected_covered'] for r in rows)
    rescued = [r['opaque_id'] for r in rows if not r['original_covered'] and r['selected_covered']]
    lost = [r['opaque_id'] for r in rows if r['original_covered'] and not r['selected_covered']]
    lost_prior_exact = [r['opaque_id'] for r in rows if r['opaque_id'] in lost and r['original_fate'] == 'selected']
    require(original_count == BASELINE_COVERED and digest(FORMAL) == FORMAL_SHA,
            'Historical baseline or official test receipt differs')
    decision = 'COVERAGE_ONLY_PASS' if len(rescued) >= len(lost) + 1 and not lost else 'STOP_FIXED_D24_64'
    write(out, {'kind': 'postlock_development_rank_coverage_only', **_binding(),
                'selection_lock_sha256': lock_sha, 'previous_rank_audit_sha256': RANK_AUDIT_SHA,
                'batch_id': RUN_ID, 'full_development_denominator': 48, 'n_diagnostic_families': FAMILY_COUNT,
                'original_cover_count': original_count, 'selected_cover_count': selected_count,
                'net_cover_gain': selected_count - original_count, 'rescued_truth_mappings': rescued,
                'lost_truth_mappings': lost, 'removed_truth_in_original_exact_scenes': lost_prior_exact,
                'scenes_with_replacement': sum(bool(r['added_ranks']) for r in rows),
                'added_candidate_count': sum(len(r['added_ranks']) for r in rows),
                'decision': decision, 'new_predictions_or_endpoint_scores': False,
                'local_pose_fits': 0, 'truth_archives_opened': 0, 'images_opened': 0,
                'formal_config_or_results_modified': False, 'rows': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    lock = sub.add_parser('lock')
    lock.add_argument('--out', type=Path, required=True)
    check = sub.add_parser('check')
    check.add_argument('--lock', type=Path, required=True)
    check.add_argument('--lock-sha', required=True)
    check.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE, ADDRESS_SPACE))
    require(not out.exists(), f'Refuse to overwrite: {out}')
    if args.command == 'lock':
        lock_selection(out)
    else:
        check_coverage(args.lock.resolve(), args.lock_sha, out)
    print(f'{args.command.upper()}_WRITTEN {digest(out)}', flush=True)


if __name__ == '__main__':
    main()
