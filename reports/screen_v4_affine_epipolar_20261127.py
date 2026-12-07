"""Write-once UF shortlist selection, then a separately invoked historical-rank lookup."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import re
import resource
import statistics
import time

import audit_v4_affine_epipolar_20261127 as gate
import audit_v4_motion_direction_20261127 as frozen

ARTIFICIAL_SHA = '3b0bc53d47fba57b75e8f29afd13efb7a2cc76856b089864c7fc571e35698be7'
PUBLIC_SHA = 'd23e14320e668a98194925416533fbf81dbf263d5dd33e2c8f8f973649bb93d6'
PRIOR_RANK = gate.ROOT / 'reports/20261126_v4_uf_stratified_original_rank_replay.json'
PRIOR_RANK_SHA = '245c49dc90697f14bb526dc126e77292253ba4854d543512341043d3afef64cb'
LIST = gate.GATE_DIR / 'shortlists_frozen.json'
COVERAGE = gate.GATE_DIR / 'postlock_coverage.json'
WIDTH, PROTECTED = 32, 24
ORIGINAL = tuple(range(1, WIDTH + 1))
RANK_CAP_S = 6.
RULE = 'keep_original_24_then_affine_support_outside_original_32_restore_unused_tail_v1'
require, digest = gate.require, gate.digest


def source_hashes():
    return {**gate.source_hashes(), **{rel: digest(gate.ROOT / rel) for rel in (
        'reports/screen_v4_affine_epipolar_20261127.py',
        'reports/test_screen_v4_affine_epipolar_20261127.py',
    )}}


def _load_gates():
    artificial_path, public_path = (gate.GATE_DIR / f'{phase}.json' for phase in ('artificial', 'public'))
    art, pub = frozen._load_locked(artificial_path), frozen._load_locked(public_path)
    require(digest(artificial_path) == ARTIFICIAL_SHA and digest(public_path) == PUBLIC_SHA,
            'Wrong artificial or public gate receipts')
    require(art['decision'] == 'PASS_ARTIFICIAL_RESOURCE'
            and pub['decision'] == 'ELIGIBLE_TO_LOCK_COVERAGE_SCREEN' and pub['resource_passed'] is True
            and pub['artificial_receipt_sha256'] == ARTIFICIAL_SHA
            and art['source_sha256'] == pub['source_sha256'] == gate.source_hashes()
            and pub['source_receipt_sha256'] == frozen.BINDINGS and pub['roster_count'] == 48
            and len(pub['rows']) == len({r['opaque_id'] for r in pub['rows']}) == 48,
            'Public gate is not valid for this shortlist screen')
    return pub


def _prefix_row(j, mapping):
    return {'rank_J': j, 'mapping_columns': list(mapping)}


def _input_row(row):
    return {k: row[k] for k in ('opaque_id', 'n', 'camera_sha256', 'input_sha256', 'result_sha256') if k in row}


def lock_shortlists(pub):
    """Never opens a file containing historical identities or truth ranks."""
    from v4_affine_epipolar_gate_20261127 import MAX_SUPPORTED, select_ranks
    roster, job, lock, manifest, snapshot = gate.verified_public()
    from dualstar.baselines import g0_v4_rank as rank
    require(Path(rank.__file__).resolve().is_relative_to(frozen.APP)
            and snapshot == pub['snapshot_source_sha256'] and roster == [r['opaque_id'] for r in pub['rows']]
            and job['solver']['beam_width'] == WIDTH
            and job['solver']['baseline_method'] == rank.configuration('norm_r2', 1)['method'],
            'Original ranker configuration or public roster mismatch')
    rows = []
    for row in pub['rows']:
        sid, state = row['opaque_id'], row['state']
        start = time.monotonic()
        base = {**_input_row(row), 'public_state': state}
        if state == 'original_refusal':
            rows.append({**base, 'refusal': row['refusal'], 'selection': 'original_refusal', 'selected_original_ranks': []})
        elif state != 'affine_available':
            rows.append({**base, 'selection': 'fallback_original_32', 'selected_original_ranks': list(ORIGINAL)})
        else:
            actual, scene = gate._anonymous_scene(sid, job, lock, manifest)
            require(scene is not None and actual == _input_row(row), 'Different anonymous source for ranking')
            _, batch, _, _ = scene
            ranked = sorted(rank._rankings(batch, 'norm_r2', start + RANK_CAP_S))
            expected_count = math.factorial(row['n'])
            require(len(ranked) == row['mapping_count'] == expected_count, 'Incomplete original full permutation ranking')
            rel = 'payload/result.json'
            replay = frozen._read(frozen.PRED / 'UF' / sid / rel, row['result_sha256'])
            # The composite receipt also contains an old winner. Only the sort
            # diagnostic is accessed; no candidate-fit/pose/winner is used.
            diagnostic = replay['prediction']['diagnostics']
            prefix = [_prefix_row(j, m) for j, m in ranked[:WIDTH]]
            require(diagnostic['mappings_ranked'] == diagnostic['mappings_possible'] == expected_count
                    and prefix == diagnostic['ranked_beam'] and len(prefix) == WIDTH,
                    f'Original top-32 failed exact replay: {sid}')
            require(1 <= len(row['supported']) == row['maps_supported'] <= MAX_SUPPORTED, 'Malformed affine support')
            selected, reason = select_ranks([m for _, m in ranked], row['supported'])
            elapsed = time.monotonic() - start
            require(elapsed < RANK_CAP_S, f'Original comparator replay exceeded the per-scene cap: {sid}')
            rows.append({**base, 'selection': reason, 'selected_original_ranks': list(selected),
                         'original_ranked_beam_sha256': frozen.sha256(frozen._encode(prefix)).hexdigest(),
                         'mappings_replayed': expected_count, 'original_prefix_exact': True,
                         'novel_original_ranks': [i for i in selected if i > WIDTH], 'rank_replay_wall_s': elapsed})
            print(f'AFFINE_LIST_LOCK {len(rows)}/48 {sid} {reason} {rows[-1]["novel_original_ranks"]}', flush=True)
    _validate_lists(pub, rows)
    times = [r['rank_replay_wall_s'] for r in rows if 'rank_replay_wall_s' in r]
    return {'phase': 'candidate_list_lock', 'decision': 'LISTS_LOCKED', 'public_sha256': PUBLIC_SHA,
            'artificial_sha256': ARTIFICIAL_SHA, 'rule': RULE, 'rows': rows,
            'selection_counts': dict(Counter(row['selection'] for row in rows)),
            'original_ranked_beams_replayed_exactly': len(times),
            'total_original_mappings_replayed': sum(r.get('mappings_replayed', 0) for r in rows),
            'rank_replay_s_median': statistics.median(times), 'rank_replay_s_max': max(times),
            'rank_replay_s_cap_per_scene': RANK_CAP_S}


def _validate_lists(pub, rows):
    require(len(rows) == len(pub['rows']), 'Wrong candidate-lock length')
    for received, row in zip(pub['rows'], rows, strict=True):
        require(_input_row(received) == _input_row(row) and row['public_state'] == received['state'],
                'Anon rank-list binding differs')
        selected = row['selected_original_ranks']
        if row['public_state'] == 'original_refusal':
            require(selected == [] and row['selection'] == 'original_refusal', 'Must preserve original refusal')
            continue
        require(len(set(selected)) == len(selected) == WIDTH and selected[:PROTECTED] == list(range(1, PROTECTED+1))
                and all(type(x) is int and 1 <= x <= math.factorial(row['n']) for x in selected),
                'Malformed fixed-width list')
        if row['public_state'] == 'affine_available':
            novel = [i for i in selected if i > WIDTH]
            require(row['original_prefix_exact'] is True and row['mappings_replayed'] == math.factorial(row['n'])
                    and row['novel_original_ranks'] == novel and len(novel) <= WIDTH - PROTECTED
                    and ((row['selection'] == 'replaced') if novel
                         else (row['selection'] in ('no_novel_support', 'tied_at_replacement_boundary')))
                    and selected == [*range(1, PROTECTED+1), *novel, *range(PROTECTED+1, WIDTH + 1 - len(novel))],
                    'Available-scene list violates protected prefix or restore rule')
        else:
            require(selected == list(ORIGINAL) and row['selection'] == 'fallback_original_32',
                    'Unavailable scene did not fall back to original list')


def coverage_summary(rows):
    rescued = [r['opaque_id'] for r in rows if not r['baseline_covered'] and r['selected_covered']]
    lost = [r['opaque_id'] for r in rows if r['baseline_covered'] and not r['selected_covered']]
    before = sum(r['baseline_covered'] for r in rows)
    after = sum(r['selected_covered'] for r in rows)
    return {'decision': 'PASS_AFFINE_COVERAGE_ONLY' if rescued and not lost else 'STOP_AFFINE_COVERAGE',
            'n_complete_truth_bijections': len(rows), 'original_covered': before, 'selected_covered': after,
            'net_gain': after-before, 'rescued': rescued, 'lost': lost}


def lookup_coverage(pub, expected_lock_sha, sources):
    """Read the historical rank receipt only after verifying a sealed candidate list."""
    require(re.fullmatch('[a-f0-9]{64}', expected_lock_sha) is not None, 'Supply the printed shortlist-lock SHA-256')
    lock = frozen._load_locked(LIST)
    require(digest(LIST) == expected_lock_sha and lock['phase'] == 'candidate_list_lock'
            and lock['decision'] == 'LISTS_LOCKED' and lock['rule'] == RULE
            and lock['source_sha256'] == sources and lock['public_sha256'] == PUBLIC_SHA
            and lock['read_boundary']['historical_truth_rank_receipts_opened'] == 0
            and lock['formal_test_receipt_sha256_before_and_after'] == gate.FORMAL_SHA,
            'Shortlist is not bound to the current frozen rule and receipt')
    _validate_lists(pub, lock['rows'])

    # This is the only access to any truth-derived UF artifact in this runner.
    source = frozen._read(PRIOR_RANK, PRIOR_RANK_SHA)
    require(source['batch_id'] == frozen.RUN_ID and source['full_batch_families'] == 48
            and source['replayed_families'] == source['replayed_prefixes_exactly_equal'] == 29
            and source['original_width'] == WIDTH and source['new_predictions_or_scores'] is False
            and source['prediction_lock_sha256'] == frozen.BINDINGS['predictions/predictions_frozen.json']
            and source['public_manifest_sha256'] == frozen.BINDINGS['predictions/public_manifest.json']
            and source['UF_job_sha256'] == frozen.BINDINGS['predictions/UF_job.json']
            and source['formal_test_receipt_sha256_only'] == gate.FORMAL_SHA,
            'Wrong historical coverage denominator or prediction provenance')
    by_sid = {r['opaque_id']: r for r in lock['rows']}
    rows = []
    for h in source['rows']:
        sid, n, truth_rank = h['opaque_id'], h['n'], h['truth_rank']
        row = by_sid[sid]
        require(row['public_state'] != 'original_refusal' and n == row['n']
                and 1 <= truth_rank <= h['mappings_ranked'] == math.factorial(n)
                and source['scene_input_sha256'][sid] == {'result_sha256': row['result_sha256'],
                                                          'camera_json_sha256': row['camera_sha256'],
                                                          'raw_batch_sha256': row['input_sha256']},
                f'Historical true rank has different public provenance: {sid}')
        rows.append({'opaque_id': sid, 'n': n, 'original_truth_rank': truth_rank,
                     'baseline_covered': truth_rank <= WIDTH, 'selected_covered': truth_rank in row['selected_original_ranks'],
                     'public_state': row['public_state'], 'selection': row['selection']})
    summary = coverage_summary(rows)
    require(len(rows) == len({r['opaque_id'] for r in rows}) == 29 and summary['original_covered'] == 20,
            'Historical coverage baseline does not replay')
    return {'phase': 'postlock_coverage_only', **summary, 'prior_rank_receipt_sha256': PRIOR_RANK_SHA,
            'candidate_list_lock_sha256': expected_lock_sha, 'public_sha256': PUBLIC_SHA, 'rule': RULE,
            'full_development_roster': len(lock['rows']), 'rows': rows,
            'changed_scenes_full_roster': sum(r['selection'] == 'replaced' for r in lock['rows']),
            'changed_scenes_coverage_denominator': sum(r['selection'] == 'replaced' for r in rows),
            'added_candidates_full_roster': sum(len(r.get('novel_original_ranks', [])) for r in lock['rows'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('lock', 'score'))
    parser.add_argument('--lock-sha', help='Required for score, forbidden during lock')
    args = parser.parse_args()
    if (args.phase == 'score') != bool(args.lock_sha):
        parser.error('Supply --lock-sha only in the separate score phase')
    out = LIST if args.phase == 'lock' else COVERAGE
    require(not out.exists() and not out.with_suffix('.json.sha256').exists(), 'Refusing to overwrite a sealed result')
    formal, sources = digest(gate.FORMAL), source_hashes()
    require(formal == gate.FORMAL_SHA, 'Official test receipt changed')
    runtime = frozen._registered_runtime()
    require(all(os.environ.get(k) == '1' for k in gate.THREADS), 'Set single-thread environment before imports')
    resource.setrlimit(resource.RLIMIT_AS, (gate.CAP_BYTES, gate.CAP_BYTES))
    pub = _load_gates()
    pools = []
    if args.phase == 'lock':
        from threadpoolctl import threadpool_info, threadpool_limits
        import scipy.linalg
        import scipy.optimize
        with threadpool_limits(limits=1):
            phase = lock_shortlists(pub)
            pools = threadpool_info()
            require(pools and all(p['num_threads'] == 1 for p in pools), 'Unexpected number of native threads')
    else:
        phase = lookup_coverage(pub, args.lock_sha, sources)
    require(digest(gate.FORMAL) == formal and source_hashes() == sources, 'Formal receipt or source bytes changed')
    result = {**phase, 'source_sha256': sources, 'formal_test_receipt_sha256_before_and_after': formal,
              'read_boundary': {'formal_test': 'sha256_only',
                                'historical_truth_rank_receipts_opened': int(args.phase == 'score'),
                                'score_table_or_label_archive_opened': 0, 'pixels_or_private_state_opened': 0,
                                'existing_prediction_diagnostics_used': 'original_prefix_only' if args.phase == 'lock' else False,
                                'new_pose_fits_or_end_to_end_predictions': 0},
              'environment': {'runtime': runtime, 'native_threads': [p['num_threads'] for p in pools],
                              'address_space_cap_bytes': gate.CAP_BYTES,
                              'process_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    print(phase['decision'], frozen._save(out, frozen._encode(result)), flush=True)


if __name__ == '__main__':
    main()
