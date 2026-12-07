"""Read-only structural audit of frozen UF rank prefixes; no labels or refits."""

from collections import Counter
from itertools import combinations
from hashlib import sha256
from importlib.metadata import version
import math
import resource
from pathlib import Path
import statistics
import sys
import time

from v4_candidate_artifacts import check_hashes, digest, load, require, write

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / RUN_ID
PRED = RUN / 'predictions'
APP = PRED / 'app'
DATA = ROOT / 'data/v4_fresh_dev' / RUN_ID
FORMAL = ROOT / 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'
WIDTH = 32
PREFIXES = (16, 32, 64, 128, 256)
ANCHOR = 24
SCAN = 64
NEAR_MAX = 3  # Within one transposition or one three-cycle.


def mapping_distance(left, right):
    """Number of changed A->B assignments (permutation Hamming distance)."""
    if len(left) != len(right):
        raise ValueError('Mappings must have the same size')
    return sum(a != b for a, b in zip(left, right))


def prefix_structure(ranked, n, width):
    prefix = [tuple(mapping) for _, mapping in ranked[:width]]
    if len(prefix) != width:
        raise ValueError(f'Need {width} mappings, have {len(prefix)}')
    distances = [mapping_distance(a, b) for a, b in combinations(prefix, 2)]
    edge_counts = Counter((i, j) for mapping in prefix for i, j in enumerate(mapping))
    total_edges = n * n
    return {
        'width': width,
        'edge_types_covered': len(edge_counts),
        'edge_type_universe': total_edges,
        'edge_type_coverage_fraction': len(edge_counts) / total_edges,
        'edge_frequency_min': min(edge_counts.values()),
        'edge_frequency_median_over_observed': statistics.median(edge_counts.values()),
        'edge_frequency_max': max(edge_counts.values()),
        'edge_frequency_cv_over_universe': _edge_frequency_cv(edge_counts, n, width),
        'pair_count': len(distances),
        'pairwise_hamming_min': min(distances),
        'pairwise_hamming_median': statistics.median(distances),
        'pairwise_hamming_mean': statistics.mean(distances),
        'pairwise_hamming_max': max(distances),
        'pairs_at_distance_2': sum(d == 2 for d in distances),
        'pairs_at_distance_3_or_less': sum(d <= NEAR_MAX for d in distances),
    }


def _edge_frequency_cv(edge_counts, n, width):
    values = [edge_counts.get((i, j), 0) for i in range(n) for j in range(n)]
    mean = statistics.mean(values)
    return statistics.pstdev(values) / mean if mean else 0.0


def boundary_structure(ranked):
    """Public structural signal; no selection, quality learning or truth lookup."""
    anchors = [mapping for _, mapping in ranked[:ANCHOR]]
    cutoff = ranked[WIDTH - 1][0]

    def row(rank, item):
        cost, mapping = item
        return {'rank': rank, 'rank_J_ratio_to_cutoff': cost / cutoff if cutoff > 0 else None,
                'nearest_anchor_distance': min(mapping_distance(mapping, other) for other in anchors)}

    tail = [row(rank, item) for rank, item in enumerate(ranked[ANCHOR:WIDTH], ANCHOR + 1)]
    outside = [row(rank, item) for rank, item in enumerate(ranked[WIDTH:SCAN], WIDTH + 1)]
    return {'redundant_tail_vs_anchors': [r for r in tail if r['nearest_anchor_distance'] <= NEAR_MAX],
            'distinct_outside_vs_anchors': [r for r in outside if r['nearest_anchor_distance'] > NEAR_MAX]}


def audit(progress=False):
    lock_path = PRED / 'predictions_frozen.json'
    lock = load(lock_path)
    reg_path = RUN / 'prediction_registration.json'
    reg = load(reg_path)
    reg_sha = digest(reg_path)
    roster = lock['roster']
    require(reg['batch_id'] == RUN_ID and len(roster) == len(set(roster)) == 48
            and reg['roster'] == roster and lock['registration_sha256'] == reg_sha
            and lock['terminal_rows'] == 96 and lock['truth_opened'] is False
            and set(roster) == set(lock['scene_artifacts']['UF']), 'Frozen UF prediction binding differs')
    formal_before = digest(FORMAL)
    require(formal_before == FORMAL_SHA, 'Official test receipt hash differs')
    require(reg['threads'] == 1 and reg['memory_bytes'] == 2 * 2**30 and reg['wall_s'] == 60,
            'Unexpected frozen resource contract')

    eval_path = RUN / 'evaluation.json'
    score = load(eval_path)
    score_sha = digest(eval_path)
    seal_path = RUN / 'evaluation_lock.json'
    seal = load(seal_path)
    replay_path = RUN / 'evaluation_replay.json'
    replay = load(replay_path)
    require(seal['evaluation_sha256'] == replay['byte_bound_evaluation_sha256'] == score_sha
            and score['prediction_lock_sha256'] == seal['prediction_lock_sha256'] == replay['prediction_lock_sha256'] == digest(lock_path)
            and replay['replayed_equal'] is True and score['paired']['decision'] == 'STOP_STRATIFIED_UF'
            and score['formal_results_modified'] is False, 'Frozen scoring evidence differs')

    public_lock = PRED / 'public_frozen.json'
    manifest_path = PRED / 'public_manifest.json'
    public = load(public_lock)
    manifest = load(manifest_path)
    require(lock['public_frozen_sha256'] == digest(public_lock)
            and public['manifest_sha256'] == digest(manifest_path)
            and manifest['roster'] == roster, 'Public snapshot binding differs')

    job_path = PRED / 'UF_job.json'
    job = load(job_path)
    require(job == reg['jobs']['UF'] and job['solver']['beam_width'] == WIDTH
            and job['solver']['baseline_method'] == 'g0-v4-rank-norm_r2-v1', 'Unexpected frozen UF solver')

    source_hashes = {p.relative_to(APP).as_posix(): reg['source_sha256'].get(p.relative_to(APP).as_posix())
                     for p in APP.rglob('*.py')}
    check_hashes(APP, source_hashes)
    runtime = {k: (sys.version.split()[0] if k == 'python' else version(k)) for k in reg['runtime']}
    require(runtime == reg['runtime'], 'Frozen runtime differs')
    # Of this standalone diagnostic process, before numerical library imports.
    resource.setrlimit(resource.RLIMIT_AS, (reg['memory_bytes'], reg['memory_bytes']))
    sys.path.insert(0, str(APP / 'dualstar_assoc'))
    from dualstar.baselines import g0_v4_rank as rank
    from dualstar.io.v4_candidate import admit_candidate, canonical_json
    from dualstar.io.v4_reader import _camera, sequence_id
    from dualstar.io.v4_tracklets import adapt_result
    from threadpoolctl import threadpool_info, threadpool_limits

    require(Path(rank.__file__).resolve().is_relative_to(APP), 'Rank module is not from frozen snapshot')
    uf_scores = score['rows']['UF']
    require([row['opaque_id'] for row in uf_scores] == roster, 'UF score roster differs')
    eligible = [row for row in uf_scores if row['mapping_scope'] == 'full_common_set' and row['complete_shortlist']]
    require(len(eligible) == 29, 'Unexpected read-only diagnostic denominator')

    rows = []
    with threadpool_limits(limits=1):
        require(all(pool['num_threads'] == 1 for pool in threadpool_info()), 'Audit must be single-threaded')
        for idx, scored in enumerate(eligible, 1):
            started = time.monotonic()
            deadline = started + reg['wall_s']
            sid = sequence_id(scored['opaque_id'])
            rel = f'{sid}/algorithm_input/camera.json'
            camera_path = DATA / 'payload/anonymous_stage' / rel
            camera_sha = digest(camera_path)
            require(manifest['files'][rel] == camera_sha, f'Public camera metadata changed: {sid}')
            folder = PRED / 'UF' / sid
            artifacts = lock['scene_artifacts']['UF'][sid]
            check_hashes(folder, artifacts)
            result_path = folder / 'payload/result.json'
            result = load(result_path)
            require(result['arm'] == 'UF' and result['opaque_id'] == sid and result['failure'] is None,
                    f'Frozen UF result differs: {sid}')
            track = result['tracking']
            track_sha = sha256(canonical_json(track)).hexdigest()
            [view] = adapt_result(track, _camera(camera_path), job['adapter'], track_sha)
            batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=track_sha)
            pred = result['prediction']
            require(batch is not None and decision == result['admission'] and scored['admitted']
                    and batch.input_hash == decision['raw_batch_sha256'] == pred['input_hash'],
                    f'Frozen rank input differs: {sid}')

            # Ranking consumes only anonymous observations and enumerated mappings.
            # Truth/identity artifacts are never opened by this program.
            ranked = sorted(rank._rankings(batch, 'norm_r2', deadline))
            enumerated_s = time.monotonic() - started
            old = pred['diagnostics']['ranked_beam']
            reproduced = [{'rank_J': value, 'mapping_columns': list(mapping)} for value, mapping in ranked[:WIDTH]]
            require(len(ranked) == pred['diagnostics']['mappings_ranked']
                    == math.factorial(len(batch.ids_a)) and not pred['diagnostics']['timed_out']
                    and len(old) == WIDTH and reproduced == old,
                    f'Frozen original top-32 mismatch: {sid}')
            metrics = [prefix_structure(ranked, len(batch.ids_a), k)
                       for k in PREFIXES if k <= len(ranked)]
            boundary = boundary_structure(ranked)
            elapsed = time.monotonic() - started
            require(elapsed <= reg['wall_s'], f'Diagnostic budget exceeded: {sid}')
            rows.append({
                'opaque_id': sid,
                'n': len(batch.ids_a),
                'mappings_ranked': len(ranked),
                'original_top32_exactly_reproduced': True,
                'rank_replay_including_io_s': enumerated_s,
                'scene_diagnostic_s': elapsed,
                'input_sha256': batch.input_hash,
                'camera_json_sha256': camera_sha,
                'result_json_sha256': artifacts['payload/result.json'],
                'prefixes': metrics,
                'boundary': boundary,
                'ranked_prefix_64': [{'rank_J': cost, 'mapping_columns': list(mapping)}
                                     for cost, mapping in ranked[:SCAN]],
            })
            if progress:
                print(f'UF_DIVERSITY_AUDIT {idx}/{len(eligible)} {sid} '
                      f"n={len(batch.ids_a)} diagnostic_s={elapsed:.3f}",
                      file=sys.stderr, flush=True)

    aggregate = []
    for width in PREFIXES:
        selected = [next(item for item in row['prefixes'] if item['width'] == width)
                    for row in rows if any(item['width'] == width for item in row['prefixes'])]
        aggregate.append({
            'width': width,
            'families': len(selected),
            'median_edge_coverage_fraction': statistics.median(x['edge_type_coverage_fraction'] for x in selected),
            'min_edge_coverage_fraction': min(x['edge_type_coverage_fraction'] for x in selected),
            'median_pairwise_hamming': statistics.median(x['pairwise_hamming_median'] for x in selected),
            'min_pairwise_hamming': min(x['pairwise_hamming_min'] for x in selected),
            'median_pairs_distance_2_fraction': statistics.median(x['pairs_at_distance_2'] / x['pair_count'] for x in selected),
            'median_edge_frequency_cv': statistics.median(x['edge_frequency_cv_over_universe'] for x in selected),
            'median_pairs_within_3_fraction': statistics.median(
                x['pairs_at_distance_3_or_less'] / x['pair_count'] for x in selected),
        })

    require(digest(FORMAL) == formal_before, 'Official test receipt changed during diagnostic')
    return {
        'kind': 'read_only_frozen_uf_rank_prefix_structure_diagnostic',
        'created_date': '2026-11-27',
        'scope': '29 already-scored UF full-bijection families; exploratory mechanism diagnosis only',
        'diagnostic_contract': {
            'formal_test_modified': False,
            'truth_archives_opened': 0,
            'identity_attribution_opened': False,
            'images_opened': 0,
            'prediction_or_refinement_rerun': False,
            'new_samples_or_scores': False,
            'selection_rule_tested': False,
            'thread_count': 1,
            'address_space_limit_bytes': reg['memory_bytes'],
            'per_family_wall_limit_s': reg['wall_s'],
        },
        'batch_id': RUN_ID,
        'full_batch_families': len(roster),
        'diagnostic_families': len(rows),
        'original_prefixes_exactly_reproduced': sum(row['original_top32_exactly_reproduced'] for row in rows),
        'total_ranked_mappings': sum(row['mappings_ranked'] for row in rows),
        'prediction_lock_sha256': digest(lock_path),
        'registration_sha256': reg_sha,
        'evaluation_sha256': score_sha,
        'public_manifest_sha256': digest(manifest_path),
        'formal_test_receipt_sha256_only': FORMAL_SHA,
        'frozen_source_sha256': source_hashes,
        'runtime': runtime,
        'timing': {'median_scene_diagnostic_s': statistics.median(r['scene_diagnostic_s'] for r in rows),
                   'max_scene_diagnostic_s': max(r['scene_diagnostic_s'] for r in rows),
                   'process_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'aggregate_prefixes': aggregate,
        'boundary_parameters': {'anchor': ANCHOR, 'width': WIDTH, 'scan_prefix': SCAN, 'near_max': NEAR_MAX},
        'boundary_counts': {
            'families_with_redundant_tail': sum(bool(row['boundary']['redundant_tail_vs_anchors']) for row in rows),
            'families_with_distinct_outside': sum(bool(row['boundary']['distinct_outside_vs_anchors']) for row in rows),
            'families_with_both': sum(bool(row['boundary']['redundant_tail_vs_anchors']
                                           and row['boundary']['distinct_outside_vs_anchors']) for row in rows),
        },
        'rows': rows,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists(), f'Refuse to overwrite: {out}')
    write(out, audit(progress=args.progress))
    print(f'UF_DIVERSITY_AUDIT_WRITTEN {digest(out)}', flush=True)


if __name__ == '__main__':
    main()
