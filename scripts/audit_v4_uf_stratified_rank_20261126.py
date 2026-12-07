"""Replay the original norm_r2 ranks on the locked UF endpoints, not the fits.

Only the public camera JSON and frozen tracking/configuration reconstruct each
solver input. A previously derived track-identity audit supplies the mapping to
look up after ranking. No pixel/label archives or new samples are used.
"""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from math import factorial
from pathlib import Path
import sys
import time

from v4_candidate_artifacts import check_hashes, digest, load, require, write

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / RUN_ID
PRED = RUN / 'predictions'
APP = PRED / 'app'
DATA = ROOT / 'data/v4_fresh_dev' / RUN_ID
ATTR = ROOT / 'reports/20261126_v4_uf_stratified_tracks_postlock_attribution.json'
ATTR_SHA = '411d688f5762f61d0c31a97c76faffd138e1c7e0ca473755ac2df88244b063b5'
FORMAL = ROOT / 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'
WIDTH = 32


def _true_columns(ids_a, ids_b, identities):
    labels = {side: {row['track_id']: row['target_id'] for row in identities[side]} for side in ('A', 'B')}
    left, right = ([labels[side].get(tid) for tid in ids] for side, ids in (('A', ids_a), ('B', ids_b)))
    require(left and None not in left and set(left) == set(right)
            and len(set(left)) == len(left) == len(right), 'No unique complete truth mapping in frozen tracks')
    by_label = {label: i for i, label in enumerate(right)}
    return tuple(by_label[label] for label in left)


def _rank_row(ranked, diagnostics, mapping, scored, *, sid):
    require(len(ranked) == diagnostics['mappings_ranked'] == diagnostics['mappings_possible']
            == factorial(len(mapping)), f'Incomplete original ranking replay: {sid}')
    prefix = [{'rank_J': j, 'mapping_columns': list(m)} for j, m in ranked[:WIDTH]]
    require(len(prefix) == diagnostics['mappings_completed'] == WIDTH
            and prefix == diagnostics['ranked_beam'] and not diagnostics['timed_out'],
            f'Original top-32 rank/score mismatch: {sid}')
    [(position, cost)] = [(k, j) for k, (j, m) in enumerate(ranked, 1) if m == mapping]
    cutoff = ranked[WIDTH - 1][0]
    require((position <= WIDTH) == scored['covers_truth']
            and scored['truth_shortlist_position'] == (position if position <= WIDTH else None),
            f'Frozen truth coverage differs from replay: {sid}')
    candidates = diagnostics['candidates']
    matching_fit = next((r for r in candidates if tuple(r['mapping_columns']) == mapping), None)
    require(bool(matching_fit) == scored['has_saved_truth_pose']
            and (position > WIDTH) == (scored['fate'] == 'outside_shortlist'),
            f'Frozen fit/fate differs from replay: {sid}')
    winner = candidates[0]
    require((tuple(winner['mapping_columns']) == mapping) == scored['score']['scene_exact'],
            f'Frozen winner differs from exact score: {sid}')
    return {'opaque_id': sid, 'n': len(mapping), 'baseline_km': scored['baseline_km'],
            'fate': scored['fate'], 'mappings_ranked': len(ranked), 'truth_rank': position,
            'truth_rank_J': cost, 'cutoff_32_J': cutoff, 'rank_J_delta_to_cutoff': cost - cutoff,
            'rank_J_ratio_to_cutoff': cost / cutoff if cutoff > 0 else None,
            'maps_strictly_better_than_truth': sum(j < cost for j, _ in ranked),
            'maps_tied_at_truth_score': sum(j == cost for j, _ in ranked),
            'cutoff_33_J': ranked[WIDTH][0], 'existing_truth_fit_J': matching_fit['J'] if matching_fit else None,
            'existing_winner_fit_J': winner['J'], 'original_prefix_exactly_reproduced': True}


def audit(*, progress=False):
    lock_path = PRED / 'predictions_frozen.json'
    lock = load(lock_path)
    lock_sha = digest(lock_path)
    reg_path = RUN / 'prediction_registration.json'
    reg = load(reg_path)
    reg_sha = digest(reg_path)
    roster = lock['roster']
    require(reg['batch_id'] == RUN_ID and len(roster) == len(set(roster)) == 48
            and reg['roster'] == roster and lock['registration_sha256'] == reg_sha
            and lock['terminal_rows'] == 96 and lock['truth_opened'] is False
            and set(roster) == set(lock['scene_artifacts']['UF']), 'Original prediction binding differs')
    require(digest(FORMAL) == FORMAL_SHA, 'Official test receipt hash differs')
    eval_path = RUN / 'evaluation.json'
    score = load(eval_path)
    eval_sha = digest(eval_path)
    seal_path = RUN / 'evaluation_lock.json'
    seal = load(seal_path)
    replay_path = RUN / 'evaluation_replay.json'
    replay = load(replay_path)
    require(seal['evaluation_sha256'] == replay['byte_bound_evaluation_sha256'] == eval_sha
            and score['prediction_lock_sha256'] == seal['prediction_lock_sha256'] == replay['prediction_lock_sha256'] == lock_sha
            and score['registration_sha256'] == reg_sha and replay['evaluation_lock_sha256'] == digest(seal_path)
            and replay['replayed_equal'] is True and replay['paired_runs_verified'] == 96
            and score['output_policy'] == 'candidate_only' and score['formal_results_modified'] is False
            and score['formal_truth_permitted'] is False and score['confirmation_risk'] is None
            and score['paired']['decision'] == 'STOP_STRATIFIED_UF', 'Frozen scoring evidence differs')
    require(digest(ATTR) == ATTR_SHA, 'Earlier post-lock identity audit bytes changed')
    attr = load(ATTR)
    require(attr['evaluation_sha256'] == eval_sha and attr['prediction_lock_sha256'] == lock_sha
            and attr['replay_sha256'] == digest(replay_path) and set(attr['scene_rows']) == set(roster),
            'Post-lock identities do not refer to these scores and predictions')

    public_lock = PRED / 'public_frozen.json'
    manifest_path = PRED / 'public_manifest.json'
    manifest = load(manifest_path)
    public = load(public_lock)
    require(lock['public_frozen_sha256'] == digest(public_lock) and public['registration_sha256'] == reg_sha
            and public['manifest_sha256'] == digest(manifest_path) and manifest['roster'] == roster,
            'Public camera manifest binding differs')
    job_path = PRED / 'UF_job.json'
    job = load(job_path)
    job_sha = digest(job_path)
    require(job == reg['jobs']['UF'] and job['solver'] == reg['arms']['UF']
            and job['solver']['beam_width'] == WIDTH
            and job['solver']['baseline_method'] == 'g0-v4-rank-norm_r2-v1', 'Unexpected UF solver specification')

    # Use the original code snapshot, checking every Python file before import.
    sources = {p.relative_to(APP).as_posix(): reg['source_sha256'].get(p.relative_to(APP).as_posix())
               for p in APP.rglob('*.py')}
    check_hashes(APP, sources)
    runtime = {k: (sys.version.split()[0] if k == 'python' else version(k)) for k in reg['runtime']}
    require(runtime == reg['runtime'], 'Use the frozen shuangxing runtime versions')
    sys.path.insert(0, str(APP / 'dualstar_assoc'))
    from dualstar.baselines import g0_v4_rank as rank
    from dualstar.io.v4_candidate import admit_candidate, canonical_json
    from dualstar.io.v4_reader import _camera, sequence_id
    from dualstar.io.v4_tracklets import adapt_result
    from threadpoolctl import threadpool_info, threadpool_limits

    require(Path(rank.__file__).resolve().is_relative_to(APP), 'Rank module was not loaded from the frozen snapshot')
    uf_scores = score['rows']['UF']
    require([row['opaque_id'] for row in uf_scores] == roster, 'Score row roster differs')
    eligible = [r for r in uf_scores if r['mapping_scope'] == 'full_common_set' and r['complete_shortlist']]
    require(Counter(r['fate'] for r in eligible) == {'selected': 19, 'outside_shortlist': 9, 'feasible_not_selected': 1},
            'Unexpected frozen replay denominator or fates')
    rows = []
    scene_inputs = {}
    with threadpool_limits(limits=1):
        require(all(pool['num_threads'] == 1 for pool in threadpool_info()), 'Rank replay must be single thread')
        for scored in eligible:
            sid = sequence_id(scored['opaque_id'])
            rel = f'{sid}/algorithm_input/camera.json'
            camera_path = DATA / 'payload/anonymous_stage' / rel
            camera_sha = digest(camera_path)
            require(manifest['files'][rel] == camera_sha, f'Public camera metadata changed: {sid}')
            folder = PRED / 'UF' / sid
            artifacts = lock['scene_artifacts']['UF'][sid]
            check_hashes(folder, artifacts)
            res_path = folder / 'payload/result.json'
            result = load(res_path)
            require(result['arm'] == 'UF' and result['opaque_id'] == result['tracking']['opaque_id'] == sid
                    and result['job_sha256'] == job_sha and result['failure'] is None,
                    f'Wrong frozen UF result: {sid}')
            track = result['tracking']
            track_sha = sha256(canonical_json(track)).hexdigest()
            [view] = adapt_result(track, _camera(camera_path), job['adapter'], track_sha)
            batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=track_sha)
            pred = result['prediction']
            require(batch is not None and decision == result['admission'] and scored['admitted']
                    and track_sha == scored['tracking_sha256']
                    and batch.input_hash == decision['raw_batch_sha256'] == pred['input_hash']
                    and pred['confirmation_policy'] == pred['state'] == 'candidate_only',
                    f'Original solver input could not be reproduced: {sid}')
            # Rank original observations first. Neither correct labels nor old winner
            # enter _rankings; both are used only for the post-hoc lookup/check.
            ranked = sorted(rank._rankings(batch, 'norm_r2', time.monotonic() + reg['wall_s']))
            mapping = _true_columns(batch.ids_a, batch.ids_b, attr['scene_rows'][sid]['UF']['complete_tracks'])
            rows.append(_rank_row(ranked, pred['diagnostics'], mapping, scored, sid=sid))
            scene_inputs[sid] = {'result_sha256': artifacts['payload/result.json'],
                                 'camera_json_sha256': camera_sha, 'raw_batch_sha256': batch.input_hash}
            if progress:
                print(f'UF_ORIGINAL_RANK {len(rows)}/{len(eligible)} {sid} rank={rows[-1]["truth_rank"]}',
                      file=sys.stderr, flush=True)
    outside = [row for row in rows if row['fate'] == 'outside_shortlist']
    widths = (32, 64, 128, 256, 512, 1024)
    return {'batch_id': RUN_ID, 'kind': 'postlock_original_norm_r2_rank_only_replay',
            'scope': 'already_scored_UF_complete_truth_bijections_only; no new validation or configuration',
            'full_batch_families': len(roster), 'replayed_families': len(eligible), 'original_width': WIDTH,
            'replayed_prefixes_exactly_equal': len(rows), 'total_ranked_mappings': sum(r['mappings_ranked'] for r in rows),
            'outside_top32_families': len(outside),
            'outside_top32_ranks': {r['opaque_id']: r['truth_rank'] for r in outside},
            'diagnostic_only_truth_coverage_by_prefix': {str(w): sum(r['truth_rank'] <= w for r in rows) for w in widths},
            'prediction_lock_sha256': lock_sha, 'evaluation_sha256': eval_sha, 'attribution_sha256': ATTR_SHA,
            'evaluation_replay_sha256': digest(replay_path), 'public_manifest_sha256': digest(manifest_path),
            'frozen_source_sha256': sources, 'UF_job_sha256': job_sha, 'scene_input_sha256': scene_inputs,
            'formal_test_receipt_sha256_only': FORMAL_SHA, 'runtime': runtime, 'threads': 1,
            'pixels_opened': 0, 'truth_archives_opened': 0, 'formal_results_modified': False,
            'new_predictions_or_scores': False, 'local_pose_fits_executed': 0, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write a new JSON; refuses overwrite.')
    parser.add_argument('--progress', action='store_true', help='Report each completed rank replay to stderr.')
    args = parser.parse_args()
    out = args.out.resolve() if args.out else None
    if out:
        require(not out.exists(), f'Output already exists: {out}')
    result = audit(progress=args.progress)
    if out:
        write(out, result)
        print('UF_RANK_REPLAY_AUDITED', digest(out), flush=True)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
