"""Explain five locked development refusals; do not run or alter a predictor."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import numpy as np

from dualstar.evaluation.v4_candidate_metrics import FIELDS, score_scene, truth_camera
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write


BATCH = 'v4_ua_bridge_pair_v1'
RUN = ROOT / 'runs' / f'{BATCH}_guarded_v2'
OUT = ROOT / 'runs/20261130_v4_ua_bridge_refusal_audit_v1'
DATA = ROOT / 'data/v4_fresh_dev' / BATCH / 'payload'
SELF = Path(__file__).resolve()
EVALUATOR = 'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py'
LOCK = 'predictions/predictions_frozen.json'
SUMMARY = 'scoring/summary.json'
EVALUATION = 'scoring/initial_evaluation.json'
AUTH = 'scoring/score_authorization.json'
REPLAY = 'scoring/evaluation_replay.json'
PINS = {
    LOCK: '9e0c6756dd5b666bfe45ab5c9a66b8e7c8e0f44d759a8d29ddd8bda6234a1a2e',
    SUMMARY: 'e9adf9296f7d0a6c22b6256bd50d77d7379e1d4c6ad6fc7876abbe7809869fa2',
    EVALUATION: 'e24745cbc9646295d53ed3a9cd721a69a5f846346d729ddf4c3fd62a60587d41',
    AUTH: 'bb0d1b0c1c224e41e7cfed9f560e859562325c2bdfd6644b7f2b2fac0df3f5df',
    REPLAY: '6b6693184684d5ecb983989ea52df007d3eb36bc0f0c75a2660c56c38e33695e',
}
FORMAL = {'reports/20261120_v4_1_check_test_v1_test_receipt.json':
          '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'}
SIDES = ('A', 'B')
MISSING, MERGED, OWNERS, QUALITY, ADMISSION = (
    'no_scored_endpoint_detection', 'endpoint_match_marked_merged', 'endpoints_not_in_one_track',
    'same_track_not_identity_qualified', 'shared_qualified_track_scene_refused',
)
STAGES = (MISSING, MERGED, OWNERS, QUALITY, ADMISSION)


def _contiguous_from_endpoint(observations, *, start):
    frames = [f for f, _ in observations]
    frames = frames if start else frames[::-1]
    step = 1 if start else -1
    return next((i for i, (a, b) in enumerate(zip(frames, frames[1:]), 1) if b - a != step), len(frames))


def _camera_evidence(side, endpoint_frames, truth, detections, tracks, labels, frames, eligible, events):
    matched = {r['frame']: {m['target_id']: m['detection'] for m in r['matches']}
               for r in detections if r['camera'] == side}
    owners = defaultdict(list)
    by_id = {track['track_id']: track for track in tracks}
    for track in tracks:
        for ref in track['observations']:
            owners[tuple(ref)].append(track['track_id'])
    complete = {t['track_id'] for t in labels if t['front_end_stable']
                and t['stable_id'] is not None}
    require(complete <= eligible, 'Qualified identity without a complete public track')
    qualified = {t['stable_id'] for t in labels if t['track_id'] in complete}

    def for_target(target):
        first, last = endpoint_frames
        refs = [(f, matched[f].get(target)) for f in endpoint_frames]
        missing = [f for f, p in refs if p is None]
        merged = [f for f, p in refs if p is not None and frames[f]['peaks'][p]['flags']['merged']]
        if missing:
            return MISSING, {'missing_endpoint_frames': missing,
                             'missing_endpoints_in_historical_signal_subset': sum(
                                 target in truth.historical[f] for f in missing)}
        if merged:
            return MERGED, {'merged_endpoint_frames': merged}
        starts, ends = (owners[r] for r in refs)
        if target in qualified:
            require(len(starts) == len(ends) == 1 and starts == ends and starts[0] in complete,
                    'Qualified identity does not bind the two matched references')
            return ADMISSION, {}
        if len(starts) != 1 or len(ends) != 1:
            return OWNERS, {'kind': 'unowned_or_conflicting_endpoint',
                            'owners_at_endpoints': [len(starts), len(ends)]}
        if starts == ends:
            row = next(t for t in labels if t['track_id'] == starts[0])
            return QUALITY, {'front_end_stable': row['front_end_stable'], 'purity': row['purity'],
                             'id_switches': row['id_switches']}
        before, after = by_id[starts[0]], by_id[ends[0]]
        before_end, after_start = before['observations'][-1][0], after['observations'][0][0]
        gap = after_start - before_end - 1
        event_counts = Counter(e['kind'] for e in events if before_end < e['frame'] <= after_start
                               and (e.get('track_id') in (starts[0], ends[0]) or
                                    starts[0] in e.get('track_ids', ())))
        return OWNERS, {'kind': 'endpoints_owned_by_distinct_tracks',
                        'track_spans': [[first, before_end], [after_start, last]],
                        'missing_or_overlap_frames_between_spans': gap,
                        'contiguous_observations_at_seam': [_contiguous_from_endpoint(before['observations'], start=False),
                                                            _contiguous_from_endpoint(after['observations'], start=True)],
                        'before_end_reason': before['end_reason'], 'linked_tracker_events_at_seam': dict(event_counts),
                        'frames_with_matched_nonmerged_detection': sum(
                            target in m and not frames[f]['peaks'][m[target]]['flags']['merged']
                            for f, m in matched.items())}

    return for_target


def explain(row, result, truth):
    """Use the frozen labeling rules and publish no target IDs or coordinates."""
    tracking, admission = result['tracking'], result['admission']
    variant, = tracking['variants']
    tracks = {side: variant['tracking'][side]['tracks'] for side in SIDES}
    pairs = admission['selected_exposures']
    require(row['terminal'] == 'refused' and admission['admitted'] is False and result['prediction'] is None,
            'Expected a locked refusal')
    score = score_scene(frames=tracking['frames'], tracks=tracks, selected_exposures=pairs, truth=truth,
                        threshold=variant['threshold'], admitted=False, prediction=None,
                        frozen_ids={side: {t['track_id'] for t in tracks[side]} for side in SIDES})
    require({k: score['edges'][k] for k in ('TP', 'FP', 'FN')} == row['score']['edges']
            and score['losses'] == row['score']['losses'], 'Partition does not reproduce frozen loss accounting')
    assess = {}
    for side, count in zip(SIDES, admission['complete_track_counts'], strict=True):
        parents = variant['windows'][0]['cameras'][side]
        eligible = {t['track_id'] for t in parents['eligible']}
        require(len(eligible) == count, 'Public handoff and admission counts differ')
        assess[side] = _camera_evidence(side, [e[f'frame_{side.lower()}'] for e in pairs], truth[side],
                                        score['detections'], tracks[side], score['tracks'][side],
                                        {f['frame']: f for f in tracking['frames'] if f['camera'] == side},
                                        eligible, variant['tracking'][side]['events'])
    parts, failures, at_each_side = Counter(), [], {side: Counter() for side in SIDES}
    for target in score['common_ids']:
        by_side = {side: assess[side](target) for side in SIDES}
        earliest = min((s for s, _ in by_side.values()), key=STAGES.index)
        parts[earliest] += 1
        for side, (stage, _) in by_side.items():
            at_each_side[side][stage] += 1
        if earliest != ADMISSION:
            failures.append({'first_loss': earliest,
                             'sides': {s: {'stage': stage, **detail} for s, (stage, detail) in by_side.items()
                                       if stage != ADMISSION}})
    require(parts[ADMISSION] == score['losses']['admission']
            and sum(parts[s] for s in STAGES[:-1]) == score['losses']['front_end'],
            'Refusal attribution does not conserve total FN')
    failures.sort(key=lambda r: (STAGES.index(r['first_loss']), repr(r['sides'])))
    return {'scene': row['opaque_id'], 'n': row['n'], 'truth_edges': len(score['common_ids']),
            'first_loss_counts': {k: parts[k] for k in STAGES}, 'side_loss_counts': at_each_side,
            'public_complete_tracks': admission['complete_track_counts'], 'public_admission_reasons': admission['reasons'],
            'front_end_failures': failures}


def _inputs():
    check_hashes(ROOT, FORMAL)
    check_hashes(RUN, PINS)
    lock, auth, summary, evaluation, replay = (load(RUN / p) for p in (LOCK, AUTH, SUMMARY, EVALUATION, REPLAY))
    roster = summary['roster']
    require(roster == lock['roster'] == auth['roster'] == evaluation['roster']
            and len(roster) == len(set(roster)) == 16 and lock['truth_opened'] is False
            and lock['terminal_rows'] == replay['paired_runs_verified'] == 32 and replay['replayed_equal'] is True
            and replay['evaluation_sha256'] == summary['evaluation_sha256'] == PINS[EVALUATION]
            and all(d['prediction_lock_sha256'] == PINS[LOCK] for d in (auth, evaluation, replay, summary))
            and auth['batch_id'] == BATCH and auth['formal_truth_permitted'] is False
            and summary['paired']['decision'] == 'STOP_UA_BRIDGE_PAIRED_DEV'
            and summary['output_policy'] == 'candidate_only', 'Incorrect audit batch or lock state')
    evaluator_pin = auth['scoring_source_sha256'][EVALUATOR]
    check_hashes(ROOT, {EVALUATOR: evaluator_pin})
    paired = dict(zip(roster, zip(evaluation['rows']['UA'], evaluation['rows']['UAB'], strict=True), strict=True))
    rows, sources, labels = [], {}, {}
    for sid, (u, b) in paired.items():
        require(u['opaque_id'] == b['opaque_id'] == sid and u['terminal'] == b['terminal']
                and u['tracking_sha256'] == b['tracking_sha256'] == lock['shared_tracking_sha256'][sid],
                'Unpaired frozen tracking')
        if u['terminal'] != 'refused':
            continue
        require(u['score'] == b['score'] and u['admitted'] is b['admitted'] is False and b['bridge_state'] == 'no_link',
                'Refusal not equivalent across arms')
        key = f'predictions/UA/{sid}/payload/result.json'
        sources[key] = lock['scene_artifacts']['UA'][sid]['payload/result.json']
        for side in SIDES:
            rel = f'private_truth/{sid}/{side}_truth.npz'
            labels[rel] = auth['truth_files_sha256'][rel]
        rows.append((u, key))
    require(len(rows) == 5 and len(labels) == 10, 'Unexpected audit roster size')
    check_hashes(RUN, sources)
    binding = {'scope': 'posthoc_diagnostic_of_five_already_scored_synthetic_development_refusals',
               'evaluation_artifacts_sha256': PINS, 'public_tracking_sha256': sources, 'truth_archives_sha256': labels,
               'parsed_truth_fields': list(FIELDS), 'audit_sha256': digest(SELF),
               'evaluator_sha256': evaluator_pin,
               'reads_images': False, 'reads_ephemeris_or_attitude_fields': False,
               'runs_prediction_or_writes_frozen_results': False}
    return rows, binding, summary


def _read_truth(path, pin):
    require(path.is_file() and path.resolve() == path and path.stat().st_nlink == 1, 'Noncanonical label archive')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, 'Label archive differs from locked scoring manifest')
    with np.load(BytesIO(raw), allow_pickle=False) as npz:
        require(all(npz.files.count(k) == 1 for k in FIELDS), 'Missing or nonunique diagnostic label field')
        return truth_camera({k: npz[k] for k in FIELDS})


def _audited(rows, binding, summary, contacts):
    results, totals = [], Counter()
    for i, (row, src) in enumerate(rows, 1):
        sid = row['opaque_id']
        paths = {side: f'private_truth/{sid}/{side}_truth.npz' for side in SIDES}
        pins = binding['truth_archives_sha256']
        result = load(RUN / src)
        require(result['opaque_id'] == sid and result['arm'] == 'UA', 'Unexpected frozen tracking receipt')
        write(contacts / f'{i:03}.json', {'scene': sid, 'event': 'before_truth_archive_access',
                                        'registration_sha256': digest(OUT / 'registration.json'),
                                        'paths_sha256': {p: pins[p] for p in paths.values()}})
        truth = {side: _read_truth(DATA / rel, pins[rel]) for side, rel in paths.items()}
        explanation = explain(row, result, truth)
        totals.update(explanation['first_loss_counts'])
        results.append(explanation)
    losses = summary['arms']['UA']['losses']
    require(totals[ADMISSION] == losses['admission'] and sum(totals[s] for s in STAGES[:-1]) == losses['front_end']
            and sum(totals.values()) == summary['arms']['UA']['edges']['FN'], 'Audit totals differ from locked summary')
    possible = [r['scene'] for r in results if r['first_loss_counts'][MISSING] == 0]
    return {'registration_sha256': digest(OUT / 'registration.json'), 'rows': results, 'first_loss_counts': dict(totals),
            'label_contact_sha256': {p.name: digest(p) for p in sorted(contacts.iterdir())},
            'all_truth_edges_have_scored_endpoint_hits': possible,
            'tracking_only_optimistic_exact_scene_bound_fixed_detections_and_score':
                summary['arms']['UA']['scene_exact'] + len(possible)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'audit'))
    step = parser.parse_args().step
    os.umask(0o077)
    rows, binding, summary = _inputs()
    reg = OUT / 'registration.json'
    if step == 'register':
        OUT.mkdir(mode=0o700)
        write(reg, binding)
        print('REFUSAL_AUDIT_REGISTERED', digest(reg), flush=True)
        return
    require(OUT.resolve() == OUT and {p.name for p in OUT.iterdir()} == {'registration.json'}
            and load(reg) == binding, 'Audit registration changed or a prior attempt already exists')
    contacts = OUT / 'label_access'
    contacts.mkdir(mode=0o700)
    report = _audited(rows, binding, summary, contacts)
    require(_inputs()[1] == binding and load(reg) == binding, 'Frozen inputs changed during the audit')
    write(OUT / 'result.json', report)
    print('REFUSAL_AUDIT_COMPLETE', digest(OUT / 'result.json'), flush=True)


if __name__ == '__main__':
    main()
