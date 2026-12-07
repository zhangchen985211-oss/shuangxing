"""Post-lock, label-side attribution of U/UF complete tracks and accepted splits.

This is an explanatory diagnostic of the existing 48-scene development batch. It
never opens image archives, reruns localization/tracking/association, changes a
prediction, or substitutes a score. Truth NPZs are read only to attribute the
already locked detections/tracks to target identities.
"""

from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np

import dualstar.evaluation.v4_candidate_metrics as metrics
from v4_candidate_artifacts import check_hashes, digest, load, require, write

ROOT = Path(__file__).resolve().parents[1]
ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
ARMS = ('U', 'UF')
SIDES = ('A', 'B')
THRESHOLD = 5.0


def _truth_camera(path):
    require(path.is_file() and not path.is_symlink(), f'Missing or linked truth archive: {path}')
    with np.load(path, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in metrics.FIELDS}
    return metrics.truth_camera(fields)


def _frame_labels(frames, cameras):
    matched = {'A': {}, 'B': {}}
    valid = {'A': {}, 'B': {}}
    frame_index = {}
    for frame in frames:
        side, index = frame['camera'], frame['frame']
        require(side in SIDES and type(index) is int and index not in matched[side], 'Invalid/duplicate frozen frame')
        require(frame['timestamp_s'] == cameras[side].time_s[index], 'Frame timestamp differs from private truth')
        detections = metrics._detections(frame, THRESHOLD)
        matched[side][index] = metrics.match_frame(detections, cameras[side].geometry[index])
        valid[side][index] = set(detections)
        frame_index[(side, index)] = frame
    return matched, valid, frame_index


def _complete_track_rows(tracks, track_labels, selected):
    selected_set = set(selected)
    labels = {row['track_id']: row for row in track_labels}
    complete = []
    for track in tracks:
        refs = track['observations']
        selected_refs = [ref[0] for ref in refs if ref[0] in selected_set]
        if track['stable'] is True and len(selected_refs) == len(selected) and set(selected_refs) == selected_set:
            label = labels[track['track_id']]
            complete.append({'track_id': track['track_id'], 'target_id': label['stable_id'],
                             'label_status': label['label_status'], 'purity': label['purity']})
    return complete


def _split_events(result, matched, frames_by_key, cameras):
    fit = result.get('frontend_refit')
    if fit is None:
        return []
    baseline = {(f['camera'], f['frame']): f for f in fit['baseline_frames']}
    events = []
    for frame_fit in fit['frames']:
        side, index = frame_fit['camera'], frame_fit['frame']
        output_frame = frames_by_key[(side, index)]
        baseline_frame = baseline[(side, index)]
        baseline_detections = metrics._detections(baseline_frame, THRESHOLD)
        baseline_matches = metrics.match_frame(baseline_detections, cameras[side].geometry[index])
        for attempt in frame_fit['attempts']:
            if not attempt['accepted']:
                continue
            parent = attempt['source_detection']
            children = [i for i, peak in enumerate(output_frame['peaks'])
                        if peak.get('doublefit_parent') == parent
                        and i in metrics._detections(output_frame, THRESHOLD)]
            require(len(children) == 2, f'Accepted split does not expose two eligible children: {side}/{index}/{parent}')
            child_rows = [matched[side][index].get(i) for i in children]
            child_ids = [row[0] if row is not None else None for row in child_rows]
            baseline_row = baseline_matches.get(parent)
            baseline_target_id = baseline_row[0] if baseline_row is not None else None
            events.append({'camera': side, 'frame': index, 'source_detection': parent,
                           'fitted_separation_px': attempt['fitted_separation_px'],
                           'baseline_target_id': baseline_target_id,
                           'child_detection_ids': children, 'child_target_ids': child_ids,
                           'distinct_truth_targets': len([x for x in child_ids if x is not None]) == 2
                               and child_ids[0] != child_ids[1],
                           'baseline_target_preserved': baseline_target_id is not None
                               and baseline_target_id in child_ids,
                           'additional_target_recovered': baseline_target_id is not None
                               and any(x is not None and x != baseline_target_id for x in child_ids),
                           'matched_children': sum(x is not None for x in child_ids)})
    return events


def audit():
    reg = load(REG)
    pred_path = RUN / 'predictions/predictions_frozen.json'
    pred = load(pred_path)
    pred_sha = digest(pred_path)
    evaluation_path = RUN / 'evaluation.json'
    evaluation = load(evaluation_path)
    evaluation_lock = load(RUN / 'evaluation_lock.json')
    replay = load(RUN / 'evaluation_replay.json')
    auth = load(RUN / 'score_authorization.json')
    generation = load(RUN / 'generation_receipt.json')
    qa_path = DATA / 'private/generation_qa.json'
    qa = load(qa_path)
    lineage_path = DATA / 'private/lineage.json'
    lineage = load(lineage_path)

    ids = pred['roster']
    require(len(ids) == 48 and len(set(ids)) == 48
            and pred['registration_sha256'] == digest(RUN / 'prediction_registration.json')
            and pred['truth_opened'] is False and pred['terminal_rows'] == 96
            and set(pred['scene_artifacts']) == set(ARMS), 'Prediction lock or roster differs')
    require(evaluation_lock['prediction_lock_sha256'] == pred_sha
            and replay['prediction_lock_sha256'] == pred_sha and replay['replayed_equal'] is True
            and evaluation_lock['evaluation_sha256'] == digest(evaluation_path)
            and replay['byte_bound_evaluation_sha256'] == digest(evaluation_path), 'Score lock/replay differs')
    require(auth['prediction_lock_sha256'] == pred_sha and auth['roster'] == ids
            and auth['confirmation_authorized'] is False and auth['formal_truth_permitted'] is False
            and evaluation['output_policy'] == 'candidate_only' and evaluation['confirmation_risk'] is None
            and evaluation['formal_results_modified'] is False, 'Development-only score boundary differs')
    require(generation['generation_qa_sha256'] == digest(qa_path)
            and generation['lineage_sha256'] == digest(lineage_path)
            and lineage['rows'] and len(lineage['rows']) == 48, 'Generation evidence differs')
    line_by_id = {row['opaque_id']: row for row in lineage['rows']}
    require(set(line_by_id) == set(ids), 'Lineage and locked roster differ')

    # Bind all reopened label files to the two original locked score contacts.
    contacts = {}
    for phase in ('initial', 'replay'):
        phase_dir = RUN / 'label_access' / phase
        for sid in ids:
            matches = [p for p in phase_dir.glob('*.json') if load(p).get('opaque_id') == sid]
            require(len(matches) == 1, f'{phase} contact missing or duplicated for {sid}')
            contact = load(matches[0])
            contacts.setdefault(sid, {})[phase] = contact['truth_sha256']
    truth_files = qa['payload_files']
    rows = {arm: {row['opaque_id']: row for row in evaluation['rows'][arm]} for arm in ARMS}
    scene_rows, split_events = {}, []
    truth_hashes = {}
    for sid in ids:
        scene_rows[sid] = {}
        cameras = {}
        for side in SIDES:
            relative = f'private_truth/{sid}/{side}_truth.npz'
            truth_path = DATA / 'payload' / relative
            expected_sha = truth_files[relative]
            require(digest(truth_path) == expected_sha
                    and all(contacts[sid][phase][side] == expected_sha for phase in ('initial', 'replay')),
                    f'Truth binding differs: {sid}/{side}')
            truth_hashes[relative] = expected_sha
            cameras[side] = _truth_camera(truth_path)
        require(cameras['A'].target_ids == cameras['B'].target_ids, f'Target roster differs: {sid}')
        for arm in ARMS:
            artifacts = pred['scene_artifacts'][arm][sid]
            folder = RUN / 'predictions' / arm / sid
            check_hashes(folder, artifacts)
            result_path = folder / 'payload/result.json'
            require('payload/result.json' in artifacts, f'Missing frozen result for {arm}/{sid}')
            result = load(result_path)
            score_row = rows[arm][sid]
            require(result['opaque_id'] == sid and result['arm'] == arm
                    and result['tracking']['opaque_id'] == sid, f'Frozen result binding differs: {arm}/{sid}')
            track = result['tracking']
            tracks = {side: track['variants'][0]['tracking'][side]['tracks'] for side in SIDES}
            selected = result['admission']['selected_exposures']
            require(len(selected) == 2, f'Unexpected selected window: {arm}/{sid}')
            selected_by_side = {side: [p[f'frame_{side.lower()}'] for p in selected] for side in SIDES}
            matched_by_frame, valid_by_frame, frames_by_key = _frame_labels(track['frames'], cameras)
            complete_by_side, track_rows_by_side = {}, {}
            for side in SIDES:
                stable, track_rows, conflicts = metrics._label_tracks(
                    tracks[side], matched_by_frame[side], valid_by_frame[side], selected_by_side[side])
                complete = _complete_track_rows(tracks[side], track_rows, selected_by_side[side])
                scored_count = score_row['complete_track_counts'][0 if side == 'A' else 1]
                require(len(complete) == scored_count,
                        f'Complete-track recount differs for {arm}/{sid}/{side}: {len(complete)} != {scored_count}')
                complete_by_side[side] = complete
                track_rows_by_side[side] = {'conflicts': conflicts, 'all_tracks': track_rows}
            if arm == 'UF':
                split_events.extend({'opaque_id': sid, **event} for event in
                                     _split_events(result, matched_by_frame, frames_by_key, cameras))
            scene_rows[sid][arm] = {'geometry_group': line_by_id[sid]['observation_group'],
                'admitted': score_row['admitted'], 'fate': score_row['fate'],
                'admission_reasons': score_row['admission_reasons'],
                'complete_track_counts': score_row['complete_track_counts'],
                'accepted_splits_by_camera': score_row['accepted_splits_by_camera'],
                'complete_tracks': complete_by_side,
                'track_label_conflicts': {side: track_rows_by_side[side]['conflicts'] for side in SIDES},
                'edge_score': score_row['score']['edges']}

    per_camera = {}
    for side in SIDES:
        added = lost = 0
        duplicate_ids = Counter()
        no_identity = 0
        for sid in ids:
            u_tracks = scene_rows[sid]['U']['complete_tracks'][side]
            uf_tracks = scene_rows[sid]['UF']['complete_tracks'][side]
            u_ids = [row['target_id'] for row in u_tracks if row['target_id'] is not None]
            uf_ids = [row['target_id'] for row in uf_tracks if row['target_id'] is not None]
            added += len(set(uf_ids) - set(u_ids))
            lost += len(set(u_ids) - set(uf_ids))
            duplicate_ids.update({str(tid): max(0, count - 1) for tid, count in Counter(uf_ids).items()})
            no_identity += sum(row['target_id'] is None for row in uf_tracks)
        per_camera[side] = {'new_complete_target_id_count_in_UF': added,
                            'complete_target_id_count_lost_in_UF': lost,
                            'UF_duplicate_complete_track_id_excess': sum(duplicate_ids.values()),
                            'UF_unattributed_complete_tracks': no_identity}

    event_outcomes = Counter()
    by_geometry = {}
    for event in split_events:
        ids_found = [x for x in event['child_target_ids'] if x is not None]
        if len(ids_found) == 2 and ids_found[0] != ids_found[1]:
            outcome = 'two_distinct_truth_targets'
        elif len(ids_found) == 1:
            outcome = 'one_truth_target_one_unmatched_child'
        elif not ids_found:
            outcome = 'no_truth_target_matched'
        else:
            outcome = 'other'
        event['outcome'] = outcome
        event_outcomes[outcome] += 1
        by_geometry.setdefault(scene_rows[event['opaque_id']]['UF']['geometry_group'], Counter())[outcome] += 1

    transition_ids = sorted(sid for sid in ids if rows['U'][sid]['admitted'] != rows['UF'][sid]['admitted'])
    transition_detail = {}
    for sid in transition_ids:
        transition_detail[sid] = {'geometry_group': line_by_id[sid]['observation_group'],
            'admission': {arm: scene_rows[sid][arm]['admitted'] for arm in ARMS},
            'reasons': {arm: scene_rows[sid][arm]['admission_reasons'] for arm in ARMS},
            'complete_track_counts': {arm: scene_rows[sid][arm]['complete_track_counts'] for arm in ARMS},
            'accepted_splits_by_camera': scene_rows[sid]['UF']['accepted_splits_by_camera'],
            'camera_track_identity_deltas': {side: {
                'U': scene_rows[sid]['U']['complete_tracks'][side],
                'UF': scene_rows[sid]['UF']['complete_tracks'][side]} for side in SIDES},
            'fates': {arm: rows[arm][sid]['fate'] for arm in ARMS},
            'edges': {arm: rows[arm][sid]['score']['edges'] for arm in ARMS}}

    total_accepted = sum(rows['UF'][sid]['accepted_splits'] for sid in ids)
    require(len(split_events) == total_accepted == 480, 'Accepted split-event inventory differs')
    return {'batch_id': ID, 'kind': 'postlock_track_identity_attribution_only',
        'families': len(ids), 'prediction_lock_sha256': pred_sha,
        'evaluation_sha256': digest(evaluation_path), 'replay_sha256': digest(RUN / 'evaluation_replay.json'),
        'truth_archive_reads': len(truth_hashes), 'truth_reopened_after_score_lock': True,
        'images_opened': False, 'prediction_worker_or_solver_invoked': False,
        'formal_results_modified': False, 'confirmation_authorized': False,
        'score_recomputed_or_replaced': False,
        'scope': 'descriptive_postlock_attribution_on_existing_balanced_synthetic_development_batch; not new validation',
        'complete_track_recount_matches_frozen_evaluation': True,
        'admission_transition_ids': transition_ids,
        'admission_transition_detail': transition_detail,
        'complete_track_identity_deltas_by_camera': per_camera,
        'accepted_split_events': total_accepted,
        'accepted_split_child_truth_attribution': dict(sorted(event_outcomes.items())),
        'accepted_split_child_truth_attribution_by_geometry_group': {
            group: dict(sorted(counter.items())) for group, counter in sorted(by_geometry.items())},
        'accepted_split_event_rows': split_events,
        'scene_rows': scene_rows,
        'truth_input_sha256': dict(sorted(truth_hashes.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write a new immutable diagnostic JSON; refuses overwrite.')
    args = parser.parse_args()
    result = audit()
    if args.out:
        out_path = args.out.resolve()
        write(out_path, result)
        print('UF_TRACK_ATTRIBUTION_AUDITED', digest(out_path), flush=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
