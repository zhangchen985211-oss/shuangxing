"""Link already-attributed accepted UF children to frozen complete tracks.

Reads only frozen prediction JSON and the completed post-lock attribution report.
Does not open images, truth archives, score contacts, or rerun any model stage.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from v4_candidate_artifacts import check_hashes, digest, load, require, write

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / RUN_ID
AUDIT = ROOT / 'reports/20261126_v4_uf_stratified_tracks_postlock_attribution.json'
ARMS = ('U', 'UF')
SIDES = ('A', 'B')


def _complete_track_owners(result, attributed_scene, side):
    tracks = result['tracking']['variants'][0]['tracking'][side]['tracks']
    complete = {row['track_id']: row['target_id']
                for row in attributed_scene['UF']['complete_tracks'][side]}
    selected = {row[f'frame_{side.lower()}'] for row in result['admission']['selected_exposures']}
    owners = defaultdict(list)
    track_info = {}
    for track in tracks:
        tid = track['track_id']
        frames = {frame for frame, _ in track['observations']}
        missing = sorted(selected - frames)
        track_info[tid] = {'front_end_stable': track['stable'],
                           'selected_frame_indices': sorted(selected),
                           'selected_frames_missing': missing,
                           'complete_frontend_track': tid in complete,
                           'truth_stable_target_id': complete.get(tid)}
        for frame, detection in track['observations']:
            owners[(frame, detection)].append(tid)
    return owners, complete, track_info


def audit():
    pred_path = RUN / 'predictions/predictions_frozen.json'
    pred = load(pred_path)
    pred_sha = digest(pred_path)
    attribution = load(AUDIT)
    require(attribution['prediction_lock_sha256'] == pred_sha
            and attribution['families'] == 48
            and attribution['accepted_split_events'] == 480
            and attribution['truth_archive_reads'] == 96,
            'Prior post-lock identity attribution does not bind to frozen predictions')
    roster = pred['roster']
    require(set(roster) == set(attribution['scene_rows']), 'Roster differs from attribution report')

    results = {}
    for sid in roster:
        artifacts = pred['scene_artifacts']['UF'][sid]
        folder = RUN / 'predictions/UF' / sid
        check_hashes(folder, artifacts)
        result_path = folder / 'payload/result.json'
        require('payload/result.json' in artifacts, f'Missing frozen UF result for {sid}')
        result = load(result_path)
        require(result['opaque_id'] == sid and result['arm'] == 'UF', f'Wrong frozen result for {sid}')
        results[sid] = result

    event_rows = []
    outcomes = Counter()
    child_outcomes = Counter()
    by_geometry = defaultdict(Counter)
    by_scene = defaultdict(Counter)
    baseline_identity_lost_events = []
    for source in attribution['accepted_split_event_rows']:
        sid, side = source['opaque_id'], source['camera']
        scene = attribution['scene_rows'][sid]
        owners, complete, track_info = _complete_track_owners(results[sid], scene, side)
        child_rows = []
        for detection, truth_id in zip(source['child_detection_ids'], source['child_target_ids'], strict=True):
            track_ids = owners.get((source['frame'], detection), [])
            owner_rows = [{'track_id': tid, **track_info[tid]} for tid in track_ids]
            complete_ids = sorted({complete[tid] for tid in track_ids
                                   if tid in complete and complete[tid] is not None})
            if not owner_rows:
                child_status = 'detection_not_used_by_any_track'
            elif truth_id in complete_ids:
                child_status = 'linked_to_complete_truth_stable_track'
            elif any(owner['complete_frontend_track'] for owner in owner_rows):
                child_status = 'complete_frontend_track_but_truth_identity_ambiguous'
            else:
                child_status = 'only_incomplete_frontend_track'
            child_rows.append({'detection_id': detection, 'frame_truth_target_id': truth_id,
                               'owner_tracks': owner_rows,
                               'complete_truth_target_ids': complete_ids,
                               'handoff_status': child_status})
        truth_children = source['child_target_ids']
        complete_by_child = [set(row['complete_truth_target_ids']) for row in child_rows]
        both_exact = all(truth_id is not None and truth_id in ids
                         for truth_id, ids in zip(truth_children, complete_by_child, strict=True))
        both_distinct = (bool(complete_by_child[0]) and bool(complete_by_child[1])
                         and complete_by_child[0].isdisjoint(complete_by_child[1]))
        if both_exact and both_distinct:
            outcome = 'both_children_link_to_distinct_complete_truth_tracks'
        elif any(complete_by_child):
            outcome = 'at_least_one_child_links_to_complete_truth_track'
        else:
            outcome = 'neither_child_links_to_complete_truth_track'
        u_complete_ids = {item['target_id'] for item in scene['U']['complete_tracks'][side]
                          if item['target_id'] is not None}
        uf_complete_ids = {item['target_id'] for item in scene['UF']['complete_tracks'][side]
                           if item['target_id'] is not None}
        baseline_id = source['baseline_target_id']
        baseline_complete_in_u = baseline_id is not None and baseline_id in u_complete_ids
        baseline_complete_in_uf = baseline_id is not None and baseline_id in uf_complete_ids
        secondary_targets_in_uf_not_u = sorted({target for target in truth_children
            if target is not None and target != baseline_id and target in uf_complete_ids and target not in u_complete_ids})
        row = {**source, 'child_track_links': child_rows,
               'both_children_truth_ids_in_complete_tracks': both_exact,
               'children_link_to_distinct_complete_truth_tracks': both_distinct,
               'complete_track_link_outcome': outcome,
               'baseline_truth_identity_complete_in_U': baseline_complete_in_u,
               'baseline_truth_identity_complete_in_UF': baseline_complete_in_uf,
               'secondary_truth_identities_newly_complete_in_UF': secondary_targets_in_uf_not_u}
        event_rows.append(row)
        outcomes[outcome] += 1
        by_geometry[scene['UF']['geometry_group']][outcome] += 1
        by_scene[sid][outcome] += 1
        for child in child_rows:
            child_outcomes[child['handoff_status']] += 1
        if baseline_complete_in_u and not baseline_complete_in_uf:
            baseline_identity_lost_events.append({'opaque_id': sid, 'camera': side,
                'frame': source['frame'], 'baseline_target_id': baseline_id,
                'child_target_ids': truth_children,
                'child_handoff_statuses': [child['handoff_status'] for child in child_rows],
                'child_track_links': child_rows})

    require(len(event_rows) == 480, 'Linked split event count differs')
    transitioned = {}
    for sid in attribution['admission_transition_ids']:
        detail = attribution['admission_transition_detail'][sid]
        transitioned[sid] = {
            'geometry_group': detail['geometry_group'],
            'admission': detail['admission'],
            'reasons': detail['reasons'],
            'complete_track_counts': detail['complete_track_counts'],
            'accepted_splits_by_camera': detail['accepted_splits_by_camera'],
            'complete_track_identity_deltas': detail['camera_track_identity_deltas'],
            'fates': detail['fates'], 'edge_counts': detail['edges'],
            'accepted_split_track_link_outcomes': dict(sorted(by_scene[sid].items()))}

    focus = {}
    for sid in ('S6222', 'S1091', 'S1828', 'S6123', 'S6744', 'S1217', 'S2200', 'S6762'):
        if sid in attribution['scene_rows']:
            focus[sid] = dict(transitioned[sid] if sid in transitioned else {
                'geometry_group': attribution['scene_rows'][sid]['UF']['geometry_group'],
                'admission': {arm: attribution['scene_rows'][sid][arm]['admitted'] for arm in ARMS},
                'complete_track_counts': {arm: attribution['scene_rows'][sid][arm]['complete_track_counts'] for arm in ARMS},
                'accepted_splits_by_camera': attribution['scene_rows'][sid]['UF']['accepted_splits_by_camera'],
                'complete_track_identity_deltas': {side: {
                    arm: attribution['scene_rows'][sid][arm]['complete_tracks'][side] for arm in ARMS}
                    for side in SIDES},
                'fates': {arm: attribution['scene_rows'][sid][arm]['fate'] for arm in ARMS},
                'edge_counts': {arm: attribution['scene_rows'][sid][arm]['edge_score'] for arm in ARMS},
                'accepted_split_track_link_outcomes': dict(sorted(by_scene[sid].items()))})

    s6222_events = [row for row in event_rows if row['opaque_id'] == 'S6222' and row['camera'] == 'B']
    return {
        'batch_id': RUN_ID,
        'kind': 'postlock_frozen_split_to_complete_track_link_diagnostic',
        'scope': 'frozen_prediction_json_plus_existing_label_attribution_report_only',
        'prediction_lock_sha256': pred_sha,
        'input_attribution_sha256': digest(AUDIT.resolve()),
        'families': len(roster), 'accepted_split_events_linked': len(event_rows),
        'truth_archive_reads_this_report': 0, 'pixels_opened': 0,
        'prediction_worker_or_solver_invoked': False,
        'score_recomputed_or_replaced': False, 'formal_results_modified': False,
        'complete_track_link_outcomes': dict(sorted(outcomes.items())),
        'split_child_handoff_statuses': dict(sorted(child_outcomes.items())),
        'U_complete_baseline_identity_not_complete_in_UF_event_count': len(baseline_identity_lost_events),
        'U_complete_baseline_identity_not_complete_in_UF_events': baseline_identity_lost_events,
        'complete_track_link_outcomes_by_geometry_group': {
            group: dict(sorted(counts.items())) for group, counts in sorted(by_geometry.items())},
        'transition_scenes': transitioned, 'focus_scenes': focus,
        'S6222_B_accepted_split_events': s6222_events,
        'accepted_split_event_rows_with_track_links': event_rows,
        'source_prediction_sha256': {
            f'runs/{RUN_ID}/predictions/UF/{sid}/payload/result.json':
                pred['scene_artifacts']['UF'][sid]['payload/result.json'] for sid in roster},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='Write a new immutable JSON; refuses overwrite.')
    args = parser.parse_args()
    out = args.out.resolve()
    result = audit()
    write(out, result)
    print('UF_SPLIT_TRACK_LINK_AUDITED', digest(out), flush=True)


if __name__ == '__main__':
    main()
