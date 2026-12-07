"""Standard-library audit of the locked public transition counterfactual."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_public_transition_counterfactual_v4'
SMOKE = ROOT / 'runs/20261203_v4_psf_multitarget_public_smoke_v1'
BASE = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
PUBLIC = ROOT / 'data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    return abs(a - b) <= 3e-12 * max(1., abs(a), abs(b))


def support_map(receipts, refined_frames):
    require(len(receipts) == len(refined_frames), 'Receipt/frame counts differ')
    support = {}
    attempted = set()
    for receipt, frame in zip(receipts, refined_frames, strict=True):
        camera, frame_id = frame['camera'], frame['frame']
        require(receipt['camera'] == camera and receipt['frame'] == frame_id,
                'Fit receipt frame reference differs')
        for slot in range(len(frame['peaks'])):
            support[camera, frame_id, slot] = False
        for attempt in receipt['attempts']:
            require(type(attempt['accepted']) is bool, 'Invalid support status')
            for slot in attempt['peak_indices']:
                key = camera, frame_id, slot
                require(key in support and key not in attempted,
                        'Duplicate or invalid fit receipt reference')
                attempted.add(key)
                support[key] = attempt['accepted']
    return support


def transition_refs(original_tracking, support):
    selected, rows = set(), []
    require(len(original_tracking['variants']) == 1, 'Unexpected WA variant count')
    frame_times = {}
    for frame in original_tracking['frames']:
        camera, frame_id = frame['camera'], frame['frame']
        timestamp = frame.get('timestamp_s')
        require(isinstance(camera, str) and type(frame_id) is int
                and type(timestamp) in (int, float) and math.isfinite(timestamp),
                'Invalid timestamped baseline frame')
        key = (camera, frame_id)
        require(key not in frame_times, 'Duplicate timestamped baseline frame')
        frame_times[key] = float(timestamp)
    cameras = original_tracking['variants'][0]['tracking']
    for camera in ('A', 'B'):
        for track in cameras[camera]['tracks']:
            refs = []
            for frame, slot in track['observations']:
                key = (camera, frame, slot)
                require(key in support, 'Baseline track reference has no source status')
                require(key[:2] in frame_times, 'Baseline track reference has no timestamp')
                refs.append((key, support[key]))
            for (left, left_status), (right, right_status) in zip(refs, refs[1:]):
                if left_status == right_status or right[1] - left[1] != 1:
                    continue
                delta_t = frame_times[right[:2]] - frame_times[left[:2]]
                require(delta_t > 0, 'Adjacent baseline timestamps must increase')
                supported_ref = left if left_status else right
                selected.add(supported_ref)
                rows.append({'camera': camera, 'track_id': track['track_id'],
                             'left_ref': [left[1], left[2]], 'left_supported': left_status,
                             'right_ref': [right[1], right[2]], 'right_supported': right_status,
                             'augmented_ref': [supported_ref[1], supported_ref[2]],
                             'delta_t_s': delta_t})
    return selected, rows


def endpoint_paths(tracking, side):
    eligible = tracking['variants'][0]['windows'][0]['cameras'][side]['eligible']
    return {tuple((obs['frame'], obs['peak']) for obs in track['observations'])
            for track in eligible}


def verify_scene(scene, sid, pins):
    baseline_path = BASE / f'predictions/WA/{sid}/payload/result.json'
    smoke_path = SMOKE / f'initial/{sid}/result.json'
    baseline_payload = read(baseline_path)
    smoke = read(smoke_path)
    original = baseline_payload['tracking']
    refined = smoke['tracking']
    candidate = scene['transition_covariance_only']
    support = support_map(smoke['frames'], refined['frames'])
    selected, transitions = transition_refs(original, support)
    recorded = {(row['camera'], row['frame'], row['peak'])
                for row in candidate['covariance_receipts']}
    require(recorded == selected, f'Supported-side references differ: {sid}')
    expected_transitions = [
        {k: v for k, v in row.items() if k != 'variant'}
        for row in scene['transition_covariance_only']['transitions']
    ]
    require(Counter((r['camera'], r['track_id'], tuple(r['left_ref']), r['left_supported'],
                     tuple(r['right_ref']), r['right_supported'], tuple(r['augmented_ref']),
                     r['delta_t_s'])
                    for r in transitions)
            == Counter((r['camera'], r['track_id'], tuple(r['left_ref']), r['left_supported'],
                        tuple(r['right_ref']), r['right_supported'], tuple(r['augmented_ref']),
                        r['delta_t_s'])
                       for r in expected_transitions),
            f'Transition paths differ: {sid}')

    base_frames = {(frame['camera'], frame['frame']): frame for frame in original['frames']}
    refined_frames = {(frame['camera'], frame['frame']): frame for frame in refined['frames']}
    candidate_frames = {(frame['camera'], frame['frame']): frame
                        for frame in candidate['tracking_frames']}
    require(base_frames.keys() == refined_frames.keys() == candidate_frames.keys(),
            f'Frame references changed: {sid}')
    receipt_by_ref = {(row['camera'], row['frame'], row['peak']): row
                      for row in candidate['covariance_receipts']}
    covariance_count = 0
    strict_count = 0
    unlocalized_count = 0
    for frame_ref in base_frames:
        base_frame, refined_frame, candidate_frame = (base_frames[frame_ref],
                                                       refined_frames[frame_ref],
                                                       candidate_frames[frame_ref])
        require({k: v for k, v in base_frame.items() if k != 'peaks'}
                == {k: v for k, v in refined_frame.items() if k != 'peaks'}
                == {k: v for k, v in candidate_frame.items() if k != 'peaks'},
                'Frame metadata changed')
        require(len(base_frame['peaks']) == len(refined_frame['peaks'])
                == len(candidate_frame['peaks']), 'Detection count changed')
        for slot, (base_peak, refined_peak, candidate_peak) in enumerate(
                zip(base_frame['peaks'], refined_frame['peaks'],
                    candidate_frame['peaks'], strict=True)):
            key = (frame_ref[0], frame_ref[1], slot)
            if candidate_peak.get('location') is None:
                require(key not in selected and candidate_peak == refined_peak,
                        f'Unlocalized or selected measurement changed: {sid}/{key}')
                unlocalized_count += 1
                continue
            strict_count += 1
            if key not in selected:
                require(candidate_peak == refined_peak,
                        f'Unselected peak changed: {sid}/{key}')
                continue
            delta = (float(refined_peak['location']['u']) - float(base_peak['location']['u']),
                     float(refined_peak['location']['v']) - float(base_peak['location']['v']))
            require(candidate_peak['location']['u'] == refined_peak['location']['u']
                    and candidate_peak['location']['v'] == refined_peak['location']['v'],
                    'PSF point estimate changed')
            record = receipt_by_ref[key]
            require(close(record['delta_xy_px'][0], delta[0])
                    and close(record['delta_xy_px'][1], delta[1]),
                    'Recorded displacement differs')
            old_cov = refined_peak['location']['covariance_px2']
            new_cov = candidate_peak['location']['covariance_px2']
            expected = ((old_cov[0][0] + delta[0]**2,
                         old_cov[0][1] + delta[0]*delta[1]),
                        (old_cov[1][0] + delta[1]*delta[0],
                         old_cov[1][1] + delta[1]**2))
            for i in range(2):
                for j in range(2):
                    require(close(new_cov[i][j], expected[i][j]),
                            'Covariance outer product differs')
            require(all(k in candidate_peak['location'] for k in
                        ('bearing', 'tangent_basis', 'covariance_tangent_rad2')),
                    'Derived geometry is missing')
            covariance_count += 1

    arms = {'baseline': original, 'refined': refined,
            'candidate': {'variants': candidate['tracking']}}
    endpoint_counts = {}
    for side in ('A', 'B'):
        paths = {arm: endpoint_paths(tracking, side) for arm, tracking in arms.items()}
        endpoint_counts[side] = {
            'baseline_complete_tracks': len(paths['baseline']),
            'refined_complete_tracks': len(paths['refined']),
            'candidate_complete_tracks': len(paths['candidate']),
            'refined_retained_baseline_paths': len(paths['baseline'] & paths['refined']),
            'candidate_retained_baseline_paths': len(paths['baseline'] & paths['candidate']),
            'candidate_lost_baseline_paths': [list(map(list, path))
                                              for path in sorted(paths['baseline'] - paths['candidate'])],
            'candidate_new_paths_vs_baseline': [list(map(list, path))
                                                for path in sorted(paths['candidate'] - paths['baseline'])],
            'candidate_retained_refined_paths': len(paths['refined'] & paths['candidate']),
        }
    require(endpoint_counts == scene['endpoint_paths'],
            f'Endpoint path recount differs: {sid}')
    require(smoke['baseline_tracking_replayed_exactly']
            and smoke['baseline_admission_replayed_exactly']
            and smoke['admission_before'] == baseline_payload['admission'],
            f'Prior baseline replay receipt differs: {sid}')
    require(scene['baseline']['tracking'] == original
            and scene['refined_joint_psf']['tracking'] == refined,
            f'Saved baseline/refined tracking differs from locked input: {sid}')
    require(scene['baseline']['admission'] == baseline_payload['admission']
            and scene['refined_joint_psf']['admission'] == smoke['admission_after'],
            f'Saved baseline/refined admission differs: {sid}')
    require(strict_count == scene['strict_measurements_checked']
            and unlocalized_count == scene['unlocalized_detections_skipped'],
            f'Strict measurement denominator differs: {sid}')
    return {'transitions': len(transitions), 'selected_refs': len(selected),
            'covariance_updates': covariance_count, 'strict_measurements': strict_count,
            'unlocalized_detections': unlocalized_count,
            'endpoint_paths': endpoint_counts}


def main():
    registration = read(OUT / 'registration.json')
    for name, expected in registration['source_and_artifact_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen input changed: {name}')
    initial_lock = read(OUT / 'initial_lock.json')
    replay_lock = read(OUT / 'replay_lock.json')
    require(initial_lock['registration_sha256'] == replay_lock['registration_sha256']
            == digest(OUT / 'registration.json'), 'Run registration binding differs')
    require(initial_lock['result_sha256'] == digest(OUT / 'initial.json')
            and replay_lock['result_sha256'] == digest(OUT / 'replay.json')
            and replay_lock['byte_identical']
            and (OUT / 'initial.json').read_bytes() == (OUT / 'replay.json').read_bytes(),
            'Counterfactual replay differs')
    result = read(OUT / 'initial.json')
    require(registration['kind'] == 'public_transition_conditioned_covariance_counterfactual_registration_v4'
            and result['kind'] == 'public_transition_conditioned_counterfactual_result_v4'
            and registration['counterfactual']['strict_measurement_scope']
            == 'all_non_null_locations; null_location_detections_counted_separately_and_not_sent_to_measurement'
            and result['scene_count'] == len(registration['roster']) == 32
            and result['registration_sha256'] == digest(OUT / 'registration.json')
            and result['private_truth_access'] is False
            and result['image_pixels_read'] is False
            and result['association_solver_runs'] == result['formal_scores'] == 0,
            'Scope or denominator changed')
    counts = {sid: verify_scene(scene, sid, registration['source_and_artifact_sha256'])
              for sid, scene in zip(registration['roster'], result['scenes'], strict=True)}
    transitions = sum(row['transitions'] for row in counts.values())
    selected_refs = sum(row['selected_refs'] for row in counts.values())
    updates = sum(row['covariance_updates'] for row in counts.values())
    strict = sum(row['strict_measurements'] for row in counts.values())
    unlocalized = sum(row['unlocalized_detections'] for row in counts.values())
    require(transitions == result['aggregate']['accepted_source_transitions']
            and updates == result['aggregate']['transition_covariance_detection_updates']
            and strict == result['aggregate']['strict_measurements_checked']
            and unlocalized == result['aggregate']['unlocalized_detections_skipped'],
            'Aggregate transition counts differ')
    summary = {
        'kind': 'independent_public_transition_counterfactual_recount_v4',
        'all_checks_passed': True,
        'scenes_checked': 32,
        'transition_edges_recounted': transitions,
        'unique_supported_side_refs': selected_refs,
        'covariance_updates_recounted': updates,
        'strict_measurements_checked': strict,
        'unlocalized_detections_skipped': unlocalized,
        'byte_identical_replay': True,
        'all_unselected_measurements_preserved': True,
        'baseline_and_refined_replays_match_locks': True,
        'endpoint_path_counts_recounted': True,
        'aggregate': result['aggregate'],
        'project_accuracy_updated': False,
        'private_truth_access': False,
        'image_pixels_read': False,
        'association_solver_runs': 0,
        'formal_scores': 0,
        'registration_sha256': digest(OUT / 'registration.json'),
        'result_sha256': digest(OUT / 'initial.json'),
    }
    with (OUT / 'independent_review.json').open('xb') as stream:
        stream.write((json.dumps(summary, sort_keys=True, indent=2,
                                 ensure_ascii=False, allow_nan=False) + '\n').encode())
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
