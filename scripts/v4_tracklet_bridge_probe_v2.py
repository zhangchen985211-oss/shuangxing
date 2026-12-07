"""Exploratory adjacent-exposure tracklet links from already recorded public F0 observations.

This module proposes links and can materialize a separate derived tracking view.
It keeps source online events separate from offline bridge events.
It does not modify the original tracking, admission, or predictions.
The fitted uncertainty inflation is a local diagnostic, not a calibrated probability.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dualstar.f0_tracking import TrackingConfig, _detection
from v4_candidate_artifacts import check_hashes, digest, load, require
from audit_v4_affine_trial_postlock import FORMAL, FORMAL_SHA, PINS, PRED_LOCK, ROOT, RUN
import v4_f0_track_worker as frontend


MAX_FIT_OBSERVATIONS = 5
POLICY = 'f0_adjacent_isolated_stable_tracklets_v2_event_ledger'
_I2 = np.eye(2)
UA_JOB_SHA = 'dc90786df867902cc23138a1fc996ac4c4e96ee9d84928f81ff86f058803d4d0'


def _consecutive_boundary_observations(track, direction):
    observations = track['observations']
    ordered = list(reversed(observations)) if direction == 'left' else observations
    selected = ordered[:1]
    for observation in ordered[1:MAX_FIT_OBSERVATIONS]:
        if abs(observation[0] - selected[-1][0]) != 1:
            break
        selected.append(observation)
    return list(reversed(selected)) if direction == 'left' else selected


def _design(time, origin, dt):
    return np.hstack((_I2, ((time - origin) / dt) * _I2))


def _fit_segment(observations, frames, origin, dt, cfg):
    """Fit local position and displacement per seam interval, without using the other segment."""
    designs, positions, raw_positions, raw_designs, variances = [], [], [], [], []
    for frame_id, peak_id in observations:
        frame = frames[frame_id]
        detection = _detection(peak_id, frame['peaks'][peak_id])
        design = _design(frame['timestamp_s'], origin, dt)
        whitening = np.linalg.cholesky(detection.cov)
        designs.append(np.linalg.solve(whitening, design))
        positions.append(np.linalg.solve(whitening, detection.xy))
        raw_designs.append(design)
        raw_positions.append(detection.xy)
        variances.append(float(np.linalg.eigvalsh(detection.cov)[-1]))
    design = np.vstack(designs)
    position = np.concatenate(positions)
    state, _, rank, _ = np.linalg.lstsq(design, position, rcond=None)
    if rank != 4 or not np.isfinite(state).all():
        return None
    residual = design @ state - position
    scale = max(1.0, float(residual @ residual) / (len(position) - 4))
    # Do not let a bad fit generate arbitrary slack. Bound both excess scatter
    # and individual residuals using the original one-step acceleration model.
    # This is a conservative engineering cap, not a claim of calibrated errors.
    process_var = (cfg.acceleration_sigma_rad_s2 * dt**2 / 2)**2
    if (max(variances) * (scale - 1.) > process_var
            or any(float((y - h @ state) @ (y - h @ state)) > cfg.innovation_gate_d2 * var + process_var
                   for h, y, var in zip(raw_designs, raw_positions, variances, strict=True))):
        return None
    _, upper = np.linalg.qr(design, mode='reduced')
    inverse = np.linalg.solve(upper, np.eye(4))
    covariance = inverse @ inverse.T * scale
    return state, (covariance + covariance.T) / 2, scale


def _angle(a, b):
    return math.atan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _eligible(frame, threshold):
    for i, peak in enumerate(frame['peaks']):
        if peak['status'] == 'ok' and peak['score'] >= threshold and not peak['flags']['merged']:
            yield _detection(i, peak)


def _cone_candidates(bearing, detections, limit):
    return [d.peak for d in detections if _angle(bearing, d.bearing) <= limit]


def _position_candidates(fit, frame, origin, dt, detections, gate):
    state, covariance, scale = fit
    design = _design(frame['timestamp_s'], origin, dt)
    predicted_covariance = design @ covariance @ design.T
    values = []
    for detection in detections:
        residual = detection.xy - design @ state
        innovation = predicted_covariance + scale * detection.cov
        distance = float(residual @ np.linalg.solve(innovation, residual))
        if distance <= gate:
            values.append((detection.peak, distance))
    return values


def _valid_sources(frames, tracking, threshold):
    """Validate the public tracklet references before considering any proposal."""
    require(math.isfinite(threshold) and threshold > 0, 'Invalid threshold')
    by_frame = {}
    previous = None
    for frame in frames:
        index, timestamp = frame['frame'], frame['timestamp_s']
        require(type(index) is int and index >= 0 and math.isfinite(timestamp), 'Invalid frame')
        require(previous is None or (index == previous[0] + 1 and timestamp > previous[1]),
                'Frames must be contiguous and increase in time')
        by_frame[index] = frame
        previous = index, timestamp
    require(bool(by_frame), 'No frames')
    used = set()
    for index, track in enumerate(tracking['tracks']):
        require(track['track_id'] == index and track['observations'], 'Invalid source track')
        before = None
        for reference in track['observations']:
            require(isinstance(reference, list) and len(reference) == 2, 'Invalid source reference')
            frame_id, peak_id = reference
            require(type(frame_id) is int and type(peak_id) is int and frame_id in by_frame
                    and 0 <= peak_id < len(by_frame[frame_id]['peaks']), 'Unknown source reference')
            require(before is None or frame_id > before, 'Track frames are not increasing')
            require((frame_id, peak_id) not in used, 'A localization occurs in more than one track')
            peak = by_frame[frame_id]['peaks'][peak_id]
            require(peak['status'] == 'ok' and peak['score'] >= threshold and not peak['flags']['merged'],
                    'Source does not meet the existing tracking threshold')
            used.add((frame_id, peak_id))
            before = frame_id
    return by_frame


def propose_bridges(frames, tracking, threshold, selected_frames, cfg=TrackingConfig()):
    """Propose unique links between stable, adjacent, observed tracklets.

    Both selected exposures must already have actual measurements. All competition
    checks use only public localizations; a near tie, merge, or prior ambiguous
    break is left unresolved. Neither input object is modified.
    """
    by_frame = _valid_sources(frames, tracking, threshold)
    require(len(selected_frames) == 2 and all(type(i) is int for i in selected_frames)
            and selected_frames[0] < selected_frames[1]
            and all(i in by_frame for i in selected_frames), 'Expected two selected exposures')
    first, last = selected_frames
    tracks = tracking['tracks']
    left = [t for t in tracks if t['observations'][0][0] == first and t['observations'][-1][0] < last]
    right = [t for t in tracks if t['observations'][0][0] > first and t['observations'][-1][0] == last]
    candidates, rejected = [], Counter()
    for before in left:
        for after in right:
            left_end, left_peak = before['observations'][-1]
            right_start, right_peak = after['observations'][0]
            if before['end_reason'] in ('ambiguous_assignment', 'suspected_merge'):
                rejected['explicit_ambiguous_or_merged_break'] += 1
                continue
            if before['end_reason'] not in ('miss_limit', 'end_of_window') or after['end_reason'] != 'end_of_window':
                rejected['unsupported_break'] += 1
                continue
            if right_start != left_end + 1:
                rejected['gap_or_overlap'] += 1
                continue
            a = _consecutive_boundary_observations(before, 'left')
            b = _consecutive_boundary_observations(after, 'right')
            if not before['stable'] or not after['stable'] or min(len(a), len(b)) < cfg.stable_consecutive_hits:
                rejected['insufficient_contiguous_support'] += 1
                continue
            if any(e['kind'] in ('ambiguous_assignment', 'suspected_merge') and a[0][0] <= e['frame'] <= b[-1][0]
                   for e in tracking['events']):
                rejected['boundary_ambiguity_or_merge'] += 1
                continue
            # The adapter requires every original track reference to have clear flags.
            if any(any(by_frame[f]['peaks'][p]['flags'].values())
                   for f, p in before['observations'] + after['observations']):
                rejected['source_flags'] += 1
                continue
            fl, fr = by_frame[left_end], by_frame[right_start]
            if any(peak['flags']['merged'] for frame in (fl, fr) for peak in frame['peaks']):
                rejected['merged_seam_detection'] += 1
                continue
            d0, d1 = (_detection(p, f['peaks'][p]) for p, f in ((left_peak, fl), (right_peak, fr)))
            dt = fr['timestamp_s'] - fl['timestamp_s']
            dl, dr = list(_eligible(fl, threshold)), list(_eligible(fr, threshold))
            angular_limit = min(cfg.max_step_rad, cfg.max_speed_rad_s * dt)
            # Any second observation in the physical cone vetoes the join,
            # even if a fitted likelihood prefers one by a large margin.
            if (_cone_candidates(d0.bearing, dr, angular_limit) != [right_peak]
                    or _cone_candidates(d1.bearing, dl, angular_limit) != [left_peak]):
                rejected['angular_competition_or_incompatibility'] += 1
                continue
            origin = fl['timestamp_s'] + dt / 2
            try:
                fit_before = _fit_segment(a, by_frame, origin, dt, cfg)
                fit_after = _fit_segment(b, by_frame, origin, dt, cfg)
                if fit_before is None or fit_after is None:
                    rejected['unstable_local_fit'] += 1
                    continue
                diff = fit_before[0] - fit_after[0]
                distance = float(diff @ np.linalg.solve(fit_before[1] + fit_after[1], diff))
                gate = cfg.innovation_gate_d2  # fixed numerical cap, not a 4-D confidence statement
                if not math.isfinite(distance) or not 0. <= distance <= gate:
                    rejected['incompatible_motion'] += 1
                    continue
                forward = _position_candidates(fit_before, fr, origin, dt, dr, gate)
                backward = _position_candidates(fit_after, fl, origin, dt, dl, gate)
            except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
                rejected['unstable_local_fit'] += 1
                continue
            if [peak for peak, _ in forward] != [right_peak] or [peak for peak, _ in backward] != [left_peak]:
                rejected['position_competition_or_incompatibility'] += 1
                continue
            candidates.append({'before_track_id': before['track_id'], 'after_track_id': after['track_id'],
                'boundary_frames': [left_end, right_start], 'support_counts': [len(a), len(b)],
                'state_distance_d2': distance, 'forward_position_d2': forward[0][1],
                'backward_position_d2': backward[0][1], 'scatter_inflation': [fit_before[2], fit_after[2]],
                'observations': [list(ref) for ref in before['observations'] + after['observations']]})
    left_counts = Counter(c['before_track_id'] for c in candidates)
    right_counts = Counter(c['after_track_id'] for c in candidates)
    accepted = [c for c in candidates if left_counts[c['before_track_id']] == 1
                and right_counts[c['after_track_id']] == 1]
    rejected['competing_tracklets'] += len(candidates) - len(accepted)
    return {'links': accepted, 'rejected_pairs': dict(sorted(rejected.items()))}


def _source_event(event, mapping):
    """Keep an online event tied to its source track namespace."""
    item = deepcopy(event)
    item['event_origin'] = 'online_source'
    if 'track_id' in event:
        source_id = event['track_id']
        require(source_id in mapping, 'Online event references an unknown source track')
        item['source_track_id'] = source_id
        item['derived_track_id'] = mapping[source_id]
        del item['track_id']
    if 'track_ids' in event:
        source_ids = list(event['track_ids'])
        require(all(source_id in mapping for source_id in source_ids),
                'Online event references an unknown source track set')
        item['source_track_ids'] = source_ids
        item['derived_track_ids'] = sorted({mapping[source_id] for source_id in source_ids})
        del item['track_ids']
    return item


def apply_proposals(tracking, cfg):
    """Create a separate exploratory tracking view with explicit event namespaces."""
    modified = deepcopy(tracking)
    variant, = tracking['variants']
    source_maps, all_proposals = {}, {}
    by_camera = {side: [f for f in tracking['frames'] if f['camera'] == side] for side in ('A', 'B')}
    [window] = frontend.primary_windows(tracking['windows'], cfg['exposures'])
    for side in ('A', 'B'):
        selected = [p[f'frame_{side.lower()}'] for p in window['pairs']]
        source = variant['tracking'][side]
        proposed = propose_bridges(by_camera[side], source, variant['threshold'], selected,
                                   TrackingConfig(**cfg['tracking']))
        all_proposals[side] = proposed
        joins = {x['before_track_id']: x for x in proposed['links']}
        removed = {x['after_track_id'] for x in proposed['links']}
        require(len(joins) == len(removed) == len(proposed['links']) and not set(joins) & removed,
                'Bridge references overlap')
        records, mapping, bridge_events = [], {}, []
        for old in source['tracks']:
            tid = old['track_id']
            if tid in removed:
                continue
            record = deepcopy(old)
            new_id = len(records)
            mapping[tid] = new_id
            record['track_id'] = new_id
            if tid in joins:
                link = joins[tid]
                following = source['tracks'][link['after_track_id']]
                mapping[following['track_id']] = new_id
                record['observations'] = deepcopy(link['observations'])
                streak, longest, previous = 0, 0, None
                for frame_id, _ in record['observations']:
                    streak = streak + 1 if previous is not None and frame_id == previous + 1 else 1
                    longest, previous = max(longest, streak), frame_id
                record['max_consecutive_hits'] = longest
                record['stable'] = longest >= cfg['tracking'].get('stable_consecutive_hits', 3)
                record['end_reason'] = following['end_reason']
                bridge_events.append({
                    'kind': 'exploratory_bridge',
                    'frame': link['boundary_frames'][1],
                    'event_origin': 'offline_bridge',
                    'derived_track_id': new_id,
                    'source_track_ids': [tid, following['track_id']],
                    'boundary_frames': list(link['boundary_frames']),
                })
            records.append(record)
        source_maps[side] = mapping
        if joins:
            modified['variants'][0]['tracking'][side] = {
                'tracks': records,
                'events': [_source_event(event, mapping) for event in source['events']] + bridge_events,
            }
    a, b = (modified['variants'][0]['tracking'][side] for side in ('A', 'B'))
    with patch.object(frontend, 'track_camera', side_effect=[a, b]):
        modified['variants'] = frontend.track_windows(modified['frames'], modified['windows'], cfg)
    return modified, source_maps, all_proposals

def public_probe():
    """Recompute proposals for every locked UA scene without opening labels or images."""
    check_hashes(ROOT, {FORMAL: FORMAL_SHA})
    check_hashes(RUN, {**PINS, 'predictions/UA_job.json': UA_JOB_SHA})
    lock = load(RUN / 'predictions/predictions_frozen.json')
    require(lock['truth_opened'] is False and len(lock['roster']) == 16, 'Unexpected frozen input roster')
    job = load(RUN / 'predictions/UA_job.json')
    require(job['role'] == 'dev_only' and job['release_authorized'] is False
            and job['tracking'] == asdict(TrackingConfig()), 'Unexpected frozen tracking configuration')
    rows = []
    for sid in lock['roster']:
        directory = RUN / 'predictions/UA' / sid
        check_hashes(directory, lock['scene_artifacts']['UA'][sid])
        result = load(directory / 'payload/result.json')
        trial_tracking, maps, proposals = apply_proposals(result['tracking'], job)
        [trial_window] = trial_tracking['variants'][0]['windows']
        rows.append({'opaque_id': sid, 'original_admitted': result['admission']['admitted'],
                     'original_complete_track_counts': result['admission']['complete_track_counts'],
                     'proposed_complete_track_counts': [len(trial_window['cameras'][side]['eligible'])
                                                        for side in ('A', 'B')],
                     'source_to_trial_track_ids': {side: {str(k): v for k, v in ids.items()}
                                                   for side, ids in maps.items()}, 'sides': proposals})
    return {'scope': 'exploratory_public_frozen_ua_no_truth_or_new_images',
            'prediction_lock_sha256': PINS['predictions/predictions_frozen.json'],
            'formal_receipt_sha256': FORMAL_SHA,
            'source_sha256': digest(Path(__file__).resolve()),
            'contract': {'policy': POLICY, 'max_boundary_observations': MAX_FIT_OBSERVATIONS,
                         'min_boundary_observations': TrackingConfig().stable_consecutive_hits,
                         'state_and_position_cap_d2': TrackingConfig().innovation_gate_d2,
                         'adjacent_frames_only': True, 'reuse_actual_observations_only': True,
                         'unknown_scatter_scale_is_not_calibrated_probability': True},
            'rows': rows}


if __name__ == '__main__':
    print(json.dumps(public_probe(), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True))
