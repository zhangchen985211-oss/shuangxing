"""Read-only attribution of failures in the held-out covariance-guard cohort.

This audit opens labels only after the locked shifted-mechanism evaluation.  It
does not change predictions, metrics, parameters, or the registered study.
"""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_shifted_mechanism_synthetic_v1'
OUT = RUN / 'failure_attribution.json'
FAILURE_IDS = ('P0020', 'P0025', 'P0026', 'P0027', 'P0031', 'P0052')


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def load(path):
    return json.loads(Path(path).read_bytes())


def json_number(value):
    return None if not np.isfinite(value) else float(value)


def detections(module, entry, threshold):
    found, merged = [], []
    for slot, peak in enumerate(entry['peaks']):
        if peak['score'] < threshold or peak['status'] != 'ok':
            continue
        detection = module._detection(slot, peak)
        (merged if detection.merged else found).append(detection)
    return found, merged


def trace(module, frames, threshold, cfg):
    """Replay track_camera and retain the unlabeled decisions and costs."""
    tracks, active, events, rows = [], [], [], []
    previous_frame, previous_time = None, None
    for entry in frames:
        frame, timestamp = entry['frame'], entry['timestamp_s']
        if previous_time is not None:
            for track in active:
                track.predict(timestamp - previous_time, cfg)
        previous_frame, previous_time = frame, timestamp

        def event(kind, **details):
            record = {'kind': kind, 'frame': frame, **details}
            events.append(record)
            return record

        found, merged = detections(module, entry, threshold)
        merged_ids = []
        remaining = []
        for track in active:
            if any(np.isfinite(track.cost(d, timestamp, cfg)) for d in merged):
                track.end_reason = 'suspected_merge'
                event('break', track_id=track.track_id, reason=track.end_reason)
                merged_ids.append(track.track_id)
            else:
                remaining.append(track)
        active = remaining
        active_ids = [track.track_id for track in active]
        costs = np.array(
            [[track.cost(d, timestamp, cfg) for d in found]
             for track in active], dtype=np.float64).reshape(len(active), len(found))
        links, ambiguous_tracks, ambiguous_peaks = module._assignment(costs, cfg)
        row = {
            'frame': frame,
            'timestamp_s': float(timestamp),
            'active_track_ids': active_ids,
            'detection_peaks': [d.peak for d in found],
            'costs': [[json_number(x) for x in values] for values in costs.tolist()],
            'links': [[active[i].track_id, found[j].peak]
                      for i, j in sorted(links.items())],
            'ambiguous_track_ids': sorted(active[i].track_id for i in ambiguous_tracks),
            'ambiguous_peaks': sorted(found[j].peak for j in ambiguous_peaks),
            'merged_break_track_ids': sorted(merged_ids),
            'miss_track_ids': [],
            'births': [],
        }
        if ambiguous_tracks:
            event('ambiguous_assignment',
                  track_ids=[active[i].track_id for i in sorted(ambiguous_tracks)],
                  peaks=[found[j].peak for j in sorted(ambiguous_peaks)])
        survivors = []
        for i, track in enumerate(active):
            if i in ambiguous_tracks:
                track.end_reason = 'ambiguous_assignment'
                event('break', track_id=track.track_id, reason=track.end_reason)
                continue
            if i in links:
                if track.misses:
                    event('reconnect', track_id=track.track_id, missed_frames=track.misses)
                track.update(found[links[i]], frame, timestamp)
            else:
                track.misses += 1
                track.streak = 0
                event('miss', track_id=track.track_id, missed_frames=track.misses)
                row['miss_track_ids'].append(track.track_id)
                if track.misses > cfg.max_missed_frames:
                    track.end_reason = 'miss_limit'
                    event('break', track_id=track.track_id, reason=track.end_reason)
                    continue
            survivors.append(track)
        assigned = set(links.values()) | ambiguous_peaks
        for j, detection in enumerate(found):
            if j not in assigned:
                track = module._Track.start(
                    len(tracks), detection, frame, timestamp, cfg)
                tracks.append(track)
                survivors.append(track)
                row['births'].append([track.track_id, detection.peak])
                event('birth', track_id=track.track_id, peak=detection.peak)
        active = survivors
        rows.append(row)
    return {'tracks': [track.record(cfg) for track in tracks],
            'events': events, 'rows': rows}


def origin_map(public_case, labels):
    result = {}
    for source in ('baseline', 'refined'):
        result[source] = {}
        frames = public_case[f'{source}_frames']
        rows = labels['origins'][source]
        for frame, origins in zip(frames, rows, strict=True):
            for slot, identity in enumerate(origins):
                result[source][frame['frame'], slot] = identity
    return result


def track_summary(tracking, origins):
    tracks = []
    for track in tracking['tracks']:
        observations = [
            {'frame': frame, 'peak': peak, 'origin': origins.get((frame, peak))}
            for frame, peak in track['observations']]
        tracks.append({
            'track_id': track['track_id'],
            'stable': track['stable'],
            'end_reason': track['end_reason'],
            'observations': observations,
        })
    return tracks


def frame_refs(tracking):
    result = {}
    for track in tracking['tracks']:
        for frame, peak in track['observations']:
            result.setdefault(str(frame), []).append([track['track_id'], peak])
    return {frame: sorted(values) for frame, values in result.items()}


def event_delta(refined, effective):
    def key(event):
        return (event['frame'], event['kind'], event.get('track_id'),
                event.get('reason'), event.get('peak'),
                tuple(event.get('track_ids', [])), tuple(event.get('peaks', [])))
    a, b = Counter(key(event) for event in refined['events']), Counter(
        key(event) for event in effective['events'])
    delta = []
    for item in sorted(set(a) | set(b)):
        difference = b[item] - a[item]
        if difference:
            delta.append({'event': list(item), 'effective_minus_refined': difference})
    return delta


def cost_summary(trace_doc):
    rows = []
    for row in trace_doc['rows']:
        finite = [x for values in row['costs'] for x in values if x is not None]
        rows.append({
            'frame': row['frame'],
            'min_finite_d2': min(finite) if finite else None,
            'selected_link_costs': [
                row['costs'][row['active_track_ids'].index(track_id)]
                [row['detection_peaks'].index(peak)]
                for track_id, peak in row['links']],
            'links': row['links'],
            'miss_track_ids': row['miss_track_ids'],
            'births': row['births'],
            'ambiguous_track_ids': row['ambiguous_track_ids'],
        })
    return rows


def displacement_summary(public_case, receipt):
    refined = {frame['frame']: frame for frame in public_case['refined_frames']}
    baseline = {frame['frame']: frame for frame in public_case['baseline_frames']}
    rows = []
    for frame_receipt in receipt['covariance_intervention']:
        frame_id = frame_receipt['frame']
        changed = [item for item in frame_receipt['peaks']
                   if item['transition_applied']]
        if not changed:
            continue
        magnitudes = [float(np.linalg.norm(item['delta_xy_px'])) for item in changed]
        rows.append({
            'frame': frame_id,
            'transition_applied': True,
            'delta_norms_px': magnitudes,
            'max_delta_px': max(magnitudes),
            'mean_delta_px': float(np.mean(magnitudes)),
            'pair_fit_supported': next(item['pair_fit_supported']
                                       for item in public_case['measurement_sources']
                                       if item['frame'] == frame_id),
            'refined_xy': [[float(peak['location']['u']), float(peak['location']['v'])]
                           for peak in refined[frame_id]['peaks']],
            'baseline_xy': [[float(peak['location']['u']), float(peak['location']['v'])]
                            for peak in baseline[frame_id]['peaks']],
        })
    return rows


def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(ROOT / 'dualstar_assoc'))
    from v4_psf_temporal_guard_20261203 import private_tracker, ARMS
    prediction_doc = load(RUN / 'predictions.json')
    public_cases = {case['id']: case for case in load(RUN / 'public/sequences.json')['cases']}
    labels = load(RUN / 'labels/sequences.json')['cases']
    evaluation = load(RUN / 'evaluation.json')
    tracker = private_tracker(ARMS[1])
    cfg = tracker.TrackingConfig()
    cases = []
    for case_id in FAILURE_IDS:
        case = public_cases[case_id]
        label = labels[case_id]
        prediction = prediction_doc['cases'][case_id]
        guard = prediction['ambiguity_guard_scale_010']
        refined = trace(tracker, case['refined_frames'], 5., cfg)
        effective = trace(tracker, guard['effective_filter_frames'], 5., cfg)
        origins = origin_map(case, label)['refined']
        refined_refs, effective_refs = frame_refs(refined), frame_refs(effective)
        changed_frames = sorted(set(refined_refs) | set(effective_refs),
                                key=int)
        changed_frames = [int(frame) for frame in changed_frames
                          if refined_refs.get(str(frame), [])
                          != effective_refs.get(str(frame), [])]
        receipt = guard['covariance_intervention']
        cases.append({
            'id': case_id,
            'group': case['group'],
            'evaluation_row': next(row for row in evaluation['rows'] if row['id'] == case_id),
            'guard_selection': guard['covariance_guard_receipt'],
            'introduced_ambiguity_frames': guard['covariance_guard_receipt']['introduced_ambiguity_frames'],
            'changed_assignment_frames': changed_frames,
            'first_changed_assignment_frame': changed_frames[0] if changed_frames else None,
            'transition_displacement': displacement_summary(case, guard),
            'refined_tracks': track_summary(refined, origins),
            'effective_tracks': track_summary(effective, origins),
            'refined_frame_refs': refined_refs,
            'effective_frame_refs': effective_refs,
            'event_delta': event_delta(refined, effective),
            'refined_cost_summary': cost_summary(refined),
            'effective_cost_summary': cost_summary(effective),
        })
    report = {
        'kind': 'internal_covariance_guard_shifted_mechanism_failure_attribution_v1',
        'scope': 'read-only post-score attribution; labels opened after locked evaluation; no candidate or threshold changed',
        'run': str(RUN.relative_to(ROOT)),
        'failure_cases': list(FAILURE_IDS),
        'all_failures_selected_effective': all(
            case['guard_selection']['selected_source'] == 'effective'
            for case in cases),
        'all_failures_introduced_no_ambiguity': all(
            not case['introduced_ambiguity_frames'] for case in cases),
        'cases': cases,
    }
    OUT.write_bytes(encode(report))
    print(json.dumps({
        'output': str(OUT),
        'cases': len(cases),
        'all_failures_selected_effective': report['all_failures_selected_effective'],
        'all_failures_introduced_no_ambiguity': report['all_failures_introduced_no_ambiguity'],
        'changed_assignment_frames': {
            case['id']: case['changed_assignment_frames'] for case in cases},
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
