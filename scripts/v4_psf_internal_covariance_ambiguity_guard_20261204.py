"""Experimental causal guard for transition-only tracker covariance weighting.

The guard evaluates the fixed-scale effective and public refined covariance for
the current frame from the same predicted tracker state. It uses the effective
stream only when it does not introduce an ambiguity that is absent from the
public refined stream. This module is diagnostic and is not connected to the
production tracker.
"""

import numpy as np


def _detections(module, entry, threshold):
    detections, merged = [], []
    for j, peak in enumerate(entry['peaks']):
        if peak['score'] < threshold or peak['status'] != 'ok':
            continue
        detection = module._detection(j, peak)
        (merged if detection.merged else detections).append(detection)
    return detections, merged


def _candidate_assignment(module, active, detections, merged, timestamp, cfg):
    merged_tracks = {
        track.track_id for track in active
        if any(np.isfinite(track.cost(d, timestamp, cfg)) for d in merged)
    }
    remaining = [track for track in active if track.track_id not in merged_tracks]
    costs = np.array(
        [[track.cost(d, timestamp, cfg) for d in detections]
         for track in remaining], dtype=np.float64).reshape(len(remaining), len(detections))
    links, ambiguous_tracks, ambiguous_peaks = module._assignment(costs, cfg)
    return (costs, links, ambiguous_tracks, ambiguous_peaks, merged_tracks, remaining)


def track_camera(refined_frames, effective_frames, threshold, cfg, module):
    """Track with a per-frame ambiguity guard using only current-frame state."""
    if len(refined_frames) != len(effective_frames):
        raise ValueError('Refined and effective streams must have equal length')
    tracks, active, events, guards = [], [], [], []
    previous_frame, previous_time = None, None

    for refined_entry, effective_entry in zip(
            refined_frames, effective_frames, strict=True):
        frame, timestamp = refined_entry['frame'], refined_entry['timestamp_s']
        if (type(frame) is not int or frame < 0 or not np.isfinite(timestamp)
                or (previous_frame is not None
                    and (frame != previous_frame + 1 or timestamp <= previous_time))):
            raise ValueError('Tracking requires contiguous frames and increasing times')
        if (refined_entry.keys() != effective_entry.keys()
                or {key: value for key, value in refined_entry.items() if key != 'peaks'}
                != {key: value for key, value in effective_entry.items() if key != 'peaks'}):
            raise ValueError('Frame metadata differs between streams')
        if previous_time is not None:
            for track in active:
                track.predict(timestamp - previous_time, cfg)
        previous_frame, previous_time = frame, timestamp

        def event(kind, **details):
            events.append({'kind': kind, 'frame': frame, **details})

        refined_detections, refined_merged = _detections(module, refined_entry, threshold)
        effective_detections, effective_merged = _detections(module, effective_entry, threshold)
        if len(refined_detections) != len(effective_detections):
            raise ValueError('Detection status differs between streams')

        refined_trial = _candidate_assignment(
            module, active, refined_detections, refined_merged, timestamp, cfg)
        effective_trial = _candidate_assignment(
            module, active, effective_detections, effective_merged, timestamp, cfg)
        refined_ambiguity = bool(refined_trial[2])
        effective_ambiguity = bool(effective_trial[2])
        extra_merged_breaks = effective_trial[4] - refined_trial[4]
        use_effective = not (
            (effective_ambiguity and not refined_ambiguity)
            or (effective_ambiguity and refined_ambiguity)
            or extra_merged_breaks)
        selected = 'effective' if use_effective else 'refined'
        guards.append({
            'frame': frame,
            'selected_source': selected,
            'effective_ambiguous_track_ids': sorted(
                effective_trial[5][i].track_id for i in effective_trial[2]),
            'refined_ambiguous_track_ids': sorted(
                refined_trial[5][i].track_id for i in refined_trial[2]),
            'effective_ambiguous_peaks': sorted(
                effective_detections[j].peak for j in effective_trial[3]),
            'refined_ambiguous_peaks': sorted(
                refined_detections[j].peak for j in refined_trial[3]),
            'effective_extra_merged_break_track_ids': sorted(extra_merged_breaks),
        })

        if selected == 'effective':
            detections, merged = effective_detections, effective_merged
            links, ambiguous_tracks, ambiguous_peaks = (
                effective_trial[1], effective_trial[2], effective_trial[3])
        else:
            detections, merged = refined_detections, refined_merged
            links, ambiguous_tracks, ambiguous_peaks = (
                refined_trial[1], refined_trial[2], refined_trial[3])

        remaining = []
        for track in active:
            if any(np.isfinite(track.cost(d, timestamp, cfg)) for d in merged):
                track.end_reason = 'suspected_merge'
                event('break', track_id=track.track_id, reason=track.end_reason)
            else:
                remaining.append(track)
        active = remaining
        # The trial matrices were evaluated before removing merged tracks. In
        # the existing tracker merged detections are rare and are handled
        # before assignment; recompute exactly for the remaining active set.
        costs = np.array(
            [[track.cost(d, timestamp, cfg) for d in detections]
             for track in active], dtype=np.float64).reshape(len(active), len(detections))
        links, ambiguous_tracks, ambiguous_peaks = module._assignment(costs, cfg)
        if ambiguous_tracks:
            event('ambiguous_assignment',
                  track_ids=[active[i].track_id for i in sorted(ambiguous_tracks)],
                  peaks=[detections[j].peak for j in sorted(ambiguous_peaks)])
        survivors = []
        for i, track in enumerate(active):
            if i in ambiguous_tracks:
                track.end_reason = 'ambiguous_assignment'
                event('break', track_id=track.track_id, reason=track.end_reason)
                continue
            if i in links:
                if track.misses:
                    event('reconnect', track_id=track.track_id, missed_frames=track.misses)
                track.update(detections[links[i]], frame, timestamp)
            else:
                track.misses += 1
                track.streak = 0
                event('miss', track_id=track.track_id, missed_frames=track.misses)
                if track.misses > cfg.max_missed_frames:
                    track.end_reason = 'miss_limit'
                    event('break', track_id=track.track_id, reason=track.end_reason)
                    continue
            survivors.append(track)
        assigned = set(links.values()) | ambiguous_peaks
        for j, detection in enumerate(detections):
            if j not in assigned:
                track = module._Track.start(
                    len(tracks), detection, frame, timestamp, cfg)
                tracks.append(track)
                survivors.append(track)
                event('birth', track_id=track.track_id, peak=detection.peak)
        active = survivors

    return {'tracks': [track.record(cfg) for track in tracks],
            'events': events, 'covariance_guard': guards}


def track_camera_window_guard(refined_frames, effective_frames, threshold, cfg, module):
    """Select one complete-window result from two unlabeled tracker runs."""
    refined = module.track_camera(refined_frames, threshold, cfg)
    effective = module.track_camera(effective_frames, threshold, cfg)
    refined_ambiguity_frames = sorted(
        event['frame'] for event in refined['events']
        if event['kind'] == 'ambiguous_assignment')
    effective_ambiguity_frames = sorted(
        event['frame'] for event in effective['events']
        if event['kind'] == 'ambiguous_assignment')
    use_effective = set(effective_ambiguity_frames) <= set(refined_ambiguity_frames)
    receipt = {
        'selection_scope': 'complete_camera_window',
        'selected_source': 'effective' if use_effective else 'refined',
        'effective_ambiguity_frames': effective_ambiguity_frames,
        'refined_ambiguity_frames': refined_ambiguity_frames,
        'introduced_ambiguity_frames': sorted(
            set(effective_ambiguity_frames) - set(refined_ambiguity_frames)),
        'label_free': True,
    }
    return {
        'tracking': effective if use_effective else refined,
        'raw_effective_tracking': effective,
        'refined_tracking': refined,
        'selection_receipt': receipt,
    }
