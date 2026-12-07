"""Causal gate schedule for persistent unsupported source runs.

The only change from the frozen tracker is the per-frame innovation gate:
after a supported-to-unsupported transition, use the wider threshold starting
at the second consecutive unsupported frame. All other tracker behavior and
all reported measurement coordinates/covariances stay unchanged.
"""

from dataclasses import replace
import math

import numpy as np


GATE_D2 = 10.5
DEFAULT_GATE_D2 = 9.21


def track_camera_with_persistent_fallback_gate(
        tracker, frames, measurement_sources, threshold, cfg):
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('Invalid tracking threshold')
    if len(frames) != len(measurement_sources):
        raise ValueError('Source-state rows must cover all frames')
    support = []
    for frame, source in zip(frames, measurement_sources, strict=True):
        if (source.get('frame') != frame.get('frame')
                or type(source.get('pair_fit_supported')) is not bool):
            raise ValueError('Source state does not match its frame')
        support.append(source['pair_fit_supported'])

    tracks, active, events = [], [], []
    previous_frame = previous_time = None
    seen_supported = False
    unsupported_run = 0
    gate_trace = []

    for index, entry in enumerate(frames):
        frame, timestamp = entry['frame'], entry['timestamp_s']
        if (type(frame) is not int or frame < 0 or not math.isfinite(timestamp)
                or (previous_frame is not None
                    and (frame != previous_frame + 1 or timestamp <= previous_time))):
            raise ValueError('Tracking requires contiguous frames and increasing times')
        supported = support[index]
        if supported:
            seen_supported = True
            unsupported_run = 0
        else:
            unsupported_run += 1
        relaxed = seen_supported and not supported and unsupported_run >= 2
        frame_cfg = (replace(cfg, innovation_gate_d2=GATE_D2)
                     if relaxed else cfg)
        gate_trace.append({
            'frame': frame,
            'pair_fit_supported': supported,
            'unsupported_run': unsupported_run,
            'gate_d2': frame_cfg.innovation_gate_d2,
        })
        if previous_time is not None:
            for track in active:
                track.predict(timestamp - previous_time, cfg)
        previous_frame, previous_time = frame, timestamp

        def event(kind, **details):
            events.append({'kind': kind, 'frame': frame, **details})

        detections, merged = [], []
        for peak_id, peak in enumerate(entry['peaks']):
            if peak['score'] < threshold:
                continue
            if peak['flags']['merged']:
                event('suspected_merge', peak=peak_id)
            if peak['status'] == 'ok':
                detection = tracker._detection(peak_id, peak)
                (merged if detection.merged else detections).append(detection)

        remaining = []
        for track in active:
            if any(math.isfinite(track.cost(detection, timestamp, frame_cfg))
                   for detection in merged):
                track.end_reason = 'suspected_merge'
                event('break', track_id=track.track_id, reason=track.end_reason)
            else:
                remaining.append(track)
        active = remaining
        costs = np.array(
            [[track.cost(detection, timestamp, frame_cfg) for detection in detections]
             for track in active], dtype=np.float64).reshape(len(active), len(detections))
        links, ambiguous_tracks, ambiguous_peaks = tracker._assignment(costs, frame_cfg)
        if ambiguous_tracks:
            event('ambiguous_assignment',
                  track_ids=[active[i].track_id for i in sorted(ambiguous_tracks)],
                  peaks=[detections[j].peak for j in sorted(ambiguous_peaks)])
        survivors = []
        for index_track, track in enumerate(active):
            if index_track in ambiguous_tracks:
                track.end_reason = 'ambiguous_assignment'
                event('break', track_id=track.track_id, reason=track.end_reason)
                continue
            if index_track in links:
                if track.misses:
                    event('reconnect', track_id=track.track_id,
                          missed_frames=track.misses)
                track.update(detections[links[index_track]], frame, timestamp)
            else:
                track.misses += 1
                track.streak = 0
                event('miss', track_id=track.track_id,
                      missed_frames=track.misses)
                if track.misses > cfg.max_missed_frames:
                    track.end_reason = 'miss_limit'
                    event('break', track_id=track.track_id, reason=track.end_reason)
                    continue
            survivors.append(track)
        assigned = set(links.values()) | ambiguous_peaks
        for peak_index, detection in enumerate(detections):
            if peak_index not in assigned:
                track = tracker._Track.start(len(tracks), detection, frame, timestamp, cfg)
                tracks.append(track)
                survivors.append(track)
                event('birth', track_id=track.track_id, peak=detection.peak)
        active = survivors

    result = {
        'tracks': [track.record(cfg) for track in tracks],
        'events': events,
    }
    return result, gate_trace
