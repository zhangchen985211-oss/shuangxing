"""Post-hoc WA diagnosis using saved prediction/score labels; never open truth."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from dualstar.io.v4_reader import _camera
from v4_1_full_dev_worker import admitted


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
OUT = ROOT / 'runs/20261203_v4_wa_remaining_failures_v1'
PUBLIC = ROOT / 'data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage'
EXPECTED_LOCK = '2ab5a4d4edff9cc26b1564ba8effcf3e68a8d449855fd2ada4c3e35ce707a243'
EXPECTED_SCORE = '4cd98941c744bcc31d385864cc03ca6720879ef914d72418e6c312d7cec11950'
# Existing two-PSF estimator's minimum accepted separation, not a tuned gate.
EXISTING_MIN_SPLIT_SEPARATION_PX = .65


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode()


def deny_private_archives(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = str(args[0])
        if 'private_truth' in path or path.endswith('.npz'):
            raise RuntimeError('This saved-label diagnosis cannot open image or truth archives')


class Evidence:
    def __init__(self):
        self.pins = {}

    def pin(self, path, expected=None):
        require(path.is_file() and not path.is_symlink(), f'Noncanonical evidence: {path}')
        digest = sha256(path.read_bytes()).hexdigest()
        key = path.relative_to(ROOT).as_posix()
        require(expected is None or expected == digest, f'Frozen hash differs: {key}')
        require(key not in self.pins or self.pins[key] == digest, f'Evidence changed: {key}')
        self.pins[key] = digest
        return digest

    def read(self, path, expected=None):
        self.pin(path, expected)
        return json.loads(path.read_bytes())

    def verify(self):
        for relative, expected in list(self.pins.items()):
            self.pin(ROOT / relative, expected)


def frontend_side(result, score, side):
    rows = [r for r in score['detections'] if r['camera'] == side]
    detected = {r['frame']: {m['target_id'] for m in r['matches']} for r in rows}
    selected = [p[f'frame_{side.lower()}'] for p in result['tracking']['windows'][0]['pairs']]
    tracks = score['tracks'][side]
    raw = {r['track_id']: r for r in result['tracking']['variants'][0]['tracking'][side]['tracks']}
    stable = {r['stable_id'] for r in tracks if r['front_end_stable'] and r['stable_id'] is not None}
    targets = []
    affected_tracks = set()
    for target in sorted(set(score['common_ids']) - stable):
        fragments = []
        for tr in tracks:
            hits = [r['frame'] for r in tr['frame_labels'] if r['target_id'] == target]
            if not hits:
                continue
            affected_tracks.add(tr['track_id'])
            fragments.append({'track_id': tr['track_id'], 'matched_frames_for_target': hits,
                              'all_saved_identity_labels': tr['frame_labels'],
                              'front_end_stable': tr['front_end_stable'],
                              'selected_unmatched_frames': tr['selected_unmatched_frames'],
                              'purity': tr['purity'], 'id_switches': tr['id_switches'],
                              'end_reason': raw[tr['track_id']]['end_reason'],
                              'observations': raw[tr['track_id']]['observations']})
        missing_ends = [i for i in selected if target not in detected[i]]
        targets.append({'target_id': target,
                        'frames_without_saved_detection_match': [i for i in sorted(detected) if target not in detected[i]],
                        'selected_frames_without_saved_detection_match': missing_ends,
                        'direct_evidence': 'selected_detection_match_missing' if missing_ends else
                            'both_endpoint_matches_exist_but_no_stable_identity_track',
                        'fragments': fragments})
    events = result['tracking']['variants'][0]['tracking'][side]['events']
    return {'stable_target_ids': sorted(stable), 'missing_stable_target_ids': [t['target_id'] for t in targets],
            'selected_frames': selected,
            'detection_totals': {k: sum(r[k] for r in rows) for k in ('TP', 'FP', 'FN')},
            'raw_track_count': len(raw),
            'id_switches_in_all_tracks': sum(t['id_switches'] for t in tracks),
            'id_switches_in_stable_identity_tracks': sum(t['id_switches'] for t in tracks if t['stable_id'] is not None),
            'targets_without_stable_identity_track': targets,
            'affected_track_events': [e for e in events if e.get('track_id') in affected_tracks
                                     or set(e.get('track_ids', [])) & affected_tracks]}


def near_coincident_peaks(result, score):
    matches = {(r['camera'], r['frame']): {m['detection']: m['target_id'] for m in r['matches']}
               for r in score['detections']}
    rows = []
    for frame in result['tracking']['frames']:
        peaks = frame['peaks']
        for i, a in enumerate(peaks):
            if a['status'] != 'ok' or a['score'] < 5:
                continue
            for j in range(i + 1, len(peaks)):
                b = peaks[j]
                if b['status'] != 'ok' or b['score'] < 5:
                    continue
                xy = [[p['location'][k] for k in ('u', 'v')] for p in (a, b)]
                distance = math.dist(*xy)
                if distance >= EXISTING_MIN_SPLIT_SEPARATION_PX:
                    continue
                labels = matches[frame['camera'], frame['frame']]
                rows.append({'camera': frame['camera'], 'frame': frame['frame'], 'peak_indices': [i, j],
                             'fitted_separation_px': distance, 'locations_px': xy,
                             'seed_locations_px': [[p.get('seed_u'), p.get('seed_v')] for p in (a, b)],
                             'saved_match_labels': [labels.get(i), labels.get(j)],
                             'split_components': ['doublefit_parent' in p for p in (a, b)]})
    return rows


def audit():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_white_acceleration_validation_20261203 import audit as locked_audit
    from v4_wa_saved_candidate_diagnostics_20261203 import diagnose_candidate

    integrity = locked_audit()
    evidence = Evidence()
    reg = evidence.read(RUN / 'prediction_registration.json')
    lock = evidence.read(RUN / 'predictions/predictions_frozen.json', EXPECTED_LOCK)
    evaluation = evidence.read(RUN / 'scoring/initial_evaluation.json', EXPECTED_SCORE)
    losses, fates, scenes, coincident = Counter(), Counter(), [], []
    for row in evaluation['rows']['WA']:
        sid, score = row['opaque_id'], row['score']
        result = evidence.read(RUN / f'predictions/WA/{sid}/payload/result.json',
                               lock['scene_artifacts']['WA'][sid]['payload/result.json'])
        camera_file = PUBLIC / sid / 'algorithm_input/camera.json'
        evidence.pin(camera_file)
        batch, decision = admitted(result['tracking'], _camera(camera_file), reg['jobs']['WA'])
        require(decision == result['admission'], f'Admission replay differs: {sid}')
        losses.update(score['losses'])
        pairs = near_coincident_peaks(result, score)
        coincident.extend({'opaque_id': sid, **p} for p in pairs)
        if score['scene_exact']:
            continue
        scene = {'opaque_id': sid, 'design_n': row['n'], 'baseline_km': row['baseline_km'],
                 'terminal': row['terminal'], 'edges': {k: score['edges'][k] for k in ('TP', 'FP', 'FN')},
                 'losses': score['losses'], 'admission': decision,
                 'frontend': {side: frontend_side(result, score, side) for side in ('A', 'B')},
                 'near_coincident_peaks': pairs}
        if row['terminal'] == 'candidate':
            scene['candidate_diagnosis'] = diagnose_candidate(result, score, batch)
            fates.update([scene['candidate_diagnosis']['fate']])
        scenes.append(scene)
    for path in (Path(__file__).resolve(), ROOT / 'scripts/v4_wa_saved_candidate_diagnostics_20261203.py',
                 ROOT / 'scripts/v4_cu_f0_doublefit_worker_20261124.py',
                 ROOT / 'scripts/probe_v4_cu_f0_psf_toy_20261124.py'):
        evidence.pin(path)
    evidence.verify()
    require(dict(losses) == {'admission': 17, 'association_misses': 10, 'extra_edges': 11, 'front_end': 9},
            'Unexpected WA loss decomposition')
    require(len(scenes) == 9 and sum(r['terminal'] == 'refused' for r in scenes) == 3,
            'Unexpected failure roster')
    return {'kind': 'v4_wa_remaining_failures_saved_label_diagnosis_v1',
            'scope': 'post_hoc_development_evidence_after_frozen_validation',
            'cohort_remains_independent_for_future_tuning': False,
            'truth_archives_opened': 0, 'image_archives_opened': 0,
            'tracker_runs': 0, 'association_solver_runs': 0, 'parameters_changed': False,
            'integrity': integrity, 'losses': dict(losses), 'candidate_fates': dict(fates),
            'near_coincident_threshold_source': 'existing frozen two-PSF MIN_SEP=.65; diagnostic only',
            'near_coincident_peaks_all_32_scenes': coincident,
            'visibility_limitation': 'Unmatched all-window identities are detection-match absences; visibility is not re-derived.',
            'scenes': scenes, 'input_sha256': dict(sorted(evidence.pins.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('write', 'verify'))
    mode = parser.parse_args().mode
    sys.addaudithook(deny_private_archives)
    payload = encode(audit())
    path = OUT / 'analysis.json'
    if mode == 'write':
        OUT.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(payload)
    else:
        require(path.read_bytes() == payload, 'Saved-label diagnosis replay differs')
    print(f'WA_FAILURE_DIAGNOSIS_{mode.upper()} sha256={sha256(payload).hexdigest()}')


if __name__ == '__main__':
    main()
