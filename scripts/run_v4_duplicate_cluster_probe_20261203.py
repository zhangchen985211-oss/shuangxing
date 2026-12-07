"""Register/replay a bounded public-ROI mechanism probe, without formal scoring."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np

from dualstar.io.v4_reader import _camera, _exposures
import v4_f0_track_worker as frontend
from v4_1_full_dev_worker import admitted
from v4_cu_f0_doublefit_worker_20261124 import TOY_FILENAME, _fit_from_frozen_source
from v4_duplicate_cluster_refit_probe_20261203 import candidate_groups, refit_duplicate_groups
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker
from audit_v4_wa_remaining_failures_20261203 import (
    Evidence, EXPECTED_LOCK, EXPECTED_SCORE, PUBLIC, ROOT, RUN, encode, require,
)


OUT = ROOT / 'runs/20261203_v4_duplicate_cluster_mechanism_v1'
REG = OUT / 'registration.json'
SOURCES = (
    'scripts/run_v4_duplicate_cluster_probe_20261203.py',
    'scripts/v4_duplicate_cluster_refit_probe_20261203.py',
    'scripts/v4_cu_f0_doublefit_worker_20261124.py',
    'scripts/v4_cu_f0_doublefit_localization_20261124.py',
    'scripts/v4_motion_covariance_probe_20261203.py',
    'scripts/v4_f0_track_worker.py',
    'scripts/v4_1_full_dev_worker.py',
    'scripts/probe_v4_cu_f0_psf_toy_20261124.py',
    'dualstar_assoc/tests/test_duplicate_cluster_refit_probe_20261203.py',
)


def restrict_archives(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = os.fsdecode(args[0])
    if 'private_truth' in path or '/evaluation_only/' in path:
        raise RuntimeError('Private labels/geometry are outside the mechanism probe')
    if path.endswith('.npz'):
        resolved = Path(path).resolve()
        require(resolved.is_relative_to(PUBLIC) and resolved.parent.name == 'algorithm_input'
                and resolved.name in ('A.npz', 'B.npz'), 'Only materialized public image archives may be opened')


def save_new(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(document))


def register():
    ev = Evidence()
    validation = ev.read(RUN / 'prediction_registration.json')
    lock = ev.read(RUN / 'predictions/predictions_frozen.json', EXPECTED_LOCK)
    ev.pin(RUN / 'scoring/initial_evaluation.json', EXPECTED_SCORE)
    ev.pin(ROOT / 'runs/20261203_v4_wa_remaining_failures_v1/analysis.json')
    public_lock = ev.read(RUN / 'predictions/public_frozen.json', lock['public_frozen_sha256'])
    public_manifest = ev.read(RUN / 'predictions/public_manifest.json', public_lock['manifest_sha256'])
    pre = ev.read(RUN / 'presampling_registration.json')
    for relative, expected in pre['execution_contract']['source_sha256'].items():
        ev.pin(ROOT / relative, expected)
    for relative in SOURCES:
        ev.pin(ROOT / relative)
    model = SimpleNamespace(**_fit_from_frozen_source(ROOT / 'scripts' / TOY_FILENAME).__globals__)
    selected, public_files = [], {}
    for sid in validation['roster']:
        result = ev.read(RUN / f'predictions/WA/{sid}/payload/result.json',
                         lock['scene_artifacts']['WA'][sid]['payload/result.json'])
        for frame in result['tracking']['frames']:
            groups = candidate_groups(frame['peaks'], model.MIN_SEP)
            if not groups:
                continue
            side = frame['camera']
            endpoints = {p[f'frame_{side.lower()}'] for p in result['tracking']['windows'][0]['pairs']}
            require(frame['frame'] not in endpoints,
                    'Endpoint changes require a new scoring plan, not reuse of endpoint labels')
            selected.append({'opaque_id': sid, 'camera': side, 'frame': frame['frame'], 'groups': groups})
            for name in (f'{side}.npz', 'camera.json'):
                relative = f'{sid}/algorithm_input/{name}'
                public_files[relative] = public_manifest['files'][relative]
    require(selected, 'No public duplicate-cluster mechanism to test')
    ev.verify()
    save_new(REG, {
        'kind': 'duplicate_cluster_public_roi_mechanism_registration_v1',
        'scope': 'post_hoc_development_mechanism_not_independent_validation',
        'parameters': {'duplicate_max_separation_px': model.MIN_SEP,
                       'fit': 'unchanged_frozen_two_psf_predict_20261124',
                       'crop_side_px': model.SIDE, 'component_to_original_seed_max_px': 1.5,
                       'tracking': validation['jobs']['WA']['tracking'],
                       'process_model': validation['jobs']['WA']['tracking_process_model']},
        'selection': 'all_32_frozen_WA_scenes; only_public_peak_fields; no_label_branching',
        'selected': selected, 'public_image_files_sha256': public_files,
        'roster': validation['roster'], 'input_sha256': dict(sorted(ev.pins.items())),
        'planned_actions': ['pin_public_images', 'joint_refit_selected_nonendpoint_ROIs_only',
                            'replay_original_WA_tracking_on_all_32_scenes',
                            'run_modified_WA_tracking_on_all_32_scenes',
                            'compare_admission_and_unchanged_endpoint_saved_labels'],
        'association_solver_runs': 0, 'new_formal_scores': 0, 'private_truth_access': False,
        'gate': 'at_least_one_new_admission; no_lost_admission; preserve_endpoint_identity_pairs_in_all_scenes; '
                'no_increased_conflicting_or_unlabeled_complete_endpoint_tracks',
        'limitations': ['Saved endpoint agreement is not the full track-purity score.',
                        'Newly admitted scenes have not been associated or formally scored.',
                        'No independent validation or generalization claim.'],
    })
    return {'registered_groups': sum(len(r['groups']) for r in selected),
            'registration_sha256': sha256(REG.read_bytes()).hexdigest()}


def endpoint_evidence(tracking, score, changed_refs):
    output = {}
    for side in ('A', 'B'):
        selected = [p[f'frame_{side.lower()}'] for p in tracking['windows'][0]['pairs']]
        labels = {(r['frame'], m['detection']): m['target_id'] for r in score['detections']
                  if r['camera'] == side for m in r['matches']}
        complete, correct, conflicts, partial_labels = [], [], [], []
        known_switches, impure = 0, 0
        for tr in tracking['variants'][0]['tracking'][side]['tracks']:
            refs = dict(tr['observations'])
            known = [labels.get((f, p)) for f, p in tr['observations'] if (side, f, p) not in changed_refs]
            known = [x for x in known if x is not None]
            known_switches += sum(a != b for a, b in zip(known, known[1:]))
            impure += len(set(known)) > 1
            if not tr['stable'] or not set(selected) <= set(refs):
                continue
            require(not any((side, f, refs[f]) in changed_refs for f in selected), 'Modified endpoint label reuse')
            values = [labels.get((f, refs[f])) for f in selected]
            complete.append(tr['track_id'])
            if None in values:
                partial_labels.append(tr['track_id'])
            elif values[0] != values[1]:
                conflicts.append({'track_id': tr['track_id'], 'endpoint_labels': values})
            elif values[0] in score['common_ids']:
                correct.append(values[0])
        output[side] = {'complete_endpoint_tracks': len(complete), 'complete_track_ids': complete,
                        'correct_endpoint_identity_pairs': sorted(correct),
                        'conflicting_endpoint_tracks': conflicts, 'unlabeled_endpoint_tracks': partial_labels,
                        'known_label_switches_all_tracks': known_switches,
                        'mixed_known_label_tracks': impure,
                        'new_midframe_localizations_not_scored': sum(c == side for c, _, _ in changed_refs)}
    return output


def probe():
    ev = Evidence()
    registration = ev.read(REG)
    for relative, expected in registration['input_sha256'].items():
        ev.pin(ROOT / relative, expected)
    for relative, expected in registration['public_image_files_sha256'].items():
        ev.pin(PUBLIC / relative, expected)
    validation = ev.read(RUN / 'prediction_registration.json')
    evaluation = ev.read(RUN / 'scoring/initial_evaluation.json', EXPECTED_SCORE)
    scores = {row['opaque_id']: row['score'] for row in evaluation['rows']['WA']}
    model = SimpleNamespace(**_fit_from_frozen_source(ROOT / 'scripts' / TOY_FILENAME).__globals__)
    tracker = private_tracker(ARMS[1])
    cfg = validation['jobs']['WA']
    chosen = {(r['opaque_id'], r['camera'], r['frame']): r['groups'] for r in registration['selected']}
    images, scenes, fit_receipts = {}, [], []
    newly_admitted, lost_admission, endpoint_losses, endpoint_conflicts = [], [], [], []
    for sid in registration['roster']:
        original = ev.read(RUN / f'predictions/WA/{sid}/payload/result.json')['tracking']
        camera_file = PUBLIC / sid / 'algorithm_input/camera.json'
        ev.pin(camera_file)
        camera = _camera(camera_file)
        frames, changed_refs = [], set()
        for frame in original['frames']:
            key = (sid, frame['camera'], frame['frame'])
            if key not in chosen:
                frames.append(frame)
                continue
            require(candidate_groups(frame['peaks'], model.MIN_SEP) == chosen[key], 'Public selection changed')
            image_key = sid, frame['camera']
            if image_key not in images:
                archive = PUBLIC / sid / f'algorithm_input/{frame["camera"]}.npz'
                exposure = _exposures(archive, camera)
                images[image_key] = exposure
            exposure = images[image_key]
            require(float(exposure.timestamps_s[frame['frame']]) == frame['timestamp_s'], 'Exposure time differs')
            updated, attempts = refit_duplicate_groups(exposure.images[frame['frame']], frame['peaks'],
                                                       np.linalg.inv(camera.intrinsics), model)
            require(len(updated) == len(frame['peaks']), 'Joint refit changed the detection count')
            for peak, (old, new) in enumerate(zip(frame['peaks'], updated, strict=True)):
                if old != new:
                    changed_refs.add((frame['camera'], frame['frame'], peak))
            frames.append({**frame, 'peaks': updated})
            fit_receipts.append({'opaque_id': sid, 'camera': frame['camera'], 'frame': frame['frame'],
                                 'attempts': attempts, 'peaks_after_refit': updated})
        with patch.object(frontend, 'track_camera', tracker.track_camera):
            baseline = frontend.track_windows(original['frames'], original['windows'], cfg)
            require(baseline == original['variants'], f'Frozen WA tracking failed exact replay: {sid}')
            modified = {**original, 'frames': frames,
                        'variants': frontend.track_windows(frames, original['windows'], cfg)}
        _, before = admitted(original, camera, cfg)
        _, after = admitted(modified, camera, cfg)
        prior_result = json.loads((RUN / f'predictions/WA/{sid}/payload/result.json').read_bytes())
        require(before == prior_result['admission'], f'Frozen admission failed replay: {sid}')
        old_labels = endpoint_evidence(original, scores[sid], set())
        new_labels = endpoint_evidence(modified, scores[sid], changed_refs)
        if after['admitted'] and not before['admitted']:
            newly_admitted.append(sid)
        if before['admitted'] and not after['admitted']:
            lost_admission.append(sid)
        for side in ('A', 'B'):
            a, b = old_labels[side], new_labels[side]
            if not set(a['correct_endpoint_identity_pairs']) <= set(b['correct_endpoint_identity_pairs']):
                endpoint_losses.append([sid, side])
            if (len(b['conflicting_endpoint_tracks']) + len(b['unlabeled_endpoint_tracks'])
                    > len(a['conflicting_endpoint_tracks']) + len(a['unlabeled_endpoint_tracks'])):
                endpoint_conflicts.append([sid, side])
        scenes.append({'opaque_id': sid, 'was_scene_exact': scores[sid]['scene_exact'],
                       'tracking_changed': modified != original,
                       'changed_detection_refs': [list(ref) for ref in sorted(changed_refs)],
                       'admitted_before': before['admitted'], 'admitted_after': after['admitted'],
                       'admission_reasons_after': after['reasons'],
                       'complete_counts_before': before.get('complete_track_counts'),
                       'complete_counts_after': after.get('complete_track_counts'),
                       'endpoint_evidence_before': old_labels, 'endpoint_evidence_after': new_labels,
                       'modified_tracking': modified if changed_refs else None})
    ev.verify()
    promising = bool(newly_admitted and not (lost_admission or endpoint_losses or endpoint_conflicts))
    return {'kind': 'duplicate_cluster_public_roi_mechanism_result_v1',
            'scope': registration['scope'], 'registration_sha256': sha256(REG.read_bytes()).hexdigest(),
            'input_sha256': dict(sorted(ev.pins.items())), 'families': 32, 'baseline_tracking_replays_equal': 32,
            'public_image_archives_loaded': len(images), 'private_truth_archives_opened': 0,
            'association_solver_runs': 0, 'formal_new_scores': 0,
            'accepted_joint_fits': sum(a['accepted'] for r in fit_receipts for a in r['attempts']),
            'attempted_joint_fits': sum(len(r['attempts']) for r in fit_receipts),
            'changed_scenes': [r['opaque_id'] for r in scenes if r['tracking_changed']],
            'newly_admitted': newly_admitted, 'lost_admission': lost_admission,
            'lost_endpoint_identity_evidence': endpoint_losses,
            'increased_conflicting_or_unlabeled_endpoint_tracks': endpoint_conflicts,
            'decision': 'PROMISING_FRONTEND_MECHANISM_ONLY' if promising else 'DO_NOT_ADVANCE_THIS_RULE',
            'limitations': registration['limitations'], 'fits': fit_receipts, 'scenes': scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'probe', 'verify'))
    args = parser.parse_args()
    sys.addaudithook(restrict_archives)
    if args.mode == 'register':
        output = register()
    else:
        report = probe()
        path = OUT / 'result.json'
        if args.mode == 'probe':
            save_new(path, report)
        else:
            require(path.read_bytes() == encode(report), 'Mechanism replay differs')
        output = {k: report[k] for k in ('decision', 'accepted_joint_fits', 'attempted_joint_fits',
                                          'newly_admitted', 'lost_admission', 'changed_scenes')}
        output['result_sha256'] = sha256(encode(report)).hexdigest()
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
