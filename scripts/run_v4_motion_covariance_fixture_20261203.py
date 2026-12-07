"""Freeze, compare, and review one process-covariance hypothesis on 2-D fixtures."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import v4_motion_covariance_probe_20261203 as probe
from audit_v4_ua_failure_diagnostics_20261203 import EXPECTED, RUN as OLD_RUN


ROOT = probe.ROOT
RUN = ROOT / 'runs/20261203_v4_motion_covariance_fixture_v1'
SOURCE_FILES = ('scripts/v4_motion_covariance_probe_20261203.py',
                'scripts/run_v4_motion_covariance_fixture_20261203.py',
                'dualstar_assoc/tests/test_motion_covariance_probe_20261203.py',
                'dualstar_assoc/dualstar/f0_tracking.py',
                'dualstar_assoc/dualstar/geometry/essential.py',
                'scripts/audit_v4_ua_failure_diagnostics_20261203.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def publish(name, value):
    path = RUN / name
    with path.open('xb') as stream:
        stream.write(probe.canonical(value))


def original_pins():
    for relative, expected in EXPECTED.items():
        require(probe.file_sha(OLD_RUN / relative) == expected, f'Frozen experiment changed: {relative}')
    return {str((OLD_RUN / name).relative_to(ROOT)): expected for name, expected in EXPECTED.items()}


def add_case(public, private, name, frames, observations, required, group, selected=None):
    public.append({'id': name, 'group': group, 'frames': frames,
                   'selected_frames': selected or [frames[0]['frame'], frames[-1]['frame']]})
    private.append({'id': name, 'observations': observations, 'required_identities': required})


def artificial_fixtures():
    public, private = [], []
    covariance = np.eye(2) * (4e-6) ** 2

    def regular(name, times, paths, group, *, noises=None, skip=None, distractor=None, replace_identity=False):
        frames, truth = [], []
        skip = skip or {}
        for index, timestamp in enumerate(times):
            points = []
            for identity, func in enumerate(paths, 1):
                if index in skip.get(identity, ()):
                    continue
                xy = np.asarray(func(timestamp), float)
                if noises is not None:
                    xy = xy + noises[index]
                label = identity
                if replace_identity and index >= len(times) // 2:
                    label = identity + 10
                points.append((xy, label))
            if distractor is not None and distractor(index, timestamp) is not None:
                points.append((np.asarray(distractor(index, timestamp)), None))
            if index % 2:
                points.reverse()  # Detection ordinal is not an identity.
            frame = {'frame': index, 'timestamp_s': float(timestamp),
                     'peaks': [probe.peak_from_chart(xy, covariance) for xy, _ in points]}
            frames.append(frame)
            truth.extend({'frame': index, 'peak': j, 'identity': label} for j, (_, label) in enumerate(points))
        required = [] if replace_identity else list(range(1, len(paths) + 1))
        add_case(public, private, name, frames, truth, required, group)

    times = [2. * i for i in range(17)]
    cv = lambda t: (.01 + 2e-5 * t, -.015 - 7e-6 * t)
    regular('constant_velocity', times, [cv], 'normal_motion')
    regular('smooth_acceleration', times, [lambda t: (.01 + 2e-5 * t + .5 * 2e-6 * t*t,
                                                    -.015 - 7e-6 * t + .5 * 1e-6 * t*t)], 'normal_motion')
    regular('irregular_timestamps', [0., 1.5, 4., 7.5, 9., 12., 14., 18., 19.5, 22., 24., 26., 29., 32., 35., 37., 40.],
            [cv], 'normal_motion')
    regular('velocity_change', times, [lambda t: (.01 + 2e-5*t + 3e-5*max(t-16., 0), -.015)],
            'motion_change')
    outlier = np.zeros((17, 2)); outlier[8] = [8e-5, -4e-5]
    regular('isolated_localization_outlier', times, [cv], 'localization_outlier', noises=outlier)
    # A fixed matrix of measurement-noise misspecification mechanisms. These
    # are deterministic stress fixtures, not independent data-set samples.
    for scale in (1, 2, 4, 8):
        for seed in (17, 83, 211, 907):
            noise = np.random.default_rng(seed).normal(size=(17, 2)) * 4e-6 * scale
            regular(f'noise_scale_{scale}_seed_{seed}', times, [cv], f'noise_scale_{scale}', noises=noise)
    for scale in (1, 2, 4, 8):
        noise = np.array([[(-1.) ** i, (-1.) ** (i + 1)] for i in range(17)]) * 4e-6 * scale
        regular(f'alternating_error_scale_{scale}', times, [cv], 'alternating_localization_error', noises=noise)
    regular('missing_first_endpoint', times, [cv], 'missing_observation', skip={1: [0]})
    regular('missing_last_endpoint', times, [cv], 'missing_observation', skip={1: [16]})
    regular('one_internal_gap', times, [cv], 'internal_gap', skip={1: [8]})
    regular('three_internal_gaps', times, [cv], 'internal_gap', skip={1: [8, 9, 10]})
    regular('unrelated_transient_clutter', times, [cv], 'clutter',
            distractor=lambda i, t: (-.03, .025) if i in (6, 7) else None)
    regular('nearby_transient_clutter', times, [cv], 'clutter',
            distractor=lambda i, t: (cv(t)[0] + 2e-4, cv(t)[1] + 1e-4) if i in (8, 9) else None)
    regular('last_frame_clutter', times, [cv], 'clutter',
            distractor=lambda i, t: (cv(t)[0] + 2e-4, cv(t)[1] + 1e-4) if i == 16 else None)
    regular('persistent_false_track_control', times, [cv], 'persistent_false_control',
            distractor=lambda i, t: (-.03 + t*1e-5, .025))
    regular('same_public_points_identity_replacement', times, [cv], 'identity_indistinguishable_control',
            replace_identity=True)
    # The original ambiguity regression, with labels kept out of prediction.
    frames, truth = [], []
    positions = [(-.0012, .0012), (-.0008, .0008), (-.0004, .0004)]
    for i, (left, right) in enumerate(positions):
        frames.append({'frame': i, 'timestamp_s': 2. * i,
                       'peaks': [probe.peak_from_chart((left, 0), np.eye(2)*4e-12),
                                 probe.peak_from_chart((right, 0), np.eye(2)*4e-12)]})
        truth.extend([{'frame': i, 'peak': 0, 'identity': 1}, {'frame': i, 'peak': 1, 'identity': 2}])
    for i, coordinates in ((3, [(0, .00001), (0, -.00001)]), (4, [(.0004, 0), (-.0004, 0)])):
        frames.append({'frame': i, 'timestamp_s': 2. * i,
                       'peaks': [probe.peak_from_chart(xy, np.eye(2)*4e-12) for xy in coordinates]})
        truth.extend([{'frame': i, 'peak': 0, 'identity': 1}, {'frame': i, 'peak': 1, 'identity': 2}])
    add_case(public, private, 'ambiguous_crossing', frames, truth, [1, 2], 'ambiguous_crossing')
    # A flagged merged observation must still terminate the original track.
    frames, truth = [], []
    for i in range(9):
        peak = probe.peak_from_chart((.001 + i*4e-5, .01), covariance)
        peak['flags']['merged'] = i == 4
        frames.append({'frame': i, 'timestamp_s': 2.*i, 'peaks': [peak]})
        truth.append({'frame': i, 'peak': 0, 'identity': 1})
    add_case(public, private, 'flagged_merge', frames, truth, [1], 'flagged_merge')
    return public, private


def prepare():
    require(not RUN.exists(), 'Write-once fixture run already exists')
    old_pins = original_pins()
    source = {name: probe.file_sha(ROOT / name) for name in SOURCE_FILES}
    reg = read(OLD_RUN / 'prediction_registration.json')
    require(source['dualstar_assoc/dualstar/f0_tracking.py']
            == reg['source_sha256']['dualstar_assoc/dualstar/f0_tracking.py'], 'Original tracker differs from registration')
    lock = read(OLD_RUN / 'predictions/predictions_frozen.json')
    public, private = artificial_fixtures()
    frozen_tracks, public_pins = {}, {}
    for sid, side in (('S3748', 'A'), ('S3748', 'B'), ('S2351', 'B')):
        relative = f'predictions/UA/{sid}/payload/result.json'
        path = OLD_RUN / relative
        digest = probe.file_sha(path)
        require(digest == lock['scene_artifacts']['UA'][sid]['payload/result.json'], 'Frozen public receipt changed')
        result = read(path)
        public_pins[str(path.relative_to(ROOT))] = digest
        name = f'{sid}_{side}_public'
        frames = probe.minimal_frames([f for f in result['tracking']['frames'] if f['camera'] == side])
        public.append({'id': name, 'group': 'frozen_project_public_fixture', 'frames': frames,
                       'selected_frames': [22, 38]})
        frozen_tracks[name] = result['tracking']['variants'][0]['tracking'][side]
    registration = {'kind': 'motion_covariance_fixture_exploratory_registration_20261203',
                    'scope': 'fixed_2d_mechanism_probe_not_project_performance_validation',
                    'hypothesis_formed_after_S3748_public_sequence_inspection': True,
                    'initial_formulation': 'test_process_covariance_temporal_structure_not_gate_tuning',
                    'fixture_count': len(public), 'artificial_case_count': len(private),
                    'configuration': probe.configuration(), 'source_sha256': source,
                    'original_experiment_pins': old_pins, 'public_receipt_pins': public_pins,
                    'runtime': {'python': sys.version, 'numpy': np.__version__},
                    'predictions_read_labels': False, 'private_project_truth_permitted': False,
                    'gate': {'original_project_tracking_must_replay': True,
                             'no_normal_motion_complete_identity_losses': True,
                             'no_originally_complete_artificial_case_losses': True,
                             'no_new_impure_eligible_fixture_tracks': True,
                             'no_new_eligible_identity_switches': True,
                             'no_synthetic_selected_endpoint_filling': True,
                             'ambiguous_crossing_must_remain_without_complete_tracks': True,
                             'S2351_ambiguity_break_at_31_must_remain': True,
                             'S3748_17_frame_track_must_be_restored': True,
                             'artificial_stress_continuity_gain_required': True,
                             'next_scope_if_pass': 'fixed_roster_public_tracker_replay_then_separate_label_audit',
                             'next_scope_if_fail': 'stop_this_parameterization_no_posthoc_tuning'}}
    RUN.mkdir(mode=0o700)
    publish('fixtures_public.json', {'cases': public})
    publish('artificial_labels.json', {'cases': private})
    publish('frozen_tracking_controls.json', frozen_tracks)
    registration['fixture_sha256'] = {name: probe.file_sha(RUN / name) for name in
                                      ('fixtures_public.json', 'artificial_labels.json', 'frozen_tracking_controls.json')}
    publish('registration.json', registration)
    publish('registration_lock.json', {'registration_sha256': probe.file_sha(RUN / 'registration.json')})
    return {'status': 'MECHANISM_FIXTURES_FROZEN', 'fixtures': len(public), 'artificial_cases': len(private)}


def verified_registration():
    reg = read(RUN / 'registration.json')
    require(read(RUN / 'registration_lock.json')['registration_sha256'] == probe.file_sha(RUN / 'registration.json'),
            'Fixture registration changed')
    for field in ('source_sha256', 'original_experiment_pins', 'public_receipt_pins'):
        for name, digest in reg[field].items():
            require(probe.file_sha(ROOT / name) == digest, f'Frozen source or evidence changed: {name}')
    require(reg['configuration'] == probe.configuration(), 'Probe configuration changed')
    return reg


def public_inputs(reg):
    name = 'fixtures_public.json'
    require(probe.file_sha(RUN / name) == reg['fixture_sha256'][name], 'Public fixture changed')
    return read(RUN / name)['cases']


def make_predictions(reg):
    # No label file or truth-side output is read on this path.
    public = public_inputs(reg)
    modules = {arm: probe.private_tracker(arm) for arm in probe.ARMS}
    return {arm: {case['id']: module.track_camera(case['frames'], reg['configuration']['threshold'],
                                                 module.TrackingConfig(**reg['configuration']['tracking']))
                  for case in public} for arm, module in modules.items()}


def predict():
    reg = verified_registration()
    require(not (RUN / 'evaluation.json').exists(), 'Assessment already started')
    predictions = make_predictions(reg)
    publish('predictions.json', predictions)
    publish('prediction_lock.json', {'predictions_sha256': probe.file_sha(RUN / 'predictions.json'),
                                    'registration_sha256': probe.file_sha(RUN / 'registration.json'),
                                    'public_sha256': reg['fixture_sha256']['fixtures_public.json'],
                                    'artificial_labels_read': False, 'project_truth_opened': False})
    return {'status': 'TWO_ARM_TRACKER_OUTPUTS_LOCKED',
            'tasks': sum(len(rows) for rows in predictions.values()),
            'prediction_lock_sha256': probe.file_sha(RUN / 'prediction_lock.json')}


def evaluate():
    reg = verified_registration()
    lock = read(RUN / 'prediction_lock.json')
    require(lock['predictions_sha256'] == probe.file_sha(RUN / 'predictions.json')
            and lock['registration_sha256'] == probe.file_sha(RUN / 'registration.json')
            and lock['public_sha256'] == reg['fixture_sha256']['fixtures_public.json'], 'Prediction lock changed')
    predictions = read(RUN / 'predictions.json')
    require(predictions == make_predictions(reg), 'Independent tracker replay differs')
    for name in ('artificial_labels.json', 'frozen_tracking_controls.json'):
        require(probe.file_sha(RUN / name) == reg['fixture_sha256'][name], 'Fixture label or control changed')
    labels = {r['id']: r for r in read(RUN / 'artificial_labels.json')['cases']}
    public = public_inputs(reg)
    controls = read(RUN / 'frozen_tracking_controls.json')
    old, new = probe.ARMS
    original_replay = {name: predictions[old][name] == value for name, value in controls.items()}
    require(all(original_replay.values()), 'Original tracker failed its frozen project controls')
    metrics = {arm: {} for arm in probe.ARMS}
    by_group = {arm: {} for arm in probe.ARMS}
    for case in public:
        name = case['id']
        if name not in labels:
            continue
        for arm in probe.ARMS:
            row = probe.fixture_metrics(case, labels[name], predictions[arm][name])
            metrics[arm][name] = row
            group = by_group[arm].setdefault(case['group'], {'cases': 0, 'correct_complete_identities': 0,
                                                          'exact_identity_cases': 0, 'impure_eligible_tracks': 0})
            group['cases'] += 1
            group['correct_complete_identities'] += row['correct_complete_identities']
            group['exact_identity_cases'] += row['complete_identity_set_exact']
            group['impure_eligible_tracks'] += row['eligible_impure_or_false_tracks']
    normal_losses = [case['id'] for case in public if case['id'] in labels and case['group'] == 'normal_motion'
                     and metrics[old][case['id']]['complete_identity_set_exact']
                     and not metrics[new][case['id']]['complete_identity_set_exact']]
    new_impure = [name for name in labels if metrics[new][name]['eligible_impure_or_false_tracks']
                  > metrics[old][name]['eligible_impure_or_false_tracks']]
    new_switch = [name for name in labels if metrics[new][name]['eligible_identity_switches']
                  > metrics[old][name]['eligible_identity_switches']]
    endpoint_failures = [name for name in ('missing_first_endpoint', 'missing_last_endpoint')
                         if metrics[new][name]['eligible_tracks']]
    crossing_failed = bool(metrics[new]['ambiguous_crossing']['eligible_tracks'])
    project = {}
    for name in controls:
        case = next(c for c in public if c['id'] == name)
        project[name] = {}
        for arm in probe.ARMS:
            output = predictions[arm][name]
            eligible = probe.frozen.select_original_tracks(output, case['frames'], case['selected_frames'])['eligible']
            project[name][arm] = {'tracks': len(output['tracks']), 'complete_selected_tracks': len(eligible),
                                  'event_counts': dict(sorted(Counter(e['kind'] for e in output['events']).items())),
                                  'ambiguity_break_at_31': any(e['kind'] == 'ambiguous_assignment' and e['frame'] == 31
                                                              for e in output['events'])}
    case = next(c for c in public if c['id'] == 'S3748_A_public')
    restored = any(tr['observations'] == [[i, 4 if i == 25 else 5] for i in range(22, 39)]
                   for tr in predictions[new]['S3748_A_public']['tracks'])
    diagnostics = {arm: probe.fixed_path_diagnostics(case['frames'], [[i, 4 if i == 25 else 5]
                                                                    for i in range(22, 39)], arm,
                                                    reg['configuration']['tracking']) for arm in probe.ARMS}
    stress_gains = [name for name in labels if metrics[new][name]['correct_complete_identities']
                    > metrics[old][name]['correct_complete_identities']]
    stress_losses = [name for name in labels if metrics[new][name]['correct_complete_identities']
                     < metrics[old][name]['correct_complete_identities']]
    exact_losses = [name for name in labels if metrics[old][name]['complete_identity_set_exact']
                    and not metrics[new][name]['complete_identity_set_exact']]
    reasons = []
    for condition, reason in ((normal_losses, 'normal_motion_regression'), (exact_losses, 'originally_exact_artificial_case_regression'),
                              (new_impure, 'new_impure_eligible_tracks'),
                              (new_switch, 'new_eligible_identity_switches'), (endpoint_failures, 'filled_selected_endpoint'),
                              (crossing_failed, 'ambiguous_crossing_not_refused'), (not restored, 'S3748_not_restored'),
                              (not project['S2351_B_public'][new]['ambiguity_break_at_31'], 'S2351_ambiguity_not_preserved'),
                              (not stress_gains, 'no_artificial_continuity_gain')):
        if condition:
            reasons.append(reason)
    report = {'kind': 'process_covariance_fixed_fixture_evaluation_20261203',
              'scope': reg['scope'], 'prediction_lock_sha256': probe.file_sha(RUN / 'prediction_lock.json'),
              'project_private_truth_opened': False, 'project_association_solver_runs': 0,
              'independent_project_performance_validation': False, 'source_and_original_pins_preserved': True,
              'original_tracking_replayed': original_replay, 'configuration': reg['configuration'],
              'groups': by_group, 'artificial_metrics': metrics, 'project_public_diagnostics': project,
              'S3748_fixed_path_prediction_diagnostics': diagnostics,
              'review': {'S3748_exact_17_frame_track_restored': restored,
                         'normal_motion_regressions': normal_losses, 'new_impure_eligible_cases': new_impure,
                         'originally_exact_artificial_case_losses': exact_losses,
                         'new_identity_switch_cases': new_switch, 'artificial_identity_gains': stress_gains,
                         'artificial_identity_losses': stress_losses, 'endpoint_filling': endpoint_failures,
                         'stop_reasons': reasons,
                         'decision': 'STOP_PROCESS_COVARIANCE_FIXTURE_VARIANT' if reasons
                                     else 'PASS_MECHANISM_ONLY_NEXT_FIXED_ROSTER_TRACKER_REPLAY'}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'assess', 'verify'))
    step = parser.parse_args().step
    os.umask(0o077)
    if step == 'prepare':
        output = prepare()
    elif step == 'predict':
        output = predict()
    else:
        report = evaluate()
        if step == 'assess':
            publish('evaluation.json', report)
            output = report['review']
        else:
            require((RUN / 'evaluation.json').read_bytes() == probe.canonical(report), 'Evaluation bytes did not replay')
            output = {'status': 'FIXTURE_OUTPUT_AND_ASSESSMENT_REPLAYED_EQUAL',
                      'evaluation_sha256': probe.file_sha(RUN / 'evaluation.json'), **report['review']}
            publish('evaluation_replay.json', output)
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
