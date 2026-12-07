"""Audit the sole changed public trajectory using already-saved identity evidence."""

import argparse
import json
import os
from pathlib import Path

import v4_motion_covariance_probe_20261203 as probe
import run_v4_white_acceleration_public_replay_20261203 as replay


RUN = replay.RUN
DIAG = probe.ROOT / 'runs/20261203_v4_ua_failure_diagnostics_v1/analysis.json'
DIAG_SHA = '44eab0f50b2966ba237afcfdd1776a5191944c7d5743361c58a3d45e608092d8'


def audit():
    registration = replay.read(RUN / 'identity_audit_registration.json')
    for name, expected in registration['source_and_evidence_sha256'].items():
        replay.require(probe.file_sha(probe.ROOT / name) == expected, f'Identity evidence changed: {name}')
    reg = replay.verified_registration()
    lock = replay.read(RUN / 'prediction_lock.json')
    replay.require(lock['outputs_sha256'] == probe.file_sha(RUN / 'public_tracking_outputs.json')
                   and lock['summary_sha256'] == probe.file_sha(RUN / 'summary.json'), 'Public output lock differs')
    outputs = replay.read(RUN / 'public_tracking_outputs.json')
    summary = replay.summarize(outputs, reg)
    replay.require(summary == replay.read(RUN / 'summary.json')
                   and summary['tracking_documents_changed'] == ['S3748']
                   and summary['newly_admitted'] == ['S3748']
                   and not summary['admission_losses'], 'Unexpected public replay scope')
    prior = replay.read(DIAG)
    scene = next(r for r in prior['frontend']['rows'] if r['opaque_id'] == 'S3748')
    old, new = probe.ARMS
    cases = {}
    for side in ('A', 'B'):
        detail = scene['sides'][side]
        replay.require(detail['all_frame_detection_totals']['FP'] == detail['all_frame_detection_totals']['FN'] == 0,
                       'Cannot infer pure fragment identities without complete prior detection evidence')
        old_tracks = {tr['track_id']: tr for tr in outputs[old]['S3748']['tracking']['variants'][0]['tracking'][side]['tracks']}
        identity_by_ref = {}
        for target in detail['targets']:
            for fragment in target['matching_track_fragments']:
                track = old_tracks[fragment['track_id']]
                replay.require(fragment['hits'] == len(track['observations']) and fragment['id_switches'] == 0
                               and fragment['stable_id'] in (None, target['target_id']),
                               'Prior fragment does not give pure identity for every saved observation')
                for ref in track['observations']:
                    key = tuple(ref)
                    replay.require(key not in identity_by_ref, 'Duplicate prior detection ownership')
                    identity_by_ref[key] = target['target_id']
        replay.require(len(identity_by_ref) == 8*17, 'Prior identity coverage is incomplete')
        current = outputs[new]['S3748']['tracking']['variants'][0]['tracking'][side]['tracks']
        complete, switched, used_refs = [], [], set()
        for track in current:
            refs = [tuple(r) for r in track['observations']]
            replay.require(set(refs) <= identity_by_ref.keys() and not used_refs.intersection(refs),
                           'New track duplicates or invents an observation')
            used_refs.update(refs)
            identities = [identity_by_ref[ref] for ref in refs]
            changes = sum(a != b for a, b in zip(identities, identities[1:]))
            if changes:
                switched.append(track['track_id'])
            if track['stable'] and {22, 38} <= {f for f, _ in refs}:
                replay.require(len(refs) == 17 and len(set(identities)) == 1, 'New complete trajectory is not pure')
                complete.append({'track_id': track['track_id'], 'identity': identities[0], 'observations': len(refs)})
        replay.require(not switched and len(complete) == 8
                       and {r['identity'] for r in complete} == set(scene['common_ids']),
                       'Complete identity audit failed')
        cases[side] = {'complete_identity_tracks': complete, 'new_identity_switches': switched,
                       'all_observations_are_original_measurements': True}
    unchanged = [sid for sid in reg['roster'] if sid != 'S3748']
    replay.require(all(outputs[old][sid]['tracking'] == outputs[new][sid]['tracking']
                       and outputs[old][sid]['admission'] == outputs[new][sid]['admission'] for sid in unchanged),
                   'A supposedly unchanged case differs')
    return {'kind': 'white_acceleration_saved_label_identity_audit_20261203',
            'decision': 'PASS_TRACKER_DEVELOPMENT_ONLY_END_TO_END_VALIDATION_REQUIRED',
            'unchanged_tracking_and_admission_scenes': len(unchanged), 'newly_admitted': ['S3748'],
            'S3748_sides': cases, 'new_project_truth_archive_reads': 0,
            'new_project_association_solver_runs': 0, 'new_project_association_metrics': None,
            'original_exact_scene_losses_due_to_tracker_change': [],
            'independent_performance_evidence': False,
            'label_source': str(DIAG.relative_to(probe.ROOT)), 'label_source_sha256': DIAG_SHA,
            'remaining_required_work': 'cold_start_isolated_end_to_end_development_comparison_before_new_cohort'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'audit', 'verify'))
    step = parser.parse_args().step
    os.umask(0o077)
    if step == 'register':
        replay.verified_registration()
        replay.require(probe.file_sha(DIAG) == DIAG_SHA, 'Prior identity diagnosis changed')
        replay.require(replay.read(RUN / 'replay_receipt.json')['status'] == 'FIXED_32_PUBLIC_REPLAY_EQUAL',
                       'Independent public replay required first')
        paths = [Path(__file__).resolve(), DIAG,
                 *(RUN / name for name in ('registration.json', 'prediction_lock.json', 'summary.json',
                                           'public_tracking_outputs.json', 'replay_receipt.json'))]
        value = {'kind': 'saved_label_identity_audit_registration',
                 'scope': 'S3748_only_changed_tracking_plus_31_exact_document_controls',
                 'project_truth_archives_permitted': False, 'association_solver_permitted': False,
                 'source_and_evidence_sha256': {str(p.relative_to(probe.ROOT)): probe.file_sha(p) for p in paths}}
        replay.publish('identity_audit_registration.json', value)
        result = {'status': 'SAVED_LABEL_IDENTITY_AUDIT_REGISTERED'}
    else:
        result = audit()
        if step == 'audit':
            replay.publish('identity_audit.json', result)
        else:
            replay.require((RUN / 'identity_audit.json').read_bytes() == probe.canonical(result), 'Identity replay differs')
            result = {'status': 'SAVED_LABEL_IDENTITY_AUDIT_REPLAYED_EQUAL',
                      'identity_audit_sha256': probe.file_sha(RUN / 'identity_audit.json'),
                      'decision': result['decision']}
            replay.publish('identity_audit_replay.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
