"""Score the complete, locked fresh-development comparison against its own truth."""

from collections import Counter
import os
from pathlib import Path
import sys
import time

import numpy as np

from dualstar.evaluation.v4_candidate_metrics import score_scene
from dualstar.io.v4_reader import read_public_sequence
import run_v4_fresh_dev_arms_20261123 as runner
from v4_1_dev_evaluate import _camera_checks
from v4_1_g1_entry_qa import _truth
from v4_candidate_artifacts import digest, load, require, write
import v4_fresh_dev_arm_scoring as contract
import v4_fresh_dev_arms as arms


def _verified_result(folder, terminal):
    commit_file = folder / 'verified_commit.json'
    if terminal['status'] == 'wall_timeout' or not commit_file.is_file():
        return None
    commit = load(commit_file)
    result_file = folder / 'payload/result.json'
    require(commit['result_sha256'] == digest(result_file)
            and commit['disposition'] == terminal['status'], 'Prediction commit differs from terminal')
    return load(result_file)


def score_terminal(terminal, result, truth, exposures):
    track = result['tracking'] if result is not None else None
    tracks = {side: track['variants'][0]['tracking'][side]['tracks'] if track else [] for side in ('A', 'B')}
    frozen_ids = {side: {row['track_id'] for row in tracks[side]} for side in tracks}
    prediction = result['prediction'] if terminal['status'] == 'candidate' else None
    admitted = bool(track is not None and result['admission']['admitted'])
    frames = track['frames'] if track else [
        {'camera': side, 'frame': pair[f'frame_{side.lower()}'],
         'timestamp_s': pair[f'time_{side.lower()}_s'], 'peaks': []}
        for side in tracks for pair in exposures
    ]
    require(len(exposures) in (2, 3), 'Unregistered exposure count')
    scorer = score_scene if len(exposures) == 2 else contract.score_three_exposures
    score = scorer(frames=frames, tracks=tracks, selected_exposures=list(exposures), truth=truth,
                   threshold=5., admitted=admitted, prediction=prediction, frozen_ids=frozen_ids)
    if track is None:
        score.update(detections=None, tracks=None, detection_reference_conflicts=None, losses=None)
    require(terminal['status'] == 'candidate' or (not score['scene_exact'] and score['declared_edges'] == 0),
            'A noncandidate contributed predicted edges')
    return score


def _three_epoch_eligibility(results, sequence, config):
    if any(results[arm] is None for arm in arms.ARMS):
        return False, 'missing_validated_tracking'
    track = results['C']['tracking']
    if any(results[arm]['tracking'] != track for arm in arms.ARMS):
        return False, 'tracking_differs_between_arms'
    batch, decision = runner.dev.admitted(track, sequence.camera, config)
    if batch is None:
        return False, 'two_epoch_admission_failed'
    document, missing = arms.middle_document(batch, track, sequence.camera)
    if document is None:
        return False, 'missing_middle_observations'
    require(decision['admitted'] and not missing, 'Inconsistent three-epoch eligibility')
    return True, 'complete'


def _read_truth(sid, n, sequence, files):
    cameras, local_ids = {}, {}
    for side, lo in (('A', 101), ('B', 201)):
        relative = f'private_truth/{sid}/{side}_truth.npz'
        path = runner.DATA / 'payload' / relative
        require(path.is_file() and not path.is_symlink() and digest(path) == files[relative],
                'Fresh-development truth archive changed')
        fields = _truth(path)
        exposure = getattr(sequence, side.lower())
        for name, shape in (('observer_velocity_m_s', (len(exposure.timestamps_s), 3)),
                            ('target_velocity_m_s', (len(exposure.timestamps_s), n, 3))):
            require(fields[name].shape == shape and fields[name].dtype == np.float64
                    and np.isfinite(fields[name]).all(), 'Invalid truth velocity')
        cameras[side], local_ids[side] = _camera_checks(fields, exposure, sequence.camera, n, lo)
        require(digest(path) == files[relative], 'Truth archive changed while reading')
    require(cameras['A'].target_ids == cameras['B'].target_ids and not set(local_ids['A']) & set(local_ids['B']),
            'Camera truth identities are inconsistent')
    return cameras


def _summary(rows):
    edge_rows = [row['score']['edges'] for row in rows]
    losses = [row['score']['losses'] for row in rows if row['score']['losses'] is not None]
    edges = {name: sum(row[name] for row in edge_rows) for name in ('TP', 'FP', 'FN')}
    precision = edges['TP'] / (edges['TP'] + edges['FP']) if edges['TP'] + edges['FP'] else None
    recall = edges['TP'] / (edges['TP'] + edges['FN']) if edges['TP'] + edges['FN'] else None
    return {
        'families': len(rows), 'scene_exact': sum(row['score']['scene_exact'] for row in rows),
        'scene_exact_rate': sum(row['score']['scene_exact'] for row in rows) / len(rows) if rows else None,
        'candidate_outputs': sum(row['terminal'] == 'candidate' for row in rows),
        'terminal_counts': dict(sorted(Counter(row['terminal'] for row in rows).items())),
        'edges': {**edges, 'precision': precision, 'recall': recall,
                  'f1': 2 * edges['TP'] / (2 * edges['TP'] + edges['FP'] + edges['FN'])
                  if 2 * edges['TP'] + edges['FP'] + edges['FN'] else None},
        'losses': {**{name: sum(row[name] for row in losses)
                      for name in ('front_end', 'admission', 'association_misses', 'extra_edges')},
                   'measured_families': len(losses)},
        'strata': {
            'n6': _summary_core([row for row in rows if row['n'] == 6]),
            'n8': _summary_core([row for row in rows if row['n'] == 8]),
            'baseline_0.3km': _summary_core([row for row in rows if row['baseline_km'] == .3]),
            'baseline_3km': _summary_core([row for row in rows if row['baseline_km'] == 3.0]),
        },
    }


def _summary_core(rows):
    edges = [row['score']['edges'] for row in rows]
    tp, fp, fn = (sum(edge[key] for edge in edges) for key in ('TP', 'FP', 'FN'))
    return {'families': len(rows), 'scene_exact': sum(row['score']['scene_exact'] for row in rows),
            'scene_exact_rate': sum(row['score']['scene_exact'] for row in rows) / len(rows) if rows else None,
            'TP': tp, 'FP': fp, 'FN': fn}


def _comparisons(rows):
    output = {}
    for reference, arm in (('C', 'L'), ('C', 'J'), ('C', 'R'), ('J', 'R')):
        baseline = {row['opaque_id']: row for row in rows[reference]}
        current = {row['opaque_id']: row for row in rows[arm]}
        require(set(baseline) == set(current), 'Comparison rosters differ')
        gained = [sid for sid in baseline if current[sid]['score']['scene_exact']
                  and not baseline[sid]['score']['scene_exact']]
        lost = [sid for sid in baseline if baseline[sid]['score']['scene_exact']
                and not current[sid]['score']['scene_exact']]
        fp_difference = (sum(r['score']['edges']['FP'] for r in current.values())
                         - sum(r['score']['edges']['FP'] for r in baseline.values()))
        failures = [sid for sid in baseline
                    if current[sid]['terminal'] in ('solver_timeout', 'wall_timeout', 'worker_error')
                    and baseline[sid]['terminal'] not in ('solver_timeout', 'wall_timeout', 'worker_error')]
        output[f'{arm}_vs_{reference}'] = {
            'families': len(baseline), 'gained': gained, 'lost': lost,
            'scene_exact_difference': len(gained) - len(lost), 'fp_difference': fp_difference,
            'new_resource_or_process_failures': failures,
            'local_screening_conditions_met': (
                bool(baseline and len(gained) - len(lost) >= 1 and not lost and fp_difference <= 0 and not failures)
                if (arm, reference) in (('L', 'C'), ('R', 'J'), ('R', 'C')) else None),
        }
    return output


def evaluate(*, record_contacts):
    reg = load(runner.REG)
    require(runner._source_hashes() == reg['source_sha256']
            and reg['scoring'] == contract.configuration(arms.ARMS), 'Scoring source or contract changed')
    runner._verify()
    lock = digest(runner.RUN / runner.LOCK)
    generation = load(runner.DATA / 'private/generation_qa.json')
    require(digest(runner.DATA / 'private/generation_qa.json') == load(runner.ROOT /
            'runs/20261123_v4_fresh_dev_v1/generation_receipt.json')['generation_qa_sha256'],
            'Generation QA metadata changed')
    private = runner.DATA / 'private'
    truth_root = runner.DATA / 'payload/private_truth'
    require(private.resolve() == private and not private.is_symlink()
            and {p.name for p in private.iterdir()} == {'root_key.bin', 'lineage.json', 'generation_qa.json'}
            and truth_root.resolve() == truth_root and not truth_root.is_symlink()
            and {p.name for p in truth_root.iterdir()} == set(reg['roster']),
            'Private truth inventory differs from the registered roster')
    for sid in reg['roster']:
        folder = truth_root / sid
        require(folder.is_dir() and not folder.is_symlink()
                and {p.name for p in folder.iterdir()} == {'A_truth.npz', 'B_truth.npz'},
                'Unexpected private truth files')
    rows = {arm: [] for arm in arms.ARMS}
    conditional = {arm: [] for arm in arms.ARMS}
    eligibility = {}
    contact_root = runner.RUN / 'label_access'
    if record_contacts:
        contact_root.mkdir(mode=0o700)
    for ordinal, scene in enumerate(reg['scenes'], 1):
        sid = scene['opaque_id']
        require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed before truth access')
        terminals = {arm: load(runner.RUN / arm / sid / 'terminal.json') for arm in arms.ARMS}
        results = {arm: _verified_result(runner.RUN / arm / sid, terminals[arm]) for arm in arms.ARMS}
        sequence = read_public_sequence(runner.PUBLIC, sid)
        eligible, reason = _three_epoch_eligibility(results, sequence, reg['jobs']['C'])
        eligibility[sid] = reason
        if record_contacts:
            contact = {'purpose': 'score_locked_fresh_development_predictions', 'opaque_id': sid,
                       'ordinal': ordinal, 'prediction_lock_sha256': lock,
                       'registration_sha256': digest(runner.REG),
                       'truth_sha256': {side: generation['payload_files'][
                           f'private_truth/{sid}/{side}_truth.npz'] for side in ('A', 'B')},
                       'recorded_at_unix_s': time.time()}
            write(contact_root / f'{ordinal:03}_{sid}.json', contact)
        require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed before opening truth')
        truth = _read_truth(sid, scene['n'], sequence, generation['payload_files'])
        for arm in arms.ARMS:
            base = {'opaque_id': sid, 'n': scene['n'], 'baseline_km': scene['baseline_km'],
                    'terminal': terminals[arm]['status']}
            rows[arm].append({**base, 'score': score_terminal(terminals[arm], results[arm], truth,
                                                               contract.PRIMARY_EXPOSURES)})
            if eligible:
                conditional[arm].append({**base, 'score': score_terminal(terminals[arm], results[arm], truth,
                                                                        contract.THREE_EPOCH_EXPOSURES)})
    require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed during scoring')
    return {'prediction_lock_sha256': lock, 'registration_sha256': digest(runner.REG),
            'primary': {arm: _summary(rows[arm]) for arm in arms.ARMS},
            'primary_comparisons': _comparisons(rows),
            'conditional_three_epoch': {arm: _summary(conditional[arm]) for arm in arms.ARMS},
            'conditional_comparisons': _comparisons(conditional),
            'combined_mechanism_screening': {
                'L_vs_C': bool(conditional['L'] and
                               _comparisons(rows)['L_vs_C']['local_screening_conditions_met'] and
                               _comparisons(conditional)['L_vs_C']['local_screening_conditions_met']),
                'R_vs_J_and_C': bool(conditional['R'] and
                                     all(_comparisons(rows)[name]['local_screening_conditions_met']
                                         for name in ('R_vs_J', 'R_vs_C')) and
                                     all(_comparisons(conditional)[name]['local_screening_conditions_met']
                                         for name in ('R_vs_J', 'R_vs_C'))),
                'promotion_authorized': False,
            },
            'three_epoch_eligibility': eligibility,
            'three_epoch_eligibility_counts': dict(sorted(Counter(eligibility.values()).items())),
            'rows': rows, 'conditional_rows': conditional}


def main():
    require(sys.executable == '/home/ps/anaconda3/envs/shuangxing/bin/python', 'Use the shuangxing environment')
    require(len(sys.argv) == 2 and sys.argv[1] in ('score', 'verify'), 'Expected score or verify')
    output = runner.RUN / 'evaluation.json'
    if sys.argv[1] == 'score':
        authorization = runner.RUN / 'score_authorization.json'
        require(not output.exists() and not authorization.exists() and not (runner.RUN / 'label_access').exists(),
                'Scoring has already started')
        runner._verify()
        write(authorization, {'purpose': 'score_only_after_complete_four_arm_prediction_lock',
                              'prediction_lock_sha256': digest(runner.RUN / runner.LOCK),
                              'registration_sha256': digest(runner.REG),
                              'scoring_contract': runner.load(runner.REG)['scoring'],
                              'release_authorized': False})
        document = evaluate(record_contacts=True)
        write(output, document)
        contacts = sorted((runner.RUN / 'label_access').glob('*.json'))
        write(runner.RUN / 'evaluation_lock.json', {
            'prediction_lock_sha256': digest(runner.RUN / runner.LOCK),
            'registration_sha256': digest(runner.REG),
            'authorization_sha256': digest(authorization),
            'contact_sha256': {p.name: digest(p) for p in contacts},
            'evaluation_sha256': digest(output),
            'source_sha256': runner.load(runner.REG)['source_sha256'],
            'release_authorized': False,
        })
        print(f'FOUR_ARM_EVALUATION_WRITTEN: {output}; sha256={digest(output)}', flush=True)
    else:
        lock = load(runner.RUN / 'evaluation_lock.json')
        contacts = {p.name: digest(p) for p in sorted((runner.RUN / 'label_access').glob('*.json'))}
        expected_contacts = {f'{i:03}_{sid}.json' for i, sid in enumerate(runner.load(runner.REG)['roster'], 1)}
        authorization = load(runner.RUN / 'score_authorization.json')
        require(lock['prediction_lock_sha256'] == digest(runner.RUN / runner.LOCK)
                and lock['registration_sha256'] == digest(runner.REG)
                and lock['authorization_sha256'] == digest(runner.RUN / 'score_authorization.json')
                and lock['contact_sha256'] == contacts and lock['evaluation_sha256'] == digest(output)
                and lock['source_sha256'] == runner.load(runner.REG)['source_sha256']
                and set(contacts) == expected_contacts
                and authorization['prediction_lock_sha256'] == digest(runner.RUN / runner.LOCK)
                and authorization['registration_sha256'] == digest(runner.REG)
                and authorization['scoring_contract'] == runner.load(runner.REG)['scoring'],
                'Scoring artifacts or their registration changed')
        require(load(output) == evaluate(record_contacts=False), 'Independent scoring replay differs')
        print(f'FOUR_ARM_EVALUATION_REPLAY_VERIFIED: {digest(output)}', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
