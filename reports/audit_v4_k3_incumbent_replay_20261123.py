"""Retrospective, fixed-rule replay of saved K=2 poses against locked K=3 fits.

Only saved anonymous development artifacts and their already-scored receipt are
used.  The replay does not perform optimization or read identity archives.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.io.v4_candidate import admit_candidate

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'runs/20261123_v4_k3_joint_dev_v1'
RECEIPT = ROOT / 'reports/20261123_v4_k3_joint_dev_v1_receipt.json'
RECEIPT_SHA = 'f54dd53e1cc1abe1de6dd677c20be4db8cce06c2feb6b84a0f5259be44ec09b9'
REGISTRATION = ROOT / 'reports/20261123_v4_k3_incumbent_replay_v1_registration.json'
OUT = ROOT / 'runs/20261123_v4_k3_incumbent_replay_v1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_bound(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f'Input hash mismatch: {path}')
    return json.loads(content)


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def rescore_pose(fit, observations, *, expected_j=None):
    """Evaluate one saved pose and apply the existing all-observation depth rule."""
    r, t = (np.asarray(fit['pose'][key], dtype=float) for key in ('R', 't'))
    if r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError('Invalid saved pose')
    value, positive, _ = joint.v1._evaluate(r, t, observations)
    if not math.isfinite(value.J):
        raise ValueError('Non-finite saved pose score')
    if expected_j is not None and not math.isclose(value.J, expected_j, rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError('Saved pose score did not replay')
    return float(value.J), bool(positive)


def merge_candidates(joint_rows, incumbent_rows):
    """Select by the same K=3 objective for every mapping, then lexicographic ties.

    A joint fit wins an exact within-mapping tie.  No correctness labels or
    scene identities enter this operation.
    """
    chosen = {}
    for source, rows in (('joint', joint_rows), ('incumbent', incumbent_rows)):
        for row in rows:
            mapping = tuple(row['mapping_columns'])
            candidate = {'mapping_columns': list(mapping), 'J': float(row['J']), 'source': source}
            if not math.isfinite(candidate['J']):
                raise ValueError('Non-finite candidate score')
            key = (candidate['J'], source != 'joint')
            if mapping not in chosen or key < chosen[mapping][0]:
                chosen[mapping] = (key, candidate)
    return sorted((item[1] for item in chosen.values()), key=lambda row: (row['J'], row['mapping_columns']))


def replay(batch, k3, control, variant):
    old = control['prediction']
    new = variant['prediction']
    if old['input_hash'] != batch.input_hash or new['input_hash'] != k3.input_hash:
        raise ValueError('Saved prediction and observation inputs differ')
    beams = []
    for pred in (old, new):
        diag = pred['diagnostics']
        if diag['timed_out'] or diag['last_phase'] != 'complete':
            raise ValueError('The original solver did not complete')
        beam = [tuple(r['mapping_columns']) for r in diag['ranked_beam']]
        if len(beam) != joint.v1.BEAM_WIDTH or len(set(beam)) != len(beam):
            raise ValueError('The original beam is incomplete')
        beams.append(beam)
    if beams[0] != beams[1]:
        raise ValueError('The saved candidate beams differ')
    allowed = set(beams[0])
    observed = []
    for pred in (old, new):
        rows = pred['diagnostics']['candidates']
        maps = [tuple(r['mapping_columns']) for r in rows]
        if len(set(maps)) != len(maps) or not set(maps) <= allowed:
            raise ValueError('Saved candidate list is inconsistent with the beam')
        observed.append(rows)

    joint_rows = []
    for fit in observed[1]:
        mapping = tuple(fit['mapping_columns'])
        score, positive = rescore_pose(fit, k3.observations(mapping), expected_j=fit['J'])
        if not positive:
            raise ValueError('Saved K=3 fit is no longer feasible')
        joint_rows.append({'mapping_columns': list(mapping), 'J': score})
    original = merge_candidates(joint_rows, [])
    if not original or original[0]['mapping_columns'] != new['diagnostics']['candidates'][0]['mapping_columns']:
        raise ValueError('Replayed original K=3 winner changed')
    if not math.isclose(original[0]['J'], new['J'], rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError('Replayed original winner cost changed')

    incumbents, rejected = [], 0
    for fit in observed[0]:
        mapping = tuple(fit['mapping_columns'])
        _, old_positive = rescore_pose(fit, batch.observations(mapping), expected_j=fit['J'])
        if not old_positive:
            raise ValueError('Saved K=2 candidate is no longer feasible')
        score, positive = rescore_pose(fit, k3.observations(mapping))
        if positive:
            incumbents.append({'mapping_columns': list(mapping), 'J': score})
        else:
            rejected += 1
    candidates = merge_candidates(joint_rows, incumbents)
    return {'original_winner': original[0], 'replay_winner': candidates[0],
            'candidates': candidates, 'joint_candidates': len(joint_rows),
            'k2_incumbents_evaluated': len(observed[0]),
            'k2_incumbents_positive_on_k3': len(incumbents),
            'k2_incumbents_rejected_on_k3': rejected}


def source_lock():
    receipt = read_bound(RECEIPT, RECEIPT_SHA)
    prior_registration = read_bound(ROOT / 'reports/20261123_v4_k3_joint_dev_v1_registration.json',
                                    receipt['registration_sha256'])
    for name, expected in prior_registration['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Frozen source changed: {name}')
    lock = read_bound(PREVIOUS / 'predictions_frozen.json', receipt['prediction_lock_sha256'])
    for name, expected in lock['files_sha256'].items():
        if digest(PREVIOUS / name) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    return receipt, lock


def registration():
    reg = json.loads(REGISTRATION.read_bytes())
    for path, expected in reg['implementation_sha256'].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f'Registered implementation changed: {path}')
    if reg['previous_receipt_sha256'] != RECEIPT_SHA:
        raise ValueError('Unexpected previous receipt')
    return reg


def predict():
    registration()
    _, lock = source_lock()
    rows = []
    for item in lock['roster']:
        cohort, sid = item['key'].split('/')
        if not item['admitted']:
            rows.append({'cohort': cohort, 'opaque_id': sid, 'admitted': False})
            continue
        folders = {arm: f'scenes/{arm}/{cohort}/{sid}' for arm in ('norm_r2', 'k3_joint')}
        def locked(arm, name):
            path = f'{folders[arm]}/{name}'
            return read_bound(PREVIOUS / path, lock['files_sha256'][path])
        job = locked('k3_joint', 'job.json')
        raw = locked('k3_joint', 'raw_view.json')
        mid = locked('k3_joint', 'middle.json')
        batch, _ = admit_candidate(raw, scene_id=sid, tracking_sha256=job['tracking_sha256'])
        k3 = joint.attach_middle(batch, mid)
        result = replay(batch, k3, locked('norm_r2', 'payload/result.json'),
                        locked('k3_joint', 'payload/result.json'))
        rows.append({'cohort': cohort, 'opaque_id': sid, 'admitted': True, **result})
    document = {'status': 'RETROSPECTIVE_PREDICTIONS_FROZEN', 'registration_sha256': digest(REGISTRATION),
                'prior_prediction_lock_sha256': digest(PREVIOUS / 'predictions_frozen.json'),
                'previous_scores_known_to_researcher': True, 'identity_receipts_read': False, 'rows': rows}
    prediction_path = OUT / 'predictions_frozen.json'
    write_new(prediction_path, document)
    write_new(OUT / 'prediction_digest.json', {'sha256': digest(prediction_path),
                                               'registration_sha256': digest(REGISTRATION)})
    print(f'Frozen replay for {len(rows)} scenes; {sum(r["admitted"] for r in rows)} admitted')


def score():
    registration()
    receipt, _ = source_lock()
    digest_record = json.loads((OUT / 'prediction_digest.json').read_bytes())
    prediction = read_bound(OUT / 'predictions_frozen.json', digest_record['sha256'])
    if (digest_record['registration_sha256'] != digest(REGISTRATION)
            or prediction['registration_sha256'] != digest(REGISTRATION)):
        raise ValueError('Prediction is not bound to this registration')
    previous = read_bound(PREVIOUS / 'evaluation.json', receipt['evaluation_sha256'])
    refs = {(r['cohort'], r['opaque_id']): r for r in previous['rows']}
    if len(refs) != len(prediction['rows']):
        raise ValueError('Scored roster differs')
    rows = []
    for item in prediction['rows']:
        ref = refs[(item['cohort'], item['opaque_id'])]
        if item['admitted'] != ref['admitted']:
            raise ValueError('Admission changed')
        if not item['admitted']:
            rows.append({'cohort': item['cohort'], 'opaque_id': item['opaque_id'], 'admitted': False,
                         'joint_exact': False, 'replay_exact': False})
            continue
        prior = ref['arms']['k3_joint']
        prior_mapping = prior['winner_fit']['mapping_columns']
        if item['original_winner']['mapping_columns'] != prior_mapping:
            raise ValueError('Original candidate does not match scored receipt')
        if not math.isclose(item['original_winner']['J'], prior['winner_fit']['J'], rel_tol=1e-11, abs_tol=1e-9):
            raise ValueError('Original candidate score does not match receipt')
        correct = prior['correct_fit']
        if prior['correct_in_top32'] != (correct is not None):
            raise ValueError('Correct mapping is not identifiable from this receipt')
        correct_mapping = correct['mapping_columns'] if correct else None
        front_end_misses = prior['losses']['front_end']
        original_exact = correct_mapping == prior_mapping and front_end_misses == 0
        if original_exact != prior['scene_exact']:
            raise ValueError('Exact-match rule does not replay previous score')
        winner = item['replay_winner']['mapping_columns']
        replay_exact = correct_mapping == winner and front_end_misses == 0
        row = {'cohort': item['cohort'], 'opaque_id': item['opaque_id'], 'admitted': True,
               'joint_exact': original_exact, 'replay_exact': replay_exact,
               'winner_changed': winner != prior_mapping, 'replay_source': item['replay_winner']['source'],
               'correct_in_beam': correct_mapping is not None}
        # Infer edge counts only when the retained receipt identifies the complete
        # true mapping, or when the replay picks a previously scored winner.
        if correct_mapping is not None:
            fp = sum(a != b for a, b in zip(winner, correct_mapping, strict=True))
            row['replay_edges'] = {'TP': len(winner) - fp, 'FP': fp, 'FN': fp + front_end_misses}
            for arm in ref['arms'].values():
                old_map = arm['winner_fit']['mapping_columns']
                errors = sum(a != b for a, b in zip(old_map, correct_mapping, strict=True))
                if arm['edges'] != {'TP': len(old_map) - errors, 'FP': errors, 'FN': errors + front_end_misses}:
                    raise ValueError('Edge inference does not reproduce the scored reference')
        else:
            matches = [arm['edges'] for arm in ref['arms'].values()
                       if arm['winner_fit']['mapping_columns'] == winner]
            row['replay_edges'] = matches[0] if matches and all(e == matches[0] for e in matches) else None
        rows.append(row)
    cohorts = {}
    for cohort in sorted({r['cohort'] for r in rows}):
        members = [r for r in rows if r['cohort'] == cohort]
        counts = {'scenes': len(members), 'admitted': sum(r['admitted'] for r in members),
                  'joint_exact': sum(r['joint_exact'] for r in members),
                  'replay_exact': sum(r['replay_exact'] for r in members),
                  'gains': [r['opaque_id'] for r in members if r['replay_exact'] and not r['joint_exact']],
                  'losses': [r['opaque_id'] for r in members if r['joint_exact'] and not r['replay_exact']]}
        admitted = [r for r in members if r['admitted']]
        counts['replay_edges'] = ({k: sum(r['replay_edges'][k] for r in admitted) for k in ('TP', 'FP', 'FN')}
                                  if all(r['replay_edges'] is not None for r in admitted) else None)
        cohorts[cohort] = counts
    output = {'status': 'RETROSPECTIVE_ONLY', 'prediction_sha256': digest(OUT / 'predictions_frozen.json'),
              'previous_evaluation_sha256': receipt['evaluation_sha256'], 'cohorts': cohorts, 'rows': rows,
              'new_labels_or_truth_archives_read': False, 'independent_validation': False}
    write_new(OUT / 'evaluation.json', output)
    print(json.dumps(cohorts, indent=2, sort_keys=True))


if __name__ == '__main__':
    if sys.argv[1:] == ['predict']:
        predict()
    elif sys.argv[1:] == ['score']:
        score()
    else:
        raise SystemExit('Usage: audit_v4_k3_incumbent_replay_20261123.py predict|score')
