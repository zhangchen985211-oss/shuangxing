"""Compare archived K=2 pose hypotheses on one actual, previously unfitted exposure."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import os
import sys

import numpy as np
from threadpoolctl import threadpool_info

from dualstar.geometry.essential import essential_from_pose, tangent_basis
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import CandidateBatch, THRESHOLD, canonical_json
from dualstar.io.v4_reader import PublicCamera, _camera
from dualstar.io.v4_tracklets import _measurement, _reference
import run_v4_rank_fate_dev as prior
from run_v4_1_full_dev import RUN as DEV_SOURCE, admitted, versions
from run_v4_1_sealed_batch import PYTHON, dump, sync_dir
from run_v4_1_select import DEV_RECEIPT, DEV_RUN
from v4_1_full_dev_worker import PAIRS
from v4_1_select_chain import frozen_job
from v4_1_select_inputs import checked_file, pinned_document
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

ID = '20261123_v4_k3_fixed_pose_dev_v1'
SCREEN = 'shuangxing_v4_k3_fixed_pose_dev_v1_20261123'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
LOCK, EVAL = 'predictions_frozen.json', 'evaluation.json'
ROSTER = ('S6121', 'S7877')
MID_FRAME, MID_S = 30, 60.
SCORE_SHA = prior.AFTER_LOCK[prior.DEV_SCORE]
PRIOR_REG_SHA = '45f5d20ab78a9dfbb94cc59e4e758b081fe7a4b27dc5d95d93582beebf63ab2c'
TEST = 'dualstar_assoc/tests/test_v4_k3_fixed_pose_dev.py'
SOURCES = ('scripts/run_v4_k3_fixed_pose_dev.py', 'scripts/run_v4_k3_fixed_pose_dev_screen.sh', TEST,
           'dualstar_assoc/tests/test_v4_tracklets.py',
           'docs/审查附件/v4三帧固定姿态开发诊断规格_v1.0.md')


@dataclass(frozen=True)
class FrozenCase:
    sid: str
    design_n: int
    batch: CandidateBatch
    pred: dict
    tracking: dict
    camera: PublicCamera
    source_sha256: dict

    @property
    def tracks(self):
        return {side: row['tracks'] for side, row in self.tracking['variants'][0]['tracking'].items()}

    @property
    def frozen_ids(self):
        return {side: {r['track_id'] for r in self.tracks[side]} for side in ('A', 'B')}


def read_cases():
    """Only the two consumed DEV receipts and intrinsics, never image or truth archives."""
    lock = pinned_document(DEV_RUN / LOCK, prior.DEV_LOCK_SHA)
    accept = pinned_document(DEV_RECEIPT, prior.PUBLIC_PINS[DEV_RECEIPT])
    require(lock['assigned_role'] == 'dev_only' and lock['roster'] == list(ROSTER)
            and accept['status'] == 'G3_DEV_COLD_AND_LOCKED_SCORING_PASSED'
            and accept['prediction_lock_sha256'] == prior.DEV_LOCK_SHA
            and accept['evaluation_sha256'] == SCORE_SHA and accept['no_formal_payload_opened'] is True,
            'Not the previously consumed development role')
    pins = lock['files_sha256']
    inputs, job = (pinned_document(DEV_RUN / p, pins[p]) for p in ('inputs.json', 'job.json'))
    require(inputs['assigned_role'] == 'dev_only' and tuple(inputs['scenes']) == ROSTER
            and job == frozen_job() and job['solver'] == prior.CFG, 'Development job or roster drifted')
    out = []
    for sid, row in inputs['scenes'].items():
        name = f'cold/{sid}/payload/result.json'
        term = f'cold/{sid}/terminal.json'
        source = pinned_document(DEV_RUN / name, pins[name])
        terminal = pinned_document(DEV_RUN / term, pins[term])
        require(terminal['status'] == 'candidate' and terminal['opaque_id'] == source['opaque_id'] == sid
                and terminal['payload_sha256'] == {'result.json': pins[name]}, 'Unexpected K=2 terminal')
        relative_camera = f'{sid}/algorithm_input/camera.json'
        camera_path = checked_file(DEV_SOURCE / 'public' / relative_camera, 1 << 16)
        camera_sha = row['public_sha256'][relative_camera]
        require(digest(camera_path) == camera_sha, 'Development intrinsics changed')
        camera = _camera(camera_path)
        require(digest(camera_path) == camera_sha, 'Development intrinsics changed while reading')
        batch, decision = admitted(source['tracking'], camera, job)
        pred = source['prediction']
        require(batch is not None and decision == source['admission'] and list(map(asdict, batch.exposures)) == PAIRS
                and pred['scene_id'] == batch.scene_id == sid and pred['input_hash'] == batch.input_hash
                and pred['method'] == prior.CFG['method'] and pred['objective_version'] == prior.CFG['objective_version']
                and pred['confirmation_policy'] == pred['state'] == 'candidate_only' and not pred['diagnostics']['timed_out'],
                'Original K=2 input, prediction, or exposure grid changed')
        prior._check_prediction(pred, batch, prior.CFG)
        out.append(FrozenCase(sid, row['n'], batch, pred, source['tracking'], camera,
                              {prior.rel(DEV_RUN / name): pins[name], prior.rel(camera_path): camera_sha}))
    return out


def registration(cases):
    parent = pinned_document(prior.REG, PRIOR_REG_SHA)
    sources = dict(parent['source_sha256'])
    sources.update({p: digest(ROOT / p) for p in SOURCES})
    check_hashes(ROOT, sources)
    runtime = versions()
    require(tuple(c.sid for c in cases) == ROSTER and parent['runtime'] == runtime,
            'Development roster or runtime differs')
    return {'id': ID, 'runtime': runtime, 'source_sha256': sources,
            'prior_diagnostic_registration_sha256': PRIOR_REG_SHA, 'k2_prediction_lock_sha256': prior.DEV_LOCK_SHA,
            'roster': [{'opaque_id': c.sid, 'k2_input_sha256': c.batch.input_hash, 'source_sha256': c.source_sha256} for c in cases],
            'middle': {'frame_a': MID_FRAME, 'frame_b': MID_FRAME, 'time_s': MID_S, 'interpolation': False,
                       'used_by_original_front_end': True, 'used_by_original_geometry_fit': False},
            'hypotheses': 'all_saved_positive_depth_K2_mapping_poses_only',
            'winner_rule': 'positive_depth_over_all_epochs_then_J_then_lexicographic_mapping',
            'pose_refitting': False, 'labels_after_lock_only': {prior.rel(prior.DEV_SCORE): SCORE_SHA},
            'end_to_end_K3_accuracy_or_formal_claim': False}


def middle_rays(case):
    """Use exact F0 frame/peak references and validate original localization provenance."""
    tracking = case.tracking
    [variant] = tracking['variants']
    require(tracking['opaque_id'] == case.sid and variant['threshold'] == THRESHOLD,
            'Unexpected F0 tracking configuration')
    inverse = np.linalg.inv(case.camera.intrinsics)
    by_side, missing, references = {}, {}, {}
    for side, ids in (('A', case.batch.ids_a), ('B', case.batch.ids_b)):
        entries = [x for x in tracking['frames'] if x['camera'] == side and x['frame'] == MID_FRAME]
        require(len(entries) <= 1 and (not entries or entries[0]['timestamp_s'] == MID_S),
                'Duplicated or off-grid original middle exposure')
        track_map = {r['track_id']: r for r in case.tracks[side]}
        require(len(track_map) == len(case.tracks[side]), 'Duplicate stable track IDs')
        rows, bearings, covariances, seen, absent = [], [], [], set(), []
        for tid in ids:
            track = track_map[tid]
            require(track['stable'] is True, 'Admitted track is no longer stable')
            refs = [ref for ref in track['observations'] if ref[0] == MID_FRAME]
            require(len(refs) <= 1, 'Track has multiple middle-frame observations')
            if not entries or not refs:
                absent.append(tid)
                continue
            frame, peak_index, _, peak = _reference({MID_FRAME: entries[0]}, refs[0], THRESHOLD)
            require(peak_index not in seen, 'One middle detection is assigned to multiple stable tracks')
            seen.add(peak_index)
            bearing, covariance, _, _, original = _measurement(peak, case.camera, inverse)
            measurement_sha = sha256(canonical_json(original)).hexdigest()
            rows.append({'track_id': tid, 'frame': frame, 'peak': peak_index, 'timestamp_s': MID_S,
                         'source_measurement_sha256': measurement_sha})
            bearings.append(bearing)
            covariances.append(covariance)
        references[side], missing[side] = rows, absent
        if not absent:
            bearing = np.asarray(bearings)
            by_side[side] = CovariantRays(bearing, tangent_basis(bearing), np.asarray(covariances))
    return by_side, missing, references


def epoch_rays(rays, epoch, n):
    segment = slice(epoch*n, (epoch+1)*n)
    return CovariantRays(rays.bearing[segment], rays.tangent[segment], rays.covariance[segment])


def concatenate_rays(parts):
    return CovariantRays(np.concatenate([part.bearing for part in parts]),
                         np.concatenate([part.tangent for part in parts]),
                         np.concatenate([part.covariance for part in parts]))


def measure(candidate, batch, middle):
    mapping = tuple(candidate['mapping_columns'])
    n = len(mapping)
    R, t = np.asarray(candidate['pose']['R']), np.asarray(candidate['pose']['t'])
    essential = essential_from_pose(R, t)
    endpoint_a = (epoch_rays(batch.rays_a, 0, n), epoch_rays(batch.rays_a, 1, n))
    endpoint_b = (epoch_rays(batch.rays_b, 0, n), epoch_rays(batch.rays_b, 1, n))
    k2 = batch.observations(mapping)
    J2 = objective_v2(essential, k2).J
    positive2, _, _, depth2 = check_positive_depth(R, t, k2)
    require(positive2 and math.isclose(J2, candidate['J'], rel_tol=1e-12, abs_tol=1e-12),
            'Archived K=2 pose, objective, or joint-depth witness differs')
    mid = CovariantPairs(middle['A'], middle['B'], mapping) if middle else None
    endpoints = [CovariantPairs(a, b, mapping) for a, b in zip(endpoint_a, endpoint_b, strict=True)]
    endpoint_costs = [objective_v2(essential, observations).J for observations in endpoints]
    require(math.isclose(sum(endpoint_costs), J2, rel_tol=1e-12, abs_tol=1e-12), 'K=2 endpoint objective does not replay')
    epochs = {'44': {'J': endpoint_costs[0], 'J_per_pair': endpoint_costs[0]/n},
              '76': {'J': endpoint_costs[1], 'J_per_pair': endpoint_costs[1]/n}}
    result = {'mapping_columns': list(mapping), 'J2': J2, 'J3_fixed': None,
              'positive_depth_k2_joint': positive2, 'positive_depth_k3_joint': None,
              'depth_k2_joint': depth2, 'depth_k3_joint': None, 'epochs': epochs}
    if mid is not None:
        Jmid = objective_v2(essential, mid).J
        all3 = CovariantPairs(concatenate_rays([endpoint_a[0], middle['A'], endpoint_a[1]]),
                              concatenate_rays([endpoint_b[0], middle['B'], endpoint_b[1]]), mapping)
        J3 = objective_v2(essential, all3).J
        positive3, _, _, depth3 = check_positive_depth(R, t, all3)
        require(math.isclose(J3, J2 + Jmid, rel_tol=1e-12, abs_tol=1e-12),
                'Three-epoch objective is not the frozen K=2 objective plus the true middle residual')
        epochs['60'] = {'J': Jmid, 'J_per_pair': Jmid/n}
        result.update(J3_fixed=J3, positive_depth_k3_joint=positive3, depth_k3_joint=depth3)
    return result


def ordering(rows, arm, n):
    key = {'k2': 'J2', 'k3_fixed': 'J3_fixed', 'mid_only': '60'}[arm]
    eligible = [r for r in rows if arm == 'k2' or r['positive_depth_k3_joint'] is True]
    order = [(r[key] if arm != 'mid_only' else r['epochs'][key]['J'], tuple(r['mapping_columns']))
             for r in eligible]
    order.sort()
    gap = order[1][0] - order[0][0] if len(order) > 1 else None
    denominator = {'k2': 2*n, 'k3_fixed': 3*n, 'mid_only': n}[arm]
    return {'eligible': len(order), 'winner': list(order[0][1]) if order else None,
            'winner_J': order[0][0] if order else None, 'top2_gap_J': gap,
            'top2_gap_per_pair': gap / denominator if gap is not None else None}


def probe(case):
    rays, missing, refs = middle_rays(case)
    complete = not any(missing.values())
    require(complete == (set(rays) == {'A', 'B'}), 'Inconsistent middle-observation completeness')
    candidates = case.pred['diagnostics']['candidates']
    rows = [measure(candidate, case.batch, rays if complete else None) for candidate in candidates]
    n = len(case.batch.ids_a)
    orders = {arm: ordering(rows, arm, n) for arm in ('k2', 'k3_fixed', 'mid_only')}
    require(orders['k2']['winner'] == candidates[0]['mapping_columns']
            and math.isclose(orders['k2']['winner_J'], candidates[0]['J'], rel_tol=1e-12, abs_tol=1e-12),
            'Fixed K=2 mapping/pose order differs from the archived winner')
    return {'opaque_id': case.sid, 'n': n, 'k2_input_sha256': case.batch.input_hash,
            'input_source_sha256': case.source_sha256,
            'status': 'complete_original_middle' if complete else 'missing_original_middle',
            'missing_track_ids': missing, 'middle_refs': refs, 'archived_beam_size': len(case.pred['diagnostics']['ranked_beam']),
            'archived_positive_depth': len(candidates), 'candidates': rows, 'orders': orders}


def verify_lock(cases):
    lock_path = checked_file(RUN / LOCK, 1 << 18)
    lock_sha = digest(lock_path)
    doc = load(lock_path)
    require(doc['roster'] == [c.sid for c in cases] and doc['registration_sha256'] == digest(REG)
            and set(doc['files_sha256']) == {f'{c.sid}.json' for c in cases}, 'Incomplete fixed-pose lock')
    check_hashes(RUN, doc['files_sha256'])
    rows = []
    for case in cases:
        path = checked_file(RUN / f'{case.sid}.json', 1 << 20)
        row = load(path)
        require(digest(path) == doc['files_sha256'][path.name] and row == probe(case), 'Fixed-pose geometry did not replay')
        rows.append(row)
    require(digest(lock_path) == lock_sha, 'Fixed-pose lock changed during replay')
    return lock_sha, rows


def score_row(case, probe_row, label):
    target = label['score']
    require(label['opaque_id'] == case.sid and label['n'] == case.design_n and label['terminal'] == 'candidate',
            'Score is not a registered development row')
    stable = prior.stable_ids(case, target)

    def score_mapping(mapping):
        prediction = None if mapping is None else {
            'confirmation_policy': 'candidate_only', 'state': 'candidate_only',
            'predicted_mapping': [[a, case.batch.ids_b[j]] for a, j in zip(case.batch.ids_a, mapping, strict=True)]}
        return prior._score_edges({'pred': prediction, 'admitted': True, 'frozen_ids': case.frozen_ids}, target, stable)

    original = score_mapping(tuple(case.pred['diagnostics']['candidates'][0]['mapping_columns']))
    require(all(original[key] == target[key] for key in ('scene_exact', 'prediction_present', 'edges', 'losses')),
            'Original K=2 baseline score did not replay against the pinned DEV labels')
    correct = prior.complete_mapping(case.batch.ids_a, case.batch.ids_b, stable, set(target['common_ids']))
    candidates = {tuple(row['mapping_columns']): row for row in probe_row['candidates']}
    true_row = candidates.get(correct)
    beam = {tuple(row['mapping_columns']) for row in case.pred['diagnostics']['ranked_beam']}
    true_rank = next((rank for rank, row in enumerate(case.pred['diagnostics']['ranked_beam'], 1)
                      if tuple(row['mapping_columns']) == correct), None)
    k3_winner = tuple(probe_row['orders']['k3_fixed']['winner']) if probe_row['orders']['k3_fixed']['winner'] else None
    k3_score = score_mapping(k3_winner)
    margin = {}
    for arm, key, denominator in (('k2', 'J2', 2), ('k3_fixed', 'J3_fixed', 3), ('mid_only', '60', 1)):
        values = {mapping: (row['epochs'][key]['J'] if arm == 'mid_only' else row[key])
                  for mapping, row in candidates.items()
                  if arm == 'k2' or row['positive_depth_k3_joint'] is True}
        competitors = [value for mapping, value in values.items() if mapping != correct]
        margin[arm] = ((min(competitors) - values[correct]) / (denominator * len(case.batch.ids_a))
                       if correct in values and competitors else None)
    fate = ('not_identifiable' if correct is None else 'outside_original_beam' if correct not in beam else
            'no_archived_positive_depth_pose' if true_row is None else
            'middle_missing' if true_row['positive_depth_k3_joint'] is None else
            'middle_nonpositive_depth_joint' if not true_row['positive_depth_k3_joint'] else 'scored_fixed_pose')
    return {'opaque_id': case.sid, 'n': len(case.batch.ids_a), 'status': probe_row['status'],
            'correct_mapping_fate': fate, 'correct_mapping_original_rank': true_rank,
            'archived_beam_size': probe_row['archived_beam_size'],
            'winner_epochs': {arm: candidates[tuple(probe_row['orders'][arm]['winner'])]['epochs']
                              if probe_row['orders'][arm]['winner'] is not None else None
                              for arm in ('k2', 'k3_fixed')},
            'true_mapping_epochs': true_row['epochs'] if true_row else None,
            'true_mapping_positive_depth_k3_joint': true_row['positive_depth_k3_joint'] if true_row else None,
            'true_vs_best_competitor_margin_J_per_pair': margin, 'orders': probe_row['orders'],
            'k2': {'scene_exact': original['scene_exact'], 'prediction_present': original['prediction_present'],
                   'edges': {k: original['edges'][k] for k in ('TP', 'FP', 'FN')}},
            'k3_fixed': {'scene_exact_against_k2_labels': k3_score['scene_exact'],
                         'prediction_present': k3_score['prediction_present'],
                         'edges': {k: k3_score['edges'][k] for k in ('TP', 'FP', 'FN')}},
            'winner_changed': k3_winner != tuple(probe_row['orders']['k2']['winner'])}


def evaluate(cases):
    lock_sha, probes = verify_lock(cases)  # No label artifact is reachable before the complete probe lock verifies.
    label_doc = pinned_document(prior.DEV_SCORE, SCORE_SHA)
    require(label_doc['prediction_lock_sha256'] == prior.DEV_LOCK_SHA
            and tuple(row['opaque_id'] for row in label_doc['rows']) == ROSTER, 'Pinned DEV score roster changed')
    rows = [score_row(case, probe_row, label) for case, probe_row, label in zip(cases, probes, label_doc['rows'], strict=True)]
    require(digest(RUN / LOCK) == lock_sha, 'Fixed-pose lock changed during label scoring')
    summary = {'families': len(rows), 'complete_original_middle': sum(r['status'] == 'complete_original_middle' for r in rows),
               'correct_mapping_fates': dict(sorted(Counter(r['correct_mapping_fate'] for r in rows).items())),
               'k2_scene_exact': sum(r['k2']['scene_exact'] for r in rows),
               'k3_fixed_scene_exact': sum(r['k3_fixed']['scene_exact_against_k2_labels'] for r in rows),
               'k2_edges': {k: sum(r['k2']['edges'][k] for r in rows) for k in ('TP', 'FP', 'FN')},
               'k3_fixed_edges': {k: sum(r['k3_fixed']['edges'][k] for r in rows) for k in ('TP', 'FP', 'FN')},
               'winners_changed': sum(r['winner_changed'] for r in rows),
               'k2_failed_scenes_with_true_pose_assessed': sum(not r['k2']['scene_exact']
                   and r['correct_mapping_fate'] == 'scored_fixed_pose' for r in rows)}
    return {'registration_sha256': digest(REG), 'prediction_lock_sha256': lock_sha,
            'summary': summary, 'rows': rows,
            'scope': 'consumed_DEV_fixed_hypotheses_scored_on_original_K2_labels_not_an_end_to_end_K3_metric',
            'formal_payloads_or_truth_archives_opened': False, 'pose_refits': 0, 'training': False,
            'confirmation_count': 0, 'may_promote_or_rerun_formal': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'probe', 'score', 'verify'))
    step = parser.parse_args().step
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN),
            'Use the shuangxing environment and dedicated screen')
    os.umask(0o077)
    require({pool['num_threads'] for pool in threadpool_info()} == {1}, 'Expected one numerical thread')
    cases = read_cases()
    config = registration(cases)
    if step == 'prepare':
        require(not RUN.exists() and not REG.exists() and not RECEIPT.exists(), 'Existing analysis attempt')
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        dump(REG, config)
        print('K=2 inputs, pose witnesses, DEV locks, and fixed-pose method registered', flush=True)
        return
    require(load(checked_file(REG, 1 << 20)) == config, 'Fixed-pose registration changed')
    if step == 'probe':
        hashes = {}
        for case in cases:
            row = probe(case)
            path = RUN / f'{case.sid}.json'
            dump(path, row)
            hashes[path.name] = digest(path)
            print(case.sid, row['status'], row['orders'], flush=True)
        require(config == registration(cases), 'Source or K=2 input changed during fixed-pose probe')
        dump(RUN / LOCK, {'roster': list(ROSTER), 'files_sha256': hashes, 'registration_sha256': digest(REG)})
        print('Both anonymous fixed-pose tables locked before label scoring', flush=True)
    elif step == 'score':
        require(not (RUN / EVAL).exists() and not RECEIPT.exists(), 'Existing fixed-pose score artifact')
        result = evaluate(cases)
        dump(RUN / EVAL, result)
        print(result['summary'], flush=True)
    else:
        result = evaluate(cases)
        require(result == load(checked_file(RUN / EVAL, 1 << 20)), 'Independent fixed-pose replay differed')
        dump(RECEIPT, {**{k: v for k, v in result.items() if k != 'rows'}, 'evaluation_sha256': digest(RUN / EVAL),
                       'independent_fixed_pose_replay_matched': True, 'screen': os.environ['STY']})
        print('Independent fixed-pose and locked score replay matched', flush=True)


if __name__ == '__main__':
    main()
