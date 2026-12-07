"""Retrospective diagnosis of the already-scored v1.1 UA failures.

Reconstruct labels for frozen receipts and replay the existing public ranking.
No solver fitting, new prediction, parameter change, or sample generation.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from dualstar.baselines import g0_v4_rank as rank
from dualstar.evaluation.v4_candidate_metrics import FIELDS, truth_camera
from dualstar.io.v4_reader import _camera
from audit_v4_fresh_dev_arms_20261123 import target_mapping
from run_v4_fresh_dev_arms_scoring_20261123 import score_terminal
from v4_1_full_dev_worker import admitted
from v4_fresh_dev_arm_scoring import PRIMARY_EXPOSURES


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1_1'
DATA = ROOT / 'data/v4_fresh_dev/v4_ua_uac_uaf_fallback_replication_v1_1'
PUBLIC = DATA / 'payload/anonymous_stage'
EXPECTED = {
    'prediction_registration.json': 'b54529bcf12e715507bd52ddf3476eebca9df0d17338d31a07c8d4d1e673db73',
    'predictions/predictions_frozen.json': '5964a97ba0037b4a1064df61b8692a038bbb9c8b91487ef1fade8982f4ca56c7',
    'scoring/score_authorization.json': '73e0e3f54146887e4bf403dee428adbdad58e2afab69041e1e8b243170dc4336',
    'scoring/initial_evaluation.json': '7bb646935bb504064a3342e0dc994e822a4aef5af8acbc99c95d82acd8504e51',
    'scoring/evaluation_replay.json': 'c08bfe50672d424033930cda1a913cf1c8aed51bb7c08e7233ccceb7f9be1c5f',
    'scoring/evaluation_lock.json': 'a379847e778b74caf7ee0e0eb8b9e958d727a181076bc34654cec1490a063155',
    'scoring/summary.json': '515fb31fa62b282f340aab207bd8cabb5d75b0dcf6762c790d3bf6fd352ee2fb',
}
WIDTHS = (32, 64, 128, 256, 512, 720)
FAILURES = ('S4857', 'S7185', 'S0609', 'S0810')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')


class Evidence:
    def __init__(self):
        self.pins = {}

    def pin(self, path, expected=None):
        require(path.is_file() and not path.is_symlink() and path.resolve() == path,
                f'Missing or noncanonical input: {path}')
        digest = sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(ROOT).as_posix()
        require(expected is None or digest == expected, f'Input hash mismatch: {relative}')
        require(relative not in self.pins or self.pins[relative] == digest,
                f'Input changed during diagnosis: {relative}')
        self.pins[relative] = digest
        return digest

    def read(self, path, expected=None):
        self.pin(path, expected)
        return json.loads(path.read_bytes())

    def verify(self):
        for relative, expected in list(self.pins.items()):
            self.pin(ROOT / relative, expected)


def compact_score(score):
    return {'scene_exact': score['scene_exact'],
            'edges': {k: score['edges'][k] for k in ('TP', 'FP', 'FN')},
            'losses': score['losses']}


def truth_for_scene(evidence, auth, sid, n, result):
    cameras = {}
    for side in ('A', 'B'):
        relative = f'private_truth/{sid}/{side}_truth.npz'
        path = DATA / 'payload' / relative
        evidence.pin(path, auth['truth_files_sha256'][relative])
        # Only projected image labels and visibility are materialized. No
        # ephemeris, pose, or target state is used by the public ranking.
        with np.load(path, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in FIELDS}
        camera = truth_camera(fields)
        require(camera.target_ids == frozenset(range(1, n + 1)), 'Truth target roster differs')
        timestamps = fields['time_s']
        require(sha256(np.asarray(timestamps, dtype='<f8').tobytes()).hexdigest()
                == result['arrays'][side]['timestamps_le_sha256'],
                'Truth times differ from frozen public timestamps')
        cameras[side] = camera
    return cameras


def frontend_side(side, result, score, truth):
    detections = [row for row in score['detections'] if row['camera'] == side]
    selected = [pair[f'frame_{side.lower()}'] for pair in PRIMARY_EXPOSURES]
    det_by_frame = {row['frame']: row for row in detections}
    tracks = score['tracks'][side]
    stable_ids = {row['stable_id'] for row in tracks
                  if row['front_end_stable'] and row['stable_id'] is not None}
    raw_tracks = result['tracking']['variants'][0]['tracking'][side]['tracks']
    targets = []
    matched_all = {row['frame']: {m['target_id'] for m in row['matches']} for row in detections}
    for target in score['common_ids']:
        visible_frames = [i for i in sorted(det_by_frame) if target in truth.geometry[i]]
        missing = [i for i in visible_frames if target not in matched_all[i]]
        labeled_tracks = []
        for tr in tracks:
            hits = [r['frame'] for r in tr['frame_labels'] if r['target_id'] == target]
            if hits:
                labeled_tracks.append({'track_id': tr['track_id'], 'hits': len(hits),
                                       'stable_id': tr['stable_id'],
                                       'front_end_stable': tr['front_end_stable'],
                                       'id_switches': tr['id_switches'],
                                       'selected_unmatched_frames': tr['selected_unmatched_frames']})
        missing_endpoints = [i for i in selected if target not in matched_all[i]]
        if target in stable_ids:
            cause = 'stable_track_present'
        elif missing_endpoints:
            cause = 'selected_detection_missing'
        else:
            cause = 'detections_present_but_no_stable_track'
        nearest = []
        if target not in stable_ids:
            for frame in visible_frames:
                xy = truth.geometry[frame][target]
                neighbors = [math.hypot(xy[0] - uv[0], xy[1] - uv[1])
                             for tid, uv in truth.geometry[frame].items() if tid != target]
                nearest.append(min(neighbors, default=math.inf))
        targets.append({'target_id': target, 'visible_frames': len(visible_frames),
                        'matched_frames': len(visible_frames) - len(missing),
                        'missing_frames': missing, 'selected_detection_missing': missing_endpoints,
                        'stable_track_present': target in stable_ids, 'earliest_observed_failure': cause,
                        'matching_track_fragments': labeled_tracks,
                        'nearest_truth_neighbor_min_px': min(nearest) if nearest else None,
                        'nearest_truth_neighbor_max_px': max(nearest) if nearest else None})
    require(all(row['id_switches'] == 0 for row in tracks if row['stable_id'] is not None),
            'Unexpected identity switch in labeled stable track')
    return {'selected_frames': selected,
            'selected_detections': [{k: row[k] for k in ('frame', 'TP', 'FP', 'FN')}
                                    for row in detections if row['frame'] in selected],
            'all_frame_detection_totals': {k: sum(row[k] for row in detections) for k in ('TP', 'FP', 'FN')},
            'stable_target_ids': sorted(stable_ids), 'targets': targets,
            'raw_track_count': len(raw_tracks),
            'raw_stable_track_count': sum(tr['stable'] for tr in raw_tracks),
            'end_reason_counts': dict(sorted(Counter(tr.get('end_reason') for tr in raw_tracks).items())),
            'identity_switches_in_all_labeled_tracks': sum(tr['id_switches'] for tr in tracks)}


def rank_scene(batch, mapping, result, row):
    require(batch is not None and len(batch.ids_a) == 6 and row['mapping_scope'] == 'full_common_set',
            'Unexpected ranking diagnostic input')
    # No local fitting is invoked. The same frozen public proxy enumerates all
    # mappings before the truth-derived mapping is looked up in that list.
    ranked = sorted(rank._rankings(batch, 'norm_r2', time.monotonic() + 30.))
    require(len(ranked) == len(set(m for _, m in ranked)) == math.factorial(len(batch.ids_a)),
            'Incomplete permutation enumeration')
    diagnostic = result['prediction']['diagnostics']
    original = diagnostic['affine_shortlist']['original_beam'] or diagnostic['ranked_beam']
    replay = [{'mapping_columns': list(m), 'rank_J': cost} for cost, m in ranked[:32]]
    require(replay == original, 'Original top-32 ranking differs from frozen prediction')
    positions = {m: i for i, (_, m) in enumerate(ranked, 1)}
    position = positions[mapping]
    selected = [tuple(r['mapping_columns']) for r in diagnostic['ranked_beam']]
    require((mapping in selected) == row['covers_truth'], 'Truth coverage differs from locked score')
    if row['fate'] == 'outside_shortlist':
        require(position > 32 and original == diagnostic['ranked_beam'],
                'Expected an original-beam exclusion')
    cost = ranked[position - 1][0]
    cutoff = ranked[31][0]
    return {'permutations_ranked': len(ranked), 'true_mapping_columns': list(mapping),
            'true_mapping_rank': position, 'true_mapping_proxy_J': cost,
            'rank_32_proxy_J': cutoff, 'true_to_cutoff_proxy_ratio': cost / cutoff if cutoff else None,
            'true_minus_cutoff_proxy_J': cost - cutoff,
            'original_top32_replayed_exactly': True,
            'truth_in_top_k': {str(k): position <= k for k in WIDTHS},
            'closest_top32_wrong_edges': min(sum(a != b for a, b in zip(mapping, m))
                                            for _, m in ranked[:32]),
            'affine_selection': diagnostic['affine_shortlist']['selection'],
            'affine_support_state': diagnostic['affine_shortlist']['support']['state']}


def diagnose(progress=False):
    evidence = Evidence()
    docs = {name: evidence.read(RUN / name, expected) for name, expected in EXPECTED.items()}
    reg = docs['prediction_registration.json']
    lock = docs['predictions/predictions_frozen.json']
    auth = docs['scoring/score_authorization.json']
    evaluation = docs['scoring/initial_evaluation.json']
    replay = docs['scoring/evaluation_replay.json']
    summary = docs['scoring/summary.json']
    require(replay['replayed_equal'] is True and replay['paired_runs_verified'] == 96
            and lock['terminal_rows'] == 96 and len(reg['roster']) == 32
            and summary['paired']['decision'] == 'STOP_UAF_FALLBACK'
            and replay['evaluation_sha256'] == summary['evaluation_sha256']
            == EXPECTED['scoring/initial_evaluation.json']
            and summary['evaluation_replay_sha256'] == EXPECTED['scoring/evaluation_replay.json']
            and auth['prediction_lock_sha256'] == evaluation['prediction_lock_sha256']
            == EXPECTED['predictions/predictions_frozen.json']
            and auth['allowed_scope'] == 'this_verified_synthetic_development_batch_only'
            and auth['formal_truth_permitted'] is False, 'Scored batch or replay binding differs')
    for relative, expected in reg['source_sha256'].items():
        evidence.pin(ROOT / relative, expected)
    manifest = evidence.read(RUN / 'predictions/public_manifest.json')
    frozen = evidence.read(RUN / 'predictions/public_frozen.json', lock['public_frozen_sha256'])
    require(evidence.pin(RUN / 'predictions/public_manifest.json') == frozen['manifest_sha256'],
            'Public manifest binding differs')
    rows = evaluation['rows']['UA']
    require([r['opaque_id'] for r in rows] == reg['roster'], 'UA roster changed')
    ranking_rows, frontend_rows = [], []
    for row in rows:
        # All N6 full-bijection cases provide successful controls for ranking;
        # all remaining UA failures provide the frontend audit denominator.
        ranking_case = row['n'] == 6 and row['mapping_scope'] == 'full_common_set'
        frontend_case = row['fate'] in ('refused', 'no_complete_truth_bijection')
        if not ranking_case and not frontend_case:
            continue
        sid = row['opaque_id']
        pins = lock['scene_artifacts']['UA'][sid]
        folder = RUN / 'predictions/UA' / sid
        terminal = evidence.read(folder / 'terminal.json', pins['terminal.json'])
        commit = evidence.read(folder / 'verified_commit.json', pins['verified_commit.json'])
        result = evidence.read(folder / 'payload/result.json', pins['payload/result.json'])
        require(commit['result_sha256'] == pins['payload/result.json']
                and commit['disposition'] == terminal['status'] == row['terminal'], 'Frozen task binding differs')
        camera_path = PUBLIC / sid / 'algorithm_input/camera.json'
        evidence.pin(camera_path, manifest['files'][f'{sid}/algorithm_input/camera.json'])
        camera = _camera(camera_path)
        batch, decision = admitted(result['tracking'], camera, reg['jobs']['UA'])
        require(decision == result['admission'], 'Admission reconstruction differs')
        truth = truth_for_scene(evidence, auth, sid, row['n'], result)
        score = score_terminal(terminal, result, truth, PRIMARY_EXPOSURES)
        require(compact_score(score) == row['score'], 'Detailed label reconstruction differs from locked score')
        mapping, scope = target_mapping(score, batch)
        require(scope == row['mapping_scope'], 'Detailed mapping scope differs from locked score')
        base = {k: row[k] for k in ('opaque_id', 'n', 'index', 'baseline_km', 'fate', 'score', 'mapping_scope')}
        if ranking_case:
            ranking_rows.append({**base, 'rank': rank_scene(batch, mapping, result, row)})
        if frontend_case:
            sides = {side: frontend_side(side, result, score, truth[side]) for side in ('A', 'B')}
            common = set(score['common_ids'])
            shared = set(sides['A']['stable_target_ids']) & set(sides['B']['stable_target_ids']) & common
            require(len(common) - len(shared) == row['score']['losses']['front_end'],
                    'Frontend identity loss does not equal frozen score')
            frontend_rows.append({**base, 'admission': decision, 'shared_stable_target_ids': sorted(shared),
                                  'common_ids': sorted(common), 'sides': sides})
        if progress:
            print(f'{sid}: labels agree; rank={ranking_rows[-1]["rank"]["true_mapping_rank"] if ranking_case else "NA"}',
                  file=sys.stderr, flush=True)
    failures = [r for r in ranking_rows if r['fate'] == 'outside_shortlist']
    require({r['opaque_id'] for r in failures} == set(FAILURES)
            and len(ranking_rows) == 11 and len(frontend_rows) == 9,
            'Expected 4 rank failures, 7 rank controls, and 9 frontend failures')
    evidence.pin(Path(__file__).resolve())
    evidence.verify()
    return {'kind': 'v4_ua_v1_1_retrospective_failure_diagnosis_20261203',
            'scope': 'already_scored_synthetic_development_only',
            'independent_performance_validation': False, 'prediction_modified': False,
            'solver_refits_run': 0, 'new_samples_generated': 0,
            'physical_truth_fields_materialized': False, 'truth_label_usage': 'diagnostic_only',
            'source_sha256': dict(sorted(evidence.pins.items())),
            'locked_UA_summary': summary['arms']['UA'],
            'ranking': {'families': len(ranking_rows), 'failure_count': len(failures), 'control_count': 7,
                        'truth_in_top_k': {str(k): sum(r['rank']['true_mapping_rank'] <= k for r in ranking_rows)
                                           for k in WIDTHS},
                        'outside32_in_top_k': {str(k): sum(r['rank']['true_mapping_rank'] <= k for r in failures)
                                               for k in WIDTHS}, 'rows': ranking_rows},
            'frontend': {'families': len(frontend_rows),
                         'fate_counts': dict(sorted(Counter(r['fate'] for r in frontend_rows).items())),
                         'side_target_failure_counts': dict(sorted(Counter(
                             t['earliest_observed_failure'] for r in frontend_rows for side in r['sides'].values()
                             for t in side['targets'] if not t['stable_track_present']).items())),
                         'rows': frontend_rows}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    require(not (args.output and args.verify), 'Choose output or verify')
    payload = encode(diagnose(progress=bool(args.output or args.verify)))
    if args.output:
        with args.output.open('xb') as f:
            f.write(payload)
        print(json.dumps({'status': 'RETROSPECTIVE_DIAGNOSIS_WRITTEN', 'bytes': len(payload),
                          'sha256': sha256(payload).hexdigest()}))
    elif args.verify:
        require(args.verify.read_bytes() == payload, 'Independent diagnostic replay differs')
        print(json.dumps({'status': 'RETROSPECTIVE_DIAGNOSIS_REPLAYED_EQUAL',
                          'sha256': sha256(payload).hexdigest()}))
    else:
        sys.stdout.buffer.write(payload)


if __name__ == '__main__':
    main()
