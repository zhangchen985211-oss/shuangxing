"""Read only the fixed K=3 development artifacts; never run search or scoring."""

from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

from dualstar.baselines.g0_v4 import _evaluate
from dualstar.baselines.g0_v4_k3_joint import attach_middle
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import residual_components
from dualstar.io.v4_candidate import admit_candidate


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261123_v4_k3_joint_dev_v1'
RECEIPT = ROOT / 'reports/20261123_v4_k3_joint_dev_v1_receipt.json'
RECEIPT_SHA = 'f54dd53e1cc1abe1de6dd677c20be4db8cce06c2feb6b84a0f5259be44ec09b9'
ARMS = ('norm_r2', 'k3_joint')


def read_bound(path, expected_sha):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_sha:
        raise ValueError(f'Unbound input: {path}')
    return json.loads(content)


def category(row, arm):
    result = row['arms'][arm]
    if result['terminal'] == 'not_admitted' and not row['admitted']:
        return 'not_admitted'
    if result['terminal'] != 'candidate' or not row['admitted'] or not row['middle_complete']:
        raise ValueError('Unexpected terminal in the fixed scored run')
    if result['scene_exact']:
        return 'scene_exact'
    if result['fate'] == 'outside_beam':
        return 'outside_beam'
    if result['fate'] == 'positive_depth_not_selected':
        return 'positive_depth_not_selected'
    if result['correct_mapping_won'] and result['losses']['front_end'] > 0:
        return 'correct_mapping_front_end_missing'
    raise ValueError('Unclassified scene')


def at_saved_pose(pose_fit, batch, k3):
    mapping = pose_fit['mapping_columns']
    R, t = (np.asarray(pose_fit['pose'][k]) for k in ('R', 't'))
    obs = k3.observations(mapping)
    old, _, _ = _evaluate(R, t, batch.observations(mapping))
    value, positive, _ = _evaluate(R, t, obs)
    white = residual_components(essential_from_pose(R, t), obs)[2].reshape(3, len(mapping))
    by_epoch = [float(a @ a) for a in white]
    if not (isclose(sum(by_epoch), value.J, rel_tol=1e-12, abs_tol=1e-12)
            and isclose(by_epoch[0] + by_epoch[2], old.J, rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError('Per-epoch scores are inconsistent')
    return {'J2': old.J, 'J3': value.J, 'J_by_epoch_44_60_76': by_epoch, 'positive_depth_K3': positive}


def main():
    receipt = read_bound(RECEIPT, RECEIPT_SHA)
    score = read_bound(RUN / 'evaluation.json', receipt['evaluation_sha256'])
    lock = read_bound(RUN / 'predictions_frozen.json', receipt['prediction_lock_sha256'])
    if (len(score['rows']) != len(lock['roster']) or score['decision'] != receipt['decision']
            or score['prediction_lock_sha256'] != receipt['prediction_lock_sha256']):
        raise ValueError('Paired scoring and lock are inconsistent')
    counts, regressions = {}, {}
    for row in score['rows']:
        cohort, sid = row['cohort'], row['opaque_id']
        group = counts.setdefault(cohort, {a: Counter() for a in ARMS})
        before, after = (category(row, a) for a in ARMS)
        group[ARMS[0]][before] += 1
        group[ARMS[1]][after] += 1
        if before != 'scene_exact' or after != 'positive_depth_not_selected':
            continue
        folder = f'scenes/k3_joint/{cohort}/{sid}'
        job, raw, middle = [read_bound(RUN / p, lock['files_sha256'][p])
                            for name in ('job.json', 'raw_view.json', 'middle.json')
                            for p in (f'{folder}/{name}',)]
        batch, _ = admit_candidate(raw, scene_id=sid, tracking_sha256=job['tracking_sha256'])
        k3 = attach_middle(batch, middle)
        old, joint = (row['arms'][a] for a in ARMS)
        old_true = at_saved_pose(old['correct_fit'], batch, k3)
        joint_true = at_saved_pose(joint['correct_fit'], batch, k3)
        joint_wrong = at_saved_pose(joint['winner_fit'], batch, k3)
        for fit, result, key in ((old['correct_fit'], old_true, 'J2'), (joint['correct_fit'], joint_true, 'J3'),
                                 (joint['winner_fit'], joint_wrong, 'J3')):
            if not isclose(fit['J'], result[key], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Saved fit score did not replay')
        regressions[sid] = {'saved_K2_correct_pose': old_true, 'saved_K3_correct_pose': joint_true,
                            'saved_K3_wrong_winner': joint_wrong,
                            'omitted_feasible_witness': old_true['positive_depth_K3'] and old_true['J3'] < joint_wrong['J3']}
    print(json.dumps({'counts': counts, 'regressions': regressions}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
