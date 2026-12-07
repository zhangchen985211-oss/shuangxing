"""Recount locked edges from saved labels without opening any truth archive."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/20261203_v4_white_acceleration_validation_v2'
OUT = ROOT/'reports/20261203_v4_white_acceleration_validation_readonly_audit.json'


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Unexpected artifact: {path}')
    return sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit():
    reg = load(RUN/'prediction_registration.json')
    pre = load(RUN/'presampling_registration.json')
    exp = pre['execution_contract']
    score = RUN/'scoring'
    pred = RUN/'predictions'
    lock = load(pred/'predictions_frozen.json')
    evaluation = load(score/'initial_evaluation.json')
    seal = load(score/'evaluation_lock.json')
    replay = load(score/'evaluation_replay.json')
    roster = reg['roster']
    check(len(roster) == len(set(roster)) == 32 and lock['terminal_rows'] == 64, 'Incomplete new roster')
    check(lock['registration_sha256'] == digest(RUN/'prediction_registration.json')
          and lock['execution_order_sha256'] == digest(pred/'execution_order.jsonl')
          and lock['truth_opened'] is False, 'Prediction lock registration/order differs')
    check(seal['evaluation_sha256'] == replay['evaluation_sha256'] == digest(score/'initial_evaluation.json')
          and seal['prediction_lock_sha256'] == replay['prediction_lock_sha256'] == digest(pred/'predictions_frozen.json')
          and replay['replayed_equal'] is True and replay['tasks_verified'] == 64,
          'Locked scoring and replay do not agree')
    check(evaluation['authorization_sha256'] == seal['authorization_sha256'] == digest(score/'score_authorization.json'),
          'Score authorization differs')
    for relative, expected in exp['source_sha256'].items():
        check(digest(ROOT/relative) == expected, f'Frozen source changed: {relative}')
    for phase, key in (('initial', 'initial_contacts'), ('replay', 'replay_contacts')):
        contacts = {p.name: digest(p) for p in sorted((score/f'label_access_{phase}').iterdir())}
        check(set(contacts) == {f'{i:03}.json' for i in range(1, 33)}
              and contacts == (seal if phase == 'initial' else replay)[key], 'Label-access receipts changed')
    totals, outcomes, results = {}, {}, {}
    max_wall = 0.
    for arm in ('UA', 'WA'):
        totals[arm], outcomes[arm], results[arm] = Counter(), {}, {}
        indexed = {row['opaque_id']: row for row in evaluation['rows'][arm]}
        check(list(indexed) == roster, 'Score row roster changed')
        for sid in roster:
            folder = pred/arm/sid
            actual = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}
            check(actual == lock['scene_artifacts'][arm][sid], f'Prediction hash mismatch: {arm}/{sid}')
            terminal = load(folder/'terminal.json')
            result = results[arm][sid] = load(folder/'payload/result.json')
            commit = load(folder/'verified_commit.json')
            check(commit['result_sha256'] == digest(folder/'payload/result.json')
                  and commit['disposition'] == terminal['status']
                  and 0 < commit['wall_s'] <= terminal['verified_commit_wall_s'] < 60.,
                  f'Task commit or elapsed time differs: {arm}/{sid}')
            max_wall = max(max_wall, terminal['verified_commit_wall_s'])
            row = indexed[sid]
            saved = row['score']
            common = set(saved['common_ids'])
            identities = {side: {tr['track_id']: tr['stable_id'] for tr in saved['tracks'][side]
                                if tr['front_end_stable'] and tr['stable_id'] is not None}
                          for side in ('A', 'B')}
            prediction = result['prediction'] if terminal['status'] == 'candidate' else None
            edges = prediction['predicted_mapping'] if prediction else []
            correct = set()
            for a, b in edges:
                left, right = identities['A'].get(a), identities['B'].get(b)
                if left == right and left in common:
                    correct.add(left)
            recount = {'TP': len(correct), 'FP': len(edges)-len(correct), 'FN': len(common)-len(correct)}
            exact = bool(common and prediction and recount['FP'] == recount['FN'] == 0)
            check(recount == {k: saved['edges'][k] for k in recount}
                  and exact == saved['scene_exact'], f'Saved-label edge recount differs: {arm}/{sid}')
            totals[arm].update(recount)
            totals[arm]['scene_exact'] += exact
            outcomes[arm][sid] = {'terminal': terminal['status'], 'exact': exact, 'edges': recount}
        check(dict(totals[arm]) == {**{k: evaluation['arms'][arm]['edges'][k] for k in ('TP', 'FP', 'FN')},
                                   'scene_exact': evaluation['arms'][arm]['scene_exact']}, 'Arm total recount differs')
    changed_tracking = [sid for sid in roster if results['UA'][sid]['tracking'] != results['WA'][sid]['tracking']]
    changed_outcomes = [sid for sid in roster if outcomes['UA'][sid] != outcomes['WA'][sid]]
    check(changed_outcomes == evaluation['paired']['gained'] == ['S3137']
          and evaluation['paired']['lost'] == [], 'Unexpected gained/lost scene')
    for sid in roster:
        left, right = results['UA'][sid], results['WA'][sid]
        check(left['arrays'] == right['arrays'] and left['frontend_refit'] == right['frontend_refit']
              and left['tracking']['frames'] == right['tracking']['frames']
              and left['tracking']['windows'] == right['tracking']['windows'], f'Paired measurements differ: {sid}')
    check(evaluation['paired']['stop_reasons'] == []
          and evaluation['paired']['decision'] == 'PASS_FIXED_PARAMETER_SYNTHETIC_VALIDATION', 'Declared gate did not pass')
    return {'status': 'PASS_READONLY_SAVED_LABEL_EDGE_RECOUNT_AND_ARTIFACT_AUDIT',
            'batch_id': reg['batch_id'], 'tasks': 64, 'families': 32,
            'truth_archives_opened_by_this_audit': 0, 'association_solver_runs_by_this_audit': 0,
            'prediction_lock_sha256': digest(pred/'predictions_frozen.json'),
            'evaluation_sha256': digest(score/'initial_evaluation.json'),
            'audit_source_sha256': digest(Path(__file__).resolve()),
            'totals': totals, 'changed_tracking': changed_tracking, 'changed_outcomes': changed_outcomes,
            'max_verified_commit_wall_s': max_wall,
            'paired_exact_two_sided_p': evaluation['paired']['paired_exact_two_sided_p'],
            'interpretation': 'Passes the declared engineering gate; one discordant scene does not establish a statistically significant general improvement.'}


if __name__ == '__main__':
    report = audit()
    payload = (json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    if OUT.exists():
        check(OUT.read_bytes() == payload, 'Existing audit report differs; no overwrite')
    else:
        with OUT.open('xb') as stream:
            stream.write(payload)
    print(json.dumps(report, ensure_ascii=False, indent=2))
