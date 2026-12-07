"""Score and independently replay only the locked C/S batch against its own truth."""

import argparse
from collections import Counter
import os
from statistics import median
import sys

from audit_v4_fresh_dev_arms_20261123 import target_mapping
from dualstar.io.v4_reader import read_public_sequence
import run_v4_fresh_dev_arms_scoring_20261123 as metrics
import run_v4_static_pose_dev_20261126 as pred
from v4_candidate_artifacts import digest, load, require


RUN, DATA, PUBLIC = pred.gen.RUN, pred.DATA, pred.PUBLIC
ARMS = pred.ARMS
CELLS = ((6, .3), (6, 3.), (8, .3), (8, 3.))
FAILURE = {'solver_timeout', 'wall_timeout', 'worker_error'}
AUTH = RUN / 'score_authorization.json'
EVAL = RUN / 'evaluation.json'
EVAL_LOCK = RUN / 'evaluation_lock.json'
REPLAY = RUN / 'evaluation_replay.json'
SUMMARY = RUN / 'summary.json'


def _timing(numbers):
    xs = [x for x in numbers if x is not None]
    return {'count': len(xs), 'median': median(xs) if xs else None, 'max': max(xs, default=None)}


def _fate(status, prediction, truth_mapping, scope):
    if status in FAILURE:
        return status
    if status == 'refused':
        return 'refused'
    if scope != 'full_common_set':
        return 'no_complete_truth_bijection'
    require(prediction is not None, 'Admitted complete-bijection row lacks solver receipt')
    d = prediction['diagnostics']
    beam = pred._columns(d['ranked_beam'])
    fits = pred._columns(d['candidates'])
    require(len(set(beam)) == len(beam) == d['mappings_completed'] == 32
            and len(set(fits)) == len(fits) == d['feasible_mappings'] and set(fits) <= set(beam)
            and (status == 'candidate') == bool(fits), 'Invalid completed shortlist receipt')
    if truth_mapping not in beam:
        return 'outside_shortlist'
    if truth_mapping not in fits:
        return 'in_shortlist_no_saved_feasible_pose'
    if fits[0] != truth_mapping:
        return 'feasible_not_selected'
    return 'selected'


def _row(scene, terminal, result, case, config, truth):
    score = metrics.score_terminal(terminal, result, truth, pred.PRIMARY_EXPOSURES)
    batch = prediction = None
    if result is not None:
        batch, admission = pred.reusable.executor.dev.admitted(result['tracking'], case.camera, config)
        require(admission == result['admission'], 'Scoring admission replay differs')
        prediction = result['prediction']
    mapping, scope = target_mapping(score, batch)
    fate = _fate(terminal['status'], prediction, mapping, scope)
    require(score['scene_exact'] == (fate == 'selected'), 'Truth-edge scoring and independent mapping fate differ')
    compact = {key: score[key] for key in ('scene_exact', 'edges', 'losses')}
    compact['edges'] = {k: compact['edges'][k] for k in ('TP', 'FP', 'FN')}
    d = prediction['diagnostics'] if prediction else {}
    beam = pred._columns(d.get('ranked_beam', ()))
    fits = pred._columns(d.get('candidates', ()))
    static = d.get('static_pose') or {}
    return {**scene, 'terminal': terminal['status'], 'score': compact, 'admitted': batch is not None,
            'mapping_scope': scope, 'fate': fate, 'covers_truth': scope == 'full_common_set' and mapping in beam,
            'complete_shortlist': d.get('mappings_completed') == 32 and not d.get('timed_out'),
            'has_saved_truth_pose': scope == 'full_common_set' and mapping in fits,
            'truth_shortlist_position': beam.index(mapping) + 1 if scope == 'full_common_set' and mapping in beam else None,
            'refinement_errors': d.get('refinement_errors'), 'slots_replaced': static.get('slots_replaced'),
            'static_positive_branches': static.get('feasible_poses'), 'commit_wall_s': terminal['verified_commit_wall_s'],
            'worker_wall_s': terminal['process_wall_s'], 'phase_s': result['phase_s'] if result else None,
            'worker_peak_rss_kib': result['resources']['worker_peak_rss_kib'] if result else None}


def compare(rows, shared, *, gate):
    c, s = ({item['opaque_id']: item for item in rows[a]} for a in ARMS)
    require(len(c) == len(rows['C']) == len(s) == len(rows['S']) == len(shared) == pred.N
            and set(c) == set(s) == set(shared), 'Incomplete C/S paired denominator')
    gains = [sid for sid in c if s[sid]['score']['scene_exact'] and not c[sid]['score']['scene_exact']]
    losses = [sid for sid in c if c[sid]['score']['scene_exact'] and not s[sid]['score']['scene_exact']]
    fp = sum(s[sid]['score']['edges']['FP'] - c[sid]['score']['edges']['FP'] for sid in c)
    process = [sid for sid in c if s[sid]['terminal'] in FAILURE and s[sid]['terminal'] != c[sid]['terminal']]
    numeric = [sid for sid in c if (s[sid]['refinement_errors'] or 0) > (c[sid]['refinement_errors'] or 0)]
    no_shared_receipt = [sid for sid in c if not shared[sid]]
    matched_complete = [sid for sid in c if (c[sid]['mapping_scope'] == s[sid]['mapping_scope'] == 'full_common_set'
                                            and c[sid]['complete_shortlist'] and s[sid]['complete_shortlist'])]
    require(all(c[sid]['mapping_scope'] == s[sid]['mapping_scope'] for sid in c if shared[sid]),
            'Same observations and admission disagree on truth-bijection scope')
    reasons = []
    if len(gains) - len(losses) < gate['minimum_exact_scene_gain']:
        reasons.append('insufficient_exact_scene_gain')
    if len(losses) > gate['maximum_scene_losses']:
        reasons.append('previously_exact_scene_lost')
    if fp > gate['maximum_fp_increase']:
        reasons.append('false_positive_increase')
    if len(set(process) | set(numeric)) > gate['maximum_new_runtime_or_numeric_failures']:
        reasons.append('new_runtime_or_numeric_failure')
    if no_shared_receipt and gate['same_tracking_and_admission_required']:
        reasons.append('missing_shared_input_receipt')
    return {'decision': 'PASS_FOR_LARGER_INDEPENDENT_DEVELOPMENT_ONLY' if not reasons else 'STOP_STATIC_POSE_VARIANT',
            'gained': gains, 'lost': losses, 'net_exact_gain': len(gains) - len(losses), 'fp_difference': fp,
            'new_process_or_runtime_failures': process, 'increased_scene_refinement_errors': numeric,
            'missing_shared_input_receipts': no_shared_receipt, 'stop_reasons': reasons,
            'complete_paired_shortlist_denominator': len(matched_complete),
            'true_mapping_in_pool': {'C': sum(c[sid]['covers_truth'] for sid in matched_complete),
                                     'S': sum(s[sid]['covers_truth'] for sid in matched_complete)},
            'coverage_rescued': [sid for sid in matched_complete if s[sid]['covers_truth'] and not c[sid]['covers_truth']],
            'coverage_regressed': [sid for sid in matched_complete if c[sid]['covers_truth'] and not s[sid]['covers_truth']]}


def _table(rows):
    summary = metrics._summary(rows)
    conditional = [row for row in rows if row['mapping_scope'] == 'full_common_set']
    summary.update(fate_counts=dict(Counter(row['fate'] for row in rows)),
                   full_common_truth_bijection={'families': len(conditional),
                                                'fates': dict(Counter(row['fate'] for row in conditional))},
                   admitted=sum(row['admitted'] for row in rows), refinement_errors=sum(row['refinement_errors'] or 0 for row in rows),
                   commit_wall_s=_timing(r['commit_wall_s'] for r in rows),
                   worker_wall_s=_timing(r['worker_wall_s'] for r in rows),
                   worker_solver_s=_timing(r['phase_s']['solver'] if r['phase_s'] and r['admitted'] else None for r in rows),
                   worker_peak_rss_kib=_timing(r['worker_peak_rss_kib'] for r in rows),
                   slots_replaced=dict(sorted(Counter(str(r['slots_replaced']) for r in rows
                                                     if r['slots_replaced'] is not None).items())),
                   design_cells={f'N{n}_{b}km': metrics._summary_core([r for r in rows if (r['n'], r['baseline_km']) == (n, b)])
                                 for n, b in CELLS})
    return summary


def _evaluate(phase):
    reg, lock, receipts = pred.verify()  # No label file is read before this full public replay.
    lock_path = pred.RUN / pred.LOCK
    signature = {'registration_sha256': digest(pred.REG), 'prediction_lock_sha256': digest(lock_path),
                 'generation_receipt_sha256': reg['generation_receipt_sha256'], 'roster': reg['roster'],
                 'allowed_scope': 'verified_new_synthetic_development_batch_only', 'truth_files': 2 * pred.N,
                 'formal_truth_permitted': False, 'confirmation_authorized': False}
    if phase == 'initial':
        pred.save(AUTH, signature)
    require(load(AUTH) == signature, 'Score authorization differs')
    qa_file = DATA / 'private/generation_qa.json'
    require(digest(qa_file) == reg['generation_qa_sha256'], 'Fresh generation QA differs')
    qa = load(qa_file)
    root = DATA / 'payload/private_truth'
    require(qa['registration_sha256'] == reg['generation_registration_sha256']
            and root.resolve() == root and {p.name for p in root.iterdir()} == set(reg['roster']),
            'Truth roster differs from the registered fresh batch')
    expected_truth_files = {f'private_truth/{sid}/{side}_truth.npz' for sid in reg['roster'] for side in ('A', 'B')}
    require({name for name in qa['payload_files'] if name.startswith('private_truth/')} == expected_truth_files,
            'Truth provenance has a different file roster')
    contact = RUN / 'label_access' / phase
    contact.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = {arm: [] for arm in ARMS}
    for i, scene in enumerate(reg['scenes'], 1):
        sid = scene['opaque_id']
        require((root / sid).resolve() == root / sid and {p.name for p in (root / sid).iterdir()}
                == {'A_truth.npz', 'B_truth.npz'}, 'Unexpected fresh scene truth files')
        require(digest(lock_path) == signature['prediction_lock_sha256'], 'Prediction changed before truth access')
        pred.save(contact / f'{i:03}.json', {'opaque_id': sid, 'ordinal': i, 'phase': phase,
                                           'authorization_sha256': digest(AUTH),
                                           'truth_sha256': {a: qa['payload_files'][f'private_truth/{sid}/{a}_truth.npz']
                                                            for a in ('A', 'B')}})
        seq = read_public_sequence(PUBLIC, sid)
        with pred.gen._bind(metrics.runner, DATA=DATA):
            truth = metrics._read_truth(sid, scene['n'], seq, qa['payload_files'])
        for arm in ARMS:
            rows[arm].append(_row(scene, *receipts[arm][sid], seq, reg['jobs'][arm], truth))
    require(digest(lock_path) == signature['prediction_lock_sha256'], 'Prediction changed during scoring')
    contacts = {p.name: digest(p) for p in contact.iterdir()}
    require(set(contacts) == {f'{i:03}.json' for i in range(1, pred.N + 1)}, 'Wrong label-contact roster')
    shared = lock['shared_tracking_sha256']
    table = {a: _table(rows[a]) for a in ARMS}
    pair = compare(rows, shared, gate=reg['scoring'])
    # An independent aggregate cross-check of exact & FP on the same preregistered denominator.
    require(pair['net_exact_gain'] == table['S']['scene_exact'] - table['C']['scene_exact']
            and pair['fp_difference'] == table['S']['edges']['FP'] - table['C']['edges']['FP']
            and all(x['families'] == pred.N and all(y['families'] == 4 for y in x['design_cells'].values())
                    for x in table.values()), 'Paired counts differ from the independent arm reductions')
    return {**signature, 'authorization_sha256': digest(AUTH), 'paired': pair, 'arms': table, 'rows': rows,
            'output_policy': 'candidate_only', 'confirmation_risk': None, 'formal_results_modified': False}, contacts


def score():
    report, contacts = _evaluate('initial')
    pred.save(EVAL, report)
    pred.save(EVAL_LOCK, {'evaluation_sha256': digest(EVAL), 'first_pass_contacts': contacts,
                          'prediction_lock_sha256': report['prediction_lock_sha256'],
                          'authorization_sha256': report['authorization_sha256']})
    print(f'STATIC_POSE_SCORE_LOCKED sha256={digest(EVAL)}', flush=True)


def verify():
    lock = load(EVAL_LOCK)
    initial = RUN / 'label_access/initial'
    require(lock['evaluation_sha256'] == digest(EVAL) and lock['authorization_sha256'] == digest(AUTH)
            and lock['prediction_lock_sha256'] == digest(pred.RUN / pred.LOCK)
            and lock['first_pass_contacts'] == {p.name: digest(p) for p in initial.iterdir()}, 'Score lock changed')
    report, contacts = _evaluate('replay')
    require(report == load(EVAL), 'Independent score process did not reproduce the frozen evaluation')
    pred.save(REPLAY, {'byte_bound_evaluation_sha256': digest(EVAL), 'evaluation_lock_sha256': digest(EVAL_LOCK),
                       'prediction_lock_sha256': report['prediction_lock_sha256'], 'replay_contacts': contacts,
                       'paired_runs_verified': 2 * pred.N, 'replayed_equal': True})
    pred.save(SUMMARY, {k: v for k, v in report.items() if k != 'rows'}
              | {'evaluation_sha256': digest(EVAL), 'evaluation_replay_sha256': digest(REPLAY)})
    print(f'STATIC_POSE_SCORE_REPLAY_VERIFIED {report["paired"]["decision"]} sha256={digest(SUMMARY)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('score', 'verify'))
    args = parser.parse_args()
    os.umask(0o077)
    require(sys.executable == pred.gen.PY and os.environ.get('STY', '').partition('.')[2] == pred.SCREEN,
            'Use the registered screen and shuangxing environment to open new development truth')
    (score if args.step == 'score' else verify)()
