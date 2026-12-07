"""Independent arithmetic and evidence-boundary audit after the two score passes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from v4_candidate_artifacts import check_hashes, digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
FORMAL = ROOT / 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'
ARMS = ('U', 'UF')
GROUPS = ('both', 'single', 'none', 'A_only', 'B_only')
TIMEOUTS = {'solver_timeout', 'wall_timeout'}
FAILURES = TIMEOUTS | {'worker_error'}


def _one_side_refusal(u, uf):
    before, after = u['complete_track_counts'], uf['complete_track_counts']
    if not (u['admitted'] and uf['terminal'] == 'refused'
            and 'TRACK_COUNT_MISMATCH' in (uf['admission_reasons'] or [])
            and before is not None and after is not None):
        return None
    a, b = (v - w for w, v in zip(before, after, strict=True))
    return 'A' if a > 0 and b == 0 else 'B' if b > 0 and a == 0 else None


def _timing(values):
    xs = [x for x in values if x is not None]
    return {'count': len(xs), 'median': median(xs) if xs else None, 'max': max(xs, default=None)}


def _block(ids, rows):
    ids = set(ids)
    indexed = {a: {sid: rows[a][sid] for sid in ids} for a in ARMS}
    gains = sorted(sid for sid in ids if indexed['UF'][sid]['score']['scene_exact']
                   and not indexed['U'][sid]['score']['scene_exact'])
    losses = sorted(sid for sid in ids if indexed['U'][sid]['score']['scene_exact']
                    and not indexed['UF'][sid]['score']['scene_exact'])
    one_side = {sid for sid in ids if _one_side_refusal(indexed['U'][sid], indexed['UF'][sid]) is not None}
    arm_metrics = {}
    for arm in ARMS:
        items = [indexed[arm][sid] for sid in sorted(ids)]
        full = [r for r in items if r['mapping_scope'] == 'full_common_set' and r['complete_shortlist']]
        arm_metrics[arm] = {
            'exact': sum(r['score']['scene_exact'] for r in items),
            'fates': dict(sorted(Counter(r['fate'] for r in items).items())),
            'admitted': sum(r['admitted'] for r in items),
            'edges': {k: sum(r['score']['edges'][k] for r in items) for k in ('TP', 'FP', 'FN')},
            'full_truth_bijection_with_complete_shortlist': len(full),
            'truth_mapping_in_shortlist': sum(r['covers_truth'] for r in full),
            'total_accepted_splits': sum(r['accepted_splits'] for r in items),
            'commit_wall_s': _timing(r['commit_wall_s'] for r in items),
        }
    return {'families': len(ids), 'arms': arm_metrics, 'exact_gained': gains, 'exact_lost': losses,
            'net_exact_gain': len(gains)-len(losses),
            'one_side_track_gain_and_count_refusal': sorted(one_side)}


def audit():
    reg = load(REG)
    exp = reg['execution_contract']
    check_hashes(ROOT, exp['source_sha256'])
    receipt = load(RUN / 'generation_receipt.json')
    require(receipt['families'] == 48 and receipt['frames'] == 5856
            and receipt['dedup']['known_families'] == 332 and receipt['unknown_history_excluded'] is False
            and receipt['observation_strata_QA']['matching_rendered_camera_label_files'] == 96,
            'Generation receipt differs')
    require(receipt['registration_sha256'] == digest(RUN / 'generation_registration.json')
            and digest(DATA / 'private/lineage.json') == receipt['lineage_sha256'], 'Generation lock differs')
    lineage_doc = load(DATA / 'private/lineage.json')
    lineage = {r['opaque_id']: r for r in lineage_doc['rows']}
    roster = load(DATA / 'public_roster.json')
    pred_reg_path = RUN / 'prediction_registration.json'
    pred_reg = load(pred_reg_path)
    ids = [r['opaque_id'] for r in roster]
    require(len(ids) == len(set(ids)) == len(lineage) == len(lineage_doc['rows']) == 48
            and ids == pred_reg['roster'] and pred_reg['scenes'] == roster
            and set(ids) == set(lineage) and all(set(r) == {'opaque_id', 'n', 'index', 'baseline_km'} for r in roster)
            and digest(REG) == pred_reg['presampling_sha256'],
            'Public and private roster differ or leak strata')
    require(Counter((r['n'], r['baseline_km'], r['observation_group']) for r in lineage.values()) == {
        (n, b, g): q for n, b in ((6, .3), (6, 3.), (8, .3), (8, 3.))
        for g, q in (('both', 4), ('A_only', 2), ('B_only', 2), ('none', 4))}, 'Fixed strata differ')
    eval_path, seal_path, replay_path, summary_path = (RUN / p for p in
        ('evaluation.json', 'evaluation_lock.json', 'evaluation_replay.json', 'summary.json'))
    evaluation, seal, replay, summary = (load(p) for p in (eval_path, seal_path, replay_path, summary_path))
    pred_path = RUN / 'predictions/predictions_frozen.json'
    pred, pred_sha = load(pred_path), digest(pred_path)
    require(pred['roster'] == ids and pred['registration_sha256'] == digest(pred_reg_path)
            and pred['truth_opened'] is False and pred['terminal_rows'] == 96
            and set(pred['scene_artifacts']) == set(ARMS)
            and all(set(pred['scene_artifacts'][a]) == set(ids) for a in ARMS), 'Prediction lock differs')
    for arm in ARMS:
        for sid in ids:
            check_hashes(RUN / 'predictions' / arm / sid, pred['scene_artifacts'][arm][sid])
    require(seal['evaluation_sha256'] == digest(eval_path)
            and seal['prediction_lock_sha256'] == replay['prediction_lock_sha256'] == pred_sha
            and replay['evaluation_lock_sha256'] == digest(seal_path)
            and replay['byte_bound_evaluation_sha256'] == digest(eval_path)
            and replay['replayed_equal'] is True and replay['paired_runs_verified'] == 96
            and summary == {**{k: v for k, v in evaluation.items() if k != 'rows'},
                            'evaluation_sha256': digest(eval_path), 'evaluation_replay_sha256': digest(replay_path)},
            'Evaluation lock/replay differs')
    for phase, ledger in (('initial', seal['first_pass_contacts']), ('replay', replay['replay_contacts'])):
        contacts = RUN / 'label_access' / phase
        require(set(ledger) == {p.name for p in contacts.iterdir()} == {f'{i:03}.json' for i in range(1, 49)},
                'Score label contact roster differs')
        check_hashes(contacts, ledger)
    auth = load(RUN / 'score_authorization.json')
    require(auth['generation_receipt_sha256'] == digest(RUN / 'generation_receipt.json')
            and auth['prediction_lock_sha256'] == pred_sha and auth['roster'] == ids
            and auth['truth_files'] == 96 and auth['confirmation_authorized'] is False
            and auth['formal_truth_permitted'] is False, 'Scoring authorization scope differs')
    require(evaluation['formal_results_modified'] is False and evaluation['output_policy'] == 'candidate_only'
            and evaluation['confirmation_risk'] is None and evaluation['truth_files'] == 96,
            'Scoring output boundary differs')
    rows = {a: {r['opaque_id']: r for r in evaluation['rows'][a]} for a in ARMS}
    require(all(len(rows[a]) == 48 and [r['opaque_id'] for r in evaluation['rows'][a]] == ids for a in ARMS),
            'Scored denominator incomplete')
    require(all((rows['U'][sid]['n'], rows['U'][sid]['index'], rows['U'][sid]['baseline_km']) ==
                (rows['UF'][sid]['n'], rows['UF'][sid]['index'], rows['UF'][sid]['baseline_km']) ==
                tuple(lineage[sid][k] for k in ('n', 'index', 'baseline_km')) for sid in lineage),
            'Paired rows differ')
    def groups(selected):
        selected = set(selected)
        parts = {g: {sid for sid in selected if lineage[sid]['observation_group'] == g} for g in GROUPS}
        parts['single'] = parts['A_only'] | parts['B_only']
        return {g: _block(sids, rows) for g, sids in parts.items()}

    by_group = groups(ids)
    cells = {f'N{n}/{b:.1f}km': groups(sid for sid in ids if (lineage[sid]['n'], lineage[sid]['baseline_km']) == (n, b))
             for n, b in ((6, .3), (6, 3.), (8, .3), (8, 3.))}
    summary_pair = evaluation['paired']['contrasts']['U_to_UF']
    strata = evaluation['paired']['observation_strata']
    total = _block(ids, rows)
    fp_diff = total['arms']['UF']['edges']['FP'] - total['arms']['U']['edges']['FP']
    require(total['exact_gained'] == summary_pair['gained'] and total['exact_lost'] == summary_pair['lost']
            and total['net_exact_gain'] == summary_pair['net_exact_gain']
            and fp_diff == summary_pair['fp_difference'], 'Independent paired arithmetic differs')
    require(strata['by_group'] == by_group and strata['by_n_baseline_and_group'] == cells,
            'Frozen stratum summary differs from row-level recount')
    gate = exp['scoring']
    timeout = {a: sorted(sid for sid, r in rows[a].items() if r['terminal'] in TIMEOUTS
                         or not 0 < (r['commit_wall_s'] or 0) < gate['commit_wall_limit_s']) for a in ARMS}
    require(timeout == summary_pair['resource_exceptions'], 'Independent per-scene resource recount differs')
    u, uf = (rows[a] for a in ARMS)
    events = strata['one_side_track_gain_and_count_refusal']
    require(sorted(events) == total['one_side_track_gain_and_count_refusal'] and all(
        r['track_gain_camera'] == _one_side_refusal(u[sid], uf[sid])
        and r['geometry_group'] == lineage[sid]['observation_group'] for sid, r in events.items()),
        'Reported refusal mechanism differs')
    errors = sorted(sid for sid in ids if (
        (uf[sid]['terminal'] in FAILURES and uf[sid]['terminal'] != u[sid]['terminal'])
        or (uf[sid]['refinement_errors'] or 0) > (u[sid]['refinement_errors'] or 0)))
    unpaired = sorted(sid for sid, v in pred['shared_tracking_sha256'].items() if v is None)
    reasons = [reason for failed, reason in (
        (total['net_exact_gain'] < gate['minimum_exact_scene_gain'], 'insufficient_exact_scene_gain'),
        (len(total['exact_lost']) > gate['maximum_scene_losses'], 'previously_exact_scene_lost'),
        (fp_diff > gate['maximum_fp_increase'], 'false_positive_increase'),
        (len(errors) > gate['maximum_new_runtime_or_numeric_failures'], 'new_runtime_or_numeric_failure'),
        (bool(unpaired or any(timeout.values())), 'resource_or_paired_receipt_gate_failed')) if failed]
    decision = 'STOP_STRATIFIED_UF' if reasons else 'PASS_STRATIFIED_UF_DEV_ONLY'
    require(errors == summary_pair['new_runtime_or_numeric_failures'] and reasons == summary_pair['stop_reasons']
            and decision == summary['paired']['decision'], 'Screening decision differs')
    require(digest(FORMAL) == FORMAL_SHA, 'Frozen formal test receipt changed')
    return {'batch_id': ID, 'families': len(lineage), 'terminal_rows': 96, 'generation_frames': receipt['frames'],
            'known_exclusion_families': 332, 'unknown_history_excluded': False,
            'overall_balanced_development': total, 'by_geometry_group': by_group, 'by_design_cell': cells,
            'single_side_refusal_events': events,
            'full_pair_gate': summary_pair, 'resource_exceptions': timeout, 'decision': decision,
            'replay_equal': replay['replayed_equal'], 'truth_files_per_scoring_pass': 96,
            'formal_test_receipt_sha256': FORMAL_SHA, 'formal_results_modified': False,
            'pixels_reopened': False, 'solver_reinvoked': False,
            'registration_sha256': digest(REG), 'generation_receipt_sha256': digest(RUN / 'generation_receipt.json'),
            'prediction_lock_sha256': pred_sha,
            'evaluation_sha256': digest(eval_path), 'replay_sha256': digest(replay_path),
            'scope': 'predeclared_balanced_synthetic_development_only; not a natural-prevalence accuracy estimate'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Create one new audit receipt')
    out = parser.parse_args().out
    result = audit()
    if out:
        write(out, result)
        print('UF_STRATIFIED_RESULT_AUDITED', result['decision'], digest(out), flush=True)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
