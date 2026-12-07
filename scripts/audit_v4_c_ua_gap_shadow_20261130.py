"""Post-hoc gap-threshold sensitivity analysis; never changes locked predictions."""

import math
from pathlib import Path

from v4_candidate_artifacts import ROOT, digest, load, require, write


BATCH = ROOT / 'runs/v4_c_ua_pair_v1'
OUT = ROOT / 'runs/20261130_v4_c_ua_gap_shadow_v1'
PREDICTION_LOCK = BATCH / 'predictions/predictions_frozen.json'
EVALUATION_LOCK = BATCH / 'scoring/evaluation_lock.json'
EVALUATION = BATCH / 'scoring/initial_evaluation.json'
REPLAY = BATCH / 'scoring/evaluation_replay.json'
REGISTRATION = BATCH / 'prediction_registration.json'
SHADOW_THRESHOLD = 28.0


def _metrics(rows):
    truth = sum(row['score']['edges']['TP'] + row['score']['edges']['FN'] for row in rows)
    tp = sum(row['score']['edges']['TP'] for row in rows)
    fp = sum(row['score']['edges']['FP'] for row in rows)
    fn = sum(row['score']['edges']['FN'] for row in rows)
    exact = sum(row['score']['scene_exact'] for row in rows)
    candidates = sum(row['terminal'] == 'candidate' for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / truth if truth else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {'families': len(rows), 'candidate_outputs': candidates, 'refused': len(rows) - candidates,
            'scene_exact': exact, 'scene_exact_rate': exact / len(rows) if rows else 0.0,
            'edges': {'TP': tp, 'FP': fp, 'FN': fn, 'precision': precision, 'recall': recall, 'f1': f1}}


def _by_strata(rows):
    groups = {
        'all': rows,
        'N6': [row for row in rows if row['n'] == 6],
        'N8': [row for row in rows if row['n'] == 8],
    }
    for n in (6, 8):
        for baseline in (0.3, 3.0):
            groups[f'N{n}_{baseline}km'] = [row for row in rows
                                             if row['n'] == n and row['baseline_km'] == baseline]
    return {name: _metrics(group) for name, group in groups.items()}


def _contrast(c_rows, ua_rows, registration, frozen_contrast):
    c = {row['opaque_id']: row for row in c_rows}
    ua = {row['opaque_id']: row for row in ua_rows}
    require(set(c) == set(ua), 'C and shadow-UA rosters differ')
    gains = [sid for sid in c if not c[sid]['score']['scene_exact'] and ua[sid]['score']['scene_exact']]
    losses = [sid for sid in c if c[sid]['score']['scene_exact'] and not ua[sid]['score']['scene_exact']]
    fp_increases = {sid: ua[sid]['score']['edges']['FP'] - c[sid]['score']['edges']['FP']
                    for sid in c if ua[sid]['score']['edges']['FP'] > c[sid]['score']['edges']['FP']}
    c_metrics, ua_metrics = _metrics(c_rows), _metrics(ua_rows)
    scoring = registration['scoring']
    no_new_failures = (not frozen_contrast['new_runtime_or_numeric_failures']
                       and not frozen_contrast['new_process_or_runtime_failures'])
    no_resource_exceptions = not any(frozen_contrast['resource_exceptions'].values())
    shared_inputs_ok = not frozen_contrast['missing_shared_input_receipts']
    gate_pass = (
        ua_metrics['scene_exact'] - c_metrics['scene_exact'] >= scoring['minimum_exact_scene_gain']
        and len(losses) <= scoring['maximum_scene_losses']
        and ua_metrics['edges']['TP'] - c_metrics['edges']['TP'] >= scoring['minimum_net_tp_gain']
        and ua_metrics['edges']['FP'] - c_metrics['edges']['FP'] <= scoring['maximum_fp_increase']
        and len(fp_increases) <= scoring['scenes_allowed_to_increase_fp']
        and no_new_failures and no_resource_exceptions and shared_inputs_ok
    )
    return {
        'gained_exact_scenes': gains, 'lost_exact_scenes': losses,
        'net_exact_gain': ua_metrics['scene_exact'] - c_metrics['scene_exact'],
        'TP_difference': ua_metrics['edges']['TP'] - c_metrics['edges']['TP'],
        'FP_difference': ua_metrics['edges']['FP'] - c_metrics['edges']['FP'],
        'scenes_with_FP_increase': fp_increases,
        'frozen_input_and_resource_checks_reused': {
            'no_new_runtime_or_numeric_failures': no_new_failures,
            'no_resource_exceptions': no_resource_exceptions,
            'shared_inputs_verified': shared_inputs_ok,
        },
        'metric_gate_pass_on_this_seen_batch': gate_pass,
    }


def _apply_threshold(rows, gaps, threshold):
    shadow = []
    rejected = []
    for row in rows:
        copied = {**row, 'score': {**row['score'], 'edges': dict(row['score']['edges'])}}
        gap = gaps.get(row['opaque_id'])
        if row['terminal'] == 'candidate' and gap is not None and gap < threshold:
            edge_count = row['score']['edges']['TP'] + row['score']['edges']['FN']
            copied['terminal'] = 'shadow_refused'
            copied['fate'] = 'shadow_refused'
            copied['score']['edges'] = {'TP': 0, 'FP': 0, 'FN': edge_count}
            copied['score']['scene_exact'] = False
            rejected.append(row['opaque_id'])
        shadow.append(copied)
    return shadow, rejected


def _validate_inputs():
    lock = load(PREDICTION_LOCK)
    eval_lock = load(EVALUATION_LOCK)
    evaluation = load(EVALUATION)
    replay = load(REPLAY)
    registration = load(REGISTRATION)
    require(replay['replayed_equal'] is True and replay['paired_runs_verified'] == 64,
            'The frozen evaluation replay is not clean')
    require(replay['prediction_lock_sha256'] == digest(PREDICTION_LOCK)
            and replay['evaluation_lock_sha256'] == digest(EVALUATION_LOCK)
            and replay['evaluation_sha256'] == digest(EVALUATION), 'Replay receipt does not bind current artifacts')
    require(eval_lock['prediction_lock_sha256'] == digest(PREDICTION_LOCK)
            and lock['truth_opened'] is False, 'Prediction/evaluation locks do not match the expected state')
    require(registration['batch_id'] == 'v4_c_ua_pair_v1'
            and registration['scoring']['same_public_input_and_prefit_detection_required'] is True,
            'Unexpected frozen registration')
    require(evaluation['kind'] == 'v4_c_ua_pair_locked_evaluation_v1'
            and evaluation['formal_results_modified'] is False
            and evaluation['output_policy'] == 'candidate_only', 'Unexpected evaluation artifact')
    roster = registration['roster']
    require(evaluation['roster'] == roster and lock['roster'] == roster and len(roster) == 32,
            'Registered roster mismatch')

    rows = evaluation['rows']
    gaps = {}
    for arm in ('C', 'UA'):
        require([row['opaque_id'] for row in rows[arm]] == roster, f'{arm} evaluation rows differ from roster')
        for row in rows[arm]:
            sid = row['opaque_id']
            rel = 'payload/result.json'
            expected = lock['scene_artifacts'][arm][sid][rel]
            result_path = BATCH / 'predictions' / arm / sid / rel
            require(digest(result_path) == expected, f'Frozen result digest mismatch: {arm}/{sid}')
            result = load(result_path)
            pred = result.get('prediction')
            if arm == 'UA' and row['terminal'] == 'candidate':
                require(isinstance(pred, dict) and pred['state'] == 'candidate_only',
                        f'Expected a candidate-only prediction: {sid}')
                gap = pred['top2_gap']
                require(isinstance(gap, (float, int)) and math.isfinite(gap) and gap >= 0,
                        f'Invalid top2 gap: {sid}')
                gaps[sid] = float(gap)
            if row['terminal'] != 'candidate':
                require(pred is None, f'Noncandidate has a saved prediction: {arm}/{sid}')
            edges = row['score']['edges']
            require(edges['TP'] + edges['FN'] == row['n'], f'Unexpected truth-edge denominator: {arm}/{sid}')
            exact_from_edges = edges['TP'] == row['n'] and edges['FP'] == 0 and edges['FN'] == 0
            require(row['score']['scene_exact'] is exact_from_edges, f'Exact-scene score mismatch: {arm}/{sid}')

    return lock, eval_lock, evaluation, replay, registration, gaps


def main():
    lock, eval_lock, evaluation, replay, registration, gaps = _validate_inputs()
    rows = evaluation['rows']
    c_rows, ua_rows = rows['C'], rows['UA']
    baseline = {arm: _metrics(rows[arm]) for arm in ('C', 'UA')}
    for arm in ('C', 'UA'):
        recorded = evaluation['arms'][arm]
        require(baseline[arm]['scene_exact'] == recorded['scene_exact']
                and baseline[arm]['edges']['TP'] == recorded['edges']['TP']
                and baseline[arm]['edges']['FP'] == recorded['edges']['FP']
                and baseline[arm]['edges']['FN'] == recorded['edges']['FN'],
                f'Independent baseline arithmetic differs for {arm}')

    shadow_rows, rejected = _apply_threshold(ua_rows, gaps, SHADOW_THRESHOLD)
    shadow_metrics = _metrics(shadow_rows)
    contrast = _contrast(c_rows, shadow_rows, registration,
                         evaluation['paired']['contrasts']['C_to_UA'])
    changed_rows = []
    by_c, by_ua, by_shadow = ({row['opaque_id']: row for row in arm_rows}
                              for arm_rows in (c_rows, ua_rows, shadow_rows))
    for sid in rejected:
        changed_rows.append({
            'opaque_id': sid, 'gap': gaps[sid],
            'C': {'terminal': by_c[sid]['terminal'], 'edges': by_c[sid]['score']['edges']},
            'UA_original': {'terminal': by_ua[sid]['terminal'], 'edges': by_ua[sid]['score']['edges']},
            'UA_shadow': {'terminal': by_shadow[sid]['terminal'], 'edges': by_shadow[sid]['score']['edges']},
        })

    ordered_gaps = sorted((gap, sid) for sid, gap in gaps.items())
    sweep_thresholds = sorted({0.0, SHADOW_THRESHOLD,
                               *(math.nextafter(gap, math.inf) for gap, _ in ordered_gaps)})
    sweep = []
    for threshold in sweep_thresholds:
        shadow, dropped = _apply_threshold(ua_rows, gaps, threshold)
        sweep.append({
            'threshold': threshold,
            'rejected_candidates': dropped,
            'UA': _metrics(shadow),
            'contrast_vs_C': _contrast(c_rows, shadow, registration,
                                       evaluation['paired']['contrasts']['C_to_UA']),
        })

    result = {
        'kind': 'v4_c_ua_posthoc_gap_shadow_sensitivity_v1',
        'scope': 'posthoc_shadow_rescoring_only_not_independent_validation',
        'output_policy': 'candidate_only',
        'threshold_rule': 'shadow-refuse a locked UA candidate iff top2_gap < threshold; no solver rerun',
        'threshold': SHADOW_THRESHOLD,
        'inputs': {
            'prediction_lock_sha256': digest(PREDICTION_LOCK),
            'evaluation_lock_sha256': digest(EVALUATION_LOCK),
            'initial_evaluation_sha256': digest(EVALUATION),
            'evaluation_replay_sha256': digest(REPLAY),
            'registration_sha256': digest(REGISTRATION),
            'prediction_truth_opened': lock['truth_opened'],
            'replay_equal': replay['replayed_equal'],
            'verified_predictions': replay['paired_runs_verified'],
        },
        'candidate_gap_order': [{'opaque_id': sid, 'top2_gap': gap} for gap, sid in ordered_gaps],
        'diagnostic_interval': {
            'lowest_gap': {'opaque_id': ordered_gaps[0][1], 'value': ordered_gaps[0][0]},
            'next_gap': {'opaque_id': ordered_gaps[1][1], 'value': ordered_gaps[1][0]},
            'thresholds_that_reject_only_lowest_gap': {
                'strict_lower_bound_exclusive': ordered_gaps[0][0],
                'upper_bound_inclusive': ordered_gaps[1][0],
            },
            'interpretation': 'This interval is identified after inspecting this batch and is not calibrated.',
        },
        'base_metrics': baseline,
        'shadow_at_threshold': {
            'rejected_candidates': rejected,
            'UA': shadow_metrics,
            'UA_by_stratum': _by_strata(shadow_rows),
            'contrast_vs_C': contrast,
            'changed_scenes': changed_rows,
        },
        'threshold_sweep': sweep,
        'limitations': [
            'The threshold is selected after viewing the locked development labels and is post hoc.',
            'top2_gap is an uncalibrated raw objective difference; its scale can vary with scene size and data.',
            'A passing metric gate here only nominates a rule for a new independent development batch.',
            'The frozen STOP_END_TO_END_UA_REPLACEMENT decision remains unchanged.',
        ],
    }

    require(not OUT.exists(), f'Shadow output already exists: {OUT}')
    OUT.mkdir(parents=True)
    registration_record = {
        'kind': 'v4_c_ua_posthoc_gap_shadow_registration_v1',
        'scope': result['scope'],
        'source_sha256': {str(Path(__file__).resolve().relative_to(ROOT)): digest(Path(__file__).resolve())},
        'input_sha256': result['inputs'],
        'rule': result['threshold_rule'],
        'threshold': SHADOW_THRESHOLD,
        'output_directory': str(OUT.relative_to(ROOT)),
    }
    write(OUT / 'registration.json', registration_record)
    write(OUT / 'result.json', result)
    write(OUT / 'manifest.json', {
        'registration_sha256': digest(OUT / 'registration.json'),
        'result_sha256': digest(OUT / 'result.json'),
    })
    print(f'Wrote {OUT / "result.json"}')
    print(f"Rejected at gap<{SHADOW_THRESHOLD}: {', '.join(rejected) if rejected else 'none'}")
    print(f"UA shadow TP/FP/FN: {shadow_metrics['edges']['TP']}/{shadow_metrics['edges']['FP']}/{shadow_metrics['edges']['FN']}")
    print(f"UA shadow exact scenes: {shadow_metrics['scene_exact']}/{shadow_metrics['families']}")
    print(f"Metric gate on seen batch: {contrast['metric_gate_pass_on_this_seen_batch']}")
    print('Frozen formal decision: STOP_END_TO_END_UA_REPLACEMENT')


if __name__ == '__main__':
    main()
