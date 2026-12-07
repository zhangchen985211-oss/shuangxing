"""Reconcile frozen project receipts; do not call a predictor or a scorer."""

import hashlib
import json
from math import factorial
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REG = 'runs/20261130_project_optimization_review_v1/registration.json'
FORMAL = 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
STAGES = 'reports/20261126_v41_test_retrospective_failure_attribution_v1.json'
TRIAL = 'runs/v4_affine_trial_v1/summary.json'
TRIAL_AUDIT = 'runs/v4_affine_trial_v1/postlock_bottlenecks.json'
BRIDGE = 'runs/v4_ua_bridge_pair_v1_guarded_v2/'
BRIDGE_SUMMARY = BRIDGE + 'scoring/summary.json'
LOCK = BRIDGE + 'predictions/predictions_frozen.json'
SCORE = BRIDGE + 'scoring/initial_evaluation.json'
SCORE_LOCK = BRIDGE + 'scoring/evaluation_lock.json'
REPLAY = BRIDGE + 'scoring/evaluation_replay.json'
ENDPOINTS = 'runs/20261130_v4_ua_bridge_refusal_audit_v1/result.json'
TOY = 'runs/20261130_abstract_2d_holdout_v1/result.json'
SOURCES = (FORMAL, STAGES, TRIAL, TRIAL_AUDIT, BRIDGE_SUMMARY, LOCK, SCORE, SCORE_LOCK,
           REPLAY, ENDPOINTS, TOY)
PAYLOAD = 'payload/result.json'
WIDTH = 32
MISSING = 'no_scored_endpoint_detection'


def require(ok, error):
    if not ok:
        raise ValueError(error)


def checked_json(relative_path, sha256):
    path = ROOT / relative_path
    require(path.resolve() == path, 'Read only registered paths without symlinks')
    contents = path.read_bytes()
    require(hashlib.sha256(contents).hexdigest() == sha256, f'Digest mismatch: {relative_path}')
    return json.loads(contents)


def edge_accounting(counts, losses):
    tp, fp, fn = (counts[k] for k in ('TP', 'FP', 'FN'))
    before_frontend, before_admission, in_solver = (losses[k] for k in ('front_end', 'admission', 'association_misses'))
    require(all(type(c) is int and c >= 0 for c in (tp, fp, fn, before_frontend, before_admission, in_solver))
            and before_frontend + before_admission + in_solver == fn and losses['extra_edges'] == fp,
            'FN/FP stage counts do not reconcile')
    return {'tp_fp_fn': [tp, fp, fn], 'reference_edges': tp + fn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            'fn_by_stage': {k: losses[k] for k in ('front_end', 'admission', 'association_misses')},
            'ideal_postadmission_only_tp_at_most': tp + in_solver}


def formal_stage_budget(formal, retrospective):
    aggregate, stage = formal['aggregate'], retrospective['overall']
    base = aggregate['all']
    require(formal['assigned_role'] == aggregate['assigned_role'] == 'test'
            and formal['independent_process_replay_matched'] is True
            and (aggregate['confirmed'], aggregate['wrong_confirmation_risk']) == (0, None)
            and retrospective['formal_test_rerun'] is False
            and all(base[k] == stage[k] for k in base.keys() & stage.keys()),
            'Expected the frozen aggregate test receipt and its retrospective counts')
    first = stage['first_stage']
    require(sum(first.values()) == base['families'] and first['exact'] == base['scene_exact']
            and first['unresolved_no_recorded_stage'] == 0, 'Inconsistent formal stage totals')
    require(all(sum(c['first_stage'][k] for c in retrospective['by_n'].values()) == first[k] for k in first),
            'Inconsistent formal stratum totals')
    return {**edge_accounting(base['edge_counts'], base['attributed_losses']),
            'scenes': base['families'], 'exact': base['scene_exact'], 'admitted': base['admitted'],
            'first_loss_by_scene': first,
            'ideal_postadmission_only_exact_at_most': base['families'] - first['front_end'] - first['admission']}


def mapping_columns(rows, n):
    out = [tuple(r['mapping_columns']) for r in rows]
    require(all(all(type(c) is int for c in m) and sorted(m) == list(range(n)) for m in out)
            and len(set(out)) == len(out),
            'Expected unique full permutations')
    return out


def original_rank_of_winner(diag, position, n):
    affine = diag['affine_shortlist']
    selected = affine['selected_original_ranks']
    beam = mapping_columns(diag['ranked_beam'], n)
    original = mapping_columns(affine['original_beam'], n)
    fits = mapping_columns(diag['candidates'], n)
    require(diag['timed_out'] is False and diag['uniform_refit']['state'] == 'complete'
            and len(beam) == len(original) == len(set(selected)) == len(selected) == WIDTH
            and all(type(r) is int and 1 <= r <= factorial(n) for r in selected)
            and 1 <= position <= WIDTH and fits and fits[0] == beam[position - 1]
            and set(fits) <= set(beam) and selected[:24] == list(range(1, 25)),
            'Expected a completed, prefix-preserving shortlist with an identified correct winner')
    original_by_mapping = {m: i for i, m in enumerate(original, 1)}
    require(all(original_by_mapping.get(m) == (r if r <= WIDTH else None)
                for m, r in zip(beam, selected, strict=True)), 'Membership and rank receipts differ')
    return selected[position - 1]


def bridge_coverage(src, pins):
    summary, lock, scored, score_lock, replay = (src[k] for k in (BRIDGE_SUMMARY, LOCK, SCORE, SCORE_LOCK, REPLAY))
    roster = summary['roster']
    require(roster == lock['roster'] == scored['roster'] and len(set(roster)) == len(roster) == 16
            and lock['truth_opened'] is False and lock['terminal_rows'] == replay['paired_runs_verified'] == 32
            and replay['replayed_equal'] is True and summary['evaluation_replay_sha256'] == pins[REPLAY]
            and all(obj['prediction_lock_sha256'] == pins[LOCK] for obj in (summary, scored, score_lock, replay))
            and all(obj['evaluation_sha256'] == pins[SCORE] for obj in (summary, score_lock, replay))
            and summary['arms'] == scored['arms'] and scored['formal_results_modified'] is False
            and summary['output_policy'] == 'candidate_only'
            and summary['paired']['decision'] == 'STOP_UA_BRIDGE_PAIRED_DEV', 'Unverified bridge score lock')

    exact = admitted = in_original = 0
    source_hashes, changed, results = [], [], []
    for sid, ua, uab in zip(roster, scored['rows']['UA'], scored['rows']['UAB'], strict=True):
        require(ua['opaque_id'] == uab['opaque_id'] == sid
                and ua['tracking_sha256'] == uab['tracking_sha256'] == lock['shared_tracking_sha256'][sid]
                and all(ua[k] == uab[k] for k in ('admitted', 'terminal', 'mapping_scope', 'score', 'slots_replaced')),
                'Unexpected changed upstream inputs/outcomes in the bridge batch')
        if not ua['admitted']:
            require(ua['terminal'] == 'refused' and ua['slots_replaced'] is None, 'Unexpected unadmitted result')
            continue
        admitted += 1
        require(ua['score']['scene_exact'] is True and ua['fate'] == 'selected'
                and ua['mapping_scope'] == 'full_common_set' and ua['complete_shortlist'] is True
                and ua['covers_truth'] is True and ua['has_saved_truth_pose'] is True
                and ua['shortlist_size'] == WIDTH and ua['terminal'] == 'candidate',
                'This coverage inference requires all admitted scenes to be exact complete bijections')
        exact += 1
        slots, pos = ua['slots_replaced'], ua['truth_shortlist_position']
        require(type(slots) is int and 0 <= slots <= 8 and type(pos) is int and 1 <= pos <= WIDTH,
                'Incomplete scored shortlist metadata')
        if slots == 0:
            require(ua['affine_selection'] in ('no_novel_support', 'fallback_original_32',
                                               'tied_at_replacement_boundary'), 'Unexpected unchanged list state')
            in_original += 1
            continue
        require(ua['affine_selection'] == 'replaced' and sid.startswith('S') and len(sid) == 5 and sid[1:].isdigit(),
                'Invalid replacement or payload path')
        digest = lock['scene_artifacts']['UA'][sid][PAYLOAD]
        data = checked_json(f'{BRIDGE}predictions/UA/{sid}/{PAYLOAD}', digest)
        require(data['opaque_id'] == sid and data['arm'] == 'UA' and data['admission']['admitted'] is True,
                'Scored row is not bound to the UA payload')
        diag = data['prediction']['diagnostics']
        require(sum(r > WIDTH for r in diag['affine_shortlist']['selected_original_ranks']) == slots,
                'Replacement count differs from payload')
        rank = original_rank_of_winner(diag, pos, ua['n'])
        changed.append({'original_rank_of_true_mapping': rank, 'ua_true_slot': pos,
                        'replaced_slots': slots, 'truth_outside_original': rank > WIDTH})
        source_hashes.append(digest)
        in_original += rank <= WIDTH
    for arm in ('UA', 'UAB'):
        table = summary['arms'][arm]
        require(table['families'] == len(roster) and table['admitted'] == admitted and table['scene_exact'] == exact,
                'Scored rows disagree with bridge summary')
        results.append(edge_accounting(table['edges'], table['losses']))
    require(len(changed) == sum(count for slots, count in summary['arms']['UA']['slots_replaced'].items()
                                if int(slots) > 0), 'Unexpected modified shortlist count')
    return {'scenes': len(roster), 'admitted': admitted, 'actual_ua_uab_exact': exact,
            'actual_ua': results[0], 'actual_uab': results[1],
            'admitted_true_coverage_original_top32': in_original, 'admitted_true_coverage_ua': exact,
            'new_truth_coverage_from_replacement': exact - in_original,
            'changed_lists': changed, 'reviewed_payload_sha256': source_hashes, 'uf_scores_available': False}


def endpoint_review(audit, bridge):
    missing_edges = endpoints = with_historical_filter = scenes_with_missing = 0
    for row in audit['rows']:
        failures = [f for f in row['front_end_failures'] if f['first_loss'] == MISSING]
        require(len(failures) == row['first_loss_counts'][MISSING], 'Missing-endpoint edges do not reconcile')
        missing_edges += len(failures)
        scenes_with_missing += bool(failures)
        for failure in failures:
            for side in failure['sides'].values():
                if side['stage'] == MISSING:
                    n = len(side['missing_endpoint_frames'])
                    n_hist = side['missing_endpoints_in_historical_signal_subset']
                    require(0 <= n_hist <= n <= 2, 'Invalid historical filter counts')
                    endpoints += n
                    with_historical_filter += n_hist
    loss = audit['first_loss_counts']
    require(sum(loss.values()) == bridge['actual_ua']['tp_fp_fn'][2] and missing_edges == loss[MISSING]
            and len(audit['rows']) == bridge['scenes'] - bridge['admitted'], 'Endpoint audit not on the same cohort')
    eligible_refused = [r for r in audit['rows'] if r['first_loss_counts'][MISSING] == 0]
    eligible_tp = sum(r['truth_edges'] for r in eligible_refused)
    ceiling = bridge['actual_ua_uab_exact'] + len(eligible_refused)
    require(ceiling == audit['tracking_only_optimistic_exact_scene_bound_fixed_detections_and_score'],
            'Fixed-detection scene ceiling differs from the frozen audit')
    return {'missing_edges': missing_edges, 'scenes_with_missing': scenes_with_missing, 'missing_endpoints': endpoints,
            'missing_endpoints_in_historical_filter': with_historical_filter, 'image_resolvability': 'not_determined',
            'can_partition_low_signal_vs_close_neighbor_from_aggregate': False,
            'ideal_tracking_only_exact_at_most': ceiling,
            'ideal_tracking_only_tp_at_most': bridge['actual_ua']['tp_fp_fn'][0] + eligible_tp}


def audit():
    reg_file = ROOT / REG
    require(reg_file.resolve() == reg_file, 'Expected a canonical registration path')
    reg_data = reg_file.read_bytes()
    pins = json.loads(reg_data)['sha256']
    require(set(pins) == set(SOURCES), 'Input allowlist differs from registration')
    src = {name: checked_json(name, pins[name]) for name in SOURCES}
    formal = formal_stage_budget(src[FORMAL], src[STAGES])
    trial = src[TRIAL]
    trial_post = src[TRIAL_AUDIT]
    require(trial['paired']['decision'] == 'PASS_AFFINE_PAIRED_DEV_ONLY'
            and trial_post['summary_sha256'] == pins[TRIAL]
            and trial_post['prediction_lock_sha256'] == trial['prediction_lock_sha256'],
            'Wrong UF/UA paired trial')
    affine = {arm: {**edge_accounting(t['edges'], t['losses']), 'scenes': t['families'], 'exact': t['scene_exact'],
                    'admitted': t['admitted']} for arm, t in trial['arms'].items()}
    require(affine['UA']['ideal_postadmission_only_tp_at_most']
            == trial_post['ua_edge_loss']['max_tp_at_fixed_frontend_and_admission'], 'Paired trial loss bound differs')
    bridge = bridge_coverage(src, pins)
    endpoint = endpoint_review(src[ENDPOINTS], bridge)
    return {'scope': 'different_frozen_cohorts_do_not_pool',
            'registration_sha256': hashlib.sha256(reg_data).hexdigest(), 'source_sha256': pins,
            'formal_test': formal, 'uf_ua_paired_trial': affine, 'bridge_coverage_audit': bridge,
            'bridge_endpoint_audit': endpoint, 'link_mechanism_gate': src[TOY]['verdict'],
            'next': ('PREPARE_INDEPENDENT_AFFINE_PAIR' if bridge['new_truth_coverage_from_replacement']
                     else 'RETAIN_AFFINE_DEVELOPMENT_ONLY_NO_SCALEUP_FROM_BRIDGE'),
            'opened_images_or_truth': False, 'ran_prediction_or_scoring': False}


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
