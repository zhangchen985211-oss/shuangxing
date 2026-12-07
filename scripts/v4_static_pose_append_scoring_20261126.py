"""In-memory scoring for the frozen C/U/M candidate-append comparison."""

from collections import Counter
from hashlib import sha256

from audit_v4_fresh_dev_arms_20261123 import target_mapping
from dualstar.io.v4_candidate import canonical_json
from run_v4_fresh_dev_arms_scoring_20261123 import score_terminal
from score_v4_static_pose_dev_20261126 import FAILURE, _table, _timing
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import require
from v4_fresh_dev_arm_scoring import PRIMARY_EXPOSURES


ARMS = ('C', 'U', 'M')
CONTRASTS = (('C', 'U'), ('C', 'M'), ('U', 'M'))
N = 32
BASE_WIDTH = 32
MAX_APPEND = 4
FALLBACKS = frozenset(('deadline_fallback', 'numeric_fallback'))
APPEND_STATES = FALLBACKS | {'complete', 'no_novel', 'base_not_candidate'}
COMPLETED = ('candidate', 'undetermined')


def _columns(rows):
    return [tuple(row['mapping_columns']) for row in rows]


def _append_receipt(arm, prediction, diagnostics, beam):
    if arm != 'M' or prediction is None:
        require('candidate_append' not in diagnostics, 'Unexpected append receipt')
        return None, 0, 0, None

    receipt = diagnostics['candidate_append']
    state = receipt['state']
    proposed = _columns(receipt['proposed'])
    committed = _columns(receipt['committed'])
    require(state in APPEND_STATES and len(proposed) == len(set(proposed)) <= MAX_APPEND
            and not set(proposed).intersection(beam[:BASE_WIDTH])
            and committed == beam[BASE_WIDTH:]
            and (committed == proposed and bool(committed) if state == 'complete' else not committed),
            'Invalid published candidate-append receipt')
    return state, len(proposed), len(committed), receipt.get('elapsed_s')


def _fate(status, mapping, scope, beam, fits):
    if status in FAILURE or status == 'refused':
        return status
    if scope != 'full_common_set':
        return 'no_complete_truth_bijection'
    if mapping not in beam:
        return 'outside_shortlist'
    if mapping not in fits:
        return 'in_shortlist_no_saved_feasible_pose'
    return 'selected' if fits[0] == mapping else 'feasible_not_selected'


def scored_row(scene, terminal, result, case, config, truth):
    """Score a verified terminal against caller-provided, in-memory truth."""
    arm, status = config['arm'], terminal['status']
    require(arm in ARMS and (status in COMPLETED or status in FAILURE or status == 'refused'),
            'Unexpected scoring arm or terminal')
    score = score_terminal(terminal, result, truth, PRIMARY_EXPOSURES)
    batch = prediction = tracking_sha256 = None
    if result is not None:
        tracking = result['tracking']
        batch, decision = admitted(tracking, case.camera, config)
        require(decision == result['admission'], 'Scoring admission replay differs')
        prediction = result['prediction']
        tracking_sha256 = sha256(canonical_json(tracking)).hexdigest()

    mapping, scope = target_mapping(score, batch)
    d = prediction['diagnostics'] if prediction is not None else {}
    beam, fits = (_columns(d.get(key, ())) for key in ('ranked_beam', 'candidates'))
    append_state, proposed, committed, append_elapsed = _append_receipt(arm, prediction, d, beam)
    width = BASE_WIDTH + committed
    complete = (status in COMPLETED and not d.get('timed_out')
                and len(beam) == d.get('mappings_completed') == width)
    if status in COMPLETED:
        require(complete and len(set(beam)) == width
                and len(set(fits)) == len(fits) == d['feasible_mappings'] and set(fits) <= set(beam)
                and (status == 'candidate') == bool(fits), 'Invalid completed shortlist receipt')

    fate = _fate(status, mapping, scope, beam, fits)
    require(score['scene_exact'] == (fate == 'selected'),
            'Truth-edge scoring and independent mapping fate differ')
    covered = scope == 'full_common_set' and mapping in beam
    compact = {key: score[key] for key in ('scene_exact', 'edges', 'losses')}
    compact['edges'] = {key: score['edges'][key] for key in ('TP', 'FP', 'FN')}
    extra_errors = d.get('uniform_refit', {}).get('extra_refinement_errors', 0) if arm != 'C' else 0
    return {**scene, 'terminal': status, 'score': compact, 'admitted': batch is not None,
            'tracking_sha256': tracking_sha256, 'mapping_scope': scope, 'fate': fate,
            'covers_truth': covered, 'complete_shortlist': complete,
            'has_saved_truth_pose': scope == 'full_common_set' and mapping in fits,
            'truth_shortlist_position': beam.index(mapping) + 1 if covered else None,
            'shortlist_size': len(beam), 'refinement_errors': (d.get('refinement_errors') or 0) + extra_errors,
            'extra_refinement_errors': extra_errors, 'slots_replaced': None,
            'candidate_append_state': append_state, 'candidate_append_proposed': proposed,
            'candidate_append_committed': committed, 'candidate_append_elapsed_s': append_elapsed,
            'commit_wall_s': terminal['verified_commit_wall_s'], 'worker_wall_s': terminal['process_wall_s'],
            'phase_s': result['phase_s'] if result is not None else None,
            'worker_peak_rss_kib': result['resources']['worker_peak_rss_kib'] if result is not None else None}


def _compare(reference_arm, variant_arm, reference, variant, roster, missing_shared, gate):
    gained = [sid for sid in roster if variant[sid]['score']['scene_exact'] and not reference[sid]['score']['scene_exact']]
    lost = [sid for sid in roster if reference[sid]['score']['scene_exact'] and not variant[sid]['score']['scene_exact']]
    fp = sum(variant[sid]['score']['edges']['FP'] - reference[sid]['score']['edges']['FP'] for sid in roster)
    process = [sid for sid in roster if variant[sid]['terminal'] in FAILURE
               and variant[sid]['terminal'] != reference[sid]['terminal']]
    numeric = [sid for sid in roster if (variant[sid]['refinement_errors'] or 0)
               > (reference[sid]['refinement_errors'] or 0)]
    fallback = [sid for sid in roster if variant[sid]['candidate_append_state'] in FALLBACKS]
    new_failures = sorted(set(process) | set(numeric) | set(fallback))
    complete = [sid for sid in roster if reference[sid]['mapping_scope'] == variant[sid]['mapping_scope'] == 'full_common_set'
                and reference[sid]['complete_shortlist'] and variant[sid]['complete_shortlist']]

    net = len(gained) - len(lost)
    reasons = []
    if gate is not None:
        if net < gate['minimum_exact_scene_gain']:
            reasons.append('insufficient_exact_scene_gain')
        if len(lost) > gate['maximum_scene_losses']:
            reasons.append('previously_exact_scene_lost')
        if fp > gate['maximum_fp_increase']:
            reasons.append('false_positive_increase')
        if len(new_failures) > gate['maximum_new_runtime_or_numeric_failures']:
            reasons.append('new_runtime_or_numeric_failure')
        if missing_shared and gate['same_tracking_and_admission_required']:
            reasons.append('missing_shared_input_receipt')

    # Pool coverage and the C contrasts describe the outcome, not the U→M gate.
    return {'families': len(roster), 'descriptive_only': gate is None, 'gained': gained, 'lost': lost,
            'net_exact_gain': net, 'fp_difference': fp, 'new_process_or_runtime_failures': process,
            'increased_scene_refinement_errors': numeric, 'new_append_fallbacks': fallback,
            'new_runtime_or_numeric_failures': new_failures, 'missing_shared_input_receipts': list(missing_shared),
            'stop_reasons': reasons, 'complete_paired_shortlist_denominator': len(complete),
            'true_mapping_in_pool': {reference_arm: sum(reference[sid]['covers_truth'] for sid in complete),
                                     variant_arm: sum(variant[sid]['covers_truth'] for sid in complete)},
            'coverage_rescued': [sid for sid in complete if variant[sid]['covers_truth'] and not reference[sid]['covers_truth']],
            'coverage_regressed': [sid for sid in complete if reference[sid]['covers_truth'] and not variant[sid]['covers_truth']]}


def _arm_table(rows):
    table = _table(rows)
    states = Counter(row['candidate_append_state'] for row in rows if row['candidate_append_state'] is not None)
    return {**table, 'extra_refinement_errors': sum(row['extra_refinement_errors'] for row in rows),
            'candidate_append_states': dict(sorted(states.items())),
            'candidate_append_proposed': sum(row['candidate_append_proposed'] for row in rows),
            'candidate_append_committed': sum(row['candidate_append_committed'] for row in rows),
            'candidate_append_elapsed_s': _timing(row['candidate_append_elapsed_s'] for row in rows)}


def reduce_scores(rows, shared, gate):
    """Return (arm tables, paired report) for exactly 32 matched scenes, without I/O."""
    require(set(rows) == set(ARMS), 'Expected exactly C/U/M scoring rows')
    indexed = {arm: {row['opaque_id']: row for row in rows[arm]} for arm in ARMS}
    roster = sorted(shared)
    require(len(roster) == N and all(len(rows[arm]) == len(indexed[arm]) == N
                                    and set(indexed[arm]) == set(shared) for arm in ARMS),
            'Incomplete or duplicate C/U/M paired denominator (expected 32 scenes per arm)')
    missing_shared = [sid for sid in roster if not shared[sid]]
    for sid in roster:
        if shared[sid]:
            matched = [indexed[arm][sid] for arm in ARMS]
            require(all(row['tracking_sha256'] == shared[sid]
                        and (row['admitted'], row['mapping_scope']) == (matched[0]['admitted'], matched[0]['mapping_scope'])
                        for row in matched), f'Shared tracking, admission or scoring scope differs for {sid}')

    table = {arm: _arm_table(rows[arm]) for arm in ARMS}
    contrasts = {}
    for a, b in CONTRASTS:
        pair = _compare(a, b, indexed[a], indexed[b], roster, missing_shared, gate if a == 'U' else None)
        require(table[b]['scene_exact'] - table[a]['scene_exact'] == pair['net_exact_gain']
                and table[b]['edges']['FP'] - table[a]['edges']['FP'] == pair['fp_difference'],
                'Paired contrast differs from aggregate arm counts')
        contrasts[f'{a}_to_{b}'] = pair
    decision = 'STOP_APPEND_VARIANT' if contrasts['U_to_M']['stop_reasons'] else 'PASS_APPEND_DEVELOPMENT_ONLY'
    return table, {'contrasts': contrasts, 'decision': decision}
