"""In-memory UA/UAB scoring for the runner's verified, locked development receipts.

The caller owns prediction verification, score authorization and truth access.
Neither callback opens files, runs a solver, or publishes a score.
"""

from collections import Counter
import math
import re

from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import require
import v4_static_pose_append_scoring_20261126 as base


ARMS = ('UA', 'UAB')
FAMILIES = 16
PASS, STOP = 'PASS_UA_BRIDGE_PAIRED_DEV_ONLY', 'STOP_UA_BRIDGE_PAIRED_DEV'
GATE = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
        'maximum_new_runtime_or_numeric_failures': 0, 'commit_wall_limit_s': 60., 'affine_wall_limit_s': 2.,
        'minimum_tp_gain': 1, 'minimum_identity_consistent_links': 1}
STATES = {'UA': {'control'}, 'UAB': {'skipped_admitted', 'no_link', 'applied'}}
# The runner can bind its callbacks on the base module. Keep the original scorer.
_score_ua = base.scored_row
_SAME_OUTCOME = ('terminal', 'score', 'admitted', 'mapping_scope', 'fate', 'covers_truth',
                 'complete_shortlist', 'has_saved_truth_pose', 'truth_shortlist_position', 'shortlist_size')


def _index(value):
    return type(value) is int and value >= 0


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _gate(gate):
    limits = {key: gate.get(key, default) for key, default in GATE.items()}
    for key, hard_limit in GATE.items():
        value = limits[key]
        if key.startswith('minimum_'):
            valid = _index(value) and value >= hard_limit
        elif key.startswith('maximum_'):
            valid = _index(value) and value == hard_limit
        else:
            valid = _finite(value) and 0 < value <= hard_limit
        require(valid, f'Invalid or weakened bridge scoring gate: {key}')
    return limits


def _identity_checks(tracking, score, links):
    tracks = tracking['variants'][0]['tracking']
    effective = {side: {t['track_id']: t for t in tracks[side]['tracks']} for side in ('A', 'B')}
    labeled = {side: {t['track_id']: t for t in (score['tracks'] or {}).get(side, ())} for side in effective}
    sources, joined, checks = set(), set(), []
    for link in links:
        side = link['side']
        before, after, new = (link[key] for key in ('before_track_id', 'after_track_id', 'new_track_id'))
        refs = link['observations']
        require(side in effective and all(_index(i) for i in (before, after, new)) and before != after
                and isinstance(refs, list) and len(refs) >= 2
                and all(isinstance(ref, list) and len(ref) == 2 and all(_index(i) for i in ref) for ref in refs)
                and all(a[0] < b[0] for a, b in zip(refs, refs[1:])), 'Invalid bridge link references')
        source_keys = {(side, before), (side, after)}
        require((side, new) not in joined and not sources & source_keys, 'Overlapping bridge links')
        sources.update(source_keys)
        joined.add((side, new))

        ref_frames = {frame for frame, _ in refs}
        track, label = effective[side].get(new), labeled[side].get(new)
        reasons = []
        if track is None or label is None:
            reasons.append('missing_joined_track_or_label_record')
        if track is not None and track['observations'] != refs:
            reasons.append('effective_observations_differ')
        if label is not None:
            assignments = label['frame_labels']
            identities = {item['target_id'] for item in assignments}
            if (label['front_end_stable'] is not True or label['stable_id'] is None
                    or identities != {label['stable_id']} or label['id_switches'] != 0):
                reasons.append('unstable_or_mixed_identity')
            if (label['matched_frames'] != len(refs) or label['valid_frames'] != len(refs)
                    or len(assignments) != len(refs) or {item['frame'] for item in assignments} != ref_frames
                    or label['selected_unmatched_frames']):
                reasons.append('not_all_observations_matched')
            if label['unknown_references'] or label['conflicting_references'] or label['duplicate_frame_reference']:
                reasons.append('unknown_duplicate_or_conflicting_references')
        checks.append({'side': side, 'before_track_id': before, 'after_track_id': after, 'new_track_id': new,
                       'observation_count': len(refs), 'matched_frames': label['matched_frames'] if label else None,
                       'valid_frames': label['valid_frames'] if label else None,
                       'id_switches': label['id_switches'] if label else None,
                       'all_observations_match_same_truth_identity': not reasons,
                       'identity_failure_reasons': reasons})
    return checks


def scored_row(scene, terminal, result, case, config, truth):
    """Use the original scorer on effective tracking; audit even refused joins."""
    arm, status = config['arm'], terminal['status']
    require(arm in ARMS, 'Unexpected bridge scoring arm')
    require(status in base.FAILURE or (result is not None and terminal.get('returncode') in (None, 0)),
            'Nonfailure terminal without a verified worker result')
    state, links, affine = None, [], None
    if result is not None:
        audit = result['bridge_audit']
        state, links = audit['state'], audit['links']
        require(state in STATES[arm] and isinstance(links, list) and bool(links) == (state == 'applied'),
                'Unexpected bridge state or link list for arm')
        prediction = result['prediction']
        affine = prediction['diagnostics'].get('affine_shortlist') if prediction is not None else None

    row = _score_ua(scene, terminal, result, case, {**config, 'arm': 'U'}, truth)
    checks = []
    if links:
        # The base row is compact. Ask the same evaluator for its full track
        # records; it uses tracking even when the terminal contributes no edges.
        score = base.score_terminal(terminal, result, truth, base.PRIMARY_EXPOSURES)
        checks = _identity_checks(result['tracking'], score, links)
    wall = affine.get('wall_s') if affine is not None else None
    return {**row, 'bridge_state': state, 'joined_track_checks': checks,
            'commit_wall_s': row['commit_wall_s'] if _finite(row['commit_wall_s']) else None,
            'affine_wall_s': wall if _finite(wall) else None,
            'affine_selection': affine.get('selection') if affine is not None else None,
            'slots_replaced': (sum(i > 32 for i in affine.get('selected_original_ranks', ()))
                               if affine is not None else None)}


def _resource_failed(row, limits):
    commit, affine = row['commit_wall_s'], row['affine_wall_s']
    return (row['terminal'] in ('wall_timeout', 'solver_timeout')
            or not (_finite(commit) and 0 < commit < limits['commit_wall_limit_s'])
            or (affine is None and row['admitted'])
            or (affine is not None and not (_finite(affine) and 0 <= affine < limits['affine_wall_limit_s'])))


def _arm_table(rows):
    checks = [check for row in rows for check in row['joined_track_checks']]
    good = sum(check['all_observations_match_same_truth_identity'] is True for check in checks)
    return {**base._table(rows),
            'mapping_scope_counts': dict(sorted(Counter(r['mapping_scope'] for r in rows).items())),
            'bridge_states': dict(sorted(Counter(r['bridge_state'] or 'no_payload' for r in rows).items())),
            'bridge_links': len(checks), 'identity_consistent_links': good, 'identity_failed_or_unknown_links': len(checks) - good,
            'affine_wall_s': base._timing(r['affine_wall_s'] for r in rows)}


def reduce_scores(rows, shared, gate, *, expected_roster=None):
    """Return (arm tables, paired report); no I/O or changes to either arm's rows."""
    limits = _gate(gate)
    require(set(rows) == set(ARMS) and len(shared) == FAMILIES, 'Expected a full 16-family UA/UAB roster')
    if expected_roster is None:
        roster = sorted(shared)
    else:
        # The on-disk runner always supplies the ordered public design rows
        # from the checked registration, not from the scorer or the lock alone.
        fields = ('opaque_id', 'n', 'index', 'baseline_km')
        require(len(expected_roster) == FAMILIES and all(set(s) == set(fields) for s in expected_roster),
                'Invalid preregistered scoring roster')
        roster = [s['opaque_id'] for s in expected_roster]
        require(len(set(roster)) == FAMILIES and set(roster) == set(shared)
                and all(canonical_json([{k: row.get(k) for k in fields} for row in rows[a]])
                        == canonical_json(expected_roster) for a in ARMS),
                'Scoring roster order or design differs from registration')
    indexed = {arm: {row['opaque_id']: row for row in rows[arm]} for arm in ARMS}
    require(all(len(rows[a]) == len(indexed[a]) == FAMILIES and set(indexed[a]) == set(shared) for a in ARMS),
            'Incomplete or duplicate paired denominator (expected 16 scenes per arm)')
    ua, uab = (indexed[a] for a in ARMS)
    missing, changed_unbridged, wrong_bridge_state = [], [], []
    fp_increases, new_solve_errors = {}, {}
    tp_delta = 0
    for sid in roster:
        u, b = ua[sid], uab[sid]
        anchor = shared[sid]
        u_hash, b_hash = u['tracking_sha256'], b['tracking_sha256']
        applied = b['bridge_state'] == 'applied'
        for arm, row in zip(ARMS, (u, b)):
            state = row['bridge_state']
            require((row['tracking_sha256'] is None and state is None and row['terminal'] in base.FAILURE
                     or row['tracking_sha256'] is not None and state in STATES[arm])
                    and bool(row['joined_track_checks']) == (state == 'applied'), 'Inconsistent scored bridge receipt')
        if anchor is None or u_hash is None or b_hash is None:
            missing.append(sid)
        if anchor is not None:
            require(isinstance(anchor, str) and re.fullmatch(r'[0-9a-f]{64}', anchor)
                    and (u_hash is None or u_hash == anchor)
                    and (b_hash is None or (b_hash != anchor if applied else b_hash == anchor)),
                    f'Effective tracking disagrees with the verified control binding: {sid}')
        ue, be = (r['score']['edges'] for r in (u, b))
        require(ue['TP'] + ue['FN'] == be['TP'] + be['FN'], f'Unpaired truth-edge denominator: {sid}')
        for row, edges in ((u, ue), (b, be)):
            require(row['terminal'] == 'candidate' or not (edges['TP'] or edges['FP'] or row['score']['scene_exact']),
                    f'Noncandidate contributed an output: {sid}')
        tp_delta += be['TP'] - ue['TP']
        if be['FP'] > ue['FP']:
            fp_increases[sid] = be['FP'] - ue['FP']

        if applied and u['terminal'] == 'refused' and not u['admitted'] and b['admitted']:
            new_solve_errors[sid] = b['refinement_errors']
        if u['terminal'] not in base.FAILURE and b['terminal'] not in base.FAILURE:
            if ((applied and (u['terminal'] != 'refused' or u['admitted']))
                    or (not applied and b['bridge_state'] != ('skipped_admitted' if u['admitted'] else 'no_link'))):
                wrong_bridge_state.append(sid)
            if not applied and any(u[k] != b[k] for k in _SAME_OUTCOME):
                changed_unbridged.append(sid)

    # Exclude only the nonexistent numerical comparison for an intentional new
    # solve. Keep its actual errors in the row and arm totals.
    compare_uab = {sid: {**uab[sid], 'refinement_errors': ua[sid]['refinement_errors']}
                   if sid in new_solve_errors else uab[sid] for sid in roster}
    pair = base._compare(*ARMS, ua, compare_uab, roster, missing,
                         {**limits, 'same_tracking_and_admission_required': True})
    del pair['new_append_fallbacks']
    table = {a: _arm_table(rows[a]) for a in ARMS}
    bridge = table['UAB']
    failures = {a: [s for s in roster if indexed[a][s]['terminal'] in base.FAILURE] for a in ARMS}
    resources = {a: [s for s in roster if _resource_failed(indexed[a][s], limits)] for a in ARMS}
    pair.update(tp_difference=tp_delta, fp_increases=fp_increases,
                admission_gained=[s for s in roster if uab[s]['admitted'] and not ua[s]['admitted']],
                admission_lost=[s for s in roster if ua[s]['admitted'] and not uab[s]['admitted']],
                applied_scenes=[s for s in roster if uab[s]['bridge_state'] == 'applied'],
                bridge_links=bridge['bridge_links'], identity_consistent_links=bridge['identity_consistent_links'],
                identity_failed_or_unknown_links=bridge['identity_failed_or_unknown_links'],
                new_solve_refinement_errors=new_solve_errors, process_or_runtime_failures=failures,
                resource_exceptions=resources, unbridged_outcome_changes=changed_unbridged,
                invalid_bridge_transitions=wrong_bridge_state)
    reasons = pair['stop_reasons']
    for stop, reason in (
            (not bridge['bridge_links'], 'no_bridge_links'),
            (bridge['identity_failed_or_unknown_links'], 'bridge_identity_failed_or_unknown'),
            (bridge['identity_consistent_links'] < limits['minimum_identity_consistent_links'],
             'insufficient_identity_consistent_links'),
            (tp_delta < limits['minimum_tp_gain'], 'insufficient_tp_gain'),
            (fp_increases, 'false_positive_increase'),
            (any(failures.values()), 'process_or_runtime_failure'),
            (any(resources.values()), 'resource_gate_failed'),
            (changed_unbridged, 'unbridged_outcome_changed'),
            (wrong_bridge_state, 'invalid_bridge_transition')):
        if stop and reason not in reasons:
            reasons.append(reason)
    return table, {'contrasts': {'UA_to_UAB': pair}, 'decision': STOP if reasons else PASS}
