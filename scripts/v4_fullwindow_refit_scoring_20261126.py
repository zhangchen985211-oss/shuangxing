"""Independent-development scoring; refusal and failure remain in the denominator."""

from v4_candidate_artifacts import require
import v4_static_pose_append_scoring_20261126 as base


ARMS = ('U', 'UF')
FAMILIES = 32
_score_u = base.scored_row


def split_counts(result):
    fit = result['frontend_refit']
    attempts = [a for r in fit['frames'] for a in r['attempts']] if fit else []
    return len(attempts), sum(a['accepted'] for a in attempts)


def scored_row(scene, terminal, result, case, config, truth):
    # Same arms for geometry and edge scoring. Only the F0 detections differ.
    require(config['arm'] in ARMS, 'Unexpected full-window arm')
    row = _score_u(scene, terminal, result, case, {**config, 'arm': 'U'}, truth)
    row = {k: v for k, v in row.items() if not k.startswith('candidate_append_')}
    attempts, accepted = split_counts(result) if result is not None else (0, 0)
    return {**row, 'fit_attempts': attempts, 'accepted_splits': accepted}


def reduce_scores(rows, bindings, gate):
    require(set(rows) == set(ARMS) and len(bindings) == FAMILIES, 'Expected full paired roster')
    roster = sorted(bindings)
    indexed = {a: {r['opaque_id']: r for r in rows[a]} for a in ARMS}
    require(all(len(rows[a]) == FAMILIES and set(indexed[a]) == set(roster) for a in ARMS),
            'Incomplete or duplicated arm roster')
    u, uf = (indexed[a] for a in ARMS)
    for sid, anchor in bindings.items():
        if anchor is not None:
            require(u[sid]['tracking_sha256'] == anchor and uf[sid]['tracking_sha256'],
                    'Scored control tracking differs from the prefit pair anchor')
    unpaired = [s for s in roster if bindings[s] is None]
    # The common reducer also checks an M-only fallback flag. UF has no
    # fallback: it publishes the fitted window or an explicit failure.
    uf_for_compare = {sid: {**row, 'candidate_append_state': None} for sid, row in uf.items()}
    pair = base._compare('U', 'UF', u, uf_for_compare, roster, unpaired,
                         {**gate, 'same_tracking_and_admission_required': False})
    del pair['new_append_fallbacks']
    pair['admission_gained'] = [s for s in roster if uf[s]['admitted'] and not u[s]['admitted']]
    pair['admission_lost'] = [s for s in roster if u[s]['admitted'] and not uf[s]['admitted']]
    pair['resource_exceptions'] = {a: [s for s in roster if indexed[a][s]['terminal'] in ('wall_timeout', 'solver_timeout')
                                     or not 0 < (indexed[a][s]['commit_wall_s'] or 0) < gate['commit_wall_limit_s']]
                                   for a in ARMS}
    if any(pair['resource_exceptions'].values()) or unpaired:
        pair['stop_reasons'].append('resource_or_paired_receipt_gate_failed')
    table = {a: {**base._table(rows[a]),
                 'fit_attempts': sum(r['fit_attempts'] for r in rows[a]),
                 'accepted_splits': sum(r['accepted_splits'] for r in rows[a]),
                 'doublefit_wall_s': base._timing(r['phase_s']['doublefit'] if r['phase_s'] else None for r in rows[a])}
             for a in ARMS}
    require(table['UF']['scene_exact'] - table['U']['scene_exact'] == pair['net_exact_gain']
            and table['UF']['edges']['FP'] - table['U']['edges']['FP'] == pair['fp_difference'], 'Paired score differs')
    return table, {'contrasts': {'U_to_UF': pair}, 'decision': 'STOP_FULLWINDOW_REFIT' if pair['stop_reasons']
                   else 'PASS_FULLWINDOW_DEV_ONLY'}
