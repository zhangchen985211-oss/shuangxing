"""Authorize, score, and independently replay the locked synthetic G28 batch."""

import argparse
from collections import Counter
import math
import os
import sys

from dualstar.io.v4_reader import read_public_sequence
import run_v4_c_ua_gap_validation_20261130 as trial
import run_v4_c_ua_pair_scoring as original
import run_v4_ua_bridge_pair_staged_scoring as staged
from v4_candidate_artifacts import check_hashes, digest, require


ART = trial.artifacts
VIEW = trial.policy.POLICY_ID
VIEWS = (*trial.ARMS, VIEW)
FAILURES = frozenset(('solver_timeout', 'wall_timeout', 'worker_error'))
STEPS = ('authorize', 'score', 'replay')


def policy_score(raw, choice):
    """Suppress predicted edges, preserving the reference set and runtime diagnostics."""
    terminal = raw['terminal']
    require((raw['opaque_id'], terminal) == (choice['opaque_id'], choice['raw_terminal']),
            'Policy disposition does not bind the raw scored scene')
    action = choice['action']
    row = {**raw, 'raw_terminal': terminal, 'terminal': choice['policy_terminal'], 'policy_action': action}
    if action != 'shadow_refused':
        require(row['terminal'] == terminal and action == ('preserve_candidate' if terminal == 'candidate'
                                                         else 'preserve_non_candidate'), 'Unexpected G28 disposition')
        return row
    require(terminal == 'candidate' and row['terminal'] == 'refused', 'Invalid G28 shadow refusal')
    score = raw['score']
    edges, losses = score['edges'], score['losses']
    if losses is not None:
        losses = {**losses, 'association_misses': losses['association_misses'] + edges['TP'], 'extra_edges': 0}
    return {**row, 'fate': 'shadow_refused', 'score': {**score, 'scene_exact': False, 'losses': losses,
                                                     'edges': {'TP': 0, 'FP': 0, 'FN': edges['TP'] + edges['FN']}}}


def _totals(rows):
    tp, fp, fn = (sum(row['score']['edges'][key] for row in rows) for key in ('TP', 'FP', 'FN'))
    exact = sum(row['score']['scene_exact'] for row in rows)
    terminal = dict(sorted(Counter(row['terminal'] for row in rows).items()))
    return {'families': len(rows), 'scene_exact': exact, 'scene_exact_rate': exact / len(rows),
            'edges': {'TP': tp, 'FP': fp, 'FN': fn,
                      'precision': tp / (tp + fp) if tp + fp else None,
                      'recall': tp / (tp + fn) if tp + fn else None,
                      'f1': (2 * tp) / (2 * tp + fp + fn) if tp or fp or fn else None},
            'terminal_counts': terminal, 'refused': terminal.get('refused', 0),
            'shadow_refused': sum(row.get('policy_action') == 'shadow_refused' for row in rows),
            'runtime_failures': sum(terminal.get(key, 0) for key in FAILURES),
            'refinement_errors': sum(row['refinement_errors'] or 0 for row in rows)}


def _contrast(reference, variant, roster):
    gains, losses, per_scene_fp, new_failures = [], [], {}, {}
    tp = fp = 0
    for sid in roster:
        left, right = reference[sid], variant[sid]
        a, b = left['score'], right['score']
        if b['scene_exact'] and not a['scene_exact']:
            gains.append(sid)
        if a['scene_exact'] and not b['scene_exact']:
            losses.append(sid)
        delta = b['edges']['FP'] - a['edges']['FP']
        if delta > 0:
            per_scene_fp[sid] = delta
        tp += b['edges']['TP'] - a['edges']['TP']
        fp += delta
        failures = []
        if right['terminal'] in FAILURES and right['terminal'] != left['terminal']:
            failures.append(right['terminal'])
        if (right['refinement_errors'] or 0) > (left['refinement_errors'] or 0):
            failures.append('more_refinement_errors')
        if failures:
            new_failures[sid] = failures
    return {'gained_scenes': gains, 'lost_scenes': losses, 'net_exact_scene_gain': len(gains) - len(losses),
            'net_tp_gain': tp, 'total_fp_increase': fp, 'per_scene_fp_increase': per_scene_fp,
            'new_runtime_or_numeric_failures': new_failures}


def reduce_scores(*, scenes, rows, decisions, anchors, criterion):
    """Three fixed views, one complete denominator, one predeclared gate; no label I/O."""
    fields = ('n', 'index', 'baseline_km')
    roster = [row['opaque_id'] for row in scenes]
    require(tuple(tuple(row[k] for k in fields) for row in scenes) == trial.SLOTS
            and len(roster) == len(set(roster)) and set(rows) == set(trial.ARMS) and set(anchors) == set(roster)
            and [row['opaque_id'] for row in decisions] == roster, 'Incomplete registered G28 score denominator')
    require(all([{k: row[k] for k in ('opaque_id', *fields)} for row in rows[arm]] == scenes for arm in trial.ARMS),
            'Raw score rows differ from the registered scenes')
    rows = {**rows, VIEW: [policy_score(raw, choice) for raw, choice in zip(rows['UA'], decisions, strict=True)]}
    by_id = {view: {row['opaque_id']: row for row in rows[view]} for view in VIEWS}
    missing, resources = [], {arm: {} for arm in trial.ARMS}
    for sid in roster:
        reference_counts = set()
        for view in VIEWS:
            row = by_id[view][sid]
            score = row['score']
            edges = score['edges']
            require(set(edges) == {'TP', 'FP', 'FN'} and all(type(v) is int and v >= 0 for v in edges.values())
                    and (row['terminal'] == 'candidate' or (edges['TP'] == edges['FP'] == 0 and not score['scene_exact'])),
                    f'Invalid edge accounting: {view}/{sid}')
            reference_counts.add(edges['TP'] + edges['FN'])
        require(len(reference_counts) == 1, f'Reference-edge denominator differs: {sid}')
        pair = [by_id[arm][sid]['public_prefit_sha256'] for arm in trial.ARMS]
        if anchors[sid] is None:
            require(None in pair, f'Pairing receipt omitted despite two public anchors: {sid}')
            missing.append(sid)
        else:
            require(all(anchor == anchors[sid] for anchor in pair), f'Mismatched public/prefit score input: {sid}')
        for arm in trial.ARMS:
            row = by_id[arm][sid]
            issues = []
            commit, affine = row['commit_wall_s'], row['affine_wall_s']
            if commit is None or not (math.isfinite(commit) and 0 < commit < criterion['commit_wall_limit_s']):
                issues.append('no_in_budget_verified_commit')
            if row['terminal'] in FAILURES:
                issues.append(row['terminal'])
            if affine is not None and not (math.isfinite(affine) and 0 <= affine < criterion['affine_wall_limit_s']):
                issues.append('affine_stage_budget')
            if issues:
                resources[arm][sid] = issues

    rule = criterion['primary']
    require((rule['left'], rule['right']) == ('C', VIEW) and rule['pass']['require_independent_score_replay_equal'],
            'Unexpected primary G28 contrast')
    primary = _contrast(by_id['C'], by_id[VIEW], roster)
    c = rule['pass']
    tests = ((primary['net_exact_scene_gain'] >= c['minimum_net_exact_scene_gain'], 'insufficient_exact_scene_gain'),
             (len(primary['lost_scenes']) <= c['maximum_loss_of_C_exact_scenes'], 'previously_exact_scene_lost'),
             (primary['net_tp_gain'] >= c['minimum_net_tp_gain'], 'insufficient_net_tp_gain'),
             (primary['total_fp_increase'] <= c['maximum_total_fp_increase'], 'total_false_positive_increase'),
             (max(primary['per_scene_fp_increase'].values(), default=0) <= c['maximum_per_scene_fp_increase'],
              'per_scene_false_positive_increase'),
             (len(primary['new_runtime_or_numeric_failures']) <= c['maximum_new_runtime_or_numeric_failures'],
              'new_runtime_or_numeric_failure'),
             (not missing, 'missing_paired_public_input_receipt'),
             (not any(resources.values()), 'resource_gate_failed'))
    stops = [reason for passed, reason in tests if not passed]
    comparisons = {'C_vs_UA_G28': primary, 'C_vs_UA_raw': _contrast(by_id['C'], by_id['UA'], roster),
                   'UA_G28_vs_UA_raw': _contrast(by_id['UA'], by_id[VIEW], roster)}
    tables = {view: {**_totals(rows[view]), 'cells': {
        f'N{n}_{baseline}km': _totals([row for row in rows[view] if (row['n'], row['baseline_km']) == (n, baseline)])
        for n in (6, 8) for baseline in (.3, 3.)}} for view in VIEWS}
    return tables, {'comparisons': comparisons, 'missing_public_prefit': missing, 'resource_exceptions': resources,
                    'stop_reasons': stops, 'passes_registered_metrics': not stops}, rows


def truth_manifest(reg):
    with trial.bind(staged.pair, DATA=trial.DATA):
        return staged._truth_manifest(reg)


def _authorization(reg, verification, files):
    return {'kind': f'{trial.ID}_scoring_authorization', 'batch_id': trial.ID, 'namespace': trial.NAMESPACE,
            **{key: value for key, value in verification.items() if key.endswith('_sha256')},
            'prediction_verification_sha256': ART._sha(verification),
            'experiment_contract_sha256': reg['experiment_contract_sha256'], 'roster': reg['roster'],
            'truth_files_sha256': files, 'output_policy': 'candidate_only',
            'allowed_scope': 'this_locked_synthetic_development_batch_only', 'formal_truth_permitted': False}


def _authorize(exp, independent):
    reg, _, _, _, verification = trial.locked(exp)
    require(independent == ART._bytes(verification), 'Independent raw and policy lock replay differs')
    trial.SCORE.mkdir(mode=0o700, exist_ok=True)
    allowed = {staged.VERIFY, staged.AUTH}
    require(ART._names(trial.SCORE) <= allowed | {name + '.pending' for name in allowed}, 'Scoring already started')
    auth = _authorization(reg, verification, truth_manifest(reg))
    trial.publish(trial.SCORE / staged.VERIFY, verification)
    trial.publish(trial.SCORE / staged.AUTH, auth)
    return {'status': 'G28_SCORING_AUTHORIZED_NOT_RUN', 'authorization_sha256': digest(trial.SCORE / staged.AUTH)}


def _locked_auth(reg, verification):
    trial._matches(trial.SCORE / staged.VERIFY, verification, 'Missing or changed independent public lock replay')
    require(trial.bridge.regular_artifact(trial.SCORE / staged.AUTH), 'Missing G28 scoring authorization')
    auth = _authorization(reg, verification, truth_manifest(reg))
    trial._matches(trial.SCORE / staged.AUTH, auth, 'Missing or changed G28 scoring authorization')
    return auth


def _receipt_pins(auth):
    return {trial.PRED / trial.LOCK: auth['prediction_lock_sha256'], trial.POLICY_LOCK: auth['policy_lock_sha256'],
            trial.REG: auth['prediction_registration_sha256'], trial.PRESAMPLING: auth['presampling_sha256'],
            trial.RAW_VERIFY: auth['raw_verification_sha256'], trial.ROOT / trial.POLICY_SOURCE: auth['policy_source_sha256']}


def _score_rows(reg, lock, policy, receipts, auth, phase):
    rows = {arm: [] for arm in trial.ARMS}
    auth_path = trial.SCORE / staged.AUTH
    auth_hash = digest(auth_path)
    pins = _receipt_pins(auth) | {auth_path: auth_hash}
    contacts = trial.SCORE / f'label_access_{phase}'
    contacts.mkdir(mode=0o700)  # Never revisit labels in an interrupted scoring phase.
    metrics = staged.metrics
    with trial.bind(metrics.runner, DATA=trial.DATA):
        for i, scene in enumerate(reg['scenes'], 1):
            check_hashes(trial.ROOT, {trial._rel(path): expected for path, expected in pins.items()})
            sid = scene['opaque_id']
            sequence = read_public_sequence(trial.PUBLIC, sid)
            files = {name: auth['truth_files_sha256'][name]
                     for name in (f'private_truth/{sid}/{side}_truth.npz' for side in ('A', 'B'))}
            trial.publish(contacts / f'{i:03}.json', {'phase': phase, 'opaque_id': sid, 'ordinal': i,
                                                      'event': 'before_truth_archive_access', 'authorization_sha256': auth_hash,
                                                      'policy_lock_sha256': auth['policy_lock_sha256'],
                                                      'prediction_lock_sha256': auth['prediction_lock_sha256'],
                                                      'truth_files_sha256': files})
            truth = metrics._read_truth(sid, scene['n'], sequence, files)
            for arm in trial.ARMS:
                rows[arm].append(original.scored_row(scene, *receipts[arm][sid], sequence, reg['jobs'][arm], truth))
    check_hashes(trial.ROOT, {trial._rel(path): expected for path, expected in pins.items()})
    tables, paired, rows = reduce_scores(scenes=reg['scenes'], rows=rows, decisions=policy['rows'],
                                       anchors=lock[trial.SHARED], criterion=reg['scoring'])
    return {'kind': f'{trial.ID}_locked_evaluation', 'batch_id': trial.ID, 'roster': reg['roster'],
            'authorization_sha256': auth_hash, 'policy_lock_sha256': auth['policy_lock_sha256'],
            'prediction_lock_sha256': auth['prediction_lock_sha256'], 'output_policy': 'candidate_only',
            'paired': paired, 'views': tables, 'rows': rows}


def _score(exp, phase):
    require(phase in ('initial', 'replay'), 'Invalid G28 scoring phase')
    reg, raw, policy, receipts, verification = trial.locked(exp)
    auth = _locked_auth(reg, verification)
    evaluation, seal, replay, summary = (trial.SCORE / name for name in (staged.EVALUATION, staged.SEAL, staged.REPLAY, staged.SUMMARY))

    def seal_value():
        return {'evaluation_sha256': digest(evaluation), 'authorization_sha256': digest(trial.SCORE / staged.AUTH),
                'prediction_lock_sha256': auth['prediction_lock_sha256'], 'policy_lock_sha256': auth['policy_lock_sha256'],
                'initial_contacts': staged._contacts(trial.SCORE / 'label_access_initial', reg['roster'])}

    allowed = {staged.VERIFY, staged.AUTH}
    if phase == 'replay':
        allowed.update((staged.EVALUATION, staged.SEAL, 'label_access_initial'))
        trial._matches(seal, seal_value(), 'Missing or changed G28 initial evaluation seal')
    require(ART._names(trial.SCORE) == allowed, 'Scoring phase already attempted or artifacts are ambiguous')
    report = _score_rows(reg, raw, policy, receipts, auth, phase)
    if phase == 'initial':
        trial.publish(evaluation, report)
        trial.publish(seal, seal_value())
        return {'status': 'INITIAL_SCORES_LOCKED_REPLAY_REQUIRED', 'evaluation_sha256': digest(evaluation)}
    trial._matches(seal, seal_value(), 'Initial evaluation seal changed during replay')
    trial._matches(evaluation, report, 'Independent G28 scoring did not reproduce the locked bytes')
    replay_value = {**seal_value(), 'replayed_equal': True, 'evaluation_lock_sha256': digest(seal),
                    'paired_runs_verified': verification['tasks'],
                    'replay_contacts': staged._contacts(trial.SCORE / 'label_access_replay', reg['roster'])}
    trial.publish(replay, replay_value)
    rule = reg['scoring']['primary']
    decision = rule['pass']['decision'] if report['paired']['passes_registered_metrics'] else rule['fail_decision']
    trial.publish(summary, {k: v for k, v in report.items() if k != 'rows'} |
                  {'decision': decision, 'evaluation_sha256': digest(evaluation), 'evaluation_replay_sha256': digest(replay)})
    return {'decision': decision, 'summary_sha256': digest(summary), 'evaluation_replay_sha256': digest(replay)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=STEPS)
    step = parser.parse_args(argv).step
    trial.generation.require_host(writer=True)
    independent = trial.independent_verification('verify') if step == 'authorize' else None
    with trial.batch_guard(trial.RUN, write=True):
        exp = trial.execution_contract()
        result = _authorize(exp, independent) if step == 'authorize' else _score(exp, 'initial' if step == 'score' else step)
        check_hashes(trial.ROOT, exp['prior_evidence_sha256'])
        check_hashes(trial.ROOT, exp['frozen_formal_receipt_sha256'])
    sys.stdout.buffer.write(ART._bytes(result))


if __name__ == '__main__':
    os.umask(0o077)
    main()
