"""Authorize, score, and separately reproduce the complete locked UF/UA pair."""

import argparse
from collections import Counter
import math
import os
import subprocess
import sys

from scipy.stats import binomtest

from dualstar.io.v4_reader import read_public_sequence
import run_v4_affine_replication as trial
import run_v4_ua_bridge_pair_staged_scoring as staged
from v4_candidate_artifacts import digest, require


ARMS, ROOT = trial.ARMS, trial.ROOT
artifacts, generation, affine = trial.artifacts, trial.generation, trial.affine
base = affine.SCORER
VERIFY, AUTH = staged.VERIFY, staged.AUTH
EVALUATION, SEAL, REPLAY, SUMMARY = staged.EVALUATION, staged.SEAL, staged.REPLAY, staged.SUMMARY


def paired_counts(uf, ua, roster):
    gained = sum(ua[s]['score']['scene_exact'] and not uf[s]['score']['scene_exact'] for s in roster)
    lost = sum(uf[s]['score']['scene_exact'] and not ua[s]['score']['scene_exact'] for s in roster)
    discordant = gained + lost
    interval = None
    if discordant:
        conf = binomtest(gained, discordant).proportion_ci(confidence_level=.95, method='exact')
        interval = [float(conf.low), float(conf.high)]
    return {'families': len(roster), 'gained': gained, 'lost': lost, 'net_exact_gain': gained - lost,
            'net_exact_rate_difference': (gained - lost) / len(roster),
            'complete_truth_bijections': sum(uf[s]['mapping_scope'] == ua[s]['mapping_scope'] == 'full_common_set'
                                             for s in roster),
            'discordant_pairs': discordant, 'ua_win_rate_among_discordant_pairs': gained / discordant if discordant else None,
            'ua_win_rate_among_discordant_pairs_exact_ci95': interval}


def reduce_scores(rows, anchors, gate, scenes):
    """Apply the prospectively declared gates to all registered scenes."""
    fields = ('n', 'index', 'baseline_km')
    roster = [scene['opaque_id'] for scene in scenes]
    require(tuple(tuple(scene[key] for key in fields) for scene in scenes) == trial.SLOTS
            and len(roster) == len(set(roster)) and set(anchors) == set(roster)
            and set(rows) == set(ARMS), 'Unexpected registered scoring roster')
    require(all(len(rows[a]) == len(scenes)
                and [{k: r[k] for k in ('opaque_id', *fields)} for r in rows[a]] == scenes for a in ARMS),
            'Incomplete or changed paired score roster')
    uf, ua = ({r['opaque_id']: r for r in rows[a]} for a in ARMS)
    increases, missing, resources = {}, [], {a: {} for a in ARMS}
    tp_difference = 0
    for sid in roster:
        left, right = uf[sid], ua[sid]
        left_edges, right_edges = left['score']['edges'], right['score']['edges']
        require(left_edges['TP'] + left_edges['FN'] == right_edges['TP'] + right_edges['FN'],
                f'Unpaired reference-edge counts: {sid}')
        anchor = anchors[sid]
        if anchor is None:
            missing.append(sid)
        else:
            require(left['tracking_sha256'] == right['tracking_sha256'] == anchor
                    and left['admitted'] == right['admitted'] and left['mapping_scope'] == right['mapping_scope'],
                    f'Unpaired scored tracking or admission: {sid}')
        tp_difference += right_edges['TP'] - left_edges['TP']
        fp_delta = right_edges['FP'] - left_edges['FP']
        if fp_delta > 0:
            increases[sid] = fp_delta
        for arm, row in zip(ARMS, (left, right), strict=True):
            edges = row['score']['edges']
            if row['terminal'] != 'candidate':
                require(not (edges['TP'] or edges['FP'] or row['score']['scene_exact']),
                        f'Noncandidate reported output: {arm}/{sid}')
            seconds = row['commit_wall_s']
            reasons = []
            if seconds is None or not math.isfinite(seconds) or not 0 < seconds < gate['commit_wall_limit_s']:
                reasons.append('no_in_budget_verified_commit')
            if row['terminal'] in ('wall_timeout', 'solver_timeout'):
                reasons.append(row['terminal'])
            seconds = row['affine_wall_s']
            if seconds is not None and (not math.isfinite(seconds) or not 0 <= seconds < gate['affine_wall_limit_s']):
                reasons.append('affine_stage_budget')
            if reasons:
                resources[arm][sid] = reasons

    contrast = base._compare(*ARMS, uf, ua, roster, missing, gate)
    del contrast['new_append_fallbacks']
    contrast.update(tp_difference=tp_difference, scenes_with_fp_increase=increases, resource_exceptions=resources,
                    changed_lists=sum(r['slots_replaced'] > 0 for r in rows['UA']),
                    added_mappings=sum(r['slots_replaced'] for r in rows['UA']),
                    affine_input_states=dict(Counter(r['affine_input_state'] or r['terminal'] for r in rows['UA'])),
                    affine_wall_s=base._timing(r['affine_wall_s'] for r in rows['UA']))
    stop = contrast['stop_reasons']
    if tp_difference < gate['minimum_net_tp_gain']:
        stop.append('insufficient_net_tp_gain')
    if len(increases) > gate['scenes_allowed_to_increase_fp']:
        stop.append('per_scene_false_positive_increase')
    if any(resources.values()):
        stop.append('resource_gate_failed')

    strata = {'all': paired_counts(uf, ua, roster)}
    for n in (6, 8):
        strata[f'N{n}'] = paired_counts(uf, ua, [s for s in roster if uf[s]['n'] == n])
        for b in (.3, 3.):
            key = f'N{n}_{b}km'
            strata[key] = paired_counts(uf, ua, [s for s in roster if uf[s]['n'] == n and uf[s]['baseline_km'] == b])
    go = not stop
    n8 = strata['N8']
    table = {a: base._table(rows[a]) for a in ARMS}
    require(contrast['net_exact_gain'] == table['UA']['scene_exact'] - table['UF']['scene_exact']
            and contrast['fp_difference'] == table['UA']['edges']['FP'] - table['UF']['edges']['FP']
            and tp_difference == table['UA']['edges']['TP'] - table['UF']['edges']['TP'],
            'Paired totals differ from arm totals')
    return table, {'contrasts': {'UF_to_UA': contrast}, 'strata': strata,
                   'decision': gate['decisions']['pass' if go else 'fail'],
                   'n8_positive_scope': go and n8['complete_truth_bijections'] >= gate['minimum_n8_truth_bijections']
                   and n8['net_exact_gain'] > 0 and n8['lost'] == 0}


def truth_manifest(reg):
    # The same metadata-only check used for the previous registered batch.
    with trial.bind(staged.pair, DATA=trial.DATA):
        return staged._truth_manifest(reg)


def authorization(reg, verification, files):
    return {'kind': 'v4_affine_replication_locked_scoring_v1', 'batch_id': trial.ID,
            'prediction_lock_sha256': verification['prediction_lock_sha256'],
            'prediction_verification_sha256': artifacts._sha(verification),
            'experiment_contract_sha256': reg['experiment_contract_sha256'],
            'generation_qa_sha256': reg['generation_qa_sha256'], 'roster': reg['roster'],
            'truth_files_sha256': files, 'output_policy': 'candidate_only',
            'allowed_scope': 'this_verified_synthetic_development_batch_only', 'formal_truth_permitted': False}


def authorize(exp, independent):
    reg, _, _, verification = trial.locked(exp)
    require(independent == artifacts._bytes(verification), 'Independent public prediction verification differs')
    auth = authorization(reg, verification, truth_manifest(reg))
    trial.SCORE.mkdir(mode=0o700, exist_ok=True)
    require(artifacts._names(trial.SCORE) <= {VERIFY, AUTH, VERIFY + '.pending', AUTH + '.pending'},
            'Evaluation already started')
    trial.publish(trial.SCORE / VERIFY, verification)
    trial.publish(trial.SCORE / AUTH, auth)
    return {'score_authorization_sha256': digest(trial.SCORE / AUTH), 'paired_terminals_verified': verification['tasks']}


def score_rows(reg, lock, receipts, auth, phase):
    rows = {a: [] for a in ARMS}
    contacts = trial.SCORE / f'label_access_{phase}'
    contacts.mkdir(mode=0o700, exist_ok=True)
    auth_hash = digest(trial.SCORE / AUTH)
    lock_path = trial.PRED / trial.LOCK
    metrics = staged.metrics
    with trial.bind(metrics.runner, DATA=trial.DATA):
        for ordinal, scene in enumerate(reg['scenes'], 1):
            sid = scene['opaque_id']
            require(digest(lock_path) == auth['prediction_lock_sha256'] and digest(trial.SCORE / AUTH) == auth_hash,
                    'Prediction lock or scoring authorization changed before label access')
            sequence = read_public_sequence(trial.PUBLIC, sid)
            pins = {path: auth['truth_files_sha256'][path] for path in
                    (f'private_truth/{sid}/{a}_truth.npz' for a in ('A', 'B'))}
            trial.publish(contacts / f'{ordinal:03}.json', {
                'phase': phase, 'opaque_id': sid, 'ordinal': ordinal, 'event': 'before_truth_archive_access',
                'prediction_lock_sha256': auth['prediction_lock_sha256'], 'authorization_sha256': auth_hash,
                'truth_files_sha256': pins,
            })
            truth = metrics._read_truth(sid, scene['n'], sequence, pins)
            for arm in ARMS:
                rows[arm].append(affine.scored_row(scene, *receipts[arm][sid], sequence, reg['jobs'][arm], truth))
    require(digest(lock_path) == auth['prediction_lock_sha256'] and digest(trial.SCORE / AUTH) == auth_hash,
            'Prediction lock or scoring authorization changed during evaluation')
    arms, paired = reduce_scores(rows, lock['shared_tracking_sha256'], reg['scoring'], reg['scenes'])
    return {'kind': 'v4_affine_replication_locked_evaluation_v1', 'batch_id': trial.ID,
            'prediction_lock_sha256': auth['prediction_lock_sha256'], 'authorization_sha256': auth_hash,
            'roster': reg['roster'], 'output_policy': 'candidate_only', 'confirmation_risk': None,
            'formal_results_modified': False, 'arms': arms, 'paired': paired, 'rows': rows}


def score(exp, phase):
    require(phase in ('initial', 'replay'), 'Unknown score phase')
    folder = trial.SCORE
    reg, lock, receipts, verification = trial.locked(exp)
    require(artifacts._matches(folder / VERIFY, verification), 'Independent prediction verification is required before scoring')
    auth = authorization(reg, verification, truth_manifest(reg))
    require(artifacts._matches(folder / AUTH, auth), 'Missing or changed scoring authorization')

    evaluation, seal = folder / EVALUATION, folder / SEAL

    def seal_value():
        return {'evaluation_sha256': digest(evaluation), 'authorization_sha256': digest(folder / AUTH),
                'prediction_lock_sha256': auth['prediction_lock_sha256'],
                'initial_contacts': staged._contacts(folder / 'label_access_initial', reg['roster'])}

    if phase == 'replay':
        require(artifacts._matches(seal, seal_value()), 'Missing or changed initial evaluation lock')
    report = score_rows(reg, lock, receipts, auth, phase)
    trial.formal_receipts()
    if phase == 'initial':
        trial.publish(evaluation, report)
        trial.publish(seal, seal_value())
        return {'evaluation_sha256': digest(evaluation)}
    require(artifacts._matches(seal, seal_value()) and artifacts._matches(evaluation, report),
            'Independent scoring did not reproduce the exact locked evaluation bytes')
    replay = {'replayed_equal': True, 'evaluation_sha256': digest(evaluation), 'evaluation_lock_sha256': digest(seal),
              'prediction_lock_sha256': auth['prediction_lock_sha256'], 'paired_runs_verified': len(ARMS) * len(reg['roster']),
              'replay_contacts': staged._contacts(folder / 'label_access_replay', reg['roster'])}
    trial.publish(folder / REPLAY, replay)
    trial.publish(folder / SUMMARY, {k: v for k, v in report.items() if k != 'rows'} |
                  {'evaluation_sha256': digest(evaluation), 'evaluation_replay_sha256': digest(folder / REPLAY)})
    return {'decision': report['paired']['decision'], 'summary_sha256': digest(folder / SUMMARY), **replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('authorize', 'score', 'replay'))
    step = parser.parse_args().step
    generation.require_host(writer=True)
    trial.formal_receipts()
    exp = trial.execution_contract()
    independent = None
    if step == 'authorize':
        run = subprocess.run([generation.PY, '-B', '-u', str(ROOT / trial.ENTRY), 'verify'], cwd=ROOT,
                             stdin=subprocess.DEVNULL, capture_output=True)
        if run.returncode:
            sys.stderr.buffer.write(run.stderr)
        run.check_returncode()
        independent = run.stdout
    with generation.bridge.batch_guard(trial.RUN, write=True):
        result = authorize(exp, independent) if step == 'authorize' else score(exp, 'initial' if step == 'score' else 'replay')
    trial.formal_receipts()
    sys.stdout.buffer.write(artifacts._bytes(result))


if __name__ == '__main__':
    os.umask(0o077)
    main()
