"""Freeze, run and replay the fixed U/UF observation-stratified replication."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys

import run_v4_fullwindow_refit_20261126 as previous
import v4_uf_stratified_batch_20261126 as batch
from v4_candidate_artifacts import digest, load, require


ROOT, ID, RUN, DATA = batch.ROOT, batch.ID, batch.RUN, batch.DATA
PRED, REG, PRECHECK = (RUN / p for p in ('predictions', 'prediction_registration.json', 'engineering_preflight.json'))
PRESAMPLING = ROOT / 'reports' / f'{ID}_registration.json'
PRE_SCREEN = 'shuangxing_v4_uf_stratified_preflight_20261126'
LAUNCHER = 'scripts/run_v4_uf_stratified_screen_20261126.sh'
TEST = 'dualstar_assoc/tests/test_v4_uf_stratified_pipeline.py'
LOCK_KIND = 'fresh_dev_stratified_U_UF_predictions_v1'
PREVIOUS_PREFLIGHT_SHA = 'b11cd17644508adf867b55d2e7b195db0ba8ba09dbb88a83c4bfe4852a81fb4b'
runner, pilot, scoring = previous.runner, previous.pilot, previous.scoring
bind, save = previous.bind, previous.SAVE
ARMS = previous.ARMS
GROUPS = ('both', 'single', 'none', 'A_only', 'B_only')
PASS, STOP = 'PASS_STRATIFIED_UF_DEV_ONLY', 'STOP_STRATIFIED_UF'


def execution_contract():
    frozen = json.loads(batch.cu.catalog_audit.pinned(
        batch.prior.RUN / 'generation_registration.json', batch.PINS['generation_registration.json']))
    inherited = previous.execution_contract()
    require(inherited == frozen['experiment_contract'], 'The registered U and UF methods or runtime changed')
    paths = (Path(__file__).relative_to(ROOT).as_posix(), batch.APP, batch.PROTOCOL, LAUNCHER, TEST)
    src = {p: digest(ROOT / p) for p in paths}
    return {**inherited, 'batch_id': ID, 'families': len(batch.SLOTS), 'protocol_sha256': src[batch.PROTOCOL],
            'generation_contract': batch.contract(), 'prior_uf_generation_sha256': batch.PINS,
            'source_sha256': {**inherited['source_sha256'], **src},
            'prior_execution_contract_sha256': pilot.digest_value(inherited),
            'engineering_smoke': {**inherited['engineering_smoke'], 'prior_receipt_sha256': PREVIOUS_PREFLIGHT_SHA}}


def preflight_evidence(exp):
    rec = load(PRECHECK)
    require(rec['contract_sha256'] == pilot.digest_value(exp) and rec['known_exclusion_families'] == batch.KNOWN
            and rec['truth_opened_for_scoring'] is False and rec['fresh_roster_drawn'] is False
            and rec['prior_public_worker_smoke'] == {
                'summary_sha256': PREVIOUS_PREFLIGHT_SHA, 'contract_sha256': exp['prior_execution_contract_sha256']},
            'Expected completed, pre-sampling engineering checks')
    coverage = rec['engineering_geometry_coverage']
    require(set(coverage) == {batch.cell_name(n, b) for n, b in batch.CELLS}
            and all(g['probes'] == batch.CANDIDATE_CAP == sum(g['geometric_counts'].values())
                    and 0 < g['draws_to_quota'] <= g['probes']
                    and all(g['geometric_counts'][k] >= q for k, q in batch.QUOTAS.items()) for g in coverage.values()),
            'Required engineering coverage was not met')
    return {'summary_sha256': digest(PRECHECK), 'contract_sha256': rec['contract_sha256']}


def preflight(exp):
    if PRECHECK.is_file():
        return preflight_evidence(exp)
    require(not any(os.path.lexists(p) for p in (PRESAMPLING, DATA, batch.STAGE, RUN / 'generation_registration.json')),
            'Preflight must precede fresh sampling')
    host = runner._host_resources(exp['max_parallel_families'])
    inherited = previous.execution_contract()
    smoke = previous.preflight_receipt(inherited)
    require(smoke['summary_sha256'] == PREVIOUS_PREFLIGHT_SHA
            and smoke['contract_sha256'] == exp['prior_execution_contract_sha256'], 'Unbound public U/UF preflight')
    # No scoring, prior image payload, solver, or new evaluation roster in these probes.
    coverage = batch.preflight()
    save(PRECHECK, {'contract_sha256': pilot.digest_value(exp), 'known_exclusion_families': batch.KNOWN,
                    'truth_opened_for_scoring': False, 'fresh_roster_drawn': False, 'host': host,
                    'prior_public_worker_smoke': smoke, 'engineering_geometry_coverage': coverage,
                    'screen': os.environ['STY']})
    print('UF_STRATIFIED_PREFLIGHT_PASSED', digest(PRECHECK), flush=True)
    return preflight_evidence(exp)


def scored_row(scene, terminal, result, case, config, truth):
    row = scoring.scored_row(scene, terminal, result, case, config, truth)
    d = result['admission'] if result is not None else None
    fit = result['frontend_refit'] if result is not None else None
    split_by_camera = {s: 0 for s in batch.SIDES}
    if fit:
        for frame in fit['frames']:
            split_by_camera[frame['camera']] += sum(a['accepted'] for a in frame['attempts'])
    require(sum(split_by_camera.values()) == row['accepted_splits'], 'Split count differs across cameras')
    return {**row, 'complete_track_counts': d.get('complete_track_counts') if d else None,
            'admission_reasons': d['reasons'] if d else None, 'accepted_splits_by_camera': split_by_camera}


def _one_side_refusal(u, uf):
    counts_u, counts_uf = (r['complete_track_counts'] for r in (u, uf))
    reasons = uf['admission_reasons'] or []
    if not (u['admitted'] and uf['terminal'] == 'refused' and 'TRACK_COUNT_MISMATCH' in reasons
            and counts_u is not None and counts_uf is not None):
        return None
    a, b = (after - before for before, after in zip(counts_u, counts_uf, strict=True))
    return 'A' if a > 0 and b == 0 else 'B' if b > 0 and a == 0 else None


def reduce_scored(rows, bindings, gate, lineage):
    """Keep the full-roster gate; descriptive strata never override that decision."""
    batch.check_strata(lineage)
    by_id = {r['opaque_id']: r for r in lineage}
    require(len(by_id) == len(lineage) and set(by_id) == set(bindings)
            and all((r['n'], r['index'], r['baseline_km']) == tuple(by_id[r['opaque_id']][k] for k in
                   ('n', 'index', 'baseline_km')) for arm in ARMS for r in rows[arm]), 'Score and geometry rosters differ')
    with bind(scoring, FAMILIES=len(batch.SLOTS)):
        table, paired = scoring.reduce_scores(rows, bindings, gate)
    pair = paired['contrasts']['U_to_UF']
    indexed = {a: {r['opaque_id']: r for r in rows[a]} for a in ARMS}
    one_side = {}
    for sid in sorted(by_id):
        u, uf = (indexed[a][sid] for a in ARMS)
        side = _one_side_refusal(u, uf)
        if side is not None:
            g = by_id[sid]['observation_group']
            one_side[sid] = {'geometry_group': g, 'track_gain_camera': side,
                             'complete_track_counts': {a: indexed[a][sid]['complete_track_counts'] for a in ARMS},
                             'uf_admission_reasons': uf['admission_reasons'],
                             'uf_split_counts_by_camera': uf['accepted_splits_by_camera']}

    def block(ids):
        def arm_metrics(arm):
            items = [indexed[arm][s] for s in ids]
            fates = dict(sorted(Counter(r['fate'] for r in items).items()))
            full = [r for r in items if r['mapping_scope'] == 'full_common_set' and r['complete_shortlist']]
            return {'exact': sum(r['score']['scene_exact'] for r in items), 'fates': fates,
                    'admitted': sum(r['admitted'] for r in items),
                    'edges': {k: sum(r['score']['edges'][k] for r in items) for k in ('TP', 'FP', 'FN')},
                    'full_truth_bijection_with_complete_shortlist': len(full),
                    'truth_mapping_in_shortlist': sum(r['covers_truth'] for r in full),
                    'total_accepted_splits': sum(r['accepted_splits'] for r in items),
                    'commit_wall_s': scoring.base._timing(r['commit_wall_s'] for r in items)}

        ids = set(ids)
        gains, losses = (sorted(ids.intersection(pair[k])) for k in ('gained', 'lost'))
        return {'families': len(ids), 'arms': {a: arm_metrics(a) for a in ARMS}, 'exact_gained': gains,
                'exact_lost': losses, 'net_exact_gain': len(gains) - len(losses),
                'one_side_track_gain_and_count_refusal': sorted(ids.intersection(one_side))}

    def in_group(group, row):
        g = row['observation_group']
        return g in ('A_only', 'B_only') if group == 'single' else g == group

    by_group = {g: block(s for s, r in by_id.items() if in_group(g, r)) for g in GROUPS}
    cells = {batch.cell_name(n, b): {
        g: block(s for s, r in by_id.items() if (r['n'], r['baseline_km']) == (n, b) and in_group(g, r))
        for g in GROUPS} for n, b in batch.CELLS}
    primary = [by_group[g] for g in ('both', 'single', 'none')]
    require(sum(g['families'] for g in primary) == len(bindings)
            and sum(g['net_exact_gain'] for g in primary) == pair['net_exact_gain'], 'Stratified score does not conserve totals')
    return table, {**paired, 'decision': STOP if pair['stop_reasons'] else PASS,
                   'observation_strata': {'by_group': by_group, 'by_n_baseline_and_group': cells,
                                          'one_side_track_gain_and_count_refusal': one_side,
                                          'aggregate_is_balanced_design_not_population_rate': True}}


def _reduce_committed(rows, bindings, gate):
    # Invoked only after the prediction lock, scoring authorization and label check.
    receipt = load(RUN / 'generation_receipt.json')
    auth = load(RUN / 'score_authorization.json')
    require(auth['generation_receipt_sha256'] == digest(RUN / 'generation_receipt.json')
            and auth['prediction_lock_sha256'] == digest(PRED / runner.old.LOCK)
            and auth['formal_truth_permitted'] is False, 'Geometry join requires the verified batch lock and authorization')
    raw = batch.cu.catalog_audit.pinned(DATA / 'private/lineage.json', receipt['lineage_sha256'])
    return reduce_scored(rows, bindings, gate, json.loads(raw)['rows'])


@contextmanager
def trial():
    with bind(runner, generation=batch, ID=ID, RUN=RUN, DATA=DATA, PUBLIC=batch.PUBLIC, SCREEN=batch.SCREEN,
              SLOTS=batch.SLOTS, KNOWN=batch.KNOWN, ARMS=ARMS, APP=previous.APP, WORKER=previous.WORKER,
              PRED=PRED, REG=REG, PRESAMPLING=PRESAMPLING, PRECHECK=PRECHECK, LOCK_KIND=LOCK_KIND,
              layout=previous.layout, shared_receipts=previous.paired_receipts, _preflight_evidence=preflight_evidence), \
         bind(previous.executor, _validate_result=previous.validate_result), \
         bind(previous.old_scoring, scored_row=scored_row, reduce_scores=_reduce_committed):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=('contract', 'preflight', 'register', 'predict', 'verify-predictions', 'score', 'verify'))
    step = p.parse_args().step
    screen = os.environ.get('STY', '').partition('.')[2]
    require(sys.executable == batch.PY and (step in ('contract', 'register', 'verify-predictions')
            or screen == (PRE_SCREEN if step == 'preflight' else batch.SCREEN)), 'Use the registered screen and shuangxing')
    exp = execution_contract()
    if step == 'contract':
        print('UF_STRATIFIED_CONTRACT', pilot.digest_value(exp), flush=True)
        return
    with trial():
        if step == 'verify-predictions':
            runner.verify_predictions(exp)
            return
        RUN.mkdir(mode=0o700, exist_ok=True)
        with (RUN / 'execution.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if step == 'preflight':
                preflight(exp)
            elif step == 'register':
                require(PRESAMPLING.exists() or not any(os.path.lexists(p) for p in
                        (DATA, batch.STAGE, RUN / 'generation_registration.json')), 'Register before new draws')
                save(PRESAMPLING, runner._presampling(exp))
                print('UF_STRATIFIED_REGISTERED', digest(PRESAMPLING), flush=True)
            elif step == 'predict':
                runner.predict(exp)
            else:
                runner.score(exp, 'initial' if step == 'score' else 'replay')


if __name__ == '__main__':
    os.umask(0o077)
    main()
