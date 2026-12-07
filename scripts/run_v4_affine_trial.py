"""Register, execute and score an isolated, fixed-width UF/UA development pair."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import math
from hashlib import sha256
import os
from pathlib import Path
import sys

import run_v4_fullwindow_refit_20261126 as old
import v4_affine_trial_generation as generation
import v4_affine_trial_worker as worker
from audit_v4_affine_epipolar_20261127 import FORMAL, FORMAL_SHA, SCENE_CAP_S, frozen
from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import check_hashes, digest, load, require

ROOT, ID, RUN, DATA, PUBLIC = generation.ROOT, generation.ID, generation.RUN, generation.DATA, generation.PUBLIC
ARMS, SLOTS, runner, bind, save = worker.ARMS, generation.SLOTS, old.runner, old.bind, old.SAVE
PRED, REG, PRECHECK, SMOKE, PRESAMPLING = (RUN / f for f in ('predictions', 'prediction_registration.json',
    'engineering_preflight.json', 'engineering_smoke', 'presampling_registration.json'))
WORKER = 'scripts/v4_affine_trial_worker.py'
ENTRY = 'scripts/run_v4_affine_trial.py'
LAUNCHER = 'scripts/run_v4_affine_trial_screen.sh'
APP = (*old.APP, WORKER, 'reports/audit_v4_affine_epipolar_20261127.py',
       'reports/audit_v4_motion_direction_20261127.py', 'reports/v4_affine_epipolar_gate_20261127.py')
TEST = 'reports/test_v4_affine_trial.py'
LOCK_KIND = 'fresh_dev_paired_affine_shortlist_predictions_v1'
SMOKE_CASES = {'S8878': ('candidate', 'replaced'), 'S9360': ('candidate', 'no_novel_support'),
               'S6762': ('refused', 'refused')}
PARALLEL = 4
SCORER = old.old_scoring
PASS, STOP = 'PASS_AFFINE_PAIRED_DEV_ONLY', 'STOP_AFFINE_PAIRED_DEV'


def formal_unchanged():
    require(digest(FORMAL) == FORMAL_SHA, 'Frozen test receipt differs')


def execution_contract():
    path = generation.previous.RUN / 'generation_registration.json'
    check_hashes(path.parent, generation.PINS)
    prior = load(path)['experiment_contract']
    check_hashes(ROOT, prior['source_sha256'])
    jobs = {a: worker.job_config(a) for a in ARMS}
    require(jobs['UF'] == prior['jobs']['UF']
            and {**jobs['UA'], 'arm': 'UF', 'solver': jobs['UF']['solver']} == jobs['UF']
            and old.executor._runtime() == prior['runtime'], 'Frozen UF job or runtime differs')
    import screen_v4_affine_epipolar_20261127 as screen
    screen._load_gates()
    gate_refs = {str(p.relative_to(ROOT)): digest(p) for p in (screen.LIST, screen.COVERAGE)}
    require(list(gate_refs.values()) == ['5b219f43f82245dea1e9b4d2f8f42d1e129309a983cb14123ed1c5d87a6f0b4c',
                                        '01b8f30cb5a5cb689e7a2d2466de70dd9d9afdfff511c6f9a6af39829c0232fd'],
            'Earlier governance receipt differs')
    sources = {p: digest(ROOT / p) for p in dict.fromkeys((*prior['source_sha256'], *APP, generation.APP,
                generation.PROTOCOL, ENTRY, LAUNCHER, TEST))}
    return {**prior, 'batch_id': ID, 'families': len(SLOTS), 'protocol_sha256': sources[generation.PROTOCOL],
            'generation_contract': generation.contract(), 'source_sha256': sources, 'jobs': jobs,
            'frozen_affine_screen_sha256_only': gate_refs, 'max_parallel_families': PARALLEL,
            'arms': {a: jobs[a]['solver'] for a in ARMS},
            'engineering_smoke': {s: list(v) for s, v in SMOKE_CASES.items()},
            'scoring': {**prior['scoring'], 'primary_contrast': list(ARMS), 'denominator': 'all_16_registered_families',
                        'same_tracking_and_admission_required': True, 'affine_wall_limit_s': SCENE_CAP_S}}


def validate_result(run, sid, result, scene, reg, arm):
    # Both arms must prove the *same* full-window frontend; the base executor
    # still checks the actual arm, method, mounts, costs and original job hash.
    state = old.validate_result(run, sid, result, scene, reg, arm)
    pred = result['prediction']
    if pred is None:
        return state
    diag = pred['diagnostics']
    beam = diag['ranked_beam']
    if not diag['timed_out']:
        require(diag['mappings_possible'] == diag['mappings_ranked'] and len(beam) == diag['mappings_completed']
                == diag['mappings_started'] == len({tuple(r['mapping_columns']) for r in beam}) == 32,
                'Wrong completed shortlist or fit budget')
    if arm == 'UA':
        audit = diag['affine_shortlist']
        require(math.isfinite(audit['wall_s']) and 0 <= audit['wall_s'] <= result['phase_s']['solver'],
                'Invalid affine timing')
        if not diag['timed_out']:
            ranks = audit['selected_original_ranks']
            require(len(ranks) == len(set(ranks)) == 32 and ranks[:24] == list(range(1, 25))
                    and all(type(i) is int and 1 <= i <= diag['mappings_possible'] for i in ranks),
                    'Invalid selected rank list')
            if audit['selection'] == 'replaced':
                novel = [i for i in ranks if i > 32]
                require(1 <= len(novel) <= 8 and ranks == [*range(1,25), *novel, *range(25,33-len(novel))]
                        and len(audit['original_beam']) == 32
                        and all(beam[k] == audit['original_beam'][i-1] for k, i in enumerate(ranks) if i <= 32),
                        'Protected mappings or restored slots changed')
                support = {tuple(r['mapping']) for r in audit['support']['supported']}
                orig = {tuple(r['mapping_columns']) for r in audit['original_beam']}
                additions = {tuple(beam[k]['mapping_columns']) for k, i in enumerate(ranks) if i > 32}
                require(audit['support']['state'] == 'affine_available' and len(additions) == len(novel)
                        and additions <= support and additions.isdisjoint(orig), 'Unqualified affine addition')
            else:
                require(ranks == list(worker.ORIGINAL) and audit['selection'] in ('fallback_original_32',
                        'tied_at_replacement_boundary', 'no_novel_support'), 'Invalid no-change receipt')
    else:
        require('affine_shortlist' not in diag, 'Comparator applied new selection')
    return state


def paired_receipts(receipts, roster):
    anchors = {}
    for sid in roster:
        (baseline, a), (variant, b) = (receipts[arm][sid] for arm in ARMS)
        anchors[sid] = None
        if a is None or b is None:
            continue
        require(all(a[k] == b[k] for k in ('arrays', 'tracking', 'admission', 'frontend_refit')),
                f'Paired observations differ: {sid}')
        anchors[sid] = sha256(canonical_json(a['tracking'])).hexdigest()
        if all(t['status'] in ('candidate', 'refused', 'undetermined') for t in (baseline, variant)):
            p, q = a['prediction'], b['prediction']
            if p is None or q is None:
                require(p is q is None and baseline['status'] == variant['status'] == 'refused', 'Refusal changed')
                continue
            d, e = p['diagnostics'], q['diagnostics']
            audit = e['affine_shortlist']
            require(not e['timed_out'] and (audit['original_beam'] is None or audit['original_beam'] == d['ranked_beam']),
                    'Original rank order differs in paired worker')
            if audit['selection'] != 'replaced':
                require(all(d[k] == e[k] for k in ('ranked_beam', 'candidates', 'mapping_seeds'))
                        and old._winner(p) == old._winner(q), 'No-change solver result differs')
    return anchors


def scored_row(scene, terminal, result, case, config, truth):
    row = _original_scored_row(scene, terminal, result, case, {**config, 'arm': 'U'}, truth)
    pred = result['prediction'] if result else None
    audit = pred['diagnostics'].get('affine_shortlist') if pred else None
    return {**row, 'affine_input_state': audit['support']['state'] if audit else None,
            'affine_selection': audit['selection'] if audit else None,
            'affine_wall_s': audit['wall_s'] if audit else None,
            'slots_replaced': sum(i > 32 for i in audit['selected_original_ranks']) if audit else 0}


def reduce_scores(rows, anchors, gate):
    index = {a: {r['opaque_id']: r for r in rows[a]} for a in ARMS}
    roster = sorted(anchors)
    require(len(roster) == len(SLOTS) and all(len(rows[a]) == len(SLOTS) and set(index[a]) == set(roster) for a in ARMS),
            'Missing paired scene from scoring')
    for sid, anchor in anchors.items():
        require(anchor is None or all(index[a][sid]['tracking_sha256'] == anchor for a in ARMS), 'Scored tracking differs')
    pair = SCORER._compare(*ARMS, *(index[a] for a in ARMS), roster,
                           [s for s in roster if anchors[s] is None], gate)
    pair.pop('new_append_fallbacks')
    pair['resource_exceptions'] = {a: [s for s in roster if index[a][s]['terminal'] in ('wall_timeout','solver_timeout')
         or not 0 < (index[a][s]['commit_wall_s'] or 0) < gate['commit_wall_limit_s']
         or (index[a][s]['affine_wall_s'] or 0) >= gate['affine_wall_limit_s']] for a in ARMS}
    if any(pair['resource_exceptions'].values()):
        pair['stop_reasons'].append('resource_gate_failed')
    pair['changed_lists'] = sum(row['slots_replaced'] > 0 for row in rows['UA'])
    pair['added_mappings'] = sum(row['slots_replaced'] for row in rows['UA'])
    pair['affine_input_states'] = dict(Counter(row['affine_input_state'] or row['terminal'] for row in rows['UA']))
    pair['affine_wall_s'] = SCORER._timing(row['affine_wall_s'] for row in rows['UA'])
    table = {a: SCORER._table(rows[a]) for a in ARMS}
    return table, {'contrasts': {'UF_to_UA': pair}, 'decision': STOP if pair['stop_reasons'] else PASS}


def preflight_evidence(exp):
    receipt = load(PRECHECK)
    require(receipt['contract_sha256'] == old.pilot.digest_value(exp) and receipt['known_families'] == generation.KNOWN
            and receipt['truth_opened'] is False and receipt['fresh_roster_drawn'] is False
            and receipt['smoke_sha256'] == digest(SMOKE / runner.old.LOCK), 'Engineering bindings differ')
    return {'summary_sha256': digest(PRECHECK), 'contract_sha256': receipt['contract_sha256']}


def preflight(exp):
    if PRECHECK.exists():
        return preflight_evidence(exp)
    require(not any(p.exists() for p in (PRESAMPLING, DATA, generation.STAGE)), 'Preflight must precede new sampling')
    runner._host_resources(PARALLEL)
    generation.preflight()
    roster, _, lock, manifest, _ = frozen._public_bindings()
    require(set(SMOKE_CASES) <= set(roster), 'Archived smoke inputs unavailable')
    manifest = {**manifest, 'roster': list(SMOKE_CASES), 'scenes': {s: manifest['scenes'][s] for s in SMOKE_CASES},
                'files': {p: h for p, h in manifest['files'].items() if p.split('/')[0] in SMOKE_CASES}}
    scenes = [{'opaque_id': s, 'index': i, **{k: manifest['scenes'][s][k] for k in ('n', 'baseline_km')}}
              for i, s in enumerate(SMOKE_CASES)]
    reg = runner._base_registration('affine_known_public_smoke_v1', exp, scenes)
    receipts, anchors = runner._publish_predictions(SMOKE, reg, manifest, data=frozen.PUBLIC_ROOT,
                                                    public=frozen.PUBLIC_CAMERA, parallel=len(SMOKE_CASES))
    require(all(anchors.values()), 'Missing paired engineering receipt')
    from screen_v4_affine_epipolar_20261127 import LIST
    prior_lists = {r['opaque_id']: r['selected_original_ranks'] for r in load(LIST)['rows']}
    rows = {}
    for sid, (terminal, selection) in SMOKE_CASES.items():
        (a, base), (b, variant) = (receipts[arm][sid] for arm in ARMS)
        path = f'payload/result.json'
        original = frozen._read(frozen.PRED / 'UF' / sid / path, lock['scene_artifacts']['UF'][sid][path])
        require(a['status'] == b['status'] == terminal and base['tracking'] == original['tracking']
                and base['admission'] == original['admission']
                and old._winner(base['prediction']) == old._winner(original['prediction']), 'UF comparator replay failed')
        pred = variant['prediction']
        audit = pred['diagnostics']['affine_shortlist'] if pred else None
        require((audit['selection'] if audit else 'refused') == selection
                and (audit['selected_original_ranks'] if audit else []) == prior_lists[sid]
                and (audit is None or audit['wall_s'] < SCENE_CAP_S)
                and all(0 < t['verified_commit_wall_s'] < old.executor.WALL for t in (a, b)), 'Smoke gate failed')
        rows[sid] = {'terminal': terminal, 'selection': selection,
                     'wall_s': {arm: t['verified_commit_wall_s'] for arm, t in zip(ARMS, (a,b), strict=True)}}
    save(PRECHECK, {'contract_sha256': old.pilot.digest_value(exp), 'known_families': generation.KNOWN,
                    'smoke_sha256': digest(SMOKE / runner.old.LOCK), 'smoke': rows, 'truth_opened': False,
                    'fresh_roster_drawn': False, 'formal_test_receipt_sha256_only': FORMAL_SHA})
    print('AFFINE_ENGINEERING_PASSED', digest(PRECHECK), flush=True)
    return preflight_evidence(exp)


# Keep the shared scorer's original entrypoint available without recursing
# into this experiment-specific wrapper.
_original_scored_row = SCORER.scored_row


@contextmanager
def trial():
    with bind(runner, generation=generation, ID=ID, RUN=RUN, DATA=DATA, PUBLIC=PUBLIC, SCREEN=generation.SCREEN,
              SLOTS=SLOTS, KNOWN=generation.KNOWN, ARMS=ARMS, APP=APP, WORKER=WORKER, PRED=PRED, REG=REG,
              PRESAMPLING=PRESAMPLING, PRECHECK=PRECHECK, LOCK_KIND=LOCK_KIND, MAX_PARALLEL=PARALLEL,
              layout=layout, shared_receipts=paired_receipts, _preflight_evidence=preflight_evidence), \
         bind(old.executor, _validate_result=validate_result), \
         bind(SCORER, scored_row=scored_row, reduce_scores=reduce_scores):
        yield


def layout(scenes):
    tasks = ((s['opaque_id'], a) for s in scenes for a in (ARMS if s['index'] % 2 == 0 else ARMS[::-1]))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'predict', 'verify-predictions', 'score', 'verify'))
    step = parser.parse_args().step
    require(sys.executable == generation.PY and (step in ('contract', 'verify-predictions')
            or os.environ.get('STY', '').partition('.')[2] == generation.SCREEN), 'Use registered runtime and screen')
    formal_unchanged()
    exp = execution_contract()
    if step == 'contract':
        print('AFFINE_CONTRACT', old.pilot.digest_value(exp), flush=True)
        return
    RUN.mkdir(mode=0o700, exist_ok=True)
    with (RUN / 'execution.lock').open('a') as handle, trial():
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if step == 'preflight':
            preflight(exp)
        elif step == 'register':
            require(PRESAMPLING.exists() or not any(p.exists() for p in (generation.STAGE, DATA)), 'Register before sampling')
            save(PRESAMPLING, runner._presampling(exp))
            print('AFFINE_PRESAMPLING_REGISTERED', digest(PRESAMPLING), flush=True)
        elif step == 'predict':
            runner.predict(exp)
        elif step == 'verify-predictions':
            runner.verify_predictions(exp)
        else:
            runner.score(exp, 'initial' if step == 'score' else 'replay')
        formal_unchanged()


if __name__ == '__main__':
    os.umask(0o077)
    main()
