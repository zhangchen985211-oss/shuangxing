"""Complete the engineering gate and one checkpointed C/U/M development batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys

import run_v4_static_pose_dev_20261126 as old
import v4_static_pose_append_generation_20261126 as generation
import v4_static_pose_append_worker_20261126 as worker
from v4_candidate_artifacts import digest, load, require

ROOT, PY, ID, SCREEN, RUN, DATA, PUBLIC, SLOTS, KNOWN, PROTOCOL = (
    getattr(generation, key) for key in ('ROOT', 'PY', 'ID', 'SCREEN', 'RUN', 'DATA', 'PUBLIC', 'SLOTS', 'KNOWN', 'PROTOCOL'))
ARMS, SCHEDULE = worker.ARMS, generation.SCHEDULE
PRE_SCREEN = 'shuangxing_v4_static_pose_append_preflight_20261126'
PRIOR = ROOT / 'runs/20261126_v4_static_pose_factorial_v1/generation_registration.json'
PRIOR_SHA = '03adf9cedd2f07a98c5f251ddbc7501ac9ebf5490bb7098c63be81b4d9c83b15'
LOCK_KIND = 'fresh_dev_M_public_predictions_v1'
ENTRY = 'scripts/run_v4_static_pose_append_20261126.py'
LAUNCHER = 'scripts/run_v4_static_pose_append_screen_20261126.sh'
SCORER = 'scripts/v4_static_pose_append_scoring_20261126.py'
WORKER = 'scripts/v4_static_pose_append_worker_20261126.py'
MODEL = 'dualstar_assoc/dualstar/baselines/g0_v4_static_pose_append.py'
TEST_PATHS = tuple(f'dualstar_assoc/tests/test_v4_static_pose_append{s}.py' for s in ('', '_scoring', '_generation', '_trial'))
APP = (*old.APP, 'dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py', MODEL, WORKER)
PRED, REG, SMOKE = RUN / 'predictions', RUN / 'prediction_registration.json', RUN / 'engineering_smoke'
PRECHECK = RUN / 'engineering_preflight.json'
PRESAMPLING = ROOT / 'reports'/f'{ID}_registration.json'
SAVE = old.save
reusable = old.reusable
pilot, executor = reusable.pilot, reusable.executor
MAX_PARALLEL = 4


def execution_contract():
    require(digest(PRIOR) == PRIOR_SHA, 'Frozen factorial generation registration changed')
    frozen = load(PRIOR)['experiment_contract']
    extra = (generation.APP, PROTOCOL, ENTRY, LAUNCHER, SCORER, MODEL, WORKER, *TEST_PATHS)
    sources = {name: digest(ROOT / name) for name in dict.fromkeys((*frozen['source_sha256'], *APP, *extra))}
    require(all(sources[name] == expected for name, expected in frozen['source_sha256'].items()),
            'Frozen front end, fitter, proposal, or evaluation source changed')
    jobs = {a: worker.job_config(a) for a in ARMS}
    require(all(jobs[a] == frozen['jobs'][a] for a in ('C', 'U')) and
            {**jobs['M'], 'arm': 'U', 'solver': jobs['U']['solver']} == jobs['U'], 'C/U or shared front end changed')
    runtime = executor._runtime()
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    require(runtime == frozen['runtime'] and resources == frozen['resources']
            and jobs['M']['solver']['max_append'] == 4
            and jobs['M']['solver']['additional_starts_per_mapping'] == 22, 'Resource or append allocation changed')
    scoring = {k: v for k, v in frozen['scoring'].items() if k not in ('contrasts', 'combination_gate_references')}
    return {'batch_id': ID, 'families': len(SLOTS), 'protocol_sha256': sources[PROTOCOL], 'source_sha256': sources,
            'factorial_generation_registration_sha256': PRIOR_SHA, 'generation_contract': generation.contract(),
            'runtime': runtime, 'resources': resources, 'max_parallel_families': MAX_PARALLEL, 'jobs': jobs,
            'arms': {a: jobs[a]['solver'] for a in ARMS}, 'scoring': {**scoring, 'primary_contrast': ['U', 'M'],
                'context_contrasts': [['C', 'U'], ['C', 'M']], 'new_append_fallback_counts_as_failure': True}}


def layout(scenes):
    tasks = ((row['opaque_id'], arm) for row in scenes for arm in SCHEDULE[row['index'] % len(SCHEDULE)])
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def _columns(rows):
    return [tuple(row['mapping_columns']) for row in rows]


def _uniform_contract(prediction, c):
    d = prediction['diagnostics']
    local = {'input_hash': prediction['input_hash'], 'diagnostics': {'ranked_beam': d['ranked_beam'],
             'candidates': d['uniform_refit']['baseline_candidates']}}
    pilot._uniform_receipt(prediction, local, 'U')
    if c is not None and not c['diagnostics']['timed_out']:
        pilot._uniform_receipt(prediction, c, 'U')


def _u_pool_from_m(m, c=None):
    """Recover and validate M's original U prefix and all retained fits from its receipt."""
    d = m['diagnostics']
    p = d['candidate_append']
    state = p['state']
    origin_width = worker.append.proposal.WIDTH
    beam, fits = d['ranked_beam'], d['candidates']
    orig = beam[:origin_width]
    orig_keys = set(_columns(orig))
    surviving = [row for row in fits if tuple(row['mapping_columns']) in orig_keys]
    proposed, committed = _columns(p['proposed']), _columns(p['committed'])
    total = _columns(beam)
    require(state in ('complete', 'no_novel', 'base_not_candidate', *worker.append.FALLBACK)
            and len(proposed) == len(set(proposed)) <= 4 and not orig_keys.intersection(proposed)
            and len(total) == len(set(total)) and len(_columns(fits)) == len(set(_columns(fits))),
            'Invalid M receipt')
    for rows in (p['proposed'], p['committed']):
        require(all(sorted(row['mapping_columns']) == list(range(len(row['mapping_columns']))) for row in rows),
                'M proposal is not a permutation')
    require(beam[origin_width:] == p['committed'] and set(_columns(fits)) <= set(total)
            and d['feasible_mappings'] == len(fits) and (m['state'] == 'candidate_only') == bool(fits)
            and fits == sorted(fits, key=lambda row: (row['J'], row['mapping_columns'])), 'Invalid published M shortlist')
    if state == 'complete':
        m_width = origin_width + len(committed)
        require(0 < len(committed) <= 4 and p['committed'] == p['proposed'] and len(beam) == m_width
                and d['mappings_completed'] == m_width and d['mappings_started'] == m_width
                and [row['mapping_columns'] for row in p['per_mapping']] == [list(x) for x in committed]
                and all(row['starts'] == 22 and row['errors'] == 0 for row in p['per_mapping'])
                and p['baseline_fits']['refinement_errors'] == 0 and p['exception_type'] is None,
                'M committed incomplete fits or exceeded frozen allocation')
    else:
        require(not committed and beam == orig and fits == surviving
                and (p['exception_type'] is not None) == (state in worker.append.FALLBACK)
                and (state == 'base_not_candidate') == (m['state'] != 'candidate_only'), 'M changed a fallback output')
    if state in ('complete', 'no_novel') or p['proposed']:
        require(p['pose_branches'] == 256 and p['mappings_expanded'] == 64 and 0 <= p['feasible_poses'] <= 256,
                'M fixed proposal counters differ')
    winner = surviving[0] if surviving else {}
    require(p['base_winner_columns'] == winner.get('mapping_columns'), 'M lost its original U winner')
    if fits:
        require((m['J'], m['q'], m['pose'], m['top2_gap']) ==
                (fits[0]['J'], fits[0]['q'], fits[0]['pose'], fits[1]['J'] - fits[0]['J'] if len(fits) > 1 else None),
                'M selected candidate is inconsistent with the retained pool')
    projection = {**m, 'diagnostics': {**d, 'ranked_beam': orig, 'candidates': surviving},
                  'J': winner.get('J'), 'top2_gap': surviving[1]['J'] - winner['J'] if len(surviving) > 1 else None}
    _uniform_contract(projection, c)
    return orig, surviving


def shared_receipts(receipts, roster):
    shared = {}
    for sid in roster:
        c, u, m = (receipts[a][sid][1] for a in ARMS)
        present = [r for r in (c, u, m) if r is not None]
        require(not present or all((r['tracking'], r['admission']) == (present[0]['tracking'], present[0]['admission'])
                                   for r in present), f'Front end or admission changed in {sid}')
        shared[sid] = pilot.digest_value(u['tracking']) if len(present) == len(ARMS) else None
        pc, pu, pm = (r['prediction'] if r is not None else None for r in (c, u, m))
        if pu is not None:
            _uniform_contract(pu, pc)
        if pm is not None:
            prefix, retained = _u_pool_from_m(pm, pc)
            if pu is not None and not (pu['diagnostics']['timed_out'] or pm['diagnostics']['timed_out']):
                require(prefix == pu['diagnostics']['ranked_beam'] and retained == pu['diagnostics']['candidates']
                        and pm['input_hash'] == pu['input_hash'], f'M changed U candidates: {sid}')
                if pm['diagnostics']['candidate_append']['state'] != 'complete':
                    fields = ('state', 'predicted_mapping', 'J', 'q', 'pose', 'top2_gap', 'reason_codes')
                    require(all(pm[f] == pu[f] for f in fields), f'M changed the U fallback decision: {sid}')
    return shared


@contextmanager
def _prediction_scope(run, data, public):
    with generation.gen._bind(reusable, ID=ID, REG=REG, APP=APP, ARMS=ARMS, RUN=run), \
         generation.gen._bind(executor, RUN=run, APP=APP, WORKER=WORKER, DATA=data, PUBLIC=public):
        yield


def _base_registration(kind, exp, scenes):
    return {'kind': kind, 'batch_id': ID, 'role': 'fresh_dev_only', 'scenes': scenes,
            'roster': [r['opaque_id'] for r in scenes], 'jobs': exp['jobs'], 'arms': exp['arms'],
            'scoring': exp['scoring'], 'runtime': exp['runtime'], 'source_sha256': exp['source_sha256'],
            'experiment_contract_sha256': pilot.digest_value(exp), 'may_open_truth': False, 'may_score': False,
            'release_authorized': False, **exp['resources']}


def _host_resources(parallel):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    disk = shutil.disk_usage(ROOT).free
    cpus = len(os.sched_getaffinity(0))
    require(cpus >= parallel and available >= (2 * parallel + 6) * 2**30 and disk >= 2 * generation.cu.LIMIT_PAYLOAD,
            'Insufficient resources; do not draw or replace a roster')
    return {'available_bytes': available, 'free_disk_bytes': disk, 'logical_cpus_in_affinity': cpus}


def _publish_predictions(run, reg, manifest, *, data, public, parallel):
    order = layout(reg['scenes'])
    with _prediction_scope(run, data, public):
        if not run.is_dir():
            reusable._snapshot(run, reg, manifest)
        reusable._setup(run, reg, manifest)
        (run / 'checkpoints').mkdir(exist_ok=True)

        def family(tasks):
            for task in tasks:
                reusable._recover_task(run, reg, manifest, task)

        groups = [order[i:i+len(ARMS)] for i in range(0, len(order), len(ARMS))]
        if parallel == 1:
            for tasks in groups:
                family(tasks)
        else:
            _host_resources(parallel)
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                list(pool.map(family, groups))
        receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=True)
        shared = shared_receipts(receipts, reg['roster'])
        pilot._publish_order(run, order)
        lock = reusable._lock_value(run, reg, order, shared)
        SAVE(run / old.LOCK, {**lock, 'kind': LOCK_KIND})
    return receipts, shared


def _preflight_evidence(exp):
    rec = load(PRECHECK)
    require(rec['contract_sha256'] == pilot.digest_value(exp) and rec['catalog_count'] == KNOWN
            and rec['truth_opened'] is False and rec['fresh_roster_drawn'] is False
            and rec['worker_terminals'] == {f'{a}/{sid}': status for a in ARMS for sid, status in old.SMOKE_EXPECT.items()}
            and rec['public_smoke_lock_sha256'] == digest(SMOKE / old.LOCK)
            and 0 < rec['committed_additions'] <= 4 and rec['max_commit_wall_s'] < executor.WALL,
            'Engineering preflight differs or did not complete cleanly')
    return {'summary_sha256': digest(PRECHECK), 'contract_sha256': rec['contract_sha256']}


def preflight(exp):
    if PRECHECK.is_file():
        return _preflight_evidence(exp)
    require(not (RUN / 'generation_registration.json').exists() and not os.path.lexists(DATA),
            'Engineering preflight must precede any fresh sample')
    host = _host_resources(MAX_PARALLEL)
    generation.preflight()
    require(digest(old.SMOKE_MANIFEST) == old.SMOKE_MANIFEST_SHA, 'Public engineering fixtures changed')
    manifest = load(old.SMOKE_MANIFEST)
    require(set(manifest['roster']) == set(old.SMOKE_EXPECT), 'Public engineering fixtures are not the registered ones')
    scenes = [{'opaque_id': sid, 'index': i, **{k: manifest['scenes'][sid][k] for k in ('n', 'baseline_km')}}
              for i, sid in enumerate(manifest['roster'])]
    reg = _base_registration('append_public_engineering_smoke_v1', exp, scenes)
    receipts, shared = _publish_predictions(SMOKE, reg, manifest, data=pilot.source_runner.DATA,
                                           public=pilot.source_runner.PUBLIC, parallel=1)
    states = {f'{a}/{sid}': term['status'] for a, rows in receipts.items() for sid, (term, _) in rows.items()}
    admitted = next(sid for sid, status in old.SMOKE_EXPECT.items() if status == 'candidate')
    pt = receipts['M'][admitted][1]['prediction']['diagnostics']['candidate_append']
    require(all(shared.values()) and states == {f'{a}/{sid}': status for a in ARMS for sid, status in old.SMOKE_EXPECT.items()}
            and pt['state'] == 'complete' and pt['committed'], 'Smoke did not exercise a completed append and a refusal')
    timings = {f'{a}/{sid}': t['verified_commit_wall_s'] for a, rows in receipts.items() for sid, (t, _) in rows.items()}
    SAVE(PRECHECK, {'contract_sha256': pilot.digest_value(exp), 'catalog_count': KNOWN,
                    'truth_opened': False, 'fresh_roster_drawn': False, 'worker_terminals': states,
                    'public_smoke_lock_sha256': digest(SMOKE / old.LOCK), 'host': host,
                    'committed_additions': len(pt['committed']), 'append_s': pt['elapsed_s'],
                    'commit_wall_s': timings, 'max_commit_wall_s': max(timings.values()),
                    'max_worker_peak_rss_kib': max(r['resources']['worker_peak_rss_kib']
                                                  for rows in receipts.values() for _, r in rows.values())})
    print('M_ENGINEERING_PREFLIGHT_PASSED', digest(PRECHECK), flush=True)
    return _preflight_evidence(exp)


def _presampling(exp):
    return {'batch_id': ID, 'screen_name': SCREEN, 'environment_python': PY,
            'protocol_sha256': exp['protocol_sha256'], 'execution_contract': exp,
            'engineering_preflight': _preflight_evidence(exp), 'known_exclusion_families': KNOWN,
            'planned_terminal_rows': len(SLOTS) * len(ARMS), 'formal_results_modified': False,
            'declared_role': 'same_generator_independent_synthetic_development_only'}


def _registration(exp):
    require(load(PRESAMPLING) == _presampling(exp), 'Presampling registration changed')
    reg_path, receipt_path = RUN / 'generation_registration.json', RUN / 'generation_receipt.json'
    reg, receipt = load(reg_path), load(receipt_path)
    generation._check_receipt(receipt, ID, KNOWN)
    require(reg['contract'] == generation.contract() and reg['experiment_contract'] == exp
            and reg['engineering_preflight_sha256'] == _preflight_evidence(exp)
            and receipt['registration_sha256'] == digest(reg_path)
            and receipt['data_path'] == DATA.relative_to(ROOT).as_posix()
            and receipt['anonymous_root'] == PUBLIC.relative_to(ROOT).as_posix(), 'New generation commitments differ')
    roster, manifest = DATA / 'public_roster.json', DATA / 'anonymous_manifest.json'
    require(digest(roster) == receipt['public_roster_sha256'] and digest(manifest) == receipt['anonymous_manifest_sha256'],
            'Public commitments changed')
    scenes = load(roster)
    require(all(set(r) == {'opaque_id', 'n', 'index', 'baseline_km'} for r in scenes)
            and [tuple(r[k] for k in ('n', 'index', 'baseline_km')) for r in scenes] == list(SLOTS), 'Design roster differs')
    base = _base_registration(ID, exp, scenes)
    require(len(set(base['roster'])) == len(SLOTS) and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in base['roster'])
            and PUBLIC.resolve() == PUBLIC and {p.name for p in PUBLIC.iterdir()} == set(base['roster']), 'Wrong public roster')
    return {**base, 'generation_receipt_sha256': digest(receipt_path), 'generation_registration_sha256': digest(reg_path),
            'generation_qa_sha256': receipt['generation_qa_sha256'], 'public_manifest_sha256': digest(manifest),
            'public_roster_sha256': digest(roster), 'presampling_sha256': digest(PRESAMPLING)}


def verify_predictions(exp):
    reg, lock = load(REG), load(PRED / old.LOCK)
    order = layout(reg['scenes'])
    require(reg == _registration(exp) and [json.loads(line) for line in (PRED / old.ORDER).read_text().splitlines()] == order
            and all({p.name for p in (PRED / a).iterdir()} == set(reg['roster']) for a in ARMS)
            and {p.name for p in (PRED / 'checkpoints').iterdir()} == {f'{i:03}.json' for i in range(1, len(order) + 1)},
            'Prediction roster or schedule differs')
    with _prediction_scope(PRED, DATA, PUBLIC):
        manifest = executor._manifest(reg)
        reusable._setup(PRED, reg, manifest)
        expected = reusable._lock_value(PRED, reg, order, lock['shared_tracking_sha256'])
        require(lock == {**expected, 'kind': LOCK_KIND}, 'Prediction lock differs')
        receipts = reusable._read_receipts(PRED, reg, manifest, replay_public_worker=True)
    require(lock['shared_tracking_sha256'] == shared_receipts(receipts, reg['roster']), 'Shared receipt lock differs')
    print(f'M_PREDICTIONS_VERIFIED families={len(SLOTS)} tasks={len(order)}; truth not opened', flush=True)
    return reg, lock, receipts


def predict(exp):
    precheck = _preflight_evidence(exp)
    require(load(PRESAMPLING) == _presampling(exp), 'Register only after the engineering gate')
    if (PRED / old.LOCK).exists():
        verify_predictions(exp)
        return
    _host_resources(MAX_PARALLEL)
    generation.generate(exp, precheck)
    reg = _registration(exp)
    SAVE(REG, reg)
    with _prediction_scope(PRED, DATA, PUBLIC):
        manifest = executor._manifest(reg)
    _publish_predictions(PRED, reg, manifest, data=DATA, public=PUBLIC, parallel=MAX_PARALLEL)
    print('M_PREDICTIONS_LOCKED', digest(PRED / old.LOCK), flush=True)


def _score_phase(exp, phase):
    import v4_static_pose_append_scoring_20261126 as scoring
    from dualstar.io.v4_reader import read_public_sequence
    import run_v4_fresh_dev_arms_scoring_20261123 as metrics

    reg, lock, receipts = verify_predictions(exp)
    lock_path = PRED / old.LOCK
    signature = {'registration_sha256': digest(REG), 'prediction_lock_sha256': digest(lock_path),
                 'generation_receipt_sha256': reg['generation_receipt_sha256'], 'roster': reg['roster'],
                 'allowed_scope': 'this_verified_new_synthetic_development_batch_only', 'truth_files': 2*len(SLOTS),
                 'formal_truth_permitted': False, 'confirmation_authorized': False}
    auth = RUN / 'score_authorization.json'
    if phase == 'initial':
        SAVE(auth, signature)
    require(load(auth) == signature, 'M scoring authorization differs')
    qa_path, truth_root = DATA / 'private/generation_qa.json', DATA / 'payload/private_truth'
    require(digest(qa_path) == reg['generation_qa_sha256'], 'New generation QA changed')
    qa = load(qa_path)
    files = qa['payload_files']
    expected = {f'private_truth/{sid}/{a}_truth.npz' for sid in reg['roster'] for a in ('A', 'B')}
    require(qa['registration_sha256'] == reg['generation_registration_sha256'] and truth_root.resolve() == truth_root
            and {p.name for p in truth_root.iterdir()} == set(reg['roster'])
            and {k for k in files if k.startswith('private_truth/')} == expected, 'Scoring label roster differs')
    work, contacts = RUN / 'score_checkpoints'/phase, RUN / 'label_access'/phase
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    contacts.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = {a: [] for a in ARMS}
    with generation.gen._bind(metrics.runner, DATA=DATA):
        for i, scene in enumerate(reg['scenes'], 1):
            sid = scene['opaque_id']
            folder = truth_root / sid
            require(digest(lock_path) == signature['prediction_lock_sha256'] and folder.resolve() == folder
                    and {p.name for p in folder.iterdir()} == {'A_truth.npz', 'B_truth.npz'}, 'Scoring inputs changed')
            binding = {'opaque_id': sid, 'ordinal': i, 'phase': phase, 'authorization_sha256': digest(auth),
                       'truth_sha256': {a: files[f'private_truth/{sid}/{a}_truth.npz'] for a in ('A', 'B')}}
            contact, checkpoint = contacts / f'{i:03}.json', work / f'{i:03}.json'
            SAVE(contact, binding)
            key = {**binding, 'contact_sha256': digest(contact), 'prediction_lock_sha256': signature['prediction_lock_sha256']}
            if checkpoint.exists():
                previous = load(checkpoint)
                require(previous['key'] == key, 'Existing score checkpoint differs')
                score_rows = previous['rows']
            else:
                sequence = read_public_sequence(PUBLIC, sid)
                truth = metrics._read_truth(sid, scene['n'], sequence, files)
                score_rows = {a: scoring.scored_row(scene, *receipts[a][sid], sequence, reg['jobs'][a], truth) for a in ARMS}
                SAVE(checkpoint, {'key': key, 'rows': score_rows})
            for a in ARMS:
                rows[a].append(score_rows[a])
    require(digest(lock_path) == signature['prediction_lock_sha256'], 'Predictions changed during scoring')
    expected_contacts = {f'{i:03}.json' for i in range(1, len(SLOTS)+1)}
    hashes = {p.name: digest(p) for p in contacts.iterdir() if p.suffix == '.json'}
    require(set(hashes) == expected_contacts, 'Label contact count differs')
    arms, paired = scoring.reduce_scores(rows, lock['shared_tracking_sha256'], reg['scoring'])
    report = {**signature, 'authorization_sha256': digest(auth), 'arms': arms, 'paired': paired, 'rows': rows,
              'formal_results_modified': False, 'output_policy': 'candidate_only', 'confirmation_risk': None}
    return report, hashes


def score(exp, phase):
    evaluation, seal, replay, summary = (RUN / x for x in ('evaluation.json', 'evaluation_lock.json',
                                                           'evaluation_replay.json', 'summary.json'))
    if phase == 'replay':
        require(seal.is_file(), 'Initial score lock is required')
    result, contacts = _score_phase(exp, phase)
    if phase == 'initial':
        SAVE(evaluation, result)
        SAVE(seal, {'evaluation_sha256': digest(evaluation), 'first_pass_contacts': contacts,
                    'prediction_lock_sha256': result['prediction_lock_sha256'],
                    'authorization_sha256': result['authorization_sha256']})
        print('M_SCORE_LOCKED', digest(evaluation), flush=True)
    else:
        original_contacts = {p.name: digest(p) for p in (RUN / 'label_access/initial').iterdir() if p.suffix == '.json'}
        require(load(seal) == {'evaluation_sha256': digest(evaluation), 'first_pass_contacts': original_contacts,
                               'prediction_lock_sha256': result['prediction_lock_sha256'],
                               'authorization_sha256': result['authorization_sha256']}
                and result == load(evaluation), 'Independent score pass did not reproduce the frozen results')
        SAVE(replay, {'byte_bound_evaluation_sha256': digest(evaluation), 'evaluation_lock_sha256': digest(seal),
                      'prediction_lock_sha256': result['prediction_lock_sha256'], 'replay_contacts': contacts,
                      'paired_runs_verified': len(ARMS) * len(SLOTS), 'replayed_equal': True})
        SAVE(summary, {k: v for k, v in result.items() if k != 'rows'} |
             {'evaluation_sha256': digest(evaluation), 'evaluation_replay_sha256': digest(replay)})
        print('M_SCORE_REPLAY_VERIFIED', result['paired']['decision'], digest(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'predict', 'verify-predictions', 'score', 'verify'))
    step = parser.parse_args().step
    screen = os.environ.get('STY', '').partition('.')[2]
    require(sys.executable == PY and (step in ('contract', 'register', 'verify-predictions') or
            screen == (PRE_SCREEN if step == 'preflight' else SCREEN)), 'Use the registered screen and shuangxing environment')
    exp = execution_contract()
    if step == 'contract':
        print('M_CONTRACT', pilot.digest_value(exp), flush=True)
    elif step == 'register':
        require(PRESAMPLING.exists() or (not os.path.lexists(DATA) and not (RUN / 'generation_registration.json').exists()),
                'Registration must precede generation')
        SAVE(PRESAMPLING, _presampling(exp))
        print('M_PRESAMPLING_REGISTERED', digest(PRESAMPLING), flush=True)
    elif step == 'verify-predictions':
        verify_predictions(exp)
    else:
        RUN.mkdir(mode=0o700, exist_ok=True)
        with (RUN / 'execution.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if step == 'preflight':
                preflight(exp)
            elif step == 'predict':
                predict(exp)
            else:
                score(exp, 'initial' if step == 'score' else 'replay')


if __name__ == '__main__':
    os.umask(0o077)
    main()
