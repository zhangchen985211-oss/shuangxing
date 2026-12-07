"""Freeze a fresh C/S/U/SU batch and replay its strictly scoped paired scores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

import run_v4_static_pose_expand_20261126 as prev
from v4_candidate_artifacts import digest, load, require


gen, cu, ROOT, PY = prev.gen, prev.cu, prev.ROOT, prev.PY
ID = '20261126_v4_static_pose_factorial_v1'
SCREEN = 'shuangxing_v4_static_pose_factorial_20261126'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
PROTOCOL = 'docs/审查附件/v4候选扩展与统一重拟合四臂开发预登记_v1.0.md'
APP = 'scripts/run_v4_static_pose_factorial_20261126.py'
LAUNCHER = 'scripts/run_v4_static_pose_factorial_screen_20261126.sh'
WORKER = 'scripts/v4_static_pose_factorial_worker_20261126.py'
UNIFORM = 'dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py'
TEST = 'dualstar_assoc/tests/test_v4_static_pose_factorial_trial.py'
NAMESPACE = 'shuangxing/v4/fresh-dev/static-pose-factorial/v1'
KNOWN = 236
PARALLEL = 4
SLOTS = prev.SLOTS
ARMS = ('C', 'S', 'U', 'SU')
SCHEDULE = (('C', 'S', 'SU', 'U'), ('S', 'U', 'C', 'SU'), ('U', 'SU', 'S', 'C'), ('SU', 'C', 'U', 'S'))
COMPARISONS = (('C', 'S'), ('C', 'U'), ('C', 'SU'), ('S', 'SU'), ('U', 'SU'))
PREV_META = Path('/cs_expansion_provenance')
PREV_RECEIPT = 'cs_expansion_generation_receipt.json'
PREV_PINS = {
    'generation_registration.json': '4c5923b4d8700f494891cdf66315d27730f29e8c87f1584e280ba9dba38dbf9c',
    'generation_receipt.json': '8e59660a62f1f752365d5f563bd62820bf16b60ec268a007d55b31c7622ec630',
    'summary.json': '9dfae8a448237df80dca44c30f55333c7b687bfd7095e2f8a998b2d8348ca23a',
    'evaluation_replay.json': '15dc69f1b72924e71369bdd2705da148d3cac5ab135c870cf968681018caa050',
}


def contract():
    parent = prev.contract()
    del parent['first_arms_in_slot_order']
    return {**parent, 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [list(SCHEDULE[i % 4]) for _, i, _ in SLOTS]}


def _previous():
    blobs = {name: cu.catalog_audit.pinned(prev.RUN / name, expected) for name, expected in PREV_PINS.items()}
    reg, receipt, summary, replay = (json.loads(blobs[name]) for name in PREV_PINS)
    require(reg['contract'] == prev.contract() and receipt['status'] == cu.STATUS and receipt['families'] == 32
            and receipt['registration_sha256'] == PREV_PINS['generation_registration.json']
            and receipt['dedup']['known_families'] == 204 and receipt['dedup']['no_replacement'] is True
            and summary['paired']['decision'] == 'PASS_INDEPENDENT_DEVELOPMENT_FIXED_S'
            and summary['evaluation_replay_sha256'] == PREV_PINS['evaluation_replay.json']
            and replay['replayed_equal'] is True and replay['paired_runs_verified'] == 64,
            'Missing verified C/S independent development eligibility')
    return blobs, reg


def _known(design):
    from v4_1_batch import Catalog, COORDINATES

    known = prev._known(design)
    receipt = json.loads(cu.catalog_audit.pinned(cu.FROZEN / PREV_RECEIPT, PREV_PINS['generation_receipt.json']))
    cu._require_private_mount(PREV_META, gen.CU_META_FILES, 'Expansion provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(PREV_META, receipt)
    require(lineage['batch_id'] == receipt['batch_id'] == prev.ID and lineage['namespace'] == prev.NAMESPACE
            and lineage['coordinates'] == COORDINATES
            and receipt['registration_sha256'] == PREV_PINS['generation_registration.json'],
            'Expansion lineage mismatch')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    with gen._bind(cu, BATCH=prev.ID, SLOTS=prev.SLOTS, NAMESPACE=prev.NAMESPACE):
        checks = cu._check_plan(known, rows, id_seed)
    require(len(known.rows) == 204 and len(rows) == 32 and checks == lineage['checks'] == receipt['dedup'],
            'Expansion exclusion replay differs')
    return Catalog(known.rows + rows, known.reserved_ids | {r['opaque_id'] for r in rows},
                   (*known.seeds, id_seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)),
                   known.forbidden_root_values, {})


def _inputs(screen, *, experiment, preflight):
    from importlib.metadata import version

    blobs, parent = _previous()
    sources = {name: cu.catalog_audit.pinned(prev.RUN / 'generation_snapshot' / name, expected)
               for name, expected in parent['frozen_sha256'].items()}
    sources.update({PREV_RECEIPT: blobs['generation_receipt.json'], APP: (ROOT / APP).read_bytes(),
                    'csu_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes()})
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
           'frozen_sha256': {name: sha256(content).hexdigest() for name, content in sources.items()},
           'prior_expansion_sha256': PREV_PINS, 'known_exclusion_families': KNOWN,
           'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
           'worker_timeouts_s': parent['worker_timeouts_s']}
    if experiment is not None:
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    args = prev._command(snapshot, mode, stage)
    if mode != 'smoke':
        mounts = ['--dir', str(PREV_META)]
        for name in gen.CU_META_FILES:
            path = prev.DATA / 'private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                    'Invalid expansion provenance source')
            mounts.extend(('--ro-bind', str(path), str(PREV_META / name)))
        index = args.index('--remount-ro')
        args[index:index] = mounts
    return args


def _generation_scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC, PROTOCOL=PROTOCOL,
                     APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract, _known=_known,
                     _bound_inputs=_inputs, _command=_command)


def layout(scenes):
    tasks = ((row['opaque_id'], a) for row in scenes for a in SCHEDULE[row['index'] % 4])
    return [{'ordinal': i, 'opaque_id': sid, 'arm': a} for i, (sid, a) in enumerate(tasks, 1)]


def compare(rows, shared, gate, score):
    result = {}
    for a, b in COMPARISONS:
        paired = score.compare({'C': rows[a], 'S': rows[b]}, shared, gate=gate)
        coverage = paired.pop('true_mapping_in_pool')
        paired.pop('decision')
        result[f'{a}_to_{b}'] = {**paired, 'true_mapping_in_pool': {a: coverage['C'], b: coverage['S']}}
    return {'contrasts': result, 'decision': 'PASS_COMBINED_DEVELOPMENT_ONLY'
            if all(not result[f'{a}_to_SU']['stop_reasons'] for a in ('C', 'S', 'U')) else 'STOP_COMBINED_VARIANT'}


def _run(step):
    import run_v4_static_pose_dev_20261126 as pred
    import score_v4_static_pose_dev_20261126 as score
    import v4_static_pose_factorial_worker_20261126 as worker

    require(sys.executable == PY and (step in ('contract', 'verify-predictions')
            or os.environ.get('STY', '').partition('.')[2] == SCREEN), 'Use the registered screen and environment')
    reusable = pred.reusable
    app = (*pred.APP, WORKER, UNIFORM)
    sources = (*pred.SOURCES, prev.APP, prev.PROTOCOL, prev.LAUNCHER, WORKER, UNIFORM, PROTOCOL, APP, LAUNCHER, TEST)
    score_paths = {'AUTH': 'score_authorization.json', 'EVAL': 'evaluation.json', 'EVAL_LOCK': 'evaluation_lock.json',
                   'REPLAY': 'evaluation_replay.json', 'SUMMARY': 'summary.json'}

    def execution_contract():
        _, prior = _previous()
        frozen = prior['experiment_contract']
        current = {name: digest(ROOT / name) for name in sources}
        require(all(current[name] == expected for name, expected in frozen['source_sha256'].items()),
                'Frozen C/S sources changed')
        require(digest(pred.BASE) == pred.BASE_SHA, 'Frozen C/U registration changed')
        old_u = load(pred.BASE)
        jobs = {a: worker.job_config(a) for a in ARMS}
        require({a: jobs[a] for a in ('C', 'S')} == frozen['jobs'] and jobs['U'] == old_u['jobs']['U']
                and current[UNIFORM] == old_u['source_sha256'][UNIFORM]
                and all({**j, 'arm': 'C', 'solver': jobs['C']['solver']} == jobs['C'] for j in jobs.values()),
                'Single-factor jobs or common F0 changed')
        require(all(jobs['SU']['solver'][k] == v for k, v in jobs['S']['solver'].items() if k != 'method')
                and all(jobs['SU']['solver'][k] == v for k, v in jobs['U']['solver'].items()
                        if k not in ('method', 'baseline_method'))
                and jobs['SU']['solver']['baseline_method'] == jobs['S']['solver']['method'], 'SU changed frozen factors')
        runtime = reusable.executor._runtime()
        resources = {'wall_s': reusable.executor.WALL, 'outer_s': reusable.executor.OUTER,
                     'memory_bytes': reusable.executor.MEMORY, 'file_bytes': reusable.executor.FILE_BYTES, 'threads': 1}
        require(runtime == frozen['runtime'] == old_u['runtime'] and resources == frozen['resources']
                and all(old_u[k] == v for k, v in resources.items()), 'Resources or environment changed')
        return {'batch_id': ID, 'families': len(SLOTS), 'generation_contract': contract(), 'protocol_sha256': current[PROTOCOL],
                'source_sha256': current, 'prior_expansion_sha256': PREV_PINS, 'prior_cu_registration_sha256': pred.BASE_SHA,
                'runtime': runtime, 'resources': resources, 'jobs': jobs, 'arms': {a: jobs[a]['solver'] for a in ARMS},
                'max_parallel_families': PARALLEL, 'scoring': {**frozen['scoring'],
                  'denominator': 'all_32_registered_families', 'contrasts': [list(pair) for pair in COMPARISONS],
                  'combination_gate_references': ['C', 'S', 'U']}}

    def shared_receipts(receipts, roster):
        shared = {}
        for sid in roster:
            checks = [result for a in ARMS for _, result in (receipts[a][sid],) if result is not None]
            require(not checks or all((r['tracking'], r['admission']) == (checks[0]['tracking'], checks[0]['admission'])
                                      for r in checks), f'Four-arm tracking or admission differs: {sid}')
            shared[sid] = reusable.pilot.digest_value(checks[0]['tracking']) if len(checks) == len(ARMS) else None
            ps = {a: r['prediction'] if r else None for a in ARMS for _, r in (receipts[a][sid],)}
            pred._shortlist_receipt(ps['C'], ps['S'])
            for baseline, variant in (('C', 'U'), ('S', 'SU')):
                b, v = ps[baseline], ps[variant]
                if v is None:
                    continue
                d = v['diagnostics']
                refit = d['uniform_refit']
                local = {'input_hash': v['input_hash'], 'diagnostics': {
                         'ranked_beam': d['ranked_beam'], 'candidates': refit['baseline_candidates']}}
                reusable.pilot._uniform_receipt(v, local, 'U')
                if b is not None and not b['diagnostics']['timed_out'] and refit['state'] != 'baseline_timeout':
                    reusable.pilot._uniform_receipt(v, b, 'U')
                    require(d['ranked_beam'] == b['diagnostics']['ranked_beam']
                            and refit['baseline_candidates'] == b['diagnostics']['candidates']
                            and d.get('static_pose') == b['diagnostics'].get('static_pose'),
                            f'{baseline}/{variant} changed shortlist, proposals, or baseline fits')
        return shared

    def public_run(run, reg, manifest, *, data, public, replay):
        order = layout(reg['scenes'])
        with pred._scope(run, data, public), pred._public(run, data, public):
            if not run.is_dir():
                reusable._snapshot(run, reg, manifest)
            reusable._setup(run, reg, manifest)
            (run / 'checkpoints').mkdir(exist_ok=True)

            def family(tasks):
                for task in tasks:
                    reusable._recover_task(run, reg, manifest, task)

            groups = [order[i:i + len(ARMS)] for i in range(0, len(order), len(ARMS))]
            if run == pred.SMOKE:
                for tasks in groups:
                    family(tasks)
            else:
                # Predicted workers each have a 2 GiB cap, plus 6 GiB host reserve.
                available = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines()
                                     if row.startswith('MemAvailable:'))) * 1024
                require(available >= (2 * PARALLEL + 6) * 2**30 and len(os.sched_getaffinity(0)) >= PARALLEL,
                        'Insufficient resources for registered four-family concurrency; resume without resampling')
                with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
                    list(pool.map(family, groups))
            receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=replay)
            shared = shared_receipts(receipts, reg['roster'])
            reusable.pilot._publish_order(run, order)
            lock = reusable._lock_value(run, reg, order, shared)
            pred.save(run / pred.LOCK, {**lock, 'kind': 'fresh_dev_csu_public_predictions_v1'})
        return receipts, shared

    def registration():
        exp = execution_contract()
        reg = load(RUN / 'generation_registration.json')
        receipt = load(RUN / 'generation_receipt.json')
        require(reg['contract'] == contract() and reg['experiment_contract'] == exp
                and reg['engineering_preflight_sha256'] == pred._preflight_evidence(exp)
                and receipt['status'] == cu.STATUS and receipt['registration_sha256'] == digest(RUN / 'generation_registration.json')
                and receipt['batch_id'] == ID and receipt['families'] == len(SLOTS)
                and receipt['frames'] == 2 * len(SLOTS) * len(cu.TIMES) and receipt['dedup']['known_families'] == KNOWN
                and receipt['dedup']['no_replacement'] is True and receipt['unknown_history_excluded'] is False
                and receipt['data_path'] == DATA.relative_to(ROOT).as_posix()
                and receipt['anonymous_root'] == PUBLIC.relative_to(ROOT).as_posix()
                and receipt['formal_payload_scores_or_key_mounted'] is False and all(receipt[k] is False for k in cu.FLAGS),
                'Generation commitments differ')
        roster_file, manifest = DATA / 'public_roster.json', DATA / 'anonymous_manifest.json'
        require(digest(roster_file) == receipt['public_roster_sha256']
                and digest(manifest) == receipt['anonymous_manifest_sha256'], 'Public commitments differ')
        scenes = load(roster_file)
        require(all(set(r) == {'opaque_id', 'n', 'index', 'baseline_km'} for r in scenes)
                and [tuple(r[k] for k in ('n', 'index', 'baseline_km')) for r in scenes] == list(SLOTS), 'Design roster differs')
        out = pred._registration_base(ID, exp, scenes)
        require(len(set(out['roster'])) == len(SLOTS) and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in out['roster'])
                and PUBLIC.resolve() == PUBLIC and {p.name for p in PUBLIC.iterdir()} == set(out['roster'])
                and [[r['arm'] for r in layout(scenes)[i:i+len(ARMS)]] for i in range(0, len(SLOTS)*len(ARMS), len(ARMS))]
                == reg['contract']['arms_in_slot_order'], 'Public roster or arm order differs')
        return {**out, 'generation_receipt_sha256': digest(RUN / 'generation_receipt.json'),
                'generation_registration_sha256': digest(RUN / 'generation_registration.json'),
                'generation_qa_sha256': receipt['generation_qa_sha256'], 'public_manifest_sha256': digest(manifest),
                'public_roster_sha256': digest(roster_file)}

    def verify_predictions():
        reg = load(pred.REG)
        require(reg == registration(), 'Prediction registration changed')
        path = pred.RUN
        lock = load(path / pred.LOCK)
        order = layout(reg['scenes'])
        require([json.loads(line) for line in (path / pred.ORDER).read_text().splitlines()] == order
                and all({p.name for p in (path / a).iterdir()} == set(reg['roster']) for a in ARMS)
                and {p.name for p in (path / 'checkpoints').iterdir()} == {f'{i:03}.json' for i in range(1, len(order) + 1)},
                'Incomplete four-arm terminal/checkpoint roster')
        with pred._scope(path, DATA, PUBLIC), pred._public(path, DATA, PUBLIC):
            manifest = reusable.executor._manifest(reg)
            reusable._setup(path, reg, manifest)
            expected = reusable._lock_value(path, reg, order, lock['shared_tracking_sha256'])
            require(lock == {**expected, 'kind': 'fresh_dev_csu_public_predictions_v1'}, 'Prediction lock differs')
            receipts = reusable._read_receipts(path, reg, manifest, replay_public_worker=True)
        require(lock['shared_tracking_sha256'] == shared_receipts(receipts, reg['roster']), 'Shared receipt lock differs')
        print(f'FOUR_ARM_PREDICTIONS_REPLAY_VERIFIED families={len(SLOTS)} tasks={len(order)}; truth not opened', flush=True)
        return reg, lock, receipts

    def evaluate(phase):
        reg, lock, receipts = verify_predictions()
        lock_path = pred.RUN / pred.LOCK
        signature = {'registration_sha256': digest(pred.REG), 'prediction_lock_sha256': digest(lock_path),
                     'generation_receipt_sha256': reg['generation_receipt_sha256'], 'roster': reg['roster'],
                     'allowed_scope': 'verified_new_synthetic_factorial_batch_only', 'truth_files': 2 * len(SLOTS),
                     'formal_truth_permitted': False, 'confirmation_authorized': False}
        if phase == 'initial':
            pred.save(score.AUTH, signature)
        require(load(score.AUTH) == signature, 'Four-arm scoring authorization differs')
        qa_file, truth_root = DATA / 'private/generation_qa.json', DATA / 'payload/private_truth'
        require(digest(qa_file) == reg['generation_qa_sha256'], 'Generation QA changed')
        qa = load(qa_file)
        files = qa['payload_files']
        expected = {f'private_truth/{sid}/{a}_truth.npz' for sid in reg['roster'] for a in ('A', 'B')}
        require(qa['registration_sha256'] == reg['generation_registration_sha256'] and truth_root.resolve() == truth_root
                and {p.name for p in truth_root.iterdir()} == set(reg['roster'])
                and {name for name in files if name.startswith('private_truth/')} == expected, 'Truth roster differs')
        contact = RUN / 'label_access' / phase
        contact.mkdir(mode=0o700, parents=True, exist_ok=True)
        rows = {a: [] for a in ARMS}
        with gen._bind(score.metrics.runner, DATA=DATA):
            for i, scene in enumerate(reg['scenes'], 1):
                sid = scene['opaque_id']
                folder = truth_root / sid
                require(digest(lock_path) == signature['prediction_lock_sha256'] and folder.resolve() == folder
                        and {p.name for p in folder.iterdir()} == {'A_truth.npz', 'B_truth.npz'}, 'Scoring inputs changed')
                pred.save(contact / f'{i:03}.json', {'opaque_id': sid, 'ordinal': i, 'phase': phase,
                          'authorization_sha256': digest(score.AUTH),
                          'truth_sha256': {a: files[f'private_truth/{sid}/{a}_truth.npz'] for a in ('A', 'B')}})
                seq = score.read_public_sequence(PUBLIC, sid)
                truth = score.metrics._read_truth(sid, scene['n'], seq, files)
                for a in ARMS:
                    t, r = receipts[a][sid]
                    row = score._row(scene, t, r, seq, reg['jobs'][a], truth)
                    pp = (r.get('prediction') or {}) if r else {}
                    additional = pp.get('diagnostics', {}).get('uniform_refit', {})
                    row['extra_refinement_errors'] = additional.get('extra_refinement_errors', 0)
                    row['refinement_errors'] = (row['refinement_errors'] or 0) + row['extra_refinement_errors']
                    rows[a].append(row)
        require(digest(lock_path) == signature['prediction_lock_sha256'], 'Prediction lock changed during scoring')
        contacts = {p.name: digest(p) for p in contact.iterdir()}
        require(set(contacts) == {f'{i:03}.json' for i in range(1, len(SLOTS) + 1)}, 'Wrong label-contact roster')
        paired = compare(rows, lock['shared_tracking_sha256'], reg['scoring'], score)
        table = {a: score._table(rows[a]) for a in ARMS}
        require(all(t['families'] == len(SLOTS) and all(v['families'] == 8 for v in t['design_cells'].values())
                    for t in table.values()) and all(
            table[b]['scene_exact'] - table[a]['scene_exact'] == paired['contrasts'][f'{a}_to_{b}']['net_exact_gain']
            and table[b]['edges']['FP'] - table[a]['edges']['FP'] == paired['contrasts'][f'{a}_to_{b}']['fp_difference']
            for a, b in COMPARISONS), 'Contrasts differ from aggregate counts')
        return {**signature, 'authorization_sha256': digest(score.AUTH), 'rows': rows, 'arms': table, 'paired': paired,
                'formal_results_modified': False, 'output_policy': 'candidate_only', 'confirmation_risk': None}, contacts

    def verify_score():
        lock = load(score.EVAL_LOCK)
        initial = RUN / 'label_access/initial'
        require(lock == {'evaluation_sha256': digest(score.EVAL), 'authorization_sha256': digest(score.AUTH),
                         'prediction_lock_sha256': digest(pred.RUN / pred.LOCK),
                         'first_pass_contacts': {p.name: digest(p) for p in initial.iterdir()}}, 'Score lock changed')
        report, contacts = evaluate('replay')
        require(report == load(score.EVAL), 'Independent score process did not reproduce all four arms')
        pred.save(score.REPLAY, {'byte_bound_evaluation_sha256': digest(score.EVAL), 'evaluation_lock_sha256': digest(score.EVAL_LOCK),
                                 'prediction_lock_sha256': digest(pred.RUN / pred.LOCK), 'replay_contacts': contacts,
                                 'paired_runs_verified': len(ARMS) * len(SLOTS), 'replayed_equal': True})
        pred.save(score.SUMMARY, {k: v for k, v in report.items() if k != 'rows'}
                  | {'evaluation_sha256': digest(score.EVAL), 'evaluation_replay_sha256': digest(score.REPLAY)})
        print('FOUR_ARM_SCORE_REPLAY_VERIFIED', report['paired']['decision'], digest(score.SUMMARY), flush=True)

    if step == 'contract':
        print('FOUR_ARM_CONTRACT', reusable.pilot.digest_value(execution_contract()), flush=True)
        return
    with _generation_scope(), gen._bind(pred, ID=ID, SCREEN=SCREEN, DATA=DATA, PUBLIC=PUBLIC, ARMS=ARMS, N=len(SLOTS),
                      APP=app, WORKER=WORKER, RUN=RUN/'predictions', SMOKE=RUN/'engineering_smoke',
                      REG=RUN/'prediction_registration.json', PRECHECK=RUN/'engineering_preflight.json',
                      _execute=public_run, execution_contract=execution_contract), gen._bind(
                      score, RUN=RUN, DATA=DATA, PUBLIC=PUBLIC, ARMS=ARMS, _evaluate=evaluate,
                      **{k: RUN / file for k, file in score_paths.items()}):
        if step == 'predict':
            RUN.mkdir(mode=0o700, exist_ok=True)
            with (RUN / 'execution.lock').open('a') as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if (pred.RUN / pred.LOCK).is_file():
                    return verify_predictions()
                exp = execution_contract()
                precheck = pred.preflight(exp)
                gen.generate(exp, precheck)
                reg = registration()
                pred.save(pred.REG, reg)
                with pred._public(pred.RUN, DATA, PUBLIC):
                    manifest = reusable.executor._manifest(reg)
                public_run(pred.RUN, reg, manifest, data=DATA, public=PUBLIC, replay=False)
                print('FOUR_ARM_PREDICTIONS_LOCKED', digest(pred.RUN / pred.LOCK), flush=True)
        elif step == 'verify-predictions':
            verify_predictions()
        elif step == 'score':
            score.score()
        else:
            verify_score()


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in ('catalog', 'smoke', 'generate', 'verify'):
        with _generation_scope():
            if sys.argv[2] == 'smoke':
                require(not PREV_META.exists() and not prev.PILOT_META.exists(), 'Smoke received historical provenance')
            gen._worker(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('step', choices=('contract', 'predict', 'verify-predictions', 'score', 'verify'))
        _run(parser.parse_args().step)
