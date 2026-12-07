"""Register, freeze and score the Stage A observation-only norm_r2 trace."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic

import run_v4_rank_fate_dev as fate
from dualstar.baselines import g0_v4_seed_trace as method
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from run_v4_1_sealed_batch import PYTHON, create, dump, sync_dir
from run_v4_pose_rerank_dev import LABEL_PINS, _same_control, labels_for, raw_view
from v4_1_select_chain import context
from v4_1_select_inputs import checked_file
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, namespace_ids
from v4_seed_trace_dev_worker import FILE_BYTES, MEMORY_BYTES

ID = '20261123_v4_seed_trace_dev_v1'
SCREEN = 'shuangxing_v4_seed_trace_dev_v1_20261123'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
LOCK = 'predictions_frozen.json'
EVAL = 'evaluation.json'
FATE_REG_SHA = '45f5d20ab78a9dfbb94cc59e4e758b081fe7a4b27dc5d95d93582beebf63ab2c'
FATE_LOCK_SHA = 'eac0fbefda3d31d25013f618fb5b5e7f8f7c0d0c299355ec94877dc28eba0e9f'
WORKER = 'scripts/v4_seed_trace_dev_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/baselines/g0_v4_seed_trace.py')
APP = (*fate.prior.APP_FILES, *EXTRA)
ART_SOURCES = (*EXTRA, 'scripts/v4_seed_trace_artificial.py', 'dualstar_assoc/tests/test_v4_seed_trace_dev.py',
               'dualstar_assoc/tests/test_v4_rank_cov.py', 'dualstar_assoc/tests/test_v4_candidate.py')
SOURCES = (*APP, *ART_SOURCES, 'scripts/run_v4_seed_trace_dev.py', 'scripts/run_v4_seed_trace_dev_screen.sh',
           'scripts/run_v4_pose_rerank_dev.py', 'dualstar_assoc/dualstar/baselines/g0_v4_pose_rerank.py',
           'dualstar_assoc/dualstar/baselines/g0_v4_rank_cov.py', 'docs/审查附件/v4固定候选位姿求解诊断规格草案_v0.2.md')
WALL_S = 65.
CFG = method.configuration()
OK = {'candidate', 'undetermined'}


def roster(cases):
    return [{'key': c.key, 'admitted': c.batch is not None, 'input_sha256': c.batch.input_hash if c.batch else None}
            for c in cases]


def registration(cases, accepted):
    prior = fate.require_registration()
    require(digest(fate.REG) == FATE_REG_SHA and digest(fate.RUN / fate.LOCK) == FATE_LOCK_SHA
            and CFG == prior['solver'] and sum(c.batch is not None for c in cases) == 9, 'Prior diagnosis or roster changed')
    sources = prior['source_sha256'] | {p: digest(ROOT / p) for p in SOURCES if p not in prior['source_sha256']}
    check_hashes(ROOT, sources)
    return {'id': ID, 'trace_version': method.VERSION, 'stage': 'A_fixed_candidate_observation_only',
            'prior_registration_sha256': FATE_REG_SHA, 'prior_exhaustive_rank_lock_sha256': FATE_LOCK_SHA,
            'artificial_acceptance_sha256': accepted, 'source_sha256': sources, 'solver': CFG,
            'admission': admission_configuration(), 'runtime': runtime_versions(), 'roster': roster(cases),
            'resources': {'threads': 1, 'solver_s': CFG['budget_s'], 'wall_s': WALL_S, 'address_space_bytes': MEMORY_BYTES,
                          'file_size_bytes': FILE_BYTES, 'scheduling': 'isolated_sequential_workers'},
            'parity': 'all_non_timing_prediction_fields_and_full_exhaustive_rank_costs',
            'label_receipts_after_lock_only': {fate.rel(p): h for p, h in LABEL_PINS.items()},
            'may_open_formal_inputs_raw_pixels_or_truth_archives': False, 'may_confirm_or_promote_to_formal': False}


def artifact_acceptance(path):
    rec = load(checked_file(path, 1 << 16))
    require(rec['status'] == 'ARTIFICIAL_SEED_TRACE_PARITY_PASSED' and rec['formal_or_development_inputs_read'] is False
            and rec['runtime'] == runtime_versions() and rec['screen'] == os.environ.get('STY')
            and rec['source_sha256'] == {p: digest(ROOT / p) for p in ART_SOURCES}, 'Artificial acceptance changed')
    return digest(path)


def require_registration(cases):
    reg = load(checked_file(REG, 2**20))
    require(reg == registration(cases, digest(checked_file(RUN / 'artificial.json', 1 << 16))), 'Registration drifted')
    check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})


def command(case, folder):
    argv = fate.prior._command(case.sid, folder)
    app = RUN / 'app'
    binds = {f'/app/{p}': str(app / p) for p in fate.prior.APP_FILES}
    for i, value in enumerate(argv[:-2]):
        if value == '--ro-bind' and argv[i + 2] in binds:
            argv[i + 1] = binds.pop(argv[i + 2])
    require(not binds and argv[-2] == f'/app/{fate.prior.WORKER}', 'Original worker mount layout changed')
    at = argv.index('--bind')
    argv[at:at] = [v for p in EXTRA for v in ('--ro-bind', str(app / p), f'/app/{p}')]
    argv[-2] = f'/app/{WORKER}'
    argv.insert(argv.index('/usr/bin/prlimit') + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return argv


def job_for(raw):
    return {'trace_version': method.VERSION, 'solver': CFG, 'admission': admission_configuration(), 'runtime': runtime_versions(),
            'tracking_sha256': json.loads(raw)['batch']['quality_flags']['tracking_result_sha256'],
            'raw_view_sha256': sha256(raw).hexdigest()}


def feasible(row):
    return row['J'] is not None and row['depth']['positive_depth']


def validate_trace(pred, traces):
    """Independently reconstruct the finite seed pool and every retained fit."""
    d = pred['diagnostics']
    metadata = d['mapping_seeds']
    candidates = {tuple(r['mapping_columns']): {k: v for k, v in r.items() if k != 'mapping_columns'} for r in d['candidates']}
    require(len(traces) == len(metadata), 'Trace omitted a started seed roster')
    counts = Counter()
    for i, (r, m) in enumerate(zip(traces, metadata, strict=True)):
        complete = i < d['mappings_completed']
        require(r['mapping_columns'] == m['mapping_columns'] and r['rank_J'] == m['rank_J'] and r['complete'] is complete,
                'Mapping trace order changed')
        seeds = r['seeds']
        require(len(seeds) <= m['seed_count'] and (not complete or len(seeds) == m['seed_count'])
                and [s['index'] for s in seeds] == list(range(len(seeds))), 'Seed roster changed')
        counts['seeds'] += len(seeds)
        ready = len(seeds) == m['seed_count']
        ordered = sorted((not feasible(s['initial']), s['initial']['J'], s['index'])
                         for s in seeds if ready and s['initial']['J'] is not None)
        places = {idx: place for place, (_, _, idx) in enumerate(ordered, 1)}
        require(all(s['pool_rank'] == places.get(s['index']) for s in seeds), 'Seed pool order changed')
        selected = sorted((s for s in seeds if s['refinement'] is not None), key=lambda x: x['refinement_rank'])
        require(all((s['refinement_rank'] is None) == (s['refinement'] is None) for s in seeds)
                and [s['refinement_rank'] for s in selected] == list(range(1, len(selected) + 1))
                and [s['index'] for s in selected] == [p[2] for p in ordered[:len(selected)]]
                and len(selected) <= CFG['refine_seeds']
                and (not complete or len(selected) == min(len(ordered), CFG['refine_seeds'])), 'Local optimizer used different seeds')
        fits = []
        for s in selected:
            a = s['refinement']
            state = a['state']
            counts['attempts'] += 1
            counts['residual_calls'] += a['residual_calls']
            require(type(a['residual_calls']) is int and a['residual_calls'] >= 0
                    and state in {'finished', 'numeric_error', 'deadline'}
                    and (state != 'deadline' or (not complete and s is selected[-1] and d['timed_out'])), 'Bad refinement terminal')
            if feasible(s['initial']):
                fits.append((s['initial'], s['index'], 'initial'))
            if state == 'finished':
                e = a['endpoint']
                require(1 <= e['nfev'] <= CFG['max_nfev'] and a['residual_calls'] >= e['nfev']
                        and e['source'] == f"refined:{s['initial']['source']}"
                        and e['local_stop_success'] == (a['scipy_status'] > 0), 'Invalid endpoint evidence')
                counts['finished'] += 1
                counts['max_nfev_hits'] += a['scipy_status'] == 0 and e['nfev'] == CFG['max_nfev']
                if feasible(e):
                    fits.append((e, s['index'], 'refined'))
            else:
                require('endpoint' not in a, 'Unfinished refinement has an endpoint')
                counts['numeric_errors'] += state == 'numeric_error'
        best = (min(fits, key=lambda x: x[0]['J']) if fits else None) if complete else None
        require(r['retained'] == ({'seed_index': best[1], 'stage': best[2]} if best else None)
                and candidates.get(tuple(r['mapping_columns'])) == (best[0] if best else None),
                'Retained candidate does not replay from trace')
    require(counts['attempts'] == d['refinement_attempts'] and counts['numeric_errors'] == d['refinement_errors'],
            'Refinement attempt counts do not replay')
    return {key: counts[key] for key in ('seeds', 'attempts', 'finished', 'max_nfev_hits', 'numeric_errors', 'residual_calls')}


def validate_result(case, folder, job, result, host, old_costs):
    require(set(result) == {'trace_version', 'prediction', 'mapping_traces', 'rank_costs_lexicographic', 'admission',
                            'isolation', 'job_sha256', 'resources'} and result['trace_version'] == method.VERSION
            and result['job_sha256'] == digest(folder / 'job.json'), 'Wrong worker result binding')
    iso = result['isolation']
    extra = {f'/app/{p}' for p in EXTRA}
    ro = [(p, set(opts.split(','))) for p, opts in iso['mounts'] if p in extra]
    require(len(ro) == len(extra) and {p for p, _ in ro} == extra and all('ro' in m and 'rw' not in m for _, m in ro),
            'Diagnostic code mounts differ')
    fate.prior._check_isolation(case.sid, {**iso, 'mounts': [m for m in iso['mounts'] if m[0] not in extra]}, host)
    res = result['resources']
    require(res['address_space_bytes'] == MEMORY_BYTES and res['file_size_bytes'] == FILE_BYTES
            and res['opencv_threads'] == 1 and set(res['library_threads']) == {1}
            and 0 < res['peak_rss_kib'] <= MEMORY_BYTES // 1024, 'Worker resource evidence differs')
    b, admission = admit_candidate(load(folder / 'raw_view.json'), scene_id=case.sid, tracking_sha256=job['tracking_sha256'])
    require(b is not None and b.input_hash == case.batch.input_hash and result['admission'] == admission, 'Admission changed')
    pred, costs = result['prediction'], result['rank_costs_lexicographic']
    d = pred['diagnostics']
    require(pred['scene_id'] == case.sid and pred['input_hash'] == b.input_hash and pred['method'] == CFG['method']
            and pred['objective_version'] == CFG['objective_version'] and pred['confirmation_policy'] == 'candidate_only',
            'Prediction binding changed')
    require(math.isfinite(pred['elapsed_s']) and pred['elapsed_s'] >= 0
            and (d['rank_wall_s'] is None or 0 <= d['rank_wall_s'] <= pred['elapsed_s']), 'Invalid solver time')
    require(len(costs) == d['mappings_ranked'] and costs == old_costs[:len(costs)], 'Frozen exhaustive rank costs changed')
    fate._check_prediction(pred, b, CFG)
    validate_trace(pred, result['mapping_traces'])
    if d['timed_out']:
        return 'solver_timeout'
    require(costs == old_costs and _same_control(case.pred, pred), f'Non-timing prediction changed: {case.key}')
    return 'candidate' if pred['state'] == 'candidate_only' else 'undetermined'


def folder_for(case):
    return RUN / 'scenes' / case.key


def run_case(case, host, old_costs):
    folder = folder_for(case)
    folder.mkdir(parents=True, mode=0o700)
    binding = roster([case])[0]
    if case.batch is None:
        dump(folder / 'terminal.json', {**binding, 'status': 'not_admitted', 'wall_s': None, 'exit_code': None})
        print(f'{case.key} original refusal retained', flush=True)
        return
    raw = raw_view(case.batch)
    job = job_for(raw)
    create(folder / 'raw_view.json', raw)
    dump(folder / 'job.json', job)
    (folder / 'payload').mkdir(mode=0o700)
    print(f'{case.key} start', flush=True)
    start = monotonic()
    with (folder / 'worker.log').open('xb') as log:
        try:
            rc = subprocess.run(command(case, folder), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                timeout=WALL_S, check=False).returncode
            status = 'worker_error' if rc else None
        except subprocess.TimeoutExpired:
            rc, status = None, 'wall_timeout'
    wall = monotonic() - start
    if status is None:
        try:
            result = load(checked_file(folder / 'payload/result.json', FILE_BYTES))
            status = validate_result(case, folder, job, result, host, old_costs)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            dump(folder / 'terminal.json', {**binding, 'status': 'invalid_worker_result', 'detail': str(exc), 'wall_s': wall, 'exit_code': rc})
            raise
    dump(folder / 'terminal.json', {**binding, 'status': status, 'wall_s': wall, 'exit_code': rc})
    print(f'{case.key} {status} worker_wall_s={wall:.3f}', flush=True)


def read_case(case, host, old_costs):
    folder = folder_for(case)
    p = checked_file(folder / 'terminal.json', 1 << 16)
    term = load(p)
    binding = roster([case])[0]
    require(set(term) == {*binding, 'status', 'wall_s', 'exit_code'} and all(term[k] == v for k, v in binding.items()),
            'Changed terminal binding')
    names = {p.name for p in folder.iterdir()}
    paths, result = [p], None
    if case.batch is None:
        require(names == {'terminal.json'} and term['status'] == 'not_admitted' and term['wall_s'] is None
                and term['exit_code'] is None, 'Refused scene was re-run')
    else:
        required = {'raw_view.json', 'job.json', 'worker.log'}
        require(names == {'terminal.json', 'payload', *required} and math.isfinite(term['wall_s']) and term['wall_s'] >= 0,
                'Unexpected admitted scene artifacts')
        paths += [checked_file(folder / name) for name in sorted(required)]
        raw = raw_view(case.batch)
        job = job_for(raw)
        require((folder / 'raw_view.json').read_bytes() == raw and load(folder / 'job.json') == job, 'Changed worker request')
        payload = folder / 'payload'
        names = {p.name for p in payload.iterdir()}
        require(payload.resolve() == payload and len(names) <= 1 and names <= {'result.json', 'result.pending'}, 'Unexpected payload')
        paths += [checked_file(payload / name, FILE_BYTES) for name in sorted(names)]
        if term['exit_code'] == 0:
            require(names == {'result.json'}, 'Missing successful result')
            result = load(payload / 'result.json')
            require(term['status'] == validate_result(case, folder, job, result, host, old_costs), 'Changed solver terminal')
        else:
            require((term['status'] == 'wall_timeout' and term['exit_code'] is None)
                    or (term['status'] == 'worker_error' and type(term['exit_code']) is int and term['exit_code'] != 0),
                    'Invalid worker failure terminal')
    return (term, result), {p.relative_to(RUN).as_posix(): digest(p) for p in paths}


def collect(cases):
    sha, costs = fate.verify_rank_lock(cases)
    require(sha == FATE_LOCK_SHA, 'Prior exhaustive ranking lock changed')
    launch = checked_file(RUN / 'launch.json', 1 << 16)
    doc = load(launch)
    require(doc['registration_sha256'] == digest(REG) and set(doc['host_namespaces']) == set(NAMESPACES), 'Launch changed')
    require({p.name for p in (RUN / 'scenes').iterdir()} == set(fate.COUNTS), 'Missing development cohort')
    for cohort in fate.COUNTS:
        require({p.name for p in (RUN / 'scenes' / cohort).iterdir()} == {c.sid for c in cases if c.cohort == cohort}, 'Roster changed')
    hashes, data = {launch.name: digest(launch)}, {}
    for case in cases:
        data[case.key], files = read_case(case, doc['host_namespaces'], costs[case.key])
        hashes.update(files)
    return {'registration_sha256': digest(REG), 'prior_exhaustive_rank_lock_sha256': sha, 'roster': roster(cases),
            'files_sha256': hashes}, data


def locked_cases(cases):
    path = checked_file(RUN / LOCK, 2**20)
    sha = digest(path)
    lock = load(path)
    current, data = collect(cases)  # Collect only the forced public artifacts, never dereference arbitrary lock entries.
    require(current == lock and digest(path) == sha, 'Incomplete or changed prediction lock')
    require(all(data[c.key][0]['status'] in (OK if c.batch else {'not_admitted'}) for c in cases),
            'Incomplete diagnostic; no labels will be opened')
    return sha, data


def mapping_summary(r):
    if r is None:
        return None
    rows = []
    for s in r['seeds']:
        initial, a = s['initial'], s['refinement']
        e = a.get('endpoint') if a else None
        rows.append({'seed_index': s['index'], 'source': initial['source'], 'pool_rank': s['pool_rank'],
                     'refinement_rank': s['refinement_rank'], 'initial_J': initial['J'],
                     'initial_positive_depth': initial['depth']['positive_depth'],
                     'refinement_state': a['state'] if a else None, 'scipy_status': a.get('scipy_status') if a else None,
                     'endpoint_J': e['J'] if e else None, 'endpoint_positive_depth': e['depth']['positive_depth'] if e else None,
                     'nfev': e['nfev'] if e else None, 'residual_calls': a['residual_calls'] if a else None})
    return {'mapping_columns': r['mapping_columns'], 'retained': r['retained'], 'seeds': rows}


def evaluate(cases):
    sha, data = locked_cases(cases)
    labels = labels_for(cases)
    rows = []
    for c in cases:
        term, result = data[c.key]
        target, stable, original = labels[c.key]
        b = c.batch
        pred = result['prediction'] if result else None
        score = fate._score_edges({'pred': pred, 'admitted': b is not None, 'frozen_ids': c.frozen_ids}, target, stable)
        require(score == original, 'Frozen score did not replay')
        truth = fate.complete_mapping(b.ids_a, b.ids_b, stable, set(target['common_ids'])) if b else None
        rank, proxy = fate.exact_rank(truth, result['rank_costs_lexicographic']) if truth is not None else (None, None)
        d = pred['diagnostics'] if pred else {}
        traces = result['mapping_traces'] if result else []
        by_mapping = {tuple(r['mapping_columns']): r for r in traces}
        fits = {tuple(r['mapping_columns']): r for r in d.get('candidates', [])}
        winner = next(iter(fits), None)
        keep = fits[truth]['J'] if truth in fits else None
        selected = winner is not None and winner == truth
        require(not score['scene_exact'] or selected, 'Whole-scene match differs from correct anonymous winner')
        rows.append({'key': c.key, 'cohort': c.cohort, 'opaque_id': c.sid, 'actual_n': len(b.ids_a) if b else None,
                     'terminal': term['status'], 'scene_exact': score['scene_exact'], 'prediction_present': score['prediction_present'],
                     'edges': {k: score['edges'][k] for k in ('TP', 'FP', 'FN')}, 'losses': score['losses'],
                     'fate': fate.classify(rank, keep, selected) if b else 'not_admitted', 'correct_rank': rank, 'correct_proxy_J': proxy,
                     'correct_mapping_won': selected, 'correct_retained_J': keep, 'winner_J': pred['J'] if pred else None,
                     'winner_seed_trace': mapping_summary(by_mapping.get(winner)), 'correct_seed_trace': mapping_summary(by_mapping.get(truth)),
                     'solver_s': pred['elapsed_s'] if pred else None, 'original_solver_s': c.pred['elapsed_s'] if c.pred else None,
                     'worker_wall_s': term['wall_s'], 'completed_mappings': d.get('mappings_completed', 0),
                     'trace_counts': validate_trace(pred, traces) if pred else {}})
    cohorts = {}
    for name, n in fate.COUNTS.items():
        group = [r for r in rows if r['cohort'] == name]
        admits = [r for r in group if r['terminal'] in OK]
        require(len(group) == n and admits, 'Changed score denominator')
        cohorts[name] = {'families': n, 'admitted': len(admits), 'scene_exact': sum(r['scene_exact'] for r in group),
                         'predictions_present': sum(r['prediction_present'] for r in group),
                         'correct_rank_denominator': sum(r['correct_rank'] is not None for r in group),
                         'correct_in_top32': sum(r['correct_seed_trace'] is not None for r in group),
                         'fates': dict(sorted(Counter(r['fate'] for r in group).items())),
                         'edges': {k: sum(r['edges'][k] for r in group) for k in ('TP', 'FP', 'FN')},
                         'trace_counts': {k: sum(r['trace_counts'][k] for r in admits) for k in admits[0]['trace_counts']},
                         'solver_median_s': median(r['solver_s'] for r in admits),
                         'original_solver_median_s': median(r['original_solver_s'] for r in admits), 'worker_failures': 0}
    require(digest(RUN / LOCK) == sha, 'Prediction lock changed during scoring')
    return {'status': 'STAGE_A_DIAGNOSTIC_ONLY_BASELINE_PARITY_PASSED', 'registration_sha256': digest(REG),
            'prediction_lock_sha256': sha, 'cohorts': cohorts, 'rows': rows, 'training': False,
            'formal_roles_opened': False, 'raw_images_or_truth_archives_opened': False, 'candidate_changed': False,
            'confirmation_count': 0, 'formal_promotion': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'score', 'verify'))
    parser.add_argument('--artificial', type=Path)
    args = parser.parse_args()
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN), 'Use shuangxing in the registered screen')
    os.umask(0o077)
    require(digest(fate.REG) == FATE_REG_SHA, 'Prior diagnosis registration changed')
    fate.require_registration()
    if args.step == 'prepare':
        require(args.artificial and all(not p.exists() and not p.is_symlink() for p in (RUN, REG, RECEIPT)),
                'Existing attempt or missing artificial acceptance')
        accepted = artifact_acceptance(args.artificial.resolve())
        cases = fate.public_cases()
        reg = registration(cases, accepted)
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        create(RUN / 'artificial.json', args.artificial.read_bytes())
        require(digest(RUN / 'artificial.json') == accepted, 'Acceptance artifact changed while copying')
        for p in APP:
            path = RUN / 'app' / p
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            create(path, (ROOT / p).read_bytes())
        check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
        dump(REG, reg)
        print('Stage A registration and artificial acceptance frozen', flush=True)
        return
    cases = fate.public_cases()
    require_registration(cases)
    if args.step == 'predict':
        prior_lock, costs = fate.verify_rank_lock(cases)
        require(prior_lock == FATE_LOCK_SHA, 'Old rank replay lock changed')
        host = namespace_ids()
        dump(RUN / 'launch.json', {**context(), 'host_namespaces': host, 'registration_sha256': digest(REG)})
        for c in cases:
            run_case(c, host, costs[c.key])
        lock, _ = collect(cases)
        require_registration(cases)
        dump(RUN / LOCK, lock)
        print('Complete roster and all observation-only traces locked before scoring', flush=True)
    elif args.step == 'score':
        out = evaluate(cases)
        dump(RUN / EVAL, out)
        print(json.dumps(out['cohorts'], sort_keys=True), flush=True)
    else:
        out = evaluate(cases)
        require(load(checked_file(RUN / EVAL, FILE_BYTES)) == out, 'Independent frozen score replay changed')
        dump(RECEIPT, {k: v for k, v in out.items() if k != 'rows'} |
             {'evaluation_sha256': digest(RUN / EVAL), 'independent_locked_score_replay_matched': True, 'screen': os.environ['STY']})
        print('Independent locked score replay matched', flush=True)


if __name__ == '__main__':
    main()
