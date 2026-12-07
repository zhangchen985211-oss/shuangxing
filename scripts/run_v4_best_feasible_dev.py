"""Preregister, run, lock and score the single best-feasible-path development contrast."""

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

import numpy as np

import run_v4_rank_fate_dev as fate
import run_v4_seed_trace_dev as stage_a
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from run_v4_1_sealed_batch import PYTHON, create, dump, sync_dir
from run_v4_pose_rerank_dev import _same_control, labels_for, raw_view
from v4_1_select_chain import context
from v4_1_select_inputs import checked_file
from v4_best_feasible_dev_worker import ARMS as METHODS, FILE_BYTES, MEMORY_BYTES
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, namespace_ids

ID = '20261123_v4_best_feasible_dev_v1'
SCREEN = 'shuangxing_v4_best_feasible_dev_v1_20261123'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
LOCK, EVAL = 'predictions_frozen.json', 'evaluation.json'
A_REG_SHA = '4febaad5283fd7f890c0aa803130ca41972a21101162f183b02de97162fa96cc'
A_LOCK_SHA = 'e180ff19bf61508b21f78e0fecb4931db0df9f675993dd2c43c1aaa754afe415'
CONTROL, VARIANT = ARMS = tuple(METHODS)
CFG = {arm: method.configuration() for arm, method in METHODS.items()}
WORKER = 'scripts/v4_best_feasible_dev_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/baselines/g0_v4_seed_trace.py',
         'dualstar_assoc/dualstar/baselines/g0_v4_best_feasible.py')
APP = (*fate.prior.APP_FILES, *EXTRA)
ART_SOURCES = (*EXTRA, 'scripts/v4_best_feasible_artificial.py', 'dualstar_assoc/tests/test_v4_best_feasible_dev.py',
               'dualstar_assoc/tests/test_v4_rank_cov.py', 'dualstar_assoc/tests/test_v4_candidate.py')
SOURCES = (*APP, *ART_SOURCES, 'scripts/run_v4_best_feasible_dev.py', 'scripts/run_v4_best_feasible_dev_screen.sh',
           'docs/审查附件/v4局部最佳正深度点开发对照规格_v1.0.md')
WALL_S = 65.
OK = {'candidate', 'undetermined'}
FAIL = {'wall_timeout', 'worker_error', 'solver_timeout', 'numeric_error'}
PATH_FIELDS = {'callbacks', 'accepted_iterates', 'feasible_iterates', 'accepted_path', 'retained_iterate'}


def registration(cases, accepted):
    stage_a.require_registration(cases)
    require(digest(stage_a.REG) == A_REG_SHA and digest(stage_a.RUN / LOCK) == A_LOCK_SHA, 'Stage A lock changed')
    prior = load(stage_a.REG)
    sources = prior['source_sha256'] | {p: digest(ROOT / p) for p in set(SOURCES) - prior['source_sha256'].keys()}
    check_hashes(ROOT, sources)
    require(CFG[CONTROL] == prior['solver'] and set(CFG[VARIANT]) == {*CFG[CONTROL], 'local_selection'}
            and all(CFG[VARIANT][k] == v for k, v in CFG[CONTROL].items() if k != 'method'), 'Solver budget or objective changed')
    return {'id': ID, 'stage': 'B_one_local_selection_development_variant', 'stage_a_registration_sha256': A_REG_SHA,
            'stage_a_prediction_lock_sha256': A_LOCK_SHA, 'artificial_acceptance_sha256': accepted,
            'source_sha256': sources, 'solvers': CFG, 'admission': admission_configuration(), 'runtime': runtime_versions(),
            'roster': stage_a.roster(cases), 'resources': {'threads': 1, 'solver_s': CFG[CONTROL]['budget_s'], 'wall_s': WALL_S,
                'address_space_bytes': MEMORY_BYTES, 'file_size_bytes': FILE_BYTES, 'scheduling': 'isolated_alternating_arm_order'},
            'label_receipts_after_lock_only': prior['label_receipts_after_lock_only'],
            'gate': 'net_whole_scene_gain_in_at_least_one_role_no_regressions_fp_increase_or_failures',
            'may_open_formal_inputs_raw_pixels_or_truth_archives': False, 'may_confirm_or_promote_to_formal': False}


def acceptance(path):
    rec = load(checked_file(path, 1 << 16))
    require(rec['status'] == 'ARTIFICIAL_FEASIBLE_PATH_ACCEPTANCE_PASSED' and rec['formal_or_development_inputs_read'] is False
            and rec['runtime'] == runtime_versions() and rec['screen'] == os.environ['STY']
            and rec['source_sha256'] == {p: digest(ROOT / p) for p in ART_SOURCES}, 'Artificial acceptance changed')
    return digest(path)


def require_registration(cases):
    reg = load(checked_file(REG, 2**20))
    require(reg == registration(cases, digest(checked_file(RUN / 'artificial.json', 1 << 16))), 'Registration changed')
    check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})


def references(cases):
    sha, data = stage_a.locked_cases(cases)
    require(sha == A_LOCK_SHA, 'Stage A prediction lock changed')
    return {key: row[1] for key, row in data.items()}


def command(case, folder):
    app = RUN / 'app'
    argv = fate.prior._command(case.sid, folder)
    binds = {f'/app/{p}': str(app / p) for p in fate.prior.APP_FILES}
    for i, token in enumerate(argv[:-2]):
        if token == '--ro-bind' and argv[i + 2] in binds:
            argv[i + 1] = binds.pop(argv[i + 2])
    require(not binds and argv[-2] == f'/app/{fate.prior.WORKER}', 'Original isolation command changed')
    at = argv.index('--bind')
    argv[at:at] = [value for p in EXTRA for value in ('--ro-bind', str(app / p), f'/app/{p}')]
    argv[-2] = f'/app/{WORKER}'
    argv.insert(argv.index('/usr/bin/prlimit') + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return argv


def job_for(arm, raw):
    return {'arm': arm, 'solver': CFG[arm], 'admission': admission_configuration(), 'runtime': runtime_versions(),
            'tracking_sha256': json.loads(raw)['batch']['quality_flags']['tracking_result_sha256'],
            'raw_view_sha256': sha256(raw).hexdigest()}


def validate_path(batch, control, variant):
    """Reconstruct the variant and verify there were no changes to optimizer endpoints or work."""
    d, v = (r['prediction']['diagnostics'] for r in (control, variant))
    ct, vt = (r['mapping_traces'] for r in (control, variant))
    fixed = set(d) - {'candidates', 'feasible_mappings', 'rank_wall_s'}
    require(not d['timed_out'] and not v['timed_out'] and len(ct) == len(vt) == d['mappings_completed']
            and all(d[k] == v[k] for k in fixed) and control['rank_costs_lexicographic'] == variant['rank_costs_lexicographic'],
            'Variant changed ranking, seed schedule or refinement work')
    counters = Counter()
    fits = []
    old_fits = {tuple(r['mapping_columns']): r['J'] for r in d['candidates']}
    for old, new in zip(ct, vt, strict=True):
        p = tuple(old['mapping_columns'])
        require(old['complete'] is new['complete'] is True and old['mapping_columns'] == new['mapping_columns']
                and old['rank_J'] == new['rank_J'] and len(old['seeds']) == len(new['seeds']), 'Changed mapping trace')
        valid = []
        for x, y in zip(old['seeds'], new['seeds'], strict=True):
            require({k: w for k, w in x.items() if k != 'refinement'} == {k: w for k, w in y.items() if k != 'refinement'},
                    'Changed initial pose, seed order or refinement selection')
            a, b = x['refinement'], y['refinement']
            if a is None:
                require(b is None, 'Refinement was added')
                continue
            require(b is not None and {k: w for k, w in b.items() if k not in PATH_FIELDS} == a
                    and set(b) == {*a, *PATH_FIELDS} and a['state'] == 'finished', 'Optimizer endpoint, status or work changed')
            end, path = b['endpoint'], b['accepted_path']
            check = b['retained_iterate']
            visits = [(nit, nf, j, pos) for nit, nf, j, pos in path]
            require(len(visits) == b['accepted_iterates'] <= b['callbacks'] < end['nfev']
                    and all(1 <= nit <= b['callbacks'] and 2 <= nf <= end['nfev'] and type(pos) is bool
                            and (j is None or math.isfinite(j) and j >= 0) for nit, nf, j, pos in visits)
                    and all(x[0] < y[0] and x[1] < y[1] for x, y in zip(visits, visits[1:])), 'Invalid callback path')
            feasible = [(j, nit, nf) for nit, nf, j, pos in visits if pos and j is not None]
            end_ok = stage_a.feasible(end)
            require(len(feasible) == b['feasible_iterates'], 'Feasible-iterate count changed')
            best = min(feasible, default=None)
            better = best is not None and (not end_ok or best[0] < end['J'])
            require((check is not None) == better, 'Accepted-iterate selection does not replay')
            initial, idx, order = x['initial'], x['index'], x['refinement_rank']
            if stage_a.feasible(initial):
                valid.append((initial, idx, 'initial', order, 0))
            counters.update(attempts=1, callbacks=b['callbacks'], accepted_iterates=len(visits), feasible_iterates=len(feasible),
                            residual_calls=b['residual_calls'], extra_iterate_witnesses=int(better))
            if better:
                row = check['pose_row']
                require((row['J'], check['iteration'], check['nfev_at_iterate']) == best and stage_a.feasible(row)
                        and row['source'] == f"intermediate:{initial['source']}" and row['nfev'] == end['nfev']
                        and row['local_stop_success'] == end['local_stop_success'], 'Path pose is not the best accepted witness')
                pose = row['pose']
                value, pos, _ = METHODS[CONTROL].v1._evaluate(np.asarray(pose['R']), np.asarray(pose['t']), batch.observations(p))
                require(pos and math.isclose(value.J, row['J'], rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(value.q, row['q'], rel_tol=1e-12, abs_tol=1e-12), 'Saved interim pose failed objective/depth replay')
                valid.append((row, idx, 'refined_path', order, 1))
                counters['path_recovered_nonpositive_endpoint'] += int(not end_ok)
            elif end_ok:
                valid.append((end, idx, 'refined', order, 1))
        kept = min(valid, key=lambda r: (r[0]['J'], r[3], r[4]), default=None)
        require(new['retained'] == ({'seed_index': kept[1], 'stage': kept[2]} if kept else None), 'Mapping fit selection changed')
        require(p not in old_fits or kept is not None and kept[0]['J'] <= old_fits[p], 'A baseline feasible mapping was lost or worsened')
        if kept is not None:
            fits.append({'mapping_columns': list(p), **kept[0]})
            counters['path_retained_mapping'] += kept[2] == 'refined_path'
            counters['strictly_improved_mapping'] += p in old_fits and kept[0]['J'] < old_fits[p]
            counters['newly_feasible_mapping'] += p not in old_fits
    require(sorted(fits, key=lambda row: (row['J'], row['mapping_columns'])) == v['candidates'], 'Final mapping predictions do not replay')
    require(counters['attempts'] == v['refinement_attempts'], 'Refinement count changed')
    return {k: counters[k] for k in ('attempts', 'callbacks', 'accepted_iterates', 'feasible_iterates', 'residual_calls',
                                     'extra_iterate_witnesses', 'path_recovered_nonpositive_endpoint', 'path_retained_mapping',
                                     'strictly_improved_mapping', 'newly_feasible_mapping')}


def validate_result(case, arm, folder, job, result, host, ref):
    require(set(result) == {'arm', 'version', 'prediction', 'rank_costs_lexicographic', 'mapping_traces', 'job_sha256',
                            'admission', 'isolation', 'resources'} and result['arm'] == arm and result['version'] == METHODS[arm].VERSION
            and result['job_sha256'] == digest(folder / 'job.json'), 'Result job binding changed')
    iso, res = (result[k] for k in ('isolation', 'resources'))
    extra = {f'/app/{p}' for p in EXTRA}
    ro = [(p, set(opts.split(','))) for p, opts in iso['mounts'] if p in extra]
    require(len(ro) == len(extra) and {p for p, _ in ro} == extra and all('ro' in modes and 'rw' not in modes for _, modes in ro),
            'Worker code mounts changed')
    fate.prior._check_isolation(case.sid, {**iso, 'mounts': [m for m in iso['mounts'] if m[0] not in extra]}, host)
    require(res['address_space_bytes'] == MEMORY_BYTES and res['file_size_bytes'] == FILE_BYTES
            and res['opencv_threads'] == 1 and set(res['library_threads']) == {1}
            and 0 < res['peak_rss_kib'] <= MEMORY_BYTES // 1024, 'Worker resource evidence differs')
    batch, decision = admit_candidate(load(folder / 'raw_view.json'), scene_id=case.sid, tracking_sha256=job['tracking_sha256'])
    cfg = CFG[arm]
    pred, costs = result['prediction'], result['rank_costs_lexicographic']
    d = pred['diagnostics']
    require(batch is not None and case.batch.input_hash == batch.input_hash == pred['input_hash'] and result['admission'] == decision
            and pred['scene_id'] == case.sid and pred['method'] == cfg['method'] and pred['objective_version'] == cfg['objective_version']
            and pred['confirmation_policy'] == 'candidate_only', 'Prediction or admission changed scope')
    require(len(costs) == d['mappings_ranked'] and costs == ref['rank_costs_lexicographic'][:len(costs)]
            and math.isfinite(pred['elapsed_s']) and pred['elapsed_s'] >= 0
            and (d['rank_wall_s'] is None or 0 <= d['rank_wall_s'] <= pred['elapsed_s']), 'Ranking or elapsed time changed')
    fate._check_prediction(pred, batch, cfg)
    if d['timed_out'] or d['refinement_errors']:
        return ('solver_timeout' if d['timed_out'] else 'numeric_error'), {}
    require(costs == ref['rank_costs_lexicographic'], 'Incomplete ranking')
    if arm == CONTROL:
        require(_same_control(case.pred, pred) and _same_control(ref['prediction'], pred)
                and result['mapping_traces'] == ref['mapping_traces'], 'Control differs from Stage A')
        proof = stage_a.validate_trace(pred, result['mapping_traces'])
    else:
        proof = validate_path(batch, ref, result)
    return ('candidate' if pred['state'] == 'candidate_only' else 'undetermined'), proof


def folder_for(case, arm):
    return RUN / 'scenes' / case.key / arm


def binding(case, arm):
    return {**stage_a.roster([case])[0], 'arm': arm}


def run_arm(case, arm, host, ref):
    folder = folder_for(case, arm)
    folder.mkdir(parents=True, mode=0o700)
    fields = binding(case, arm)
    if case.batch is None:
        dump(folder / 'terminal.json', {**fields, 'status': 'not_admitted', 'wall_s': None, 'exit_code': None})
        print(f'{case.key} {arm} original refusal retained', flush=True)
        return
    raw = raw_view(case.batch)
    job = job_for(arm, raw)
    create(folder / 'raw_view.json', raw)
    dump(folder / 'job.json', job)
    (folder / 'payload').mkdir(mode=0o700)
    print(f'{case.key} {arm} start', flush=True)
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
            status, _ = validate_result(case, arm, folder, job, result, host, ref)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            dump(folder / 'terminal.json', {**fields, 'status': 'invalid_worker_result', 'detail': str(exc), 'wall_s': wall, 'exit_code': rc})
            raise
    dump(folder / 'terminal.json', {**fields, 'status': status, 'wall_s': wall, 'exit_code': rc})
    print(f'{case.key} {arm} {status} worker_wall_s={wall:.3f}', flush=True)


def read_arm(case, arm, host, ref):
    folder = folder_for(case, arm)
    file = checked_file(folder / 'terminal.json', 1 << 16)
    term = load(file)
    fields = binding(case, arm)
    require(set(term) == {*fields, 'status', 'wall_s', 'exit_code'} and all(term[k] == v for k, v in fields.items()), 'Terminal changed')
    names = {p.name for p in folder.iterdir()}
    paths, result, proof = [file], None, {}
    if case.batch is None:
        require(names == {'terminal.json'} and term['status'] == 'not_admitted' and term['wall_s'] is None
                and term['exit_code'] is None, 'Original refusal was processed')
    else:
        files = ('raw_view.json', 'job.json', 'worker.log')
        require(names == {'terminal.json', 'payload', *files} and math.isfinite(term['wall_s']) and term['wall_s'] >= 0,
                'Missing or extra worker files')
        paths.extend(checked_file(folder / n) for n in files)
        raw = raw_view(case.batch)
        job = job_for(arm, raw)
        require((folder / 'raw_view.json').read_bytes() == raw and load(folder / 'job.json') == job, 'Worker input changed')
        payload = folder / 'payload'
        names = {p.name for p in payload.iterdir()}
        require(payload.resolve() == payload and len(names) <= 1 and names <= {'result.json', 'result.pending'}, 'Unexpected worker payload')
        for n in sorted(names):
            p = checked_file(payload / n)
            require(p.stat().st_size <= FILE_BYTES, 'Unbounded worker payload')
            paths.append(p)
        if term['exit_code'] == 0:
            require(names == {'result.json'}, 'Missing worker result')
            result = load(payload / 'result.json')
            status, proof = validate_result(case, arm, folder, job, result, host, ref)
            require(term['status'] == status, 'Worker status changed')
        else:
            require((term['status'] == 'wall_timeout' and term['exit_code'] is None) or
                    (term['status'] == 'worker_error' and type(term['exit_code']) is int and term['exit_code'] != 0), 'Invalid failure terminal')
    return (term, result, proof), {p.relative_to(RUN).as_posix(): digest(p) for p in paths}


def collect(cases, refs):
    launch = checked_file(RUN / 'launch.json', 1 << 16)
    doc = load(launch)
    require(doc['registration_sha256'] == digest(REG) and set(doc['host_namespaces']) == set(NAMESPACES), 'Launch changed')
    require({p.name for p in (RUN / 'scenes').iterdir()} == set(fate.COUNTS), 'Cohorts changed')
    for cohort in fate.COUNTS:
        require({p.name for p in (RUN / 'scenes' / cohort).iterdir()} == {c.sid for c in cases if c.cohort == cohort}, 'Roster changed')
    hashes, data = {launch.name: digest(launch)}, {}
    for c in cases:
        require({p.name for p in folder_for(c, CONTROL).parent.iterdir()} == set(ARMS), 'Paired runs incomplete')
        data[c.key] = {}
        for arm in ARMS:
            data[c.key][arm], files = read_arm(c, arm, doc['host_namespaces'], refs[c.key])
            hashes.update(files)
    return {'registration_sha256': digest(REG), 'stage_a_prediction_lock_sha256': A_LOCK_SHA,
            'roster': stage_a.roster(cases), 'files_sha256': hashes}, data


def locked_cases(cases, refs):
    path = checked_file(RUN / LOCK, 2**20)
    sha = digest(path)
    current, data = collect(cases, refs)
    require(load(path) == current and digest(path) == sha, 'Changed or incomplete paired prediction lock')
    return sha, data


def score_arm(case, record, target, stable, truth):
    term, result, proof = record
    pred = result['prediction'] if result and term['status'] in OK else None
    score = fate._score_edges({'pred': pred, 'admitted': case.batch is not None, 'frozen_ids': case.frozen_ids}, target, stable)
    ranks = result['rank_costs_lexicographic'] if pred else []
    rank, proxy = fate.exact_rank(truth, ranks) if pred is not None and truth is not None else (None, None)
    d = pred['diagnostics'] if pred else {}
    fits = {tuple(r['mapping_columns']): r for r in d.get('candidates', [])}
    winner = next(iter(fits), None)
    wrong = next((p for p in fits if truth is not None and p != truth), None)
    correct_fit = fits.get(truth)
    winning_fit = fits.get(winner)
    selected = winner is not None and winner == truth
    require(not score['scene_exact'] or selected, 'Score differs from anonymous winner')
    return {'terminal': term['status'], 'correct_rank': rank, 'correct_proxy_J': proxy,
            'correct_in_top32': rank is not None and rank <= fate.WIDTH, 'correct_mapping_won': selected,
            'fate': fate.classify(rank, correct_fit['J'] if correct_fit else None, selected) if pred else term['status'],
            'scene_exact': score['scene_exact'], 'prediction_present': score['prediction_present'],
            'edges': {k: score['edges'][k] for k in ('TP', 'FP', 'FN')}, 'losses': score['losses'],
            'correct_fit': correct_fit, 'winner_fit': winning_fit, 'closest_wrong_fit': fits.get(wrong),
            'solver_s': pred['elapsed_s'] if pred else None, 'rank_s': d.get('rank_wall_s'), 'worker_s': term['wall_s'],
            'peak_rss_kib': result['resources']['peak_rss_kib'] if result else None, 'proof': proof}


def summarize(rows):
    out = {}
    for cohort, total in fate.COUNTS.items():
        group = [r for r in rows if r['cohort'] == cohort]
        require(len(group) == total, 'Score denominator changed')
        arms = {}
        for arm in ARMS:
            data = [r['arms'][arm] for r in group]
            proof = Counter()
            for r in data:
                proof.update(r['proof'])
            arms[arm] = {k: sum(r[k] for r in data) for k in ('scene_exact', 'correct_mapping_won', 'correct_in_top32', 'prediction_present')}
            arms[arm].update(edges={k: sum(r['edges'][k] for r in data) for k in ('TP', 'FP', 'FN')},
                             failures=sum(r['terminal'] in FAIL for r in data),
                             fates=dict(sorted(Counter(r['fate'] for r in data).items())), proof=dict(proof),
                             timing={k: {'median': median(v), 'max': max(v)} if (v := [r[k] for r in data if r[k] is not None]) else None
                                     for k in ('solver_s', 'rank_s', 'worker_s', 'peak_rss_kib')})
        def change(key, before):
            return [r['opaque_id'] for r in group if r['arms'][CONTROL][key] is before and r['arms'][VARIANT][key] is not before]
        out[cohort] = {'families': total, 'admitted': sum(r['admitted'] for r in group), 'arms': arms,
                       'gains_scene_exact': change('scene_exact', False), 'losses_scene_exact': change('scene_exact', True),
                       'gains_anonymous': change('correct_mapping_won', False), 'losses_anonymous': change('correct_mapping_won', True),
                       'fp_change': arms[VARIANT]['edges']['FP'] - arms[CONTROL]['edges']['FP']}
    return out


def decision(cohorts):
    reasons = []
    if any(r['failures'] for c in cohorts.values() for r in c['arms'].values()):
        reasons.append('PAIR_HAS_WORKER_OR_SOLVER_FAILURE')
    if any(c['losses_scene_exact'] or c['losses_anonymous'] for c in cohorts.values()):
        reasons.append('PRIOR_CORRECT_CASE_REGRESSED')
    if any(c['fp_change'] > 0 for c in cohorts.values()):
        reasons.append('FP_INCREASED_IN_A_COHORT')
    if not any(len(c['gains_scene_exact']) > len(c['losses_scene_exact']) for c in cohorts.values()):
        reasons.append('NO_NET_WHOLE_SCENE_GAIN')
    return {'status': 'STOP_VARIANT' if reasons else 'RETAIN_DEVELOPMENT_CANDIDATE_ONLY', 'reasons': reasons, 'formal_promotion': False}


def evaluate(cases, refs):
    sha, data = locked_cases(cases, refs)
    labels = labels_for(cases)
    rows = []
    for c in cases:
        t, stable, original = labels[c.key]
        b = c.batch
        truth = fate.complete_mapping(b.ids_a, b.ids_b, stable, set(t['common_ids'])) if b else None
        arms = {a: score_arm(c, data[c.key][a], t, stable, truth) for a in ARMS}
        control = arms[CONTROL]
        if control['terminal'] not in FAIL:
            require(all(control[k] == original[k] for k in ('scene_exact', 'losses', 'prediction_present')) and
                    all(control['edges'][k] == original['edges'][k] for k in control['edges']), 'Control score changed')
        rows.append({'cohort': c.cohort, 'opaque_id': c.sid, 'admitted': b is not None, 'arms': arms})
    cohorts = summarize(rows)
    require(digest(RUN / LOCK) == sha, 'Prediction lock changed during scoring')
    return {'registration_sha256': digest(REG), 'prediction_lock_sha256': sha, 'stage_a_prediction_lock_sha256': A_LOCK_SHA,
            'cohorts': cohorts, 'rows': rows, 'decision': decision(cohorts), 'training': False,
            'formal_roles_opened': False, 'raw_images_or_truth_archives_opened': False, 'confirmation_count': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'score', 'verify'))
    parser.add_argument('--artificial', type=Path)
    args = parser.parse_args()
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN), 'Use shuangxing and the registered screen')
    os.umask(0o077)
    if args.step == 'prepare':
        require(args.artificial and all(not p.exists() and not p.is_symlink() for p in (RUN, REG, RECEIPT)),
                'Existing attempt or missing artificial acceptance')
        accepted = acceptance(args.artificial.resolve())
        cases = fate.public_cases()
        reg = registration(cases, accepted)
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        create(RUN / 'artificial.json', args.artificial.read_bytes())
        require(digest(RUN / 'artificial.json') == accepted, 'Artificial witness changed while copying')
        for p in APP:
            path = RUN / 'app' / p
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            create(path, (ROOT / p).read_bytes())
        check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
        dump(REG, reg)
        print('Stage B single-factor comparison preregistered', flush=True)
        return
    cases = fate.public_cases()
    require_registration(cases)
    refs = references(cases)
    if args.step == 'predict':
        host = namespace_ids()
        dump(RUN / 'launch.json', {**context(), 'host_namespaces': host, 'registration_sha256': digest(REG)})
        index = 0
        for c in cases:
            for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
                run_arm(c, arm, host, refs[c.key])
            index += c.batch is not None
        lock, _ = collect(cases, refs)
        require_registration(cases)
        dump(RUN / LOCK, lock)
        print('Both complete rosters locked before label reads', flush=True)
    elif args.step == 'score':
        out = evaluate(cases, refs)
        dump(RUN / EVAL, out)
        for name, row in out['cohorts'].items():
            print(name, json.dumps(row, sort_keys=True), flush=True)
        print(out['decision'], flush=True)
    else:
        out = evaluate(cases, refs)
        require(load(checked_file(RUN / EVAL, FILE_BYTES)) == out, 'Independent frozen scoring changed')
        dump(RECEIPT, {k: v for k, v in out.items() if k != 'rows'} |
             {'evaluation_sha256': digest(RUN / EVAL), 'independent_locked_score_replay_matched': True, 'screen': os.environ['STY']})
        print('Independent locked score replay matched', flush=True)


if __name__ == '__main__':
    main()
