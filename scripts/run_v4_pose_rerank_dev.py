"""Preregister, lock and score a bounded pose-probe ranking variant on used development roles."""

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
from dualstar.baselines import g0_v4_pose_rerank as method
from dualstar.io.v4_candidate import K, THRESHOLD, admit_candidate, admission_configuration, canonical_json
from run_v4_1_sealed_batch import PYTHON, create, dump, sync_dir
from v4_1_select_chain import context
from v4_1_select_inputs import checked_file, pinned_document
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, namespace_ids
from v4_pose_rerank_dev_worker import FILE_BYTES, MEMORY_BYTES

ID = '20261123_v4_pose_rerank_dev_v1'
SCREEN = 'shuangxing_v4_pose_rerank_dev_v1_20261123'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
LOCK = 'predictions_frozen.json'
EVAL = 'evaluation.json'
FATE_REG_SHA = '45f5d20ab78a9dfbb94cc59e4e758b081fe7a4b27dc5d95d93582beebf63ab2c'
TEST = 'dualstar_assoc/tests/test_v4_pose_rerank.py'
WORKER = 'scripts/v4_pose_rerank_dev_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/baselines/g0_v4_pose_rerank.py',
         'dualstar_assoc/dualstar/baselines/g0_v4_rank_cov.py')
APP = (*fate.prior.APP_FILES, *EXTRA)
SPEC = 'docs/审查附件/v4物理候选重排开发对照规格_v1.0.md'
SOURCES = (*APP, TEST, SPEC, 'dualstar_assoc/tests/test_v4_rank_cov.py',
           'scripts/run_v4_pose_rerank_dev.py', 'scripts/run_v4_pose_rerank_dev_screen.sh',
           'scripts/v4_pose_rerank_artificial.py')
LABEL_PINS = {p: fate.AFTER_LOCK[p] for p in (fate.LABELS, fate.RANK_SCORE, fate.DEV_SCORE)}
WALL_S = 65.
OK = {'candidate', 'undetermined'}
FAIL = {'wall_timeout', 'worker_error', 'solver_timeout'}
WIDTH = fate.WIDTH


def registration(cases, artificial_sha):
    require(digest(fate.REG) == FATE_REG_SHA, 'Prior diagnostic registration changed')
    prior = fate.require_registration()
    sources = {**prior['source_sha256']}
    for p in SOURCES:
        sources.setdefault(p, digest(ROOT / p))
    check_hashes(ROOT, sources)
    return {'id': ID, 'purpose': 'paired_cached_observations_bounded_pose_reranking_development',
            'prior_registration_sha256': FATE_REG_SHA, 'artificial_acceptance_sha256': artificial_sha,
            'source_sha256': sources, 'admission': admission_configuration(),
            'runtime': runtime_versions(), 'solvers': {a: method.configuration(a) for a in method.ARMS},
            'roster': [{'key': c.key, 'admitted': c.batch is not None,
                        'input_sha256': c.batch.input_hash if c.batch else None} for c in cases],
            'resources': {'threads': 1, 'solver_s': 60., 'wall_s': WALL_S, 'address_space_bytes': MEMORY_BYTES,
                          'file_size_bytes': FILE_BYTES, 'scheduling': 'isolated_sequential_workers_alternating_arm_order'},
            'label_receipts_after_lock_only': {fate.rel(p): h for p, h in LABEL_PINS.items()},
            'gate': 'whole_scene_gain_in_at_least_one_role_no_prior_correct_regressions_or_fp_increase_or_failures',
            'may_open_formal_inputs_raw_pixels_or_truth_archives': False, 'may_confirm_or_promote_to_formal': False}


def artifact_acceptance(path):
    p = checked_file(path, 1 << 16)
    rec = load(p)
    require(rec['status'] == 'ARTIFICIAL_ENGINEERING_ACCEPTANCE_PASSED' and rec['formal_or_development_inputs_read'] is False
            and rec['runtime'] == runtime_versions() and rec['screen'] == os.environ.get('STY')
            and rec['source_sha256'] == {f: digest(ROOT / f) for f in (*EXTRA, TEST, 'scripts/v4_pose_rerank_artificial.py')},
            'Artificial acceptance not recorded for this source and runtime')
    return digest(p)


def require_registration(cases):
    path = checked_file(REG, 2**20)
    reg = load(path)
    require(reg == registration(cases, digest(checked_file(RUN / 'artificial.json', 1 << 16))), 'Comparison registration changed')
    check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
    return reg


def raw_view(batch):
    return canonical_json({'batch': json.loads(batch.raw_receipt_json), 'k': K, 'threshold': THRESHOLD})


def job_for(case, arm, raw):
    raw_hash = sha256(raw).hexdigest()
    return {'arm': arm, 'solver': method.configuration(arm), 'admission': admission_configuration(),
            'runtime': runtime_versions(), 'tracking_sha256': json.loads(raw)['batch']['quality_flags']['tracking_result_sha256'],
            'raw_view_sha256': raw_hash}


def command(app, case, folder):
    # Reuse the previously exercised isolated one-scene loader; replace live source binds with the frozen snapshot.
    argv = fate.prior._command(case.sid, folder)
    binds = {f'/app/{p}': str(app / p) for p in fate.prior.APP_FILES}
    for i, value in enumerate(argv[:-2]):
        if value == '--ro-bind' and argv[i + 2] in binds:
            argv[i + 1] = binds.pop(argv[i + 2])
    require(not binds and argv[-2] == f'/app/{fate.prior.WORKER}', 'Original worker mount layout changed')
    at = argv.index('--bind')
    argv[at:at] = [x for p in EXTRA for x in ('--ro-bind', str(app / p), f'/app/{p}')]
    argv[-2] = f'/app/{WORKER}'
    argv.insert(argv.index('/usr/bin/prlimit') + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return argv


def _same_control(old, fresh):
    def stripped(p):
        d = {k: v for k, v in p['diagnostics'].items() if k != 'rank_wall_s'}
        return {**{k: v for k, v in p.items() if k not in {'elapsed_s', 'worker_peak_rss_kib'}}, 'diagnostics': d}
    return stripped(old) == stripped(fresh)


def validate_result(case, arm, folder, result, job, host):
    require(set(result) == {'prediction', 'admission', 'isolation', 'job_sha256', 'rank_costs_lexicographic', 'resources'}
            and result['job_sha256'] == digest(folder / 'job.json'), 'Wrong worker result binding')
    iso = result['isolation']
    extra = {f'/app/{p}' for p in EXTRA}
    ro = [(p, set(opts.split(','))) for p, opts in iso['mounts'] if p in extra]
    require(len(ro) == len(extra) and {p for p, _ in ro} == extra
            and all('ro' in opts and 'rw' not in opts for _, opts in ro), 'Variant code mounts differ')
    fate.prior._check_isolation(case.sid, {**iso, 'mounts': [m for m in iso['mounts'] if m[0] not in extra]}, host)
    resources = result['resources']
    require(resources['address_space_bytes'] == MEMORY_BYTES and resources['file_size_bytes'] == FILE_BYTES
            and resources['opencv_threads'] == 1 and set(resources['library_threads']) == {1}
            and 0 < resources['peak_rss_kib'] <= MEMORY_BYTES // 1024, 'Worker resource evidence differs')
    batch, decision = admit_candidate(load(folder / 'raw_view.json'), scene_id=case.sid, tracking_sha256=job['tracking_sha256'])
    require(batch is not None and batch.input_hash == case.batch.input_hash and result['admission'] == decision,
            'Admission or anonymous input differs')
    pred = result['prediction']
    cfg = method.configuration(arm)
    require(pred['scene_id'] == case.sid and pred['input_hash'] == batch.input_hash and pred['method'] == cfg['method']
            and pred['objective_version'] == cfg['objective_version'] and pred['confirmation_policy'] == 'candidate_only',
            'Prediction changed scene, method or objective')
    fate._check_prediction(pred, batch, cfg)
    d, costs = pred['diagnostics'], result['rank_costs_lexicographic']
    require(len(costs) == d['mappings_ranked'] and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in costs),
            'Invalid exhaustive cost prefix')
    require(math.isfinite(pred['elapsed_s']) and pred['elapsed_s'] >= 0, 'Invalid solver wall time')
    if d['rank_wall_s'] is not None:
        require(0 <= d['rank_wall_s'] <= pred['elapsed_s'], 'Invalid ranking wall time')
        if arm == method.CONTROL:
            require(fate.ranked_beam(len(batch.ids_a), costs) == d['ranked_beam'],
                    'Control beam is not the original sorted cost prefix')
        else:
            require(method.validate_trace(len(batch.ids_a), costs, d),
                    'Variant shortlist cannot be reconstructed from its frozen probe trace')
    elif arm == method.VARIANT:
        require(d['probe_costs'] is None and not d['ranked_beam'], 'Incomplete variant ranking has a shortlist')
    if d['timed_out']:
        return 'solver_timeout'
    if arm == method.CONTROL:
        require(_same_control(case.pred, pred), f'Non-timing control replay changed: {case.key}')
    return 'candidate' if pred['state'] == 'candidate_only' else 'undetermined'


def check_shared(control, variant):
    """Per-mapping ranking can change its admission/order, not the fitter's behavior."""
    if control is None or variant is None:
        return 0
    a, b = (r['prediction']['diagnostics'] for r in (control, variant))
    require(all(x == y for x, y in zip(control['rank_costs_lexicographic'], variant['rank_costs_lexicographic'])),
            'Variant changed the original exhaustive norm_r2 rank table')
    sa, sb = ({tuple(s['mapping_columns']): s for s in d['mapping_seeds']}
              for d in (a, b))
    require(all(sa[p] == sb[p] for p in sa.keys() & sb.keys()), 'Shared mapping used different seeds')
    ma, mb = ({tuple(r['mapping_columns']): r for r in d['candidates']} for d in (a, b))
    done = [{tuple(p['mapping_columns']) for p in d['ranked_beam'][:d['mappings_completed']]} for d in (a, b)]
    shared = done[0] & done[1]
    require(all(ma.get(p) == mb.get(p) for p in shared), 'Common fitter changed a completed mapping outcome')
    return len(shared)


def arm_folder(case, arm):
    return RUN / 'scenes' / case.key / arm


def terminal_binding(case, arm):
    return {'key': case.key, 'arm': arm, 'input_sha256': case.batch.input_hash if case.batch else None}


def run_arm(case, arm, host):
    folder = arm_folder(case, arm)
    folder.mkdir(parents=True, mode=0o700)
    binding = terminal_binding(case, arm)
    if case.batch is None:
        dump(folder / 'terminal.json', {**binding, 'status': 'not_admitted', 'worker_wall_s': None, 'exit_code': None})
        print(f'{case.key} {arm} not_admitted', flush=True)
        return
    raw = raw_view(case.batch)
    job = job_for(case, arm, raw)
    create(folder / 'raw_view.json', raw)
    dump(folder / 'job.json', job)
    (folder / 'payload').mkdir(mode=0o700)
    args = command(RUN / 'app', case, folder)
    start = monotonic()
    print(f'{case.key} {arm} start', flush=True)
    with (folder / 'worker.log').open('xb') as log:
        try:
            proc = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=WALL_S, check=False)
            rc, status = proc.returncode, 'worker_error' if proc.returncode else None
        except subprocess.TimeoutExpired:
            rc, status = None, 'wall_timeout'
    wall = monotonic() - start
    if status is None:
        try:
            result = load(checked_file(folder / 'payload/result.json', FILE_BYTES))
            status = validate_result(case, arm, folder, result, job, host)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # A structural/invariant violation stops the protocol rather than being scored as a refusal.
            dump(folder / 'terminal.json', {**binding, 'status': 'invalid_worker_result',
                                            'worker_wall_s': wall, 'exit_code': rc, 'detail': str(exc)})
            raise
    dump(folder / 'terminal.json', {**binding, 'status': status, 'worker_wall_s': wall, 'exit_code': rc})
    print(f'{case.key} {arm} {status} worker_wall_s={wall:.3f}', flush=True)


def read_arm(case, arm, host):
    folder = arm_folder(case, arm)
    names = {p.name for p in folder.iterdir()}
    term = load(checked_file(folder / 'terminal.json', 1 << 16))
    binding = terminal_binding(case, arm)
    require(set(term) == {*binding, 'status', 'worker_wall_s', 'exit_code'} and all(term[k] == v for k, v in binding.items()),
            'Terminal is not bound to the original roster')
    paths = [checked_file(folder / 'terminal.json')]
    result = None
    if case.batch is None:
        require(names == {'terminal.json'} and term['status'] == 'not_admitted'
                and term['worker_wall_s'] is None and term['exit_code'] is None, 'Changed a prior refusal')
    else:
        require(names == {'terminal.json', 'worker.log', 'job.json', 'raw_view.json', 'payload'}, 'Missing or extra worker artifacts')
        paths += [checked_file(folder / n) for n in ('worker.log', 'job.json', 'raw_view.json')]
        raw = raw_view(case.batch)
        job = job_for(case, arm, raw)
        require((folder / 'raw_view.json').read_bytes() == raw and load(folder / 'job.json') == job and
                type(term['worker_wall_s']) in (int, float) and math.isfinite(term['worker_wall_s']) and term['worker_wall_s'] >= 0,
                'Worker used changed public inputs or elapsed time is invalid')
        payload = folder / 'payload'
        names = {p.name for p in payload.iterdir()}
        require(payload.resolve() == payload and len(names) <= 1 and names <= {'result.pending', 'result.json'}, 'Unexpected worker payload')
        for n in names:
            p = checked_file(payload / n)
            require(p.stat().st_size <= FILE_BYTES, 'Unbounded worker output')
            paths.append(p)
        if term['exit_code'] == 0:
            require(names == {'result.json'}, 'Worker success without complete output')
            result = load(payload / 'result.json')
            require(term['status'] == validate_result(case, arm, folder, result, job, host), 'Changed solver terminal status')
        else:
            require((term['status'] == 'worker_error' and type(term['exit_code']) is int and term['exit_code'] != 0)
                    or (term['status'] == 'wall_timeout' and term['exit_code'] is None), 'Invalid outer failure terminal')
    return (term, result), {p.relative_to(RUN).as_posix(): digest(p) for p in paths}


def collect(cases):
    launch = checked_file(RUN / 'launch.json', 1 << 16)
    launch_doc = load(launch)
    require(launch_doc['registration_sha256'] == digest(REG) and set(launch_doc['host_namespaces']) == set(NAMESPACES), 'Worker launch changed')
    require({p.name for p in (RUN / 'scenes').iterdir()} == set(fate.COUNTS), 'Missing development cohort')
    for cohort in fate.COUNTS:
        require({p.name for p in (RUN / 'scenes' / cohort).iterdir()} == {c.sid for c in cases if c.cohort == cohort}, 'Scene roster changed')
    hashes, data, shared = {launch.name: digest(launch)}, {}, {}
    for case in cases:
        require({p.name for p in arm_folder(case, method.CONTROL).parent.iterdir()} == set(method.ARMS), 'Incomplete paired terminals')
        arms = {}
        for arm in method.ARMS:
            arms[arm], files = read_arm(case, arm, launch_doc['host_namespaces'])
            hashes.update(files)
        shared[case.key] = check_shared(*(arms[a][1] for a in method.ARMS))
        data[case.key] = arms
    return {'registration_sha256': digest(REG), 'roster': [c.key for c in cases], 'files_sha256': hashes,
            'shared_completed_mappings': shared}, data


def locked_cases(cases):
    path = checked_file(RUN / LOCK, 2**20)
    sha = digest(path)
    lock = load(path)
    allowed = {'launch.json'}
    for c in cases:
        suffixes = ('terminal.json',) if c.batch is None else (
            'terminal.json', 'job.json', 'raw_view.json', 'worker.log', 'payload/result.json', 'payload/result.pending')
        allowed.update(f'scenes/{c.key}/{arm}/{name}' for arm in method.ARMS for name in suffixes)
    require(lock['files_sha256'].keys() <= allowed, 'Unexpected path in paired prediction lock')
    check_hashes(RUN, lock['files_sha256'])
    current, rows = collect(cases)
    require(lock == current and digest(path) == sha, 'Incomplete or changed paired prediction lock')
    return sha, lock, rows


def labels_for(cases):
    train, rank, dev = (pinned_document(p, LABEL_PINS[p]) for p in (fate.LABELS, fate.RANK_SCORE, fate.DEV_SCORE))
    require(train['prediction_lock_sha256'] == fate.prior.BASE_LOCK_SHA and rank['prediction_lock_sha256'] == fate.TRAIN_LOCK_SHA
            and rank['label_receipt_sha256'] == LABEL_PINS[fate.LABELS] and dev['prediction_lock_sha256'] == fate.DEV_LOCK_SHA,
            'Development labels do not bind to the expected predictions')
    t, r, d = ({x['opaque_id']: x for x in seq} for seq in (train['sequences'], rank['sequences'][method.CONTROL], dev['rows']))
    require(list(t) == list(r) == [c.sid for c in cases if c.cohort == 'v4_train_control']
            and list(d) == [c.sid for c in cases if c.cohort == 'v4_1_dev_only'], 'Labels changed the development roster')
    data = {}
    for c in cases:
        if c.sid in t:
            target, archived = t[c.sid], r[c.sid]
            require(target['design_n'] == archived['design_n'] == c.design_n and target['admitted'] == (c.batch is not None),
                    'Train label is not the frozen row')
        else:
            require(d[c.sid]['n'] == c.design_n and d[c.sid]['terminal'] == 'candidate', 'Dev label is not the frozen row')
            target = archived = d[c.sid]['score']
        stable = fate.stable_ids(c, target)
        original = fate._score_edges({'pred': c.pred, 'admitted': c.batch is not None, 'frozen_ids': c.frozen_ids}, target, stable)
        require(all(archived[k] == original[k] for k in original), 'Original edge score did not replay')
        data[c.key] = (target, stable, original)
    return data


def score_arm(case, terminal, result, target, stable, mapping):
    status = terminal['status']
    trace = result['prediction'] if result else None
    pred = trace if status in OK else None  # Partial results remain locked but are not reported as successful candidates.
    score = fate._score_edges({'pred': pred, 'admitted': case.batch is not None, 'frozen_ids': case.frozen_ids}, target, stable)
    diag = trace['diagnostics'] if trace else {}
    costs = result['rank_costs_lexicographic'] if result else []
    full_rank = bool(case.batch and len(costs) == math.factorial(len(case.batch.ids_a)) and diag['rank_wall_s'] is not None)
    rank, proxy = fate.exact_rank(mapping, costs) if full_rank and mapping is not None else (None, None)
    fit, winner = None, False
    if status in OK and mapping is not None:
        fits = {tuple(r['mapping_columns']): r for r in diag['candidates']}
        fit, winner = fits.get(mapping), mapping == next(iter(fits), None)
    kept = fit['J'] if fit else None
    selected_rank = None
    if status in OK and mapping is not None:
        selected_rank = next((i for i, row in enumerate(diag['ranked_beam'], 1)
                              if tuple(row['mapping_columns']) == mapping), None)
    in_beam = selected_rank is not None
    if status not in OK:
        stage = status
    elif rank is None:
        stage = 'correct_bijection_not_identifiable'
    elif not in_beam:
        stage = 'outside_beam'
    elif kept is None:
        stage = 'no_positive_depth_candidate'
    else:
        stage = 'selected' if winner else 'positive_depth_not_selected'
    require(not score['scene_exact'] or winner, 'Whole-scene match differs from correct anonymous mapping')
    return {'terminal': status, 'original_norm_r2_rank': rank, 'proxy_J': proxy, 'selected_beam_position': selected_rank,
            'correct_in_top32': in_beam, 'original_norm_r2_in_top32': rank is not None and rank <= WIDTH,
            'correct_in_original_pool128': rank is not None and rank <= method.POOL_WIDTH, 'fate': stage, 'correct_retained_J': kept, 'winner_J': pred['J'] if pred else None,
            'correct_mapping_won': winner, 'scene_exact': score['scene_exact'], 'prediction_present': score['prediction_present'],
            'edges': {k: score['edges'][k] for k in ('TP', 'FP', 'FN')}, 'losses': score['losses'],
            'solver_wall_s': trace['elapsed_s'] if trace else None, 'rank_wall_s': diag.get('rank_wall_s'),
            'probe_wall_s': diag.get('probe_wall_s'),
            'refinement_wall_s': diag.get('refinement_wall_s', trace['elapsed_s'] - diag['rank_wall_s']
                                          if trace and diag['rank_wall_s'] is not None else None),
            'worker_wall_s': terminal['worker_wall_s'],
            'peak_rss_kib': result['resources']['peak_rss_kib'] if result else None}


def summarize(rows):
    out = {}
    for cohort, count in fate.COUNTS.items():
        group = [row for row in rows if row['cohort'] == cohort]
        require(len(group) == count, 'Full cohort denominator cannot change')
        arms = {}
        for arm in method.ARMS:
            x = [r['arms'][arm] for r in group]
            times = {k: [r[k] for r in x if r[k] is not None] for k in
                     ('solver_wall_s', 'rank_wall_s', 'probe_wall_s', 'refinement_wall_s', 'worker_wall_s', 'peak_rss_kib')}
            arms[arm] = {k: sum(r[k] for r in x) for k in ('correct_in_top32', 'original_norm_r2_in_top32', 'correct_in_original_pool128',
                                      'correct_mapping_won', 'scene_exact', 'prediction_present')}
            arms[arm].update(edges={k: sum(r['edges'][k] for r in x) for k in ('TP', 'FP', 'FN')},
                             fates=dict(sorted(Counter(r['fate'] for r in x).items())),
                             in_beam_failed=dict(sorted(Counter(r['fate'] for r in x if r['correct_in_top32'] and not r['correct_mapping_won']).items())),
                             timing={k: {'n': len(v), 'median': median(v) if v else None, 'max': max(v) if v else None} for k, v in times.items()})
        a, b = method.ARMS

        def changes(key, before, after):
            return [r['opaque_id'] for r in group if r['arms'][a][key] is before and r['arms'][b][key] is after]

        out[cohort] = {'families': count, 'admitted': sum(r['admitted'] for r in group),
                       'rank_denominator': sum(r['correct_bijection_identifiable'] for r in group), 'arms': arms,
                       'gains_scene_exact': changes('scene_exact', False, True), 'losses_scene_exact': changes('scene_exact', True, False),
                       'gains_anonymous': changes('correct_mapping_won', False, True), 'losses_anonymous': changes('correct_mapping_won', True, False),
                       'entered_beam': changes('correct_in_top32', False, True), 'left_beam': changes('correct_in_top32', True, False),
                       'fp_change': arms[b]['edges']['FP'] - arms[a]['edges']['FP']}
    return out


def decision(cohorts):
    reasons = []
    if any(FAIL & data['fates'].keys() for c in cohorts.values() for data in c['arms'].values()):
        reasons.append('PAIR_HAS_WORKER_OR_SOLVER_FAILURE')
    if any(c['losses_scene_exact'] or c['losses_anonymous'] for c in cohorts.values()):
        reasons.append('PRIOR_CORRECT_CASE_REGRESSED')
    if any(c['fp_change'] > 0 for c in cohorts.values()):
        reasons.append('FP_INCREASED_IN_A_COHORT')
    if not any(len(c['gains_scene_exact']) > len(c['losses_scene_exact']) for c in cohorts.values()):
        reasons.append('NO_NET_WHOLE_SCENE_GAIN')
    return {'status': 'STOP_VARIANT' if reasons else 'RETAIN_DEVELOPMENT_CANDIDATE_ONLY', 'reasons': reasons,
            'formal_rerun_or_promotion': False}


def evaluate(cases):
    sha, lock, paired = locked_cases(cases)  # The only path to the scores fails closed here first.
    labels = labels_for(cases)
    rows = []
    for case in cases:
        target, stable, original = labels[case.key]
        b = case.batch
        correct = fate.complete_mapping(b.ids_a, b.ids_b, stable, set(target['common_ids'])) if b else None
        arms = {a: score_arm(case, *paired[case.key][a], target, stable, correct) for a in method.ARMS}
        ctrl = arms[method.CONTROL]
        if ctrl['terminal'] not in FAIL:
            require(all(ctrl[k] == original[k] for k in ('scene_exact', 'losses', 'prediction_present'))
                    and all(ctrl['edges'][k] == original['edges'][k] for k in ctrl['edges']), 'Control scoring changed')
        rows.append({'cohort': case.cohort, 'opaque_id': case.sid, 'admitted': b is not None,
                     'design_n': case.design_n, 'actual_n': len(b.ids_a) if b else None,
                     'correct_bijection_identifiable': correct is not None, 'common_count': len(target['common_ids']),
                     'shared_completed_mappings': lock['shared_completed_mappings'][case.key], 'arms': arms})
    cohorts = summarize(rows)
    require(digest(RUN / LOCK) == sha, 'Prediction lock changed during scoring')
    return {'prediction_lock_sha256': sha, 'registration_sha256': digest(REG), 'cohorts': cohorts, 'rows': rows,
            'decision': decision(cohorts), 'scope': 'cached_track_geometry_solver_only', 'training': False,
            'formal_roles_opened': False, 'raw_images_or_truth_archives_opened': False,
            'confirmation_count': 0, 'false_confirmation_risk': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'score', 'verify'))
    parser.add_argument('--artificial')
    args = parser.parse_args()
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN), 'Use shuangxing and the dedicated screen')
    os.umask(0o077)
    require(digest(fate.REG) == FATE_REG_SHA, 'Prior development registration changed')
    fate.require_registration()
    if args.step == 'prepare':
        require(args.artificial and not RUN.exists() and not REG.exists() and not RECEIPT.exists(), 'Existing attempt or no artificial acceptance')
        artificial = Path(args.artificial).resolve()
        accepted = artifact_acceptance(artificial)
        cases = fate.public_cases()
        reg = registration(cases, accepted)
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        create(RUN / 'artificial.json', artificial.read_bytes())
        require(digest(RUN / 'artificial.json') == accepted, 'Artificial acceptance changed while copying')
        for p in APP:
            path = RUN / 'app' / p
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            create(path, (ROOT / p).read_bytes())
        check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
        dump(REG, reg)
        print('Artificial acceptance and pose-reranking registration frozen', flush=True)
        return
    cases = fate.public_cases()
    require_registration(cases)
    if args.step == 'predict':
        host = namespace_ids()
        dump(RUN / 'launch.json', {**context(), 'host_namespaces': host, 'registration_sha256': digest(REG)})
        index = 0
        for case in cases:
            for arm in (method.ARMS if index % 2 == 0 else method.ARMS[::-1]):
                run_arm(case, arm, host)
            index += case.batch is not None
        lock, _ = collect(cases)
        require_registration(cases)
        dump(RUN / LOCK, lock)
        print('Both complete rosters, their predictions and failure terminals locked before labels', flush=True)
    elif args.step == 'score':
        require(not (RUN / EVAL).exists() and not RECEIPT.exists(), 'Existing evaluation or receipt')
        out = evaluate(cases)
        dump(RUN / EVAL, out)
        for cohort, r in out['cohorts'].items():
            print(cohort, r, flush=True)
        print(out['decision'], flush=True)
    else:
        current = evaluate(cases)
        require(current == load(checked_file(RUN / EVAL, FILE_BYTES)), 'Independent locked scoring replay differed')
        dump(RECEIPT, {**{k: v for k, v in current.items() if k != 'rows'}, 'evaluation_sha256': digest(RUN / EVAL),
                       'independent_locked_score_replay_matched': True, 'screen': os.environ['STY']})
        print('Independent locked-score replay matched', flush=True)


if __name__ == '__main__':
    main()
