"""Run one frozen K=2 versus K=3 joint-refit development contrast."""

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

import run_v4_best_feasible_dev as stage_b
import run_v4_rank_fate_dev as fate
import run_v4_seed_trace_dev as stage_a
from dualstar.baselines import g0_v4_k3_joint as method
from dualstar.io.v4_candidate import admit_candidate, admission_configuration, canonical_json
from run_v4_1_sealed_batch import PYTHON, create, dump, sync_dir
from run_v4_pose_rerank_dev import _same_control, labels_for, raw_view
from v4_1_select_chain import context
from v4_1_select_inputs import checked_file, pinned_document
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, namespace_ids
from v4_k3_joint_audit import audit_trace
from v4_k3_joint_dev_worker import FILE_BYTES, MEMORY_BYTES, job_for
from v4_k3_joint_sources import sources_for

ID = '20261123_v4_k3_joint_dev_v1'
SCREEN = 'shuangxing_v4_k3_joint_dev_v1_20261123'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
PARITY, LOCK, EVAL = 'k2_parity_frozen.json', 'predictions_frozen.json', 'evaluation.json'
CONTROL, VARIANT = ARMS = (method.control.ARM, method.ARM)
CFGS = {CONTROL: stage_a.CFG, VARIANT: method.configuration()}
WORKER = 'scripts/v4_k3_joint_dev_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/baselines/g0_v4_k3_joint.py')
APP = (*stage_a.APP, *EXTRA)
TEST = 'dualstar_assoc/tests/test_v4_k3_joint_dev.py'
ARTIFICIAL = 'scripts/v4_k3_joint_artificial.py'
SPEC = 'docs/审查附件/v4三历元联合重拟合开发诊断规格_v1.0.md'
ART_SOURCES = (*EXTRA, TEST, ARTIFICIAL, SPEC, 'scripts/v4_k3_joint_audit.py',
               'scripts/v4_k3_joint_sources.py', 'dualstar_assoc/tests/test_v4_k3_fixed_pose_dev.py')
SOURCES = (*APP, *ART_SOURCES, 'scripts/run_v4_k3_joint_dev.py', 'scripts/run_v4_k3_joint_dev_screen.sh',
           'scripts/run_v4_k3_fixed_pose_dev.py', 'scripts/run_v4_tracklets_train.py')
B_REG_SHA = 'f72febf7924e2615d368acdda25c2f0f2ecd30477332f2f6dc1b0e971c43b952'
WALL_S = stage_a.WALL_S
FAIL = stage_b.FAIL | {'missing_middle'}


def registration(cases, inputs, accepted):
    stage_a.require_registration(cases)
    require(digest(stage_a.REG) == stage_b.A_REG_SHA and digest(stage_a.RUN / LOCK) == stage_b.A_LOCK_SHA,
            'Stage A registration or lock changed')
    parent = pinned_document(stage_b.REG, B_REG_SHA)
    prior = load(stage_a.REG)
    sources = parent['source_sha256'] | {p: digest(ROOT / p) for p in set(SOURCES) - parent['source_sha256'].keys()}
    check_hashes(ROOT, sources)
    require(CFGS[CONTROL] == prior['solver'] and runtime_versions() == prior['runtime']
            and set(CFGS[VARIANT]) == {*CFGS[CONTROL], 'fit_epochs_s', 'ranking_and_seed_input'}
            and all(CFGS[VARIANT][k] == v for k, v in CFGS[CONTROL].items() if k != 'method'),
            'Scope, original algorithm or runtime changed')
    public = {}
    for c in cases:
        doc, missing, pins = inputs[c.key]
        public[c.key] = {'middle_sha256': sha256(canonical_json(doc)).hexdigest() if doc is not None else None,
                         'missing_track_ids': missing, 'source_sha256': pins}
    return {'id': ID, 'source_sha256': sources, 'artificial_acceptance_sha256': accepted,
            'stage_a_registration_sha256': stage_b.A_REG_SHA, 'stage_a_prediction_lock_sha256': stage_b.A_LOCK_SHA,
            'stage_b_registration_sha256': B_REG_SHA, 'runtime': runtime_versions(), 'solvers': CFGS,
            'admission': admission_configuration(), 'roster': stage_a.roster(cases), 'public_middle': public,
            'resources': {'threads': 1, 'solver_s': CFGS[CONTROL]['budget_s'], 'worker_wall_s': WALL_S,
                          'address_space_bytes': MEMORY_BYTES, 'file_size_bytes': FILE_BYTES},
            'execution_order': 'isolated_complete_k2_parity_before_any_k3_worker',
            'label_receipts_after_lock_only': prior['label_receipts_after_lock_only'],
            'gate': 'same_nominal_roster_net_whole_scene_gain_no_regressions_fp_increase_missing_or_failures',
            'may_open_formal_inputs_raw_pixels_or_truth_archives': False, 'may_confirm_or_promote_to_formal': False}


def acceptance(path):
    p = checked_file(path, 1 << 16)
    rec = load(p)
    require(rec['status'] == 'ARTIFICIAL_JOINT_REFIT_ACCEPTANCE_PASSED' and not rec['formal_or_development_inputs_read']
            and rec['runtime'] == runtime_versions() and rec['screen'] == os.environ['STY']
            and rec['source_sha256'] == {f: digest(ROOT / f) for f in ART_SOURCES}, 'Wrong synthetic acceptance')
    return digest(p)


def command(case, folder, arm):
    argv = fate.prior._command(case.sid, folder)
    binds = {f'/app/{p}': str(RUN / 'app' / p) for p in fate.prior.APP_FILES}
    for i, arg in enumerate(argv[:-2]):
        if arg == '--ro-bind' and argv[i + 2] in binds:
            argv[i + 1] = binds.pop(argv[i + 2])
    require(not binds and argv[-2] == f'/app/{fate.prior.WORKER}', 'Changed isolation command layout')
    files = {f'/app/{p}': RUN / 'app' / p for p in stage_a.EXTRA}
    if arm == VARIANT:
        files.update({f'/app/{p}': RUN / 'app' / p for p in EXTRA})
        files[f'/input/{case.sid}/middle.json'] = folder / 'middle.json'
    at = argv.index('--bind')
    argv[at:at] = [x for dest, src in files.items() for x in ('--ro-bind', str(src), dest)]
    argv[-2] = f'/app/{stage_a.WORKER if arm == CONTROL else WORKER}'
    argv.insert(argv.index('/usr/bin/prlimit') + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return argv


def request(case, arm, middle):
    raw = raw_view(case.batch)
    if arm == CONTROL:
        return {'raw_view.json': raw}, stage_a.job_for(raw)
    extra = canonical_json(middle)
    return {'raw_view.json': raw, 'middle.json': extra}, job_for(raw, extra)


def validate(case, arm, folder, job, result, host, ref, middle):
    costs = ref['rank_costs_lexicographic']
    pred, traces = result['prediction'], result['mapping_traces']
    if arm == CONTROL:
        status = stage_a.validate_result(case, folder, job, result, host, costs)
        if status in stage_a.OK:
            require(_same_control(pred, ref['prediction']) and traces == ref['mapping_traces'], 'K=2 Stage A parity failed')
        return status, stage_a.validate_trace(pred, traces)

    require(set(result) == {'version', 'prediction', 'mapping_traces', 'rank_costs_lexicographic', 'admission',
                            'isolation', 'job_sha256', 'resources'} and result['version'] == method.VERSION
            and result['job_sha256'] == digest(folder / 'job.json'), 'Invalid K=3 worker result binding')
    extra = {*(f'/app/{p}' for p in (*stage_a.EXTRA, *EXTRA)), f'/input/{case.sid}/middle.json'}
    iso, res = (result[k] for k in ('isolation', 'resources'))
    found = [(p, set(m.split(','))) for p, m in iso['mounts'] if p in extra]
    require(len(found) == len(extra) and {p for p, _ in found} == extra
            and all('ro' in m and 'rw' not in m for _, m in found), 'Unexpected extra K=3 worker mounts')
    fate.prior._check_isolation(case.sid, {**iso, 'mounts': [m for m in iso['mounts'] if m[0] not in extra]}, host)
    require(res['address_space_bytes'] == MEMORY_BYTES and res['file_size_bytes'] == FILE_BYTES and res['opencv_threads'] == 1
            and set(res['library_threads']) == {1} and 0 < res['peak_rss_kib'] <= MEMORY_BYTES // 1024, 'Worker limits changed')
    b, admission = admit_candidate(load(folder / 'raw_view.json'), scene_id=case.sid, tracking_sha256=job['tracking_sha256'])
    require(b is not None and b.input_hash == case.batch.input_hash and result['admission'] == admission, 'Original admission changed')
    joint = method.attach_middle(b, middle)
    d, actual = pred['diagnostics'], result['rank_costs_lexicographic']
    require(pred['input_hash'] == joint.input_hash == job['middle_sha256'] and pred['scene_id'] == case.sid
            and pred['method'] == method.VERSION and pred['objective_version'] == CFGS[VARIANT]['objective_version']
            and pred['confirmation_policy'] == 'candidate_only', 'K=3 prediction does not bind to the frozen inputs')
    require(len(actual) == d['mappings_ranked'] and actual == costs[:len(actual)]
            and (d['timed_out'] or actual == costs) and math.isfinite(pred['elapsed_s']) and pred['elapsed_s'] >= 0
            and (d['rank_wall_s'] is None or 0 <= d['rank_wall_s'] <= pred['elapsed_s']), 'Changed rank table or invalid timing')
    fate._check_prediction(pred, joint, CFGS[VARIANT])
    proof = audit_trace(joint, pred, traces, ref)
    if d['timed_out']:
        return 'solver_timeout', proof
    if d['refinement_errors']:
        return 'numeric_error', proof
    return ('candidate' if pred['state'] == 'candidate_only' else 'undetermined'), proof


def location(case, arm):
    return RUN / 'scenes' / arm / case.key


def binding(case, arm, middle):
    return {'arm': arm, **stage_a.roster([case])[0], 'middle_sha256': sha256(canonical_json(middle)).hexdigest()
            if arm == VARIANT and middle is not None else None}


def skipped(case, arm, middle):
    return 'not_admitted' if case.batch is None else 'missing_middle' if arm == VARIANT and middle is None else None


def run_arm(case, arm, middle, host, ref):
    folder = location(case, arm)
    folder.mkdir(parents=True, mode=0o700)
    fields = binding(case, arm, middle)
    if skip := skipped(case, arm, middle):
        dump(folder / 'terminal.json', {**fields, 'status': skip, 'wall_s': None, 'exit_code': None})
        print(f'{case.key} {arm} {skip}', flush=True)
        return
    files, job = request(case, arm, middle)
    for name, data in files.items():
        create(folder / name, data)
    dump(folder / 'job.json', job)
    (folder / 'payload').mkdir(mode=0o700)
    print(f'{case.key} {arm} start', flush=True)
    start = monotonic()
    with (folder / 'worker.log').open('xb') as log:
        try:
            rc = subprocess.run(command(case, folder, arm), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, timeout=WALL_S, check=False).returncode
            status = 'worker_error' if rc else None
        except subprocess.TimeoutExpired:
            status, rc = 'wall_timeout', None
    wall = monotonic() - start
    if status is None:
        try:
            result = load(checked_file(folder / 'payload/result.json', FILE_BYTES))
            status, _ = validate(case, arm, folder, job, result, host, ref, middle)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            dump(folder / 'terminal.json', {**fields, 'status': 'invalid_worker_result', 'detail': str(exc),
                                           'wall_s': wall, 'exit_code': rc})
            raise
    dump(folder / 'terminal.json', {**fields, 'status': status, 'wall_s': wall, 'exit_code': rc})
    print(f'{case.key} {arm} {status} worker_wall_s={wall:.3f}', flush=True)


def read_arm(case, arm, middle, host, ref):
    folder = location(case, arm)
    terminal = checked_file(folder / 'terminal.json', 1 << 16)
    term = load(terminal)
    fields = binding(case, arm, middle)
    require(set(term) == {*fields, 'status', 'wall_s', 'exit_code'} and all(term[k] == v for k, v in fields.items()),
            'Terminal binds to different inputs')
    paths, result, proof = [terminal], None, {}
    names = {p.name for p in folder.iterdir()}
    if skip := skipped(case, arm, middle):
        require(names == {'terminal.json'} and term['status'] == skip and term['wall_s'] is None and term['exit_code'] is None,
                'An ineligible scene was executed')
    else:
        files, job = request(case, arm, middle)
        require(names == {'terminal.json', 'job.json', 'worker.log', 'payload', *files}
                and math.isfinite(term['wall_s']) and term['wall_s'] >= 0, 'Invalid worker output directory')
        paths.extend(checked_file(folder / n, FILE_BYTES if n != 'worker.log' else None) for n in (*files, 'job.json', 'worker.log'))
        require(all((folder / k).read_bytes() == v for k, v in files.items()) and load(folder / 'job.json') == job,
                'Anonymous worker inputs changed')
        payload = folder / 'payload'
        names = {p.name for p in payload.iterdir()}
        require(payload.resolve() == payload and len(names) <= 1 and names <= {'result.json', 'result.pending'}, 'Unexpected worker payload')
        paths.extend(checked_file(payload / k, FILE_BYTES) for k in names)
        if term['exit_code'] == 0:
            require(names == {'result.json'}, 'Missing successful worker result')
            result = load(payload / 'result.json')
            status, proof = validate(case, arm, folder, job, result, host, ref, middle)
            require(status == term['status'], 'Solver terminal changed')
        else:
            require((term['status'] == 'wall_timeout' and term['exit_code'] is None) or
                    (term['status'] == 'worker_error' and type(term['exit_code']) is int and term['exit_code'] != 0),
                    'Invalid worker failure terminal')
    return (term, result, proof), {p.relative_to(RUN).as_posix(): digest(p) for p in paths}


def collect_arm(cases, inputs, refs, arm, host):
    root = RUN / 'scenes' / arm
    require({p.name for p in root.iterdir()} == set(fate.COUNTS), 'Cohorts changed')
    for cohort in fate.COUNTS:
        require({p.name for p in (root / cohort).iterdir()} == {c.sid for c in cases if c.cohort == cohort}, 'Roster changed')
    rows, hashes = {}, {}
    for c in cases:
        rows[c.key], files = read_arm(c, arm, inputs[c.key][0], host, refs[c.key][1])
        hashes.update(files)
    return rows, hashes


def launch_document():
    path = checked_file(RUN / 'launch.json', 1 << 16)
    launch = load(path)
    require(launch['registration_sha256'] == digest(REG) and set(launch['host_namespaces']) == set(NAMESPACES), 'Launch changed')
    return launch['host_namespaces'], digest(path)


def control_document(cases, inputs, refs, host, launch_sha):
    rows, files = collect_arm(cases, inputs, refs, CONTROL, host)
    require(all(rows[c.key][0]['status'] == refs[c.key][0]['status'] for c in cases),
            'K=2 controls did not all reproduce Stage A; the K=3 arm must not start')
    return {'registration_sha256': digest(REG), 'stage_a_prediction_lock_sha256': stage_b.A_LOCK_SHA,
            'roster': stage_a.roster(cases), 'status': 'ALL_K2_NON_TIMING_OUTPUTS_AND_SEEDS_MATCH_STAGE_A',
            'files_sha256': {'launch.json': launch_sha, **files}}, rows


def verify_parity(cases, inputs, refs, host, launch_sha):
    path = checked_file(RUN / PARITY, 2 << 20)
    sha = digest(path)
    current, rows = control_document(cases, inputs, refs, host, launch_sha)
    require(load(path) == current and digest(path) == sha, 'Missing or changed complete K=2 parity lock')
    return sha, current, rows


def pair_document(cases, inputs, refs):
    host, launch_sha = launch_document()
    parity, control, rows2 = verify_parity(cases, inputs, refs, host, launch_sha)
    require({p.name for p in (RUN / 'scenes').iterdir()} == set(ARMS), 'Incomplete arms')
    rows3, files = collect_arm(cases, inputs, refs, VARIANT, host)
    doc = {**control, 'status': 'COMPLETE_FIXED_ROSTER_PAIRED_TERMINALS', 'k2_parity_sha256': parity,
           'files_sha256': {PARITY: parity, **control['files_sha256'], **files}}
    return doc, {c.key: {CONTROL: rows2[c.key], VARIANT: rows3[c.key]} for c in cases}


def locked_cases(cases, inputs, refs):
    path = checked_file(RUN / LOCK, 2 << 20)
    sha = digest(path)
    current, rows = pair_document(cases, inputs, refs)
    require(load(path) == current and digest(path) == sha, 'Incomplete or changed paired prediction lock')
    return sha, current, rows


def summarize(rows):
    cohorts = {}
    for cohort, total in fate.COUNTS.items():
        group = [r for r in rows if r['cohort'] == cohort]
        require(len(group) == total, 'Changed score denominator')
        arms = {}
        for arm in ARMS:
            arr = [r['arms'][arm] for r in group]
            proof = Counter()
            for a in arr:
                proof.update(a['proof'])
            arms[arm] = {k: sum(a[k] for a in arr) for k in ('scene_exact', 'correct_mapping_won', 'correct_in_top32', 'prediction_present')}
            arms[arm].update(edges={k: sum(a['edges'][k] for a in arr) for k in ('TP', 'FP', 'FN')},
                             failures=sum(a['terminal'] in FAIL for a in arr), proof=dict(proof),
                             terminals=dict(sorted(Counter(a['terminal'] for a in arr).items())),
                             fates=dict(sorted(Counter(a['fate'] for a in arr).items())),
                             resources={k: {'median': median(v), 'max': max(v)} if (v := [a[k] for a in arr if a[k] is not None]) else None
                                        for k in ('solver_s', 'rank_s', 'worker_s', 'peak_rss_kib')})

        def changed(key, old):
            return [r['opaque_id'] for r in group if r['arms'][CONTROL][key] is old and r['arms'][VARIANT][key] is not old]

        cohorts[cohort] = {'families': total, 'admitted': sum(r['admitted'] for r in group),
                           'middle_complete': sum(r['middle_complete'] for r in group), 'arms': arms,
                           'gains_scene_exact': changed('scene_exact', False), 'losses_scene_exact': changed('scene_exact', True),
                           'gains_anonymous': changed('correct_mapping_won', False), 'losses_anonymous': changed('correct_mapping_won', True),
                           'fp_change': arms[VARIANT]['edges']['FP'] - arms[CONTROL]['edges']['FP']}
    return cohorts


def evaluate(cases, inputs, refs):
    sha, lock, data = locked_cases(cases, inputs, refs)
    labels = labels_for(cases)
    rows = []
    for c in cases:
        target, stable, original = labels[c.key]
        b = c.batch
        truth = fate.complete_mapping(b.ids_a, b.ids_b, stable, set(target['common_ids'])) if b else None
        arms = {}
        for k, a in enumerate(ARMS, 2):
            r = stage_b.score_arm(c, data[c.key][a], target, stable, truth)
            count = k * len(b.ids_a) if b else None
            right, wrong = r['correct_fit'], r['closest_wrong_fit']
            r['wrong_minus_correct_J_per_pair'] = (wrong['J'] - right['J']) / count if right and wrong else None
            r['fit_pair_count'] = count if data[c.key][a][1] is not None else None
            arms[a] = r
        control = arms[CONTROL]
        require(all(control[k] == original[k] for k in ('scene_exact', 'losses', 'prediction_present'))
                and all(control['edges'][k] == original['edges'][k] for k in control['edges']), 'Frozen control scores changed')
        rows.append({'cohort': c.cohort, 'opaque_id': c.sid, 'admitted': b is not None, 'middle_complete': inputs[c.key][0] is not None,
                     'middle_missing_track_ids': inputs[c.key][1], 'arms': arms})
    cohorts = summarize(rows)
    require(digest(RUN / LOCK) == sha, 'Prediction lock changed during scoring')
    return {'registration_sha256': digest(REG), 'prediction_lock_sha256': sha, 'k2_parity_sha256': lock['k2_parity_sha256'],
            'stage_a_prediction_lock_sha256': stage_b.A_LOCK_SHA, 'cohorts': cohorts, 'rows': rows,
            'decision': stage_b.decision(cohorts), 'confirmation_count': 0, 'training': False,
            'formal_roles_opened': False, 'raw_images_or_truth_archives_opened': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'score', 'verify'))
    parser.add_argument('--artificial', type=Path)
    args = parser.parse_args()
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN), 'Use shuangxing and the registered screen')
    os.umask(0o077)
    if args.step == 'prepare':
        require(args.artificial and all(not p.exists() and not p.is_symlink() for p in (RUN, REG, RECEIPT)), 'Already registered or no synthetic acceptance')
        accepted = acceptance(args.artificial.resolve())
    else:
        accepted = digest(checked_file(RUN / 'artificial.json', 1 << 16))
    cases = fate.public_cases()
    inputs = sources_for(cases)
    reg = registration(cases, inputs, accepted)
    if args.step == 'prepare':
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        create(RUN / 'artificial.json', args.artificial.read_bytes())
        require(digest(RUN / 'artificial.json') == accepted, 'Synthetic receipt changed')
        for name in APP:
            p = RUN / 'app' / name
            p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            create(p, (ROOT / name).read_bytes())
        check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
        dump(REG, reg)
        print('Frozen development roster, original inputs and 60 s middle exposure registered', flush=True)
        return
    require(load(checked_file(REG, 2 << 20)) == reg, 'Registered sources, config or observation receipts changed')
    check_hashes(RUN / 'app', {p: reg['source_sha256'][p] for p in APP})
    old_lock, refs = stage_a.locked_cases(cases)
    require(old_lock == stage_b.A_LOCK_SHA, 'Stage A binding changed')
    if args.step == 'predict':
        host = namespace_ids()
        dump(RUN / 'launch.json', {**context(), 'registration_sha256': digest(REG), 'host_namespaces': host})
        for c in cases:
            run_arm(c, CONTROL, None, host, refs[c.key][1])
        launch_sha = digest(RUN / 'launch.json')
        parity, _ = control_document(cases, inputs, refs, host, launch_sha)
        dump(RUN / PARITY, parity)
        verify_parity(cases, inputs, refs, host, launch_sha)
        print('All K=2 controls equal Stage A; parity locked before K=3', flush=True)
        for c in cases:
            run_arm(c, VARIANT, inputs[c.key][0], host, refs[c.key][1])
        lock, _ = pair_document(cases, inputs, refs)
        check_hashes(ROOT, reg['source_sha256'])
        dump(RUN / LOCK, lock)
        print('All development predictions locked before label reads', flush=True)
    elif args.step == 'score':
        score = evaluate(cases, inputs, refs)
        dump(RUN / EVAL, score)
        for cohort, row in score['cohorts'].items():
            print(cohort, json.dumps(row, sort_keys=True), flush=True)
        print(score['decision'], flush=True)
    else:
        score = evaluate(cases, inputs, refs)
        require(load(checked_file(RUN / EVAL, FILE_BYTES)) == score, 'Independent locked scoring differed')
        dump(RECEIPT, {k: v for k, v in score.items() if k != 'rows'} |
             {'evaluation_sha256': digest(RUN / EVAL), 'independent_locked_score_replay_matched': True, 'screen': os.environ['STY']})
        print('Independent paired scoring replay matched', flush=True)


if __name__ == '__main__':
    main()
