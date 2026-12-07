"""Register, generate, and lock the 32-family UA/UAC/UAF development comparison."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import importlib
import json
import math
import os
import re
import stat
import sys

import run_v4_affine_trial as affine
import run_v4_affine_replication as affine_replication
import run_v4_ua_bridge_pair as artifacts
import register_v4_ua_uac_uaf_fallback_replication_v1_1_20261202 as protocol
import v4_ua_uac_uaf_fallback_replication_generation_v1_1_20261202 as generation
import v4_adaptive_fallback_trial_worker as adaptive_worker
from preflight_v4_affine_replication_20261130 import DRAFT, OLD_DRAFT, REVIEW, planned_cohort
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, RUN, DATA, STAGE, PUBLIC = (generation.ROOT, generation.RUN, generation.DATA,
                                  generation.STAGE, generation.PUBLIC)
ID, NAMESPACE, ARMS, SLOTS, KNOWN = (generation.ID, generation.NAMESPACE, generation.ARMS,
                                     generation.SLOTS, generation.KNOWN)
runner, bind = affine.runner, affine.bind
reusable, executor = runner.reusable, runner.executor
LOCK, ORDER = reusable.LOCK, reusable.ORDER
SHARED = 'shared_tracking_sha256'
PRED, REG, SMOKE, PRECHECK, PRESAMPLING, SCORE = (RUN / name for name in (
    'predictions', 'prediction_registration.json', 'engineering_smoke_retry7',
    'engineering_preflight_retry1.json', 'presampling_registration_retry1.json', 'scoring'))
LOCK_KIND = f'{ID}_public_predictions_v1'
VERIFY_KIND = f'{ID}_readonly_prediction_verification_v1'
SMOKE_KIND = f'{ID}_public_smoke_v1'
PARALLEL = 4
TERMINALS = len(ARMS) * len(SLOTS)
ENTRY = 'scripts/run_v4_ua_uac_uaf_fallback_replication_20261202.py'
SCORER = 'scripts/run_v4_ua_uac_uaf_fallback_replication_scoring_20261202.py'
LAUNCHER = 'scripts/run_v4_ua_uac_uaf_fallback_replication_screen_20261202.sh'
REGISTRAR = 'scripts/register_v4_ua_uac_uaf_fallback_replication_v1_1_20261202.py'
CATALOG_AUDIT = 'scripts/audit_v4_ua_uaf_fallback_catalog_20261202.py'
WORKER = 'scripts/v4_adaptive_fallback_trial_worker.py'
MODEL = 'dualstar_assoc/dualstar/baselines/g0_v4_adaptive_baseline_fallback.py'
ADAPTIVE_MODEL = 'dualstar_assoc/dualstar/baselines/g0_v4_adaptive_continuation.py'
ADAPTIVE_WORKER = 'scripts/v4_adaptive_trial_worker.py'
TEST = 'dualstar_assoc/tests/test_v4_ua_uac_uaf_fallback_scoring.py'
APP = tuple(dict.fromkeys((*affine.APP, ADAPTIVE_WORKER, WORKER, MODEL, ADAPTIVE_MODEL)))
FORMAL_PINS = affine_replication.FORMAL_PINS
SMOKE_PINS = affine_replication.SMOKE_PINS
DRAFT_SHA = '4c12d231b7fda2602e900f943480df27a7710c8f9f8faf2f6b2569e2ea8ac935'
STATIC = REVIEW + 'affine_replication_static_preflight.json'
STATIC_SHA = '3ab2c9a738f74867fdda8c273d917351d7c2a270036be1e47f86d3b94fae6726'
_BASE_BATCH_GUARD = generation.bridge.batch_guard


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _protocol_record():
    sha = protocol.verify()
    row = load(RUN / 'registration.json')
    require(row['batch_id'] == ID and row['namespace'] == NAMESPACE
            and row['execution_ready'] is False and row['presampling_ready'] is False
            and row['known_exclusion_families'] == KNOWN
            and row['full_source_catalog_coverage'] is False and row['unknown_history_excluded'] is False
            and row['protocol_sha256'] == digest(ROOT / generation.PROTOCOL),
            'Unexpected UA/UAC/UAF protocol registration')
    return row, sha


def _bootstrap_lock(run):
    lock = generation.bridge.EXECUTION_LOCK
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700
                and os.path.samestat(info, run.lstat()),
                'UA/UAC/UAF run directory must be private and canonical')
        if lock in os.listdir(fd):
            return
        require(set(os.listdir(fd)) == {'registration.json', 'registration.sha256'},
                'Cannot bootstrap execution lock over unexpected artifacts')
        _protocol_record()
        try:
            created = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        except FileExistsError:
            pass
        else:
            try:
                os.fsync(created)
            finally:
                os.close(created)
            os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def batch_guard(run, *, write, create=False):
    require(run == RUN and (not create or write), 'UA/UAC/UAF guard refuses a foreign output path')
    generation.require_host(writer=write)
    if create and not os.path.lexists(run / generation.bridge.EXECUTION_LOCK):
        _bootstrap_lock(run)
    with _BASE_BATCH_GUARD(run, write=write):
        _protocol_record()
        yield


def publish(path, value):
    artifacts._publish_bytes(path, artifacts._bytes(value), resume=True)


def formal_receipts():
    check_hashes(ROOT, FORMAL_PINS)


def _checked_experiment(exp):
    expected = execution_contract()
    require(isinstance(exp, dict) and artifacts._bytes(exp) == artifacts._bytes(expected),
            'Caller execution contract differs from the recomputed contract')
    return expected


def _no_prediction_artifacts():
    require(not any(os.path.lexists(path) for path in (PRED, REG, SCORE)),
            'Prediction or scoring artifacts exist before generation')


def execution_contract():
    check_hashes(ROOT, {DRAFT: DRAFT_SHA, STATIC: STATIC_SHA})
    draft, static = (load(ROOT / name) for name in (DRAFT, STATIC))
    check_hashes(ROOT, draft['evidence_sha256'])
    parent = load(ROOT / OLD_DRAFT)['execution_contract']
    evidence = [load(ROOT / name) for name in draft['evidence_sha256'] if name.endswith('/generation_receipt.json')]
    count, historical_known = planned_cohort(draft, evidence)
    cells = {str(n): {str(b): sum(s[0] == n and s[2] == b for s in SLOTS) for b in (.3, 3.)} for n in (6, 8)}
    protocol_row, protocol_sha = _protocol_record()
    catalog_row = protocol_row['catalog_audit']
    require(count == len(SLOTS) == static['planned_families'] and historical_known == 412
            and catalog_row['known_unique_families'] == KNOWN
            and static['plan_sha256'] == DRAFT_SHA and static['ready_to_sample'] is False
            and cells == draft['cohort']['families_per_n_baseline_km'], 'Fixed design differs from draft')
    check_hashes(ROOT, parent['source_sha256'])
    frozen_ua = affine.worker.job_config('UA')
    require(parent['jobs']['UA'] == frozen_ua, 'Frozen affine-UA parent job differs')
    jobs = {arm: adaptive_worker.job_config(arm) for arm in ARMS}
    ua_core = {**jobs['UA'], 'solver': {k: v for k, v in jobs['UA']['solver'].items()
                                        if k not in ('baseline_budget_s', 'baseline_deadline_policy',
                                                     'continuation_enabled')}}
    require(ua_core == frozen_ua and jobs['UAC']['arm'] == 'UAC'
            and {k: v for k, v in jobs['UAC'].items() if k not in ('arm', 'solver')}
            == {k: v for k, v in jobs['UA'].items() if k not in ('arm', 'solver')},
            'UA control or UAC front-end job differs from the frozen affine-UA baseline')
    adaptive_solver = jobs['UAC']['solver']
    fallback_solver = jobs['UAF']['solver']
    require(adaptive_solver['baseline_method'] == affine.worker.METHOD
            and adaptive_solver['affine_selection'] == affine.worker.RULE
            and adaptive_solver['local_budget_schedule'] == [80, 200, 600]
            and adaptive_solver['baseline_budget_s'] == 43.
            and adaptive_solver['continuation_budget_s'] == 7.
            and adaptive_solver['continuation_enabled'] is True
            and jobs['UA']['solver']['continuation_enabled'] is False
            and jobs['UAF']['arm'] == 'UAF'
            and {k: v for k, v in jobs['UAF'].items() if k not in ('arm', 'solver')}
            == {k: v for k, v in jobs['UAC'].items() if k not in ('arm', 'solver')}
            and fallback_solver['method'] == adaptive_worker.METHOD
            and fallback_solver['local_selection'] == adaptive_worker.fallback.VERSION
            and fallback_solver['partial_continuation_policy']
            == 'retain_precontinuation_positive_depth_row_when_replay_converges_infeasible'
            and fallback_solver['local_budget_schedule'] == adaptive_solver['local_budget_schedule']
            and fallback_solver['baseline_budget_s'] == adaptive_solver['baseline_budget_s']
            and fallback_solver['continuation_budget_s'] == adaptive_solver['continuation_budget_s']
            and fallback_solver['continuation_enabled'] is True,
            'UAC continuation policy differs from the registered protocol')
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    runtime = executor._runtime()
    require(resources == parent['resources'] and runtime == parent['runtime']
            and runtime == static['verified_runtime'] and set(affine.APP) <= parent['source_sha256'].keys(),
            'Frozen worker, resource limits, or runtime differs')
    criteria = draft['acceptance']
    scoring = {**parent['scoring'], 'primary_contrast': ['UA', 'UAF'],
               'mechanism_contrast': ['UAC', 'UAF'],
               'denominator': 'all_32_registered_families',
               'minimum_exact_scene_gain': 2,
               'maximum_scene_losses': 0,
               'minimum_net_tp_gain': 1,
               'maximum_fp_increase': 0,
               'maximum_new_runtime_or_numeric_failures': 0,
               'same_tracking_and_admission_required': True,
               'same_public_input_and_prefit_detection_required': True,
               'minimum_n8_truth_bijections': draft['reporting']['min_n8_complete_bijections_for_separate_positive_scope'],
               'decisions': {'pass': 'RETAIN_UAF_FOR_FURTHER_SYNTHETIC_DEVELOPMENT',
                             'fail': 'STOP_UAF_FALLBACK'}}
    extra = (ENTRY, SCORER, LAUNCHER, TEST, generation.APP, generation.PROTOCOL, generation.bridge.APP,
             REGISTRAR, CATALOG_AUDIT, ADAPTIVE_WORKER, WORKER, MODEL, ADAPTIVE_MODEL,
             'dualstar_assoc/tests/test_v4_adaptive_fallback_trial_worker.py',
             'scripts/run_v4_ua_bridge_pair.py', 'scripts/run_v4_ua_bridge_pair_staged_scoring.py',
             'scripts/v4_ua_bridge_pair_validation.py', 'scripts/preflight_v4_affine_replication_20261130.py',
             'scripts/audit_project_optimization_20261130.py', 'dualstar_assoc/dualstar/evaluation/metrics.py')
    sources = {**parent['source_sha256'], **{p: digest(ROOT / p) for p in extra}}
    generation_sources = generation._inputs('engineering_preflight')[1]['frozen_sha256']
    sources.update({p: digest(ROOT / p) for p in generation_sources if p.startswith('scripts/')})
    require(sources[ENTRY] == digest(ROOT / ENTRY)
            and sources[generation.PROTOCOL] == protocol_row['protocol_sha256']
            and sources[WORKER] == digest(ROOT / WORKER) and sources[MODEL] == digest(ROOT / MODEL)
            and sources[ADAPTIVE_MODEL] == digest(ROOT / ADAPTIVE_MODEL),
            'Experiment source pins differ from the registered implementation')
    return {'batch_id': ID, 'families': count, 'draft_sha256': DRAFT_SHA, 'static_preflight_sha256': STATIC_SHA,
            'namespace': NAMESPACE, 'known_exclusion_families': KNOWN,
            'unknown_history_excluded': False, 'full_source_catalog_coverage': False,
            'protocol_registration_sha256': _protocol_record()[1],
            'protocol_sha256': sources[generation.PROTOCOL], 'generation_contract': generation.contract(),
            'generation_source_sha256': generation_sources,
        'jobs': jobs, 'arms': {arm: jobs[arm]['solver'] for arm in ARMS}, 'resources': resources, 'runtime': runtime,
            'max_parallel_families': PARALLEL, 'source_sha256': sources, 'scoring': scoring,
            'frozen_formal_receipt_sha256': FORMAL_PINS, 'smoke_source_sha256': SMOKE_PINS}


def layout(scenes):
    tasks = ((row['opaque_id'], arm) for row in scenes for arm in generation.arm_order(row['index']))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def _columns(rows):
    return [tuple(row['mapping_columns']) for row in rows]


def _validate_affine_solver(prediction, result):
    diagnostics = prediction['diagnostics']
    beam = diagnostics['ranked_beam']
    base_complete = diagnostics.get('uniform_refit', {}).get('state') in ('complete', 'no_baseline_pose')
    if base_complete:
        require(diagnostics['mappings_possible'] == diagnostics['mappings_ranked']
                and len(beam) == diagnostics['mappings_completed'] == diagnostics['mappings_started']
                == len(set(_columns(beam))) == 32,
                'Wrong completed affine-UA shortlist or fit budget')
    audit = diagnostics.get('affine_shortlist')
    require(isinstance(audit, dict) and math.isfinite(audit['wall_s'])
            and 0 <= audit['wall_s'] <= result['phase_s']['solver'],
            'Invalid affine shortlist timing')
    if base_complete:
        ranks = audit['selected_original_ranks']
        require(len(ranks) == len(set(ranks)) == 32 and ranks[:24] == list(range(1, 25))
                and all(type(i) is int and 1 <= i <= diagnostics['mappings_possible'] for i in ranks),
                'Invalid selected affine rank list')
        if audit['selection'] == 'replaced':
            novel = [i for i in ranks if i > 32]
            require(1 <= len(novel) <= 8
                    and ranks == [*range(1, 25), *novel, *range(25, 33 - len(novel))]
                    and len(audit['original_beam']) == 32
                    and all(beam[k] == audit['original_beam'][i - 1]
                            for k, i in enumerate(ranks) if i <= 32),
                    'Protected affine mappings or restored slots changed')
            support = {tuple(row['mapping']) for row in audit['support']['supported']}
            original = {tuple(row['mapping_columns']) for row in audit['original_beam']}
            additions = {tuple(beam[k]['mapping_columns']) for k, rank in enumerate(ranks) if rank > 32}
            require(audit['support']['state'] == 'affine_available' and len(additions) == len(novel)
                    and additions <= support and additions.isdisjoint(original),
                    'Unqualified affine mapping addition')
        else:
            require(ranks == list(affine.worker.ORIGINAL)
                    and audit['selection'] in ('fallback_original_32', 'tied_at_replacement_boundary',
                                               'no_novel_support'),
                    'Invalid unchanged affine shortlist receipt')
    return base_complete


def _candidate_trace_expectation(trace):
    outcome = trace.get('outcome')
    retained = outcome not in ('accepted', 'already_converged')
    return outcome, retained


def _prediction_method_expectations(arm):
    require(arm in ('UAC', 'UAF'), f'Unexpected adaptive arm: {arm}')
    # The public prediction method includes the affine worker wrapper. The
    # adaptive module's METHOD identifies only the inner continuation solver.
    expected_method = adaptive_worker.job_config(arm)['solver']['method']
    expected_adaptive_method = (adaptive_worker.adaptive.METHOD if arm == 'UAC'
                                else adaptive_worker.fallback.VERSION)
    return expected_method, expected_adaptive_method


def _validate_uac_prediction(prediction, result, arm):
    expected_method, expected_adaptive_method = _prediction_method_expectations(arm)
    require(prediction['method'] == expected_method,
            f'{arm} prediction method differs from its frozen job')
    diagnostics = prediction['diagnostics']
    require(diagnostics.get('adaptive_method') == expected_adaptive_method
            and diagnostics.get('baseline_method') == affine.worker.METHOD
            and diagnostics.get('adaptive_schedule') == [80, 200, 600]
            and diagnostics.get('baseline_budget_s') == 43.
            and diagnostics.get('continuation_budget_s') == 7.,
            f'{arm} continuation metadata differs from the registered policy')
    base_complete = _validate_affine_solver(prediction, result)
    refit = diagnostics.get('uniform_refit') or {}
    if not base_complete:
        require(diagnostics.get('last_phase') == 'baseline_incomplete'
                and diagnostics.get('baseline_candidate_pool_complete') is False
                and not diagnostics.get('continuation_traces') and not diagnostics.get('candidates')
                and prediction['state'] == 'undetermined',
                f'Incomplete UA baseline exposed a provisional {arm} result')
        return

    beam_keys = set(_columns(diagnostics['ranked_beam']))
    baseline_keys = _columns(refit.get('baseline_candidates', []))
    if refit.get('state') == 'complete':
        require(refit.get('expected_starts') == 22 * len(diagnostics['ranked_beam'])
                and refit.get('extra_refinement_attempts') == refit.get('expected_starts')
                and len(refit.get('per_mapping', [])) == 32
                and all(row.get('starts') == 22 for row in refit['per_mapping'])
                and refit.get('extra_refinement_errors') == sum(row.get('errors', 0) for row in refit['per_mapping'])
                and len(baseline_keys) == len(set(baseline_keys)) and set(baseline_keys) <= beam_keys,
                f'{arm} affine-UA baseline candidate provenance is incomplete')
    else:
        require(refit.get('state') == 'no_baseline_pose' and not baseline_keys
                and not refit.get('per_mapping') and refit.get('extra_refinement_attempts') == 0,
                f'Empty but complete affine-UA baseline is inconsistent for {arm}')

    traces = diagnostics.get('continuation_traces')
    candidates = diagnostics.get('candidates')
    require(isinstance(traces, list) and isinstance(candidates, list)
            and diagnostics.get('continuation_candidate_coverage_complete') is True
            and diagnostics.get('continuation_candidate_pool_size') == len(traces)
            and diagnostics.get('continuation_output_pool_size') == len(candidates),
            f'{arm} continuation pool accounting is incomplete')
    trace_keys = [tuple(row.get('mapping_columns', ())) for row in traces]
    output_keys = _columns(candidates)
    eliminated = [tuple(row) for row in diagnostics.get('continuation_eliminated_mappings', [])]
    require(len(trace_keys) == len(set(trace_keys)) and len(output_keys) == len(set(output_keys))
            and len(eliminated) == len(set(eliminated)) and not set(output_keys) & set(eliminated)
            and set(trace_keys) == set(output_keys) | set(eliminated)
            and len(output_keys) == diagnostics['feasible_mappings']
            and candidates == sorted(candidates, key=lambda row: (row['J'], row['mapping_columns']))
            and (prediction['state'] == 'candidate_only') == bool(candidates),
            f'{arm} emitted candidate pool does not reconcile with every continuation fate')

    by_key = {tuple(trace['mapping_columns']): trace for trace in traces}
    for row in candidates:
        trace = by_key[tuple(row['mapping_columns'])]
        expected, baseline_retained = _candidate_trace_expectation(trace)
        if arm == 'UAF' and trace.get('outcome') == 'converged_infeasible':
            expected, baseline_retained = 'infeasible_replay_fallback', True
        require(row.get('adaptive_continuation_status') == expected
                and trace.get('baseline_retained') is baseline_retained,
                f'{arm} candidate does not match its continuation trace')
    counts = {
        'continuations_started': sum(bool(row.get('attempted')) for row in traces),
        'continuations_accepted': sum(row.get('outcome') == 'accepted' for row in traces),
        'continuations_rejected': sum(bool(row.get('attempted')) and row.get('outcome') != 'accepted'
                                      for row in traces),
        'continuations_unattempted': sum(not row.get('attempted') and row.get('outcome') != 'already_converged'
                                         for row in traces),
        'continuations_already_converged': sum(row.get('outcome') == 'already_converged' for row in traces),
        'continuations_unattempted_budget': sum(row.get('outcome') == 'not_attempted_budget' for row in traces),
        'continuations_numeric_errors': sum(row.get('outcome') in ('numeric_error', 'start_reconstruction_error')
                                            for row in traces),
        'continuations_deadline': sum(row.get('outcome') == 'deadline' for row in traces),
        'continuations_converged_infeasible': sum(row.get('outcome') == 'converged_infeasible'
                                                  for row in traces),
    }
    require(all(diagnostics.get(key) == value for key, value in counts.items())
            and diagnostics.get('continuation_fallback_to_baseline')
            == bool(diagnostics.get('continuation_fallback_mappings')),
            f'{arm} continuation counters differ from the mapping traces')
    if arm == 'UAF':
        infeasible = sorted(tuple(row['mapping_columns']) for row in traces
                            if row.get('outcome') == 'converged_infeasible')
        restored = diagnostics.get('continuation_infeasible_replay_mappings')
        continuation_baseline = diagnostics.get('continuation_baseline_candidates')
        require(isinstance(continuation_baseline, list),
                'UAF continuation baseline candidate pool is missing')
        baseline_by_mapping = {tuple(row['mapping_columns']): row
                               for row in continuation_baseline}
        output_by_mapping = {tuple(row['mapping_columns']): row for row in candidates}
        require(restored == [list(key) for key in infeasible]
                and diagnostics.get('continuation_infeasible_baseline_fallbacks') == len(infeasible)
                and diagnostics.get('continuation_pool_preserved') is True
                and not diagnostics.get('continuation_eliminated_mappings')
                and diagnostics.get('continuations_eliminated_infeasible') == 0
                and all(key in output_by_mapping and key in baseline_by_mapping
                        and adaptive_worker.fallback._positive_depth_baseline_row(baseline_by_mapping[key])
                        and {k: v for k, v in output_by_mapping[key].items()
                             if k != 'adaptive_continuation_status'} == baseline_by_mapping[key]
                        and output_by_mapping[key].get('adaptive_continuation_status') == 'infeasible_replay_fallback'
                        for key in infeasible),
                'UAF did not restore exactly the converged-infeasible baseline mappings')
    if candidates:
        best = candidates[0]
        require(prediction['state'] == 'candidate_only' and prediction['predicted_mapping']
                and (prediction['J'], prediction['q'], prediction['pose'], prediction['top2_gap'])
                == (best['J'], best['q'], best['pose'],
                    candidates[1]['J'] - best['J'] if len(candidates) > 1 else None),
                f'{arm} selected prediction does not match its sorted feasible pool')
    else:
        require(prediction['state'] == 'undetermined' and not prediction['predicted_mapping']
                and prediction['J'] is None and prediction['q'] is None and prediction['pose'] is None
                and 'NO_FEASIBLE_CANDIDATE' in prediction['reason_codes'],
                f'Empty {arm} candidate pool exposed a provisional winner')


def validate_result(run, sid, result, scene, reg, arm):
    if arm == 'UA':
        return affine.validate_result(run, sid, result, scene, reg, arm)

    clean = {key: value for key, value in result.items() if key != 'frontend_refit'}
    state = affine.old._validate(run, sid, clean, scene, reg, arm)
    tracking, fit = result['tracking'], result['frontend_refit']
    phase = result['phase_s']
    require(affine.old.track_windows(tracking['frames'], tracking['windows'], reg['jobs'][arm])
            == tracking['variants'], 'UAC tracker replay differs')
    require(0 < phase['doublefit'] <= phase['frontend_admission'], 'Invalid UAC double-fit timing')
    for before, after, receipt in zip(fit['baseline_frames'], tracking['frames'], fit['frames'], strict=True):
        affine.old._check_frame(before, after, receipt)
        require(receipt['baseline_peaks_sha256'] == affine.old.worker.digest_json(before['peaks']),
                'UAC prefit peaks changed')
    prediction = result['prediction']
    if prediction is not None:
        _validate_uac_prediction(prediction, result, arm)
    return state


def paired_receipts(receipts, roster):
    anchors = {}
    for sid in roster:
        ua_term, ua = receipts['UA'][sid]
        uac_term, uac = receipts['UAC'][sid]
        uaf_term, uaf = receipts['UAF'][sid]
        anchors[sid] = None
        if ua is None or uac is None or uaf is None:
            continue
        if uac_term['status'] not in ('candidate', 'undetermined'):
            require(uaf_term['status'] == uac_term['status'],
                    f'UAF changed an existing UAC failure/refusal status: {sid}')
        for key in ('arrays', 'tracking', 'admission', 'frontend_refit'):
            require(ua[key] == uac[key] == uaf[key],
                    f'Paired UA/UAC/UAF front-end inputs differ: {sid}/{key}')
        anchors[sid] = affine.sha256(affine.canonical_json(ua['tracking'])).hexdigest()
        base_pred, adaptive_pred, fallback_pred = ua['prediction'], uac['prediction'], uaf['prediction']
        if base_pred is None or adaptive_pred is None or fallback_pred is None:
            require(base_pred is adaptive_pred is fallback_pred is None,
                    f'Prediction presence differs across paired arms: {sid}')
            continue
        require(base_pred['input_hash'] == adaptive_pred['input_hash'] == fallback_pred['input_hash'],
                f'Candidate inputs differ across UA/UAC/UAF: {sid}')
        for code in ('CONTINUATION_BUDGET_EXHAUSTED', 'SOLVER_TIMEOUT', 'NUMERICAL_FAILURE'):
            if code in adaptive_pred.get('reason_codes', ()):
                require(code in fallback_pred.get('reason_codes', ()),
                        f'UAF cleared UAC failure reason {code}: {sid}')
        d, e, f = base_pred['diagnostics'], adaptive_pred['diagnostics'], fallback_pred['diagnostics']
        if (d.get('uniform_refit', {}).get('state') == e.get('uniform_refit', {}).get('state')
                and d.get('uniform_refit', {}).get('state') in ('complete', 'no_baseline_pose')):
            require(d['ranked_beam'] == e['ranked_beam'] == f['ranked_beam']
                    and d['mapping_seeds'] == e['mapping_seeds'] == f['mapping_seeds']
                    and d['uniform_refit']['baseline_candidates'] == e['uniform_refit']['baseline_candidates']
                    == f['uniform_refit']['baseline_candidates']
                    and all(d['affine_shortlist'][key] == e['affine_shortlist'][key]
                            == f['affine_shortlist'][key]
                            for key in ('selection', 'selected_original_ranks', 'original_beam', 'support')),
                    f'UA/UAC/UAF baseline candidate generation differs: {sid}')
            ua_keys = _columns(d['candidates'])
            uac_traces = e.get('continuation_traces', [])
            uaf_traces = f.get('continuation_traces', [])
            trace_keys = [tuple(row['mapping_columns']) for row in uac_traces]
            require(set(ua_keys) == set(trace_keys)
                    and len(uac_traces) == len(uaf_traces)
                    and all(all(left.get(key) == right.get(key) for key in
                                ('mapping_columns', 'outcome', 'attempted', 'initial', 'final'))
                            for left, right in zip(uac_traces, uaf_traces, strict=True)),
                    f'UAC/UAF continuation did not replay the same complete baseline pool: {sid}')
            uac_rows = {tuple(row['mapping_columns']): row for row in e['candidates']}
            uaf_rows = {tuple(row['mapping_columns']): row for row in f['candidates']}
            infeasible = {tuple(trace['mapping_columns']) for trace in uaf_traces
                          if trace.get('outcome') == 'converged_infeasible'}
            require(set(uaf_rows) == set(ua_keys)
                    and set(uac_rows) | infeasible == set(uaf_rows)
                    and all(tuple(row['mapping_columns']) in uaf_rows for row in e['candidates'])
                    and f.get('continuation_budget_exhausted') == e.get('continuation_budget_exhausted')
                    and f.get('continuations_deadline') == e.get('continuations_deadline')
                    and f.get('continuations_numeric_errors') == e.get('continuations_numeric_errors')
                    and f.get('continuations_unattempted_budget') == e.get('continuations_unattempted_budget'),
                    f'UAF did not preserve pool coverage or UAC failure status: {sid}')
            if not e.get('continuations_accepted') and not e.get('continuations_eliminated_infeasible'):
                require(_columns(d['candidates']) == _columns(e['candidates']) == _columns(f['candidates'])
                        and all(a['J'] == b['J'] and a['pose'] == b['pose'] and b['J'] == c['J'] and b['pose'] == c['pose']
                                for a, b, c in zip(d['candidates'], e['candidates'], f['candidates'], strict=True))
                        and affine.old._winner(base_pred) == affine.old._winner(adaptive_pred)
                        == affine.old._winner(fallback_pred),
                        f'UA/UAC/UAF changed a candidate without an accepted continuation or fallback: {sid}')
    return anchors


@contextmanager
def prediction_scope():
    with bind(runner, ID=ID, REG=REG, APP=APP, WORKER=WORKER, ARMS=ARMS, LOCK_KIND=LOCK_KIND,
              layout=layout, shared_receipts=paired_receipts), bind(executor, _validate_result=validate_result):
        yield


def base_registration(kind, exp, scenes):
    with bind(runner, ID=ID):
        base = runner._base_registration(kind, exp, scenes)
    return {**base, 'ordered_tasks': layout(scenes), 'output_policy': 'candidate_only'}


def smoke_inputs(exp):
    check_hashes(affine.SMOKE, SMOKE_PINS)
    manifest = load(affine.SMOKE / 'public_manifest.json')
    roster = list(affine.SMOKE_CASES)
    require(manifest['roster'] == roster, 'Public smoke fixture roster differs')
    scenes = [{'opaque_id': sid, 'index': index,
               **{key: manifest['scenes'][sid][key] for key in ('n', 'baseline_km')}}
              for index, sid in enumerate(roster)]
    reg = base_registration(SMOKE_KIND, exp, scenes)
    artifacts._manifest_pins(manifest, reg, affine.frozen.PUBLIC_CAMERA)
    return reg, manifest


def verify_run(run, reg, manifest, *, data, public):
    order = layout(reg['scenes'])
    require(reg['ordered_tasks'] == order and len(order) == len(ARMS) * len(reg['roster'])
            and artifacts._names(run / 'checkpoints') == {f'{i:03}.json' for i in range(1, len(order) + 1)}
            and all(artifacts._names(run / arm) == set(reg['roster']) for arm in ARMS), 'Prediction roster is incomplete')
    order_bytes = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n' for row in order).encode()
    lock_path = run / LOCK
    lock_sha = digest(lock_path)
    require((run / ORDER).read_bytes() == order_bytes, 'Prediction task order differs')
    artifacts._manifest_pins(manifest, reg, public)
    with prediction_scope(), runner._prediction_scope(run, data, public):
        reusable._setup(run, reg, manifest)
        require(generation.valid_screen(load(run / 'launch.json')['screen']), 'Unexpected worker launch receipt')
        receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=True)
        anchors = paired_receipts(receipts, reg['roster'])
        expected = {**reusable._lock_value(run, reg, order, anchors), 'kind': LOCK_KIND}
    require(artifacts._matches(lock_path, expected) and digest(lock_path) == lock_sha, 'Prediction lock differs from replay')
    return expected, receipts


def _smoke_result(receipts, anchors, reg):
    old_lock = load(affine.SMOKE / LOCK)
    rows = {}
    for sid, (expected_status, expected_selection) in affine.SMOKE_CASES.items():
        require(anchors[sid] is not None, f'No shared engineering inputs: {sid}')
        rows[sid] = {}
        for arm in ARMS:
            terminal, result = receipts[arm][sid]
            path = 'payload/result.json'
            expected_arm = 'UA'
            expected = affine.frozen._read(affine.SMOKE / expected_arm / sid / path,
                                           old_lock['scene_artifacts'][expected_arm][sid][path])
            prediction = result['prediction']
            audit = prediction['diagnostics'].get('affine_shortlist') if prediction is not None else None
            expected_prediction = expected['prediction']
            expected_audit = (expected_prediction['diagnostics'].get('affine_shortlist')
                              if expected_prediction is not None else None)
            old_ranks = (expected_audit['selected_original_ranks'] if expected_audit is not None else None)
            require(terminal['status'] == expected_status and 0 < terminal['verified_commit_wall_s'] < reg['wall_s']
                    and all(result[k] == expected[k] for k in ('arrays', 'frontend_refit', 'tracking', 'admission'))
                    and (arm in ('UAC', 'UAF')
                         or affine.old._winner(prediction) == affine.old._winner(expected_prediction))
                    and (audit['selection'] if audit else 'refused') == expected_selection
                    and (audit is None or (audit['wall_s'] < reg['scoring']['affine_wall_limit_s']
                                           and audit['selected_original_ranks'] == old_ranks))
                    and (expected_audit is None or expected_audit['selection'] == expected_selection),
                    f'Public smoke differs: {arm}/{sid}')
            rows[sid][arm] = {'status': terminal['status'], 'commit_wall_s': terminal['verified_commit_wall_s'],
                              'selection': audit['selection'] if audit else None,
                              'affine_wall_s': audit['wall_s'] if audit else None,
                              'winner': affine.old._winner(prediction),
                              'continuation_counts': ({key: prediction['diagnostics'].get(key, 0) for key in (
                                  'continuations_started', 'continuations_accepted', 'continuations_rejected',
                                  'continuations_converged_infeasible', 'continuations_unattempted_budget',
                                  'continuation_infeasible_baseline_fallbacks')}
                                  if arm in ('UAC', 'UAF') and prediction is not None else None)}
        uac = receipts['UAC'][sid][1]
        uaf = receipts['UAF'][sid][1]
        if uac is not None and uaf is not None:
            uac_prediction, uaf_prediction = uac['prediction'], uaf['prediction']
            if uac_prediction is not None and uaf_prediction is not None:
                restored = uaf_prediction['diagnostics'].get('continuation_infeasible_baseline_fallbacks', 0)
                if restored == 0:
                    require(affine.old._winner(uac_prediction) == affine.old._winner(uaf_prediction),
                            f'UAF changed the smoke winner without an infeasible-replay fallback: {sid}')
    return rows


def check_preflight(exp):
    receipt = artifacts._read(PRECHECK)
    require(receipt['experiment_contract_sha256'] == artifacts._sha(exp)
            and receipt['generation_probes'] == {k: v.decode('ascii') for k, v in generation.PROBE_OUTPUT.items()}
            and receipt['known_exclusion_families'] == generation.KNOWN and receipt['truth_opened_by_prediction'] is False
            and receipt['fresh_roster_drawn'] is False and digest(SMOKE / LOCK) == receipt['smoke_lock_sha256'],
            'Engineering gate differs from the committed contract or smoke')
    return receipt


def preflight(exp):
    if os.path.lexists(PRECHECK):
        return check_preflight(exp)
    require(not any(os.path.lexists(path) for path in (PRESAMPLING, DATA, generation.STAGE, PRED, REG, SCORE)),
            'Engineering preflight must precede generation and prediction')
    runner._host_resources(PARALLEL)
    gen_evidence = generation.preflight(exp)
    reg, manifest = smoke_inputs(exp)
    with prediction_scope():
        if not (SMOKE / LOCK).is_file():
            runner._publish_predictions(SMOKE, reg, manifest, data=affine.frozen.PUBLIC_ROOT,
                                        public=affine.frozen.PUBLIC_CAMERA, parallel=len(affine.SMOKE_CASES))
    lock, receipts = verify_run(SMOKE, reg, manifest, data=affine.frozen.PUBLIC_ROOT, public=affine.frozen.PUBLIC_CAMERA)
    rows = _smoke_result(receipts, lock['shared_tracking_sha256'], reg)
    receipt = {'status': 'PASS_ENGINEERING_PREFLIGHT', 'experiment_contract_sha256': artifacts._sha(exp),
               'generation_probes': gen_evidence, 'smoke_cases': rows, 'smoke_lock_sha256': digest(SMOKE / LOCK),
               'known_exclusion_families': generation.KNOWN, 'truth_opened_by_prediction': False,
               'fresh_roster_drawn': False}
    publish(PRECHECK, receipt)
    return check_preflight(exp)


def presampling(exp):
    check_preflight(exp)
    return {'kind': f'{ID}_presampling_v1', 'batch_id': ID, 'execution_contract': exp,
            'planned_terminal_rows': TERMINALS, 'engineering_preflight_sha256': digest(PRECHECK),
            'known_exclusion_families': generation.KNOWN, 'output_policy': 'candidate_only',
            'paths': {k: p.relative_to(ROOT).as_posix() for k, p in (
                ('run', RUN), ('data', DATA), ('stage', generation.STAGE))}}


def gate(exp):
    require(artifacts._matches(PRESAMPLING, presampling(exp)), 'Missing or changed presampling registration')
    return {path.name: digest(path) for path in (PRECHECK, PRESAMPLING)}


def _verified_preflight(exp):
    checked = _checked_experiment(exp)
    receipt = check_preflight(checked)
    return checked, receipt


def _verified_presampling(exp):
    checked, receipt = _verified_preflight(exp)
    pins = gate(checked)
    return checked, pins, receipt


@contextmanager
def staged_runner():
    with bind(generation, RUNNER_MODULE=sys.modules[__name__]):
        yield


@contextmanager
def patched_bridge_guard():
    with bind(generation.bridge, batch_guard=batch_guard):
        yield


def _binding_probe():
    with staged_runner():
        live = generation.RUNNER_MODULE
        duplicate = importlib.import_module('run_v4_ua_uac_uaf_fallback_replication_20261202')
        require(live is sys.modules[__name__], 'Active UA/UAC/UAF runner module was not injected')
        require(duplicate is not live, 'Probe did not create the expected __main__/import alias pair')
        require((duplicate.ID, duplicate.NAMESPACE, duplicate.RUN, duplicate.DATA)
                == (ID, NAMESPACE, RUN, DATA), 'UA/UAC/UAF batch identity changed across module aliases')
    return {'status': 'PASS_CLI_MODULE_BINDING_PROBE'}


def _artifact_snapshot():
    rows = {}
    for base in (RUN, DATA, generation.STAGE):
        key = base.relative_to(ROOT).as_posix()
        if not os.path.lexists(base):
            rows[key] = 'ABSENT'
            continue
        for path in sorted(base.rglob('*')):
            rel = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                rows[rel] = 'SYMLINK:' + os.readlink(path)
            elif path.is_file():
                rows[rel] = digest(path)
    return rows


def _run_generation_probe(exp):
    require(not any(os.path.lexists(path) for path in (
        DATA, generation.STAGE, RUN / generation.bridge.GEN_REG,
        RUN / generation.bridge.GEN_RECEIPT, PRED, REG, SCORE)),
        'No-write generation probe requires an empty sampling and prediction namespace')
    # A fresh protocol directory has only its immutable registration files.
    # Bootstrap the control lock through the guarded path before taking the
    # no-data-write snapshot; the probe itself must not create a sample.
    with generation.bridge.batch_guard(RUN, write=True, create=True):
        pass
    before = _artifact_snapshot()

    class LowLevelGenerationReached(Exception):
        pass

    def intercept(*args, **kwargs):
        raise LowLevelGenerationReached

    original = generation.gen.generate
    generation.gen.generate = intercept
    try:
        with generation.bridge.batch_guard(RUN, write=True), staged_runner():
            try:
                generation.generate(exp, gate(exp))
            except LowLevelGenerationReached:
                pass
            else:
                raise RuntimeError('Generation path did not reach the low-level sentinel')
    finally:
        generation.gen.generate = original

    after = _artifact_snapshot()
    require(before == after and not any(os.path.lexists(path) for path in (
        DATA, generation.STAGE, RUN / generation.bridge.GEN_REG,
        RUN / generation.bridge.GEN_RECEIPT, PRED, REG, SCORE)),
        'No-write generation probe changed the sampling namespace')
    return {'status': 'PASS_CLI_GENERATION_PATH_REACHED_LOW_LEVEL_SENTINEL_NO_DATA_WRITTEN'}


def registration(exp):
    receipt = generation.verify_generation(exp, gate(exp))
    scenes = artifacts._read(DATA / 'public_roster.json')
    fields = ('n', 'index', 'baseline_km')
    require(isinstance(scenes, list) and len(scenes) == len(SLOTS)
            and all(set(row) == {'opaque_id', *fields} and isinstance(row['opaque_id'], str)
                    and re.fullmatch(r'S[0-9]{4}', row['opaque_id']) for row in scenes)
            and tuple(tuple(row[k] for k in fields) for row in scenes) == SLOTS, 'Generated roster differs from fixed slots')
    reg = base_registration(ID, exp, scenes)
    require(len(set(reg['roster'])) == len(SLOTS) and artifacts._names(PUBLIC) == set(reg['roster']), 'Public roster differs')
    return {**reg, 'generation_receipt_sha256': digest(RUN / generation.bridge.GEN_RECEIPT),
            'generation_registration_sha256': receipt['registration_sha256'],
            'public_roster_sha256': receipt['public_roster_sha256'], 'generation_qa_sha256': receipt['generation_qa_sha256'],
            'public_manifest_sha256': receipt['anonymous_manifest_sha256'], 'presampling_sha256': digest(PRESAMPLING)}


def fresh_manifest(reg):
    for sid in reg['roster']:
        require(artifacts._names(PUBLIC / sid) == {'algorithm_input'}
                and artifacts._names(PUBLIC / sid / 'algorithm_input') == set(artifacts.PUBLIC_FILES),
                f'Unexpected public files for {sid}')
    with bind(executor, DATA=DATA, PUBLIC=PUBLIC):
        return executor._manifest(reg)


def locked(exp):
    reg = registration(exp)
    require(artifacts._matches(REG, reg), 'Missing or changed prediction registration')
    lock, receipts = verify_run(PRED, reg, fresh_manifest(reg), data=DATA, public=PUBLIC)
    require(lock['terminal_rows'] == TERMINALS and lock['truth_opened'] is False, 'Expected a complete public-only lock')
    verification = {'kind': VERIFY_KIND, 'batch_id': ID, 'families': len(SLOTS), 'tasks': TERMINALS,
                    'prediction_registration_sha256': digest(REG), 'prediction_lock_sha256': digest(PRED / LOCK),
                    'presampling_sha256': reg['presampling_sha256'],
                    'generation_receipt_sha256': reg['generation_receipt_sha256'],
                    'truth_opened': False, 'output_policy': reg['output_policy']}
    return reg, lock, receipts, verification


def predict(exp):
    if (PRED / LOCK).is_file():
        return locked(exp)[-1]
    require(not os.path.lexists(SCORE), 'Scoring exists before a verified prediction lock')
    reg = registration(exp)
    require(os.path.lexists(REG) or not os.path.lexists(PRED), 'Prediction artifacts exist without registration')
    publish(REG, reg)
    manifest = fresh_manifest(reg)
    with prediction_scope():
        runner._publish_predictions(PRED, reg, manifest, data=DATA, public=PUBLIC, parallel=PARALLEL)
    lock = artifacts._read(PRED / LOCK)
    require(lock['terminal_rows'] == TERMINALS and lock['truth_opened'] is False, 'Incomplete public prediction lock')
    return {'tasks': TERMINALS, 'prediction_lock_sha256': digest(PRED / LOCK)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'generate', 'predict', 'verify',
                                          'binding-probe', 'presampling-verify', 'generate-probe'))
    step = parser.parse_args().step
    writing = step not in ('contract', 'verify', 'binding-probe', 'presampling-verify')
    generation.require_host(writer=writing)
    formal_receipts()
    exp = execution_contract()
    if step == 'contract':
        result = {'experiment_contract_sha256': artifacts._sha(exp), 'families': len(SLOTS), 'tasks': TERMINALS}
    elif step == 'binding-probe':
        result = _binding_probe()
    elif step == 'presampling-verify':
        checked, pins, receipt = _verified_presampling(exp)
        require(artifacts._bytes(checked) == artifacts._bytes(exp),
                'Presampling verifier reconstructed a different execution contract')
        result = {'status': 'PASS_PRESAMPLING_REGISTRATION_REBUILT_READ_ONLY',
                  'engineering_preflight_sha256': pins[PRECHECK.name],
                  'presampling_registration_sha256': pins[PRESAMPLING.name],
                  'families': len(SLOTS), 'tasks': TERMINALS,
                  'smoke_lock_sha256': receipt['smoke_lock_sha256']}
    elif step == 'generate-probe':
        with patched_bridge_guard():
            result = _run_generation_probe(exp)
    else:
        with patched_bridge_guard(), \
                generation.bridge.batch_guard(RUN, write=writing, create=step == 'preflight'), staged_runner():
            if step == 'preflight':
                result = preflight(exp)
            elif step == 'register':
                if not os.path.lexists(PRESAMPLING):
                    require(not any(os.path.lexists(p) for p in (DATA, generation.STAGE, RUN / generation.bridge.GEN_REG,
                                                               REG, PRED, SCORE)), 'Registration must precede sampling')
                publish(PRESAMPLING, presampling(exp))
                result = {'presampling_sha256': digest(PRESAMPLING), 'tasks': TERMINALS}
            elif step == 'generate':
                result = generation.generate(exp, gate(exp))
            elif step == 'predict':
                result = predict(exp)
            else:
                result = locked(exp)[-1]
    formal_receipts()
    sys.stdout.buffer.write(artifacts._bytes(result))


if __name__ == '__main__':
    os.umask(0o077)
    main()
