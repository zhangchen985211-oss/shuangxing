"""Register, generate, and lock the 32-family C/UA development comparison."""

from collections import Counter
from contextlib import contextmanager
import os

import run_v4_affine_replication as previous
import v4_c_ua_pair_generation as generation
import v4_c_ua_pair_worker as worker
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, RUN, DATA, PUBLIC = generation.ROOT, generation.RUN, generation.DATA, generation.PUBLIC
ID, ARMS, SLOTS = generation.ID, generation.ARMS, generation.SLOTS
artifacts, affine, bind = previous.artifacts, previous.affine, previous.bind
runner, reusable, executor = previous.runner, previous.reusable, previous.executor
LOCK, ORDER, PARALLEL = previous.LOCK, previous.ORDER, previous.PARALLEL
PRED, REG, SMOKE, PRECHECK, PRESAMPLING, SCORE = (RUN / p.name for p in (
    previous.PRED, previous.REG, previous.SMOKE, previous.PRECHECK, previous.PRESAMPLING, previous.SCORE))
LOCK_KIND = 'v4_c_ua_pair_public_predictions_v1'
VERIFY_KIND = 'v4_c_ua_pair_readonly_prediction_verification_v1'
SMOKE_KIND = 'v4_c_ua_pair_public_smoke_v1'
SHARED = 'shared_public_prefit_sha256'
ENTRY = 'scripts/run_v4_c_ua_pair.py'
SCORER = 'scripts/run_v4_c_ua_pair_scoring.py'
LAUNCHER = 'scripts/run_v4_c_ua_pair_screen.sh'
WORKER = 'scripts/v4_c_ua_pair_worker.py'
TEST = 'dualstar_assoc/tests/test_v4_c_ua_pair.py'
APP = (*affine.APP, WORKER)
PRIOR_PRESAMPLING = str(previous.PRESAMPLING.relative_to(ROOT))
PRIOR_SUMMARY = str((previous.SCORE / 'summary.json').relative_to(ROOT))
FORMAL_REG = 'reports/20261120_v4_1_select_v1_registration.json'
C_JOB = 'runs/20261124_v4_fresh_dev_cu_arms_v1/C_job.json'
PRIOR_SMOKE, PRIOR_PRECHECK = previous.SMOKE, previous.PRECHECK
SMOKE_PINS = {
    'public_manifest.json': 'b149c09283d62f21fcba58d9dad28c69dd33e44372ccd26f0940d74817a24585',
    LOCK: '23d5cc4810c4dc51337f46d034413e486e6f46240191b8fc566f4542a5b72174',
}
EVIDENCE_PINS = {
    PRIOR_PRESAMPLING: 'a657be1d5e9cee1746a2eb03a025c87d02441516403a2f863543e829966b95e4',
    PRIOR_SUMMARY: 'ac077709b0a653e39738dae6ce2c0ce404549a1cc0a81e5eb0e7ba66847c5558',
    str(PRIOR_PRECHECK.relative_to(ROOT)): '037af065dcdab5a7212f61c31d745b7d439ef274bdc3e3cbfaa98aaa5637586b',
    FORMAL_REG: 'f9639e34454ac03da2c0a38a8cc9c80220ff26c39db91f3d5ae767583ea17e01',
    C_JOB: 'd7a47f9a9c2a34ff9b52adb303fa0f0d8bd7c4475fa1759b79c282600457dfde',
}
# Transitive host-side imports that were absent from the prior registration.
ADDITIONAL_HOST_SOURCES = (
    'dualstar_assoc/dualstar/evaluation/__init__.py',
    'dualstar_assoc/dualstar/evaluation/process_supervisor.py',
    'scripts/audit_v4_1_g1_readiness.py',
    'scripts/audit_v4_1_g2_preflight.py',
    'scripts/audit_v4_affine_trial_postlock.py',
    'scripts/audit_v4_cu_f0_doublefit_20261124.py',
    'scripts/audit_v4_cu_f0_doublefit_tracking_20261124.py',
    'scripts/audit_v4_cu_f0_endpoint_competition_20261124.py',
    'scripts/audit_v4_cu_f0_threshold4_attribution_20261124.py',
    'scripts/audit_v4_cu_shortlist_rank_coverage_20261124.py',
    'scripts/run_v4_1_full_dev.py',
    'scripts/run_v4_1_sealed_batch.py',
    'scripts/run_v4_fresh_dev_arms_scoring_v2_20261123.py',
    'scripts/run_v4_fresh_dev_cl_20261124.py',
    'scripts/run_v4_ua_bridge_pair_staged.py',
    'scripts/v4_cu_f0_attribution_worker.py',
    'scripts/v4_fresh_dev_cl.py',
    'scripts/v4_fresh_dev_cu.py',
    'scripts/v4_paired_randomness.py',
    'scripts/v4_tracklet_bridge_probe_v2.py',
    'scripts/v4_ua_bridge_pair_scoring.py',
    'scripts/v4_ua_bridge_pair_worker.py',
)
_original_lock_value = reusable._lock_value
_baseline_validate = affine.old._validate
publish, formal_receipts = previous.publish, previous.formal_receipts


def execution_contract():
    check_hashes(ROOT, EVIDENCE_PINS)
    parent = load(ROOT / PRIOR_PRESAMPLING)['execution_contract']
    summary = load(ROOT / PRIOR_SUMMARY)
    require(load(PRIOR_PRECHECK)['smoke_lock_sha256'] == SMOKE_PINS[LOCK], 'Prior smoke lock pin differs')
    require(summary['paired']['decision'] == parent['scoring']['decisions']['pass'], 'Prior UF/UA retention result differs')
    check_hashes(ROOT, parent['source_sha256'])
    jobs = {arm: worker.job_config(arm) for arm in ARMS}
    formal = load(ROOT / FORMAL_REG)['frozen_worker_job']
    require(jobs['C'] == load(ROOT / C_JOB) and all(jobs['C'][k] == value for k, value in formal.items())
            and jobs['UA'] == parent['jobs']['UA'] and all(j['solver']['beam_width'] == 32 for j in jobs.values()),
            'C or UA frozen job differs')
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    runtime = executor._runtime()
    require(resources == parent['resources'] and runtime == parent['runtime'], 'Registered runtime or resources differ')
    _, generator = generation._inputs('engineering_preflight')
    generation_sources = generator['frozen_sha256']
    extra = set(ADDITIONAL_HOST_SOURCES) | set(APP) | {ENTRY, SCORER, LAUNCHER, TEST, generation.PROTOCOL}
    extra.update(p for p in generation_sources if p.startswith('scripts/'))
    inherited = parent['source_sha256']
    sources = {**inherited, **{path: digest(ROOT / path) for path in sorted(extra - inherited.keys())}}
    check_hashes(ROOT, {p: h for p, h in generation_sources.items() if p.startswith('scripts/')})
    require(sources['scripts/run_v4_ua_bridge_pair_staged.py'] ==
            '51b8ad87144f8b2c3e6c3d0b95e3a9ddbc234424a62764d37f8058b421c5b5d0',
            'Staged verification dependency differs from the earlier authorization')
    cells = Counter((n, b) for n, _, b in SLOTS)
    starts = Counter((n, b) for n, i, b in SLOTS if generation.arm_order(i)[0] == ARMS[0])
    require(cells == {(n, b): 8 for n in (6, 8) for b in (.3, 3.)}
            and starts == {cell: 4 for cell in cells} and generation.KNOWN == 444, 'Unexpected paired design')
    scoring = {**parent['scoring'], 'primary_contrast': list(ARMS), 'same_tracking_and_admission_required': False,
               'same_public_input_and_prefit_detection_required': True,
               'conditional_table': 'both_arms_complete_truth_bijection_and_complete_shortlist',
               'decisions': {'pass': 'RETAIN_END_TO_END_UA_DEV_ONLY', 'fail': 'STOP_END_TO_END_UA_REPLACEMENT'}}
    return {'batch_id': ID, 'families': len(SLOTS), 'prior_evidence_sha256': EVIDENCE_PINS,
            'protocol_sha256': sources[generation.PROTOCOL], 'generation_contract': generation.contract(),
            'generation_source_sha256': generation_sources, 'source_sha256': sources,
            'jobs': jobs, 'arms': {a: job['solver'] for a, job in jobs.items()}, 'scoring': scoring,
            'resources': resources, 'runtime': runtime, 'max_parallel_families': PARALLEL,
            'frozen_formal_receipt_sha256': previous.FORMAL_PINS, 'smoke_source_sha256': SMOKE_PINS}


def validate_result(run, sid, result, scene, reg, arm):
    if arm == 'UA':
        return affine.validate_result(run, sid, result, scene, reg, arm)
    require(arm == 'C', 'Unexpected C/UA arm')
    status = _baseline_validate(run, sid, result, scene, reg, arm)
    track = result['tracking']
    require(affine.old.track_windows(track['frames'], track['windows'], reg['jobs'][arm]) == track['variants'],
            'C tracker replay differs')
    if status in ('candidate', 'undetermined'):
        diagnostics = result['prediction']['diagnostics']
        beam = diagnostics['ranked_beam']
        require(diagnostics['mappings_possible'] == diagnostics['mappings_ranked']
                and len(beam) == diagnostics['mappings_completed'] == diagnostics['mappings_started']
                == len({tuple(row['mapping_columns']) for row in beam}) == 32,
                'C completed shortlist differs from the fixed width')
    return status


def paired_receipts(receipts, roster):
    anchors = {}
    for sid in roster:
        c, ua = (receipts[arm][sid][1] for arm in ARMS)
        anchors[sid] = None
        if c is None or ua is None:
            continue
        frames = c['tracking']['frames']
        require(c['arrays'] == ua['arrays'] and frames == ua['frontend_refit']['baseline_frames'],
                f'Paired anonymous input or prefit detection differs: {sid}')
        anchors[sid] = artifacts._sha({'arrays': c['arrays'], 'prefit_frames': frames})
    return anchors


def lock_value(run, reg, order, anchors):
    value = _original_lock_value(run, reg, order, anchors)
    value[SHARED] = value.pop('shared_tracking_sha256')
    return value


@contextmanager
def prediction_scope():
    with bind(runner, ID=ID, REG=REG, APP=APP, WORKER=WORKER, ARMS=ARMS, LOCK_KIND=LOCK_KIND,
              layout=previous.layout, shared_receipts=paired_receipts), \
            bind(executor, _validate_result=validate_result), bind(reusable, _lock_value=lock_value):
        yield


def smoke_result(receipts, anchors, reg):
    old_lock = artifacts._read(PRIOR_SMOKE / LOCK)
    rows = {}
    for sid, (status, selection) in affine.SMOKE_CASES.items():
        require(anchors[sid], f'Missing public/prefit smoke anchor: {sid}')
        c_terminal, c = receipts['C'][sid]
        ua_terminal, ua = receipts['UA'][sid]
        for arm, terminal in zip(ARMS, (c_terminal, ua_terminal), strict=True):
            require(terminal['status'] in ('candidate', 'refused', 'undetermined')
                    and 0 < terminal['verified_commit_wall_s'] < reg['wall_s'], f'Incomplete smoke: {arm}/{sid}')
        path = 'payload/result.json'
        old = affine.frozen._read(PRIOR_SMOKE / 'UA' / sid / path, old_lock['scene_artifacts']['UA'][sid][path])
        prediction = ua['prediction']
        audit = prediction['diagnostics']['affine_shortlist'] if prediction is not None else None
        old_audit = old['prediction']['diagnostics']['affine_shortlist'] if old['prediction'] is not None else None
        require(ua_terminal['status'] == status and (audit['selection'] if audit else 'refused') == selection
                and all(ua[key] == old[key] for key in ('arrays', 'frontend_refit', 'tracking', 'admission'))
                and affine.old._winner(prediction) == affine.old._winner(old['prediction'])
                and (audit is None or (0 <= audit['wall_s'] < reg['scoring']['affine_wall_limit_s']
                                       and audit['selected_original_ranks'] == old_audit['selected_original_ranks'])),
                f'UA smoke differs from the verified fixture: {sid}')
        rows[sid] = {'C': {'status': c_terminal['status'], 'commit_wall_s': c_terminal['verified_commit_wall_s']},
                     'UA': {'status': status, 'commit_wall_s': ua_terminal['verified_commit_wall_s'],
                            'selection': selection, 'affine_wall_s': audit['wall_s'] if audit else None},
                     'tracking_changed': c['tracking'] != ua['tracking'],
                     'admission_changed': c['admission'] != ua['admission']}
    require(any(row['C']['status'] == 'candidate' for row in rows.values()), 'No C candidate path exercised')
    return rows


def preflight(exp):
    if os.path.lexists(PRECHECK):
        return previous.check_preflight(exp)
    require(not any(os.path.lexists(path) for path in (PRESAMPLING, DATA, generation.STAGE, PRED, REG, SCORE)),
            'Engineering preflight must precede sampling')
    runner._host_resources(PARALLEL)
    gen_evidence = generation.preflight(exp)
    # Use the earlier comparison's actual public fixture inputs.
    check_hashes(PRIOR_SMOKE, exp['smoke_source_sha256'])
    manifest = load(PRIOR_SMOKE / 'public_manifest.json')
    roster = list(affine.SMOKE_CASES)
    require(manifest['roster'] == roster, 'Public fixture roster differs')
    scenes = [{'opaque_id': sid, 'index': index,
               **{key: manifest['scenes'][sid][key] for key in ('n', 'baseline_km')}}
              for index, sid in enumerate(roster)]
    reg = previous.base_registration(SMOKE_KIND, exp, scenes)
    public_root, public_camera = affine.frozen.PUBLIC_ROOT, affine.frozen.PUBLIC_CAMERA
    artifacts._manifest_pins(manifest, reg, public_camera)
    with prediction_scope():
        if not (SMOKE / LOCK).is_file():
            runner._publish_predictions(SMOKE, reg, manifest, data=public_root, public=public_camera, parallel=len(roster))
    lock, receipts = previous.verify_run(SMOKE, reg, manifest, data=public_root, public=public_camera)
    rows = smoke_result(receipts, lock[SHARED], reg)
    receipt = {'status': 'PASS_ENGINEERING_PREFLIGHT', 'experiment_contract_sha256': artifacts._sha(exp),
               'generation_probes': gen_evidence, 'smoke_cases': rows, 'smoke_lock_sha256': digest(SMOKE / LOCK),
               'known_exclusion_families': generation.KNOWN, 'truth_opened_by_prediction': False,
               'fresh_roster_drawn': False}
    publish(PRECHECK, receipt)
    return previous.check_preflight(exp)


@contextmanager
def staged_runner():
    # The staged runner's namespace is bound for the duration of one host process.
    with bind(previous, generation=generation, ID=ID, ARMS=ARMS, SLOTS=SLOTS, RUN=RUN, DATA=DATA, PUBLIC=PUBLIC,
              PRED=PRED, REG=REG, SMOKE=SMOKE, PRECHECK=PRECHECK, PRESAMPLING=PRESAMPLING, SCORE=SCORE,
              LOCK_KIND=LOCK_KIND, VERIFY_KIND=VERIFY_KIND, SMOKE_KIND=SMOKE_KIND, execution_contract=execution_contract,
              prediction_scope=prediction_scope, paired_receipts=paired_receipts, preflight=preflight):
        yield


def locked(exp):
    with staged_runner():
        return previous.locked(exp)


if __name__ == '__main__':
    os.umask(0o077)
    with staged_runner():
        previous.main()
