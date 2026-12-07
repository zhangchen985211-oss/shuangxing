"""Register, generate, and lock the 32-family UF/UA development comparison."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
import re
import sys

import run_v4_affine_trial as affine
import run_v4_ua_bridge_pair as artifacts
import v4_affine_replication_generation as generation
from preflight_v4_affine_replication_20261130 import DRAFT, OLD_DRAFT, REVIEW, planned_cohort
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, RUN, DATA, PUBLIC = generation.ROOT, generation.RUN, generation.DATA, generation.PUBLIC
ID, ARMS, SLOTS = generation.ID, generation.ARMS, generation.SLOTS
runner, bind = affine.runner, affine.bind
reusable, executor = runner.reusable, runner.executor
LOCK, ORDER = reusable.LOCK, reusable.ORDER
PRED, REG, SMOKE, PRECHECK, PRESAMPLING, SCORE = (RUN / name for name in (
    'predictions', 'prediction_registration.json', 'engineering_smoke', 'engineering_preflight.json',
    generation.bridge.PRESAMPLING, 'scoring'))
LOCK_KIND = 'v4_affine_replication_public_predictions_v1'
VERIFY_KIND = 'v4_affine_replication_readonly_prediction_verification_v1'
SMOKE_KIND = 'v4_affine_replication_public_smoke_v1'
PARALLEL = 4
TERMINALS = 2 * len(SLOTS)
ENTRY = 'scripts/run_v4_affine_replication.py'
SCORER = 'scripts/run_v4_affine_replication_scoring.py'
LAUNCHER = 'scripts/run_v4_affine_replication_screen.sh'
TEST = 'dualstar_assoc/tests/test_v4_affine_replication.py'
FORMAL_PINS = {
    'reports/20261120_v4_1_select_v1_receipt.json': '9988d549abf0376e31831f7781e707247e87b8777a79f13a237da1b28e886573',
    'reports/20261120_v4_1_check_test_v1_check_receipt.json': '5ec61972dfe9a20efff48080307947c5ea570f90c83fd21019d42b6d5843435c',
    'reports/20261120_v4_1_check_test_v1_test_receipt.json': affine.FORMAL_SHA,
    'reports/20261120_v4_1_check_test_v1_receipt.json': 'cfdb2c52b420c5b8364af957e8f728d863a4baa8a4ac11c70bea8c4440cfdfc6',
}
SMOKE_PINS = {
    'public_manifest.json': 'b149c09283d62f21fcba58d9dad28c69dd33e44372ccd26f0940d74817a24585',
    LOCK: '43ee947a7d280a98b50977259884af3fd8bfe9ddae08a82c34734a7d8a888a0d',
}
DRAFT_SHA = '4c12d231b7fda2602e900f943480df27a7710c8f9f8faf2f6b2569e2ea8ac935'
STATIC = REVIEW + 'affine_replication_static_preflight.json'
STATIC_SHA = '3ab2c9a738f74867fdda8c273d917351d7c2a270036be1e47f86d3b94fae6726'


def publish(path, value):
    artifacts._publish_bytes(path, artifacts._bytes(value), resume=True)


def formal_receipts():
    check_hashes(ROOT, FORMAL_PINS)


def execution_contract():
    check_hashes(ROOT, {DRAFT: DRAFT_SHA, STATIC: STATIC_SHA})
    draft, static = (load(ROOT / name) for name in (DRAFT, STATIC))
    check_hashes(ROOT, draft['evidence_sha256'])
    parent = load(ROOT / OLD_DRAFT)['execution_contract']
    evidence = [load(ROOT / name) for name in draft['evidence_sha256'] if name.endswith('/generation_receipt.json')]
    count, known = planned_cohort(draft, evidence)
    # Take the cell counts and execution order from the very slots the generator will use.
    cells = {str(n): {str(b): sum(s[0] == n and s[2] == b for s in SLOTS) for b in (.3, 3.)} for n in (6, 8)}
    starts = Counter((n, b) for n, i, b in SLOTS if generation.arm_order(i)[0] == 'UF')
    require(count == len(SLOTS) == static['planned_families'] and known == generation.KNOWN
            and static['plan_sha256'] == DRAFT_SHA and static['ready_to_sample'] is False
            and ID == draft['proposed_batch_id'] and list(ARMS) == draft['arms']
            and cells == draft['cohort']['families_per_n_baseline_km']
            and set(starts) == {(n, b) for n in (6, 8) for b in (.3, 3.)}
            and all(v == draft['cohort']['uf_first_per_cell'] for v in starts.values()), 'Fixed design differs from draft')
    check_hashes(ROOT, parent['source_sha256'])
    jobs = {arm: affine.worker.job_config(arm) for arm in ARMS}
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    runtime = executor._runtime()
    require(jobs == parent['jobs'] and resources == parent['resources'] and runtime == parent['runtime']
            and runtime == static['verified_runtime'] and set(affine.APP) <= parent['source_sha256'].keys(),
            'Frozen worker, resource limits, or runtime differs')
    criteria = draft['acceptance']
    scoring = {**parent['scoring'], 'denominator': 'all_32_registered_families',
               'minimum_exact_scene_gain': criteria['minimum_exact_scene_gain'],
               'maximum_scene_losses': criteria['maximum_loss_of_baseline_exact_scenes'],
               'minimum_net_tp_gain': criteria['minimum_net_tp_gain'],
               'maximum_fp_increase': criteria['maximum_total_fp_increase'],
               'scenes_allowed_to_increase_fp': criteria['scenes_allowed_to_increase_fp'],
               'maximum_new_runtime_or_numeric_failures': criteria['maximum_new_runtime_or_numeric_failures'],
               'same_tracking_and_admission_required': criteria['same_tracking_and_admission'],
               'minimum_n8_truth_bijections': draft['reporting']['min_n8_complete_bijections_for_separate_positive_scope'],
               'decisions': {outcome: criteria[f'next_if_{outcome}'] for outcome in ('pass', 'fail')}}
    extra = (ENTRY, SCORER, LAUNCHER, TEST, generation.APP, generation.PROTOCOL, generation.bridge.APP,
             'scripts/run_v4_ua_bridge_pair.py', 'scripts/run_v4_ua_bridge_pair_staged_scoring.py',
             'scripts/v4_ua_bridge_pair_validation.py', 'scripts/preflight_v4_affine_replication_20261130.py',
             'scripts/audit_project_optimization_20261130.py', 'dualstar_assoc/dualstar/evaluation/metrics.py')
    sources = {**parent['source_sha256'], **{p: digest(ROOT / p) for p in extra}}
    return {'batch_id': ID, 'families': count, 'draft_sha256': DRAFT_SHA, 'static_preflight_sha256': STATIC_SHA,
            'protocol_sha256': sources[generation.PROTOCOL], 'generation_contract': generation.contract(),
            'jobs': jobs, 'arms': parent['arms'], 'resources': resources, 'runtime': runtime,
            'max_parallel_families': PARALLEL, 'source_sha256': sources, 'scoring': scoring,
            'frozen_formal_receipt_sha256': FORMAL_PINS, 'smoke_source_sha256': SMOKE_PINS}


def layout(scenes):
    tasks = ((row['opaque_id'], arm) for row in scenes for arm in generation.arm_order(row['index']))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def paired_receipts(receipts, roster):
    anchors = affine.paired_receipts(receipts, roster)
    for sid, anchor in anchors.items():
        if anchor is None:
            continue
        a, b = (receipts[arm][sid][1]['prediction'] for arm in ARMS)
        if a is not None and b is not None:
            require(a['input_hash'] == b['input_hash'], f'Candidate inputs differ between arms: {sid}')
    return anchors


@contextmanager
def prediction_scope():
    with bind(runner, ID=ID, REG=REG, APP=affine.APP, WORKER=affine.WORKER, ARMS=ARMS, LOCK_KIND=LOCK_KIND,
              layout=layout, shared_receipts=paired_receipts), bind(executor, _validate_result=affine.validate_result):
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
    require(reg['ordered_tasks'] == order and len(order) == 2 * len(reg['roster'])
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
            expected = affine.frozen._read(affine.SMOKE / arm / sid / path, old_lock['scene_artifacts'][arm][sid][path])
            prediction = result['prediction']
            audit = prediction['diagnostics'].get('affine_shortlist') if prediction is not None else None
            old_ranks = (expected['prediction']['diagnostics']['affine_shortlist']['selected_original_ranks']
                         if arm == 'UA' and prediction is not None else None)
            require(terminal['status'] == expected_status and 0 < terminal['verified_commit_wall_s'] < reg['wall_s']
                    and all(result[k] == expected[k] for k in ('arrays', 'frontend_refit', 'tracking', 'admission'))
                    and affine.old._winner(prediction) == affine.old._winner(expected['prediction'])
                    and (arm == 'UF' or (audit['selection'] if audit else 'refused') == expected_selection)
                    and (audit is None or (audit['wall_s'] < reg['scoring']['affine_wall_limit_s']
                                           and audit['selected_original_ranks'] == old_ranks)), f'Public smoke differs: {arm}/{sid}')
            rows[sid][arm] = {'status': terminal['status'], 'commit_wall_s': terminal['verified_commit_wall_s'],
                              'selection': audit['selection'] if audit else None,
                              'affine_wall_s': audit['wall_s'] if audit else None}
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
    return {'kind': 'v4_affine_replication_presampling_v1', 'batch_id': ID, 'execution_contract': exp,
            'planned_terminal_rows': TERMINALS, 'engineering_preflight_sha256': digest(PRECHECK),
            'known_exclusion_families': generation.KNOWN, 'output_policy': 'candidate_only',
            'paths': {k: p.relative_to(ROOT).as_posix() for k, p in (
                ('run', RUN), ('data', DATA), ('stage', generation.STAGE))}}


def gate(exp):
    require(artifacts._matches(PRESAMPLING, presampling(exp)), 'Missing or changed presampling registration')
    return {path.name: digest(path) for path in (PRECHECK, PRESAMPLING)}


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
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'generate', 'predict', 'verify'))
    step = parser.parse_args().step
    writing = step not in ('contract', 'verify')
    generation.require_host(writer=writing)
    formal_receipts()
    exp = execution_contract()
    if step == 'contract':
        result = {'experiment_contract_sha256': artifacts._sha(exp), 'families': len(SLOTS), 'tasks': TERMINALS}
    else:
        with generation.bridge.batch_guard(RUN, write=writing, create=step == 'preflight'):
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
