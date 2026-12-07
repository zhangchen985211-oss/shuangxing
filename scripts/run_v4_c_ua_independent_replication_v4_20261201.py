"""Run an isolated new-roster C/raw-UA development comparison; no G28 policy is used."""

from contextlib import contextmanager
import importlib
import argparse
import os
import stat
import sys

import audit_v4_c_ua_independent_catalog_v4_20261201 as catalog
import register_v4_c_ua_independent_replication_v4_20261201 as protocol
import run_v4_c_ua_pair as parent
import v4_c_ua_independent_replication_generation_v4_20261201 as generation
from v4_candidate_artifacts import check_hashes, digest, load, require

ROOT, RUN, DATA, STAGE, PUBLIC = (generation.ROOT, generation.RUN, generation.DATA,
                                  generation.STAGE, generation.PUBLIC)
ID, NAMESPACE, ARMS, SLOTS, KNOWN = (generation.ID, generation.NAMESPACE, generation.ARMS,
                                    generation.SLOTS, generation.KNOWN)
PARENT_ID = 'v4_c_ua_pair_v1'
PARENT_NAMESPACE = 'shuangxing/v4/fresh-dev/c-ua-pair/v1'
bridge = generation.bridge
artifacts, reusable, executor, bind = parent.artifacts, parent.reusable, parent.executor, parent.bind
previous, affine, runner = parent.previous, parent.affine, parent.runner
paired_receipts, prediction_scope = parent.paired_receipts, parent.prediction_scope
validate_result = parent.validate_result
LOCK, ORDER, PARALLEL, SHARED = parent.LOCK, parent.ORDER, parent.PARALLEL, parent.SHARED
PRED, REG, SMOKE, PRECHECK, PRESAMPLING, SCORE = (RUN / p.name for p in (
    parent.PRED, parent.REG, parent.SMOKE, parent.PRECHECK, parent.PRESAMPLING, parent.SCORE))
LOCK_KIND = f'{ID}_public_predictions_v1'
VERIFY_KIND = f'{ID}_readonly_prediction_verification_v1'
SMOKE_KIND = f'{ID}_public_smoke_v1'
ENTRY = 'scripts/run_v4_c_ua_independent_replication_v4_20261201.py'
SCORER = 'scripts/run_v4_c_ua_independent_replication_scoring_v4_20261201.py'
LAUNCHER = 'scripts/run_v4_c_ua_independent_replication_screen_v4_20261201.sh'
GENERATION = generation.APP
REGISTRAR = 'scripts/register_v4_c_ua_independent_replication_v4_20261201.py'
CATALOG_AUDIT = 'scripts/audit_v4_c_ua_independent_catalog_v4_20261201.py'
PROTOCOL_REGISTRATION_SHA = 'b3eeb7f6f9beb357446cf034aecc8a1305dedd4db0c7efa14642bfed20958bac'
OLD_SMOKE = parent.SMOKE
SMOKE_PINS = parent.SMOKE_PINS
EVIDENCE_PINS = protocol.PINS
TESTS = tuple(f'dualstar_assoc/tests/test_v4_c_ua_independent_v4_{suffix}.py'
              for suffix in ('generation', 'runner', 'scoring', 'entrypoint'))
_BASE_BATCH_GUARD = bridge.batch_guard
_BASE_PREFLIGHT = parent.preflight


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _check_paths():
    fixed = (ROOT / 'runs/20261201_v4_c_ua_independent_replication_v4',
             ROOT / 'data/v4_fresh_dev/v4_c_ua_independent_replication_v4')
    require((RUN, DATA) == fixed == (protocol.RUN, protocol.DATA)
            and STAGE == DATA.with_name(f'.{ID}.incomplete')
            and PUBLIC == DATA / 'payload/anonymous_stage'
            and all(p.resolve() == p for p in (RUN, DATA, STAGE, PUBLIC))
            and ID != PARENT_ID and ID != generation.prior.ID
            and NAMESPACE != PARENT_NAMESPACE
            and not (DATA.is_symlink() or STAGE.is_symlink()),
            'Unexpected independent C/UA batch paths or namespace')


def _protocol_record():
    reg, side = RUN / 'registration.json', RUN / 'registration.sha256'
    require(all(bridge.regular_artifact(path) for path in (reg, side)),
            'Missing canonical independent C/UA protocol registration')
    require(PROTOCOL_REGISTRATION_SHA != 'PENDING_PROTOCOL_REGISTRATION_SHA256'
            and digest(reg) == PROTOCOL_REGISTRATION_SHA
            and side.read_bytes() == f'{PROTOCOL_REGISTRATION_SHA}  registration.json\n'.encode('ascii'),
            'Independent C/UA protocol registration pin differs')
    saved = load(reg)
    require(saved['batch_id'] == ID and saved['namespace'] == NAMESPACE
            and saved['execution_ready'] is False and saved['presampling_ready'] is False
            and saved['known_exclusion_families'] == KNOWN == 508
            and saved['full_source_catalog_coverage'] is False and saved['unknown_history_excluded'] is False,
            'Unexpected independent C/UA protocol record')
    return saved


def _bootstrap_lock(run):
    lock = bridge.EXECUTION_LOCK
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700
                and os.path.samestat(info, run.lstat()),
                'Independent C/UA run directory must be private and canonical')
        if lock in os.listdir(fd):
            return
        require(set(os.listdir(fd)) == {'registration.json', 'registration.sha256'},
                'Cannot bootstrap execution lock over unexpected artifacts')
        _protocol_record()
        try:
            new = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        except FileExistsError:
            pass
        else:
            try:
                os.fsync(new)
            finally:
                os.close(new)
            os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def batch_guard(run, *, write, create=False):
    _check_paths()
    require(run == RUN and (not create or write), 'Independent C/UA guard refuses a foreign path')
    generation.require_host(writer=write)
    if create and not os.path.lexists(run / bridge.EXECUTION_LOCK):
        _bootstrap_lock(run)
    with _BASE_BATCH_GUARD(run, write=write):
        _protocol_record()
        yield


def execution_contract():
    generation.require_host()
    _check_paths()
    saved = _protocol_record()
    evidence = saved['evidence_sha256']
    check_hashes(ROOT, evidence)
    require(digest(ROOT / REGISTRAR) == saved['registration_writer_sha256'],
            'Protocol registrar source changed')
    catalog_record = catalog.audit()
    require(catalog_record == saved['catalog_audit'] and catalog_record['known_unique_families'] == KNOWN,
            'Known catalog audit differs from the registered evidence')

    old_record = load(ROOT / 'runs/v4_c_ua_pair_v1/presampling_registration.json')
    old = old_record['execution_contract']
    old_summary = load(ROOT / 'runs/v4_c_ua_pair_v1/scoring/summary.json')
    g28_record = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json')
    g28 = g28_record['execution_contract']
    g28_summary = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/scoring/summary.json')
    g28_protocol = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/registration.json')
    require(old['batch_id'] == 'v4_c_ua_pair_v1'
            and old_summary['paired']['decision'] == 'STOP_END_TO_END_UA_REPLACEMENT'
            and g28['batch_id'] == generation.prior.ID
            and g28_record['known_exclusion_families'] == 476
            and g28_summary['decision'] == 'RETAIN_G28_CANDIDATE_ONLY_FOR_FURTHER_DEV'
            and 'C_vs_UA_raw' in g28_protocol['secondary_contrasts'],
            'Prior experiment lineage or decisions differ')
    check_hashes(ROOT, old['source_sha256'])
    check_hashes(ROOT, g28['source_sha256'])

    jobs = {arm: parent.worker.job_config(arm) for arm in ARMS}
    require(jobs == old['jobs'] == g28['jobs']
            and all(job['solver']['beam_width'] == 32 for job in jobs.values()),
            'Frozen C/UA worker jobs differ from the registered historical pair')
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    runtime = executor._runtime()
    require(resources == old['resources'] == g28['resources'] and runtime == old['runtime'] == g28['runtime'],
            'Frozen C/UA resources or runtime differ')

    _, generator_registration = generation._inputs('engineering_preflight')
    generation_sources = generator_registration['frozen_sha256']
    extra = set(parent.ADDITIONAL_HOST_SOURCES) | set(parent.APP) | {
        parent.ENTRY, parent.SCORER, parent.LAUNCHER, parent.TEST,
        ENTRY, SCORER, LAUNCHER, REGISTRAR, CATALOG_AUDIT, GENERATION, *TESTS,
        generation.PROTOCOL,
    }
    extra.update(path for path in generation_sources if path.startswith('scripts/'))
    inherited = old['source_sha256']
    sources = {**inherited,
               **{path: digest(ROOT / path) for path in sorted(extra - inherited.keys())}}
    check_hashes(ROOT, {path: h for path, h in generation_sources.items() if path.startswith('scripts/')})
    require(sources['scripts/run_v4_ua_bridge_pair_staged.py']
            == '51b8ad87144f8b2c3e6c3d0b95e3a9ddbc234424a62764d37f8058b421c5b5d0'
            and sources[GENERATION] == generation_sources[GENERATION]
            and sources[generation.PROTOCOL] == generation_sources[generation.PROTOCOL_SNAPSHOT],
            'Staged verifier, generation adapter, or protocol source differs')

    cells = {}
    first = {}
    for n, index, baseline in SLOTS:
        cells[n, baseline] = cells.get((n, baseline), 0) + 1
        if generation.arm_order(index)[0] == 'C':
            first[n, baseline] = first.get((n, baseline), 0) + 1
    require(cells == {(n, baseline): 8 for n in (6, 8) for baseline in (.3, 3.)}
            and first == {(n, baseline): 4 for n in (6, 8) for baseline in (.3, 3.)}
            and KNOWN == 508 and generator_registration['known_exclusion_families'] == 508,
            'Unexpected paired design or known exclusion count')

    scoring = {**old['scoring'], 'primary_contrast': list(ARMS),
               'same_tracking_and_admission_required': False,
               'same_public_input_and_prefit_detection_required': True,
               'conditional_table': 'both_arms_complete_truth_bijection_and_complete_shortlist',
               'decisions': {'pass': 'RETAIN_END_TO_END_UA_DEV_ONLY',
                             'fail': 'STOP_END_TO_END_UA_REPLACEMENT'}}
    return {
        'batch_id': ID, 'namespace': NAMESPACE, 'families': len(SLOTS), 'tasks': len(SLOTS) * len(ARMS),
        'known_exclusion_families': KNOWN, 'unknown_history_excluded': False,
        'full_source_catalog_coverage': False,
        'prior_evidence_sha256': evidence,
        'catalog_audit_sha256': digest(ROOT / CATALOG_AUDIT),
        'protocol_registration_sha256': PROTOCOL_REGISTRATION_SHA,
        'protocol_sha256': sources[generation.PROTOCOL],
        'generation_contract': generation.contract(), 'generation_source_sha256': generation_sources,
        'source_sha256': sources, 'jobs': jobs,
        'arms': {arm: job['solver'] for arm, job in jobs.items()}, 'scoring': scoring,
        'resources': resources, 'runtime': runtime, 'max_parallel_families': PARALLEL,
        'frozen_formal_receipt_sha256': parent.previous.FORMAL_PINS,
        'smoke_source_sha256': SMOKE_PINS,
    }


def _checked_experiment(exp):
    expected = execution_contract()
    require(artifacts._bytes(exp) == artifacts._bytes(expected), 'Caller execution contract differs')
    return expected


def _no_prediction_artifacts():
    require(not any(os.path.lexists(path) for path in (PRED, REG, SCORE)),
            'Prediction/scoring artifacts exist before generation')


def _verified_preflight(exp):
    with staged_runner():
        return parent.previous.check_preflight(exp)


def _verified_presampling(exp):
    with staged_runner():
        checked = _checked_experiment(exp)
        pins = parent.previous.gate(checked)
        preflight = parent.previous.check_preflight(checked)
    return checked, pins, preflight


@contextmanager
def staged_runner():
    with bind(generation, RUNNER_MODULE=sys.modules[__name__]):
        with bind(parent, generation=generation, ID=ID, ARMS=ARMS, SLOTS=SLOTS,
                  RUN=RUN, DATA=DATA, PUBLIC=PUBLIC, PRED=PRED, REG=REG, SMOKE=SMOKE,
                  PRECHECK=PRECHECK, PRESAMPLING=PRESAMPLING, SCORE=SCORE,
                  LOCK_KIND=LOCK_KIND, VERIFY_KIND=VERIFY_KIND, SMOKE_KIND=SMOKE_KIND,
                  execution_contract=execution_contract, preflight=preflight):
            with parent.staged_runner():
                yield


def preflight(exp):
    with staged_runner():
        checked = _checked_experiment(exp)
        require(artifacts._bytes(checked) == artifacts._bytes(exp), 'Preflight contract changed')
        return _BASE_PREFLIGHT(checked)


def locked(exp):
    with staged_runner():
        return parent.locked(_checked_experiment(exp))


def publish(path, value):
    return parent.publish(path, value)


def formal_receipts():
    return parent.formal_receipts()


@contextmanager
def patched_bridge_guard():
    with bind(bridge, batch_guard=batch_guard):
        yield


def _binding_probe():
    with staged_runner():
        live = generation.RUNNER_MODULE
        duplicate = importlib.import_module('run_v4_c_ua_independent_replication_v4_20261201')
        require(live is sys.modules[__name__], 'Active runner module was not injected')
        require(duplicate is not live, 'Probe did not create the expected __main__/import alias pair')
        require((duplicate.PARENT_ID, duplicate.PARENT_NAMESPACE)
                == (PARENT_ID, PARENT_NAMESPACE), 'Parent identity is not immutable across module import')
        duplicate._check_paths()
    print('PASS_CLI_MODULE_BINDING_PROBE')


def _run_generation_probe():
    require(not any(os.path.lexists(path) for path in (DATA, STAGE,
            RUN / bridge.GEN_REG, RUN / bridge.GEN_RECEIPT, PRED, REG, SCORE)),
            'Generation probe requires an empty sampling/prediction namespace')
    before = _artifact_snapshot()
    class LowLevelGenerationReached(Exception):
        pass
    def intercept(*args, **kwargs):
        raise LowLevelGenerationReached
    original = generation.gen.generate
    original_argv = sys.argv
    generation.gen.generate = intercept
    try:
        with patched_bridge_guard(), staged_runner():
            sys.argv = [ENTRY, 'generate']
            try:
                parent.previous.main()
            except LowLevelGenerationReached:
                pass
            else:
                raise RuntimeError('CLI did not reach the intercepted low-level generation boundary')
    finally:
        sys.argv = original_argv
        generation.gen.generate = original
    after = _artifact_snapshot()
    require(before == after and not any(os.path.lexists(path) for path in (DATA, STAGE,
            RUN / bridge.GEN_REG, RUN / bridge.GEN_RECEIPT, PRED, REG, SCORE)),
            'No-write generation probe changed the sampling namespace')
    print('PASS_CLI_GENERATION_PATH_REACHED_LOW_LEVEL_SENTINEL_NO_DATA_WRITTEN')


def _artifact_snapshot():
    rows = {}
    for base in (RUN, DATA, STAGE):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'generate', 'predict', 'verify',
                                          'binding-probe', 'presampling-verify', 'generate-probe'))
    step = parser.parse_args(argv).step
    generation.require_host(writer=step not in ('contract', 'verify', 'binding-probe', 'presampling-verify'))
    if step == 'binding-probe':
        _binding_probe()
        return
    if step == 'presampling-verify':
        with staged_runner():
            exp = execution_contract()
            checked, pins, preflight = _verified_presampling(exp)
            require(artifacts._bytes(checked) == artifacts._bytes(exp),
                    'Presampling verifier rebuilt a different execution contract')
        print(json.dumps({'status': 'PASS_PRESAMPLING_REGISTRATION_REBUILT_READ_ONLY',
                          'engineering_preflight_sha256': pins['engineering_preflight.json'],
                          'presampling_registration_sha256': pins['presampling_registration.json'],
                          'families': len(SLOTS), 'tasks': len(SLOTS) * len(ARMS)}, sort_keys=True))
        return
    if step == 'generate-probe':
        _run_generation_probe()
        return
    with patched_bridge_guard(), staged_runner():
        old_argv = sys.argv
        try:
            sys.argv = [ENTRY, step]
            parent.previous.main()
        finally:
            sys.argv = old_argv


if __name__ == '__main__':
    os.umask(0o077)
    main()
