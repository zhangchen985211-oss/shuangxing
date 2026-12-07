"""Generation-only adapter for the preregistered UA/UAB development pair."""

from contextlib import contextmanager
from dataclasses import replace
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import v4_affine_trial_generation as previous
from v4_1_batch import COORDINATES
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, PY, gen, cu = previous.ROOT, previous.PY, previous.gen, previous.cu
ID = 'v4_ua_bridge_pair_v1'
NAMESPACE = 'shuangxing/v4/fresh-dev/ua-adjacent-bridge-pair/v1'
# Guard revision: keep prior engineering receipts immutable.
RUN = ROOT / 'runs' / f'{ID}_guarded_v2'
SCREEN = 'shuangxing_v4_ua_bridge_pair_v1_guarded_v2'
DATA = ROOT / 'data/v4_fresh_dev' / ID
PUBLIC = DATA / 'payload/anonymous_stage'
STAGE = DATA.with_name(f'.{ID}.incomplete')
SLOTS = previous.SLOTS
KNOWN = 396
PROTOCOL = 'docs/审查附件/v4相邻帧轨段续接独立配对预登记_v1.0.md'
APP = 'scripts/v4_ua_bridge_pair_generation.py'
EXECUTION_LOCK = 'execution.lock'
ENGINEERING_GENERATION = 'engineering_generation.json'
ENGINEERING_PREFLIGHT = 'engineering_preflight.json'
PRESAMPLING = 'presampling_registration.json'
GEN_REG, GEN_SNAPSHOT, GEN_RECEIPT = 'generation_registration.json', 'generation_snapshot', 'generation_receipt.json'

AFFINE_META = Path('/affine_consumed_provenance')
AFFINE_RECEIPT = 'affine_consumed_generation_receipt.json'
PROTOCOL_SNAPSHOT = 'ua_bridge_pair_protocol_snapshot.md'
PINS = {
    'generation_registration.json': '902decc428c14e5679bdf1fefa4b5b51e7ec958bb9615a79d6b6abbca43a51ff',
    'generation_receipt.json': '298f34a21e607b77a556fd86a4c56b01f03d8e9850d077c867e6bccd77e20f5b',
}
MODES = ('catalog', 'smoke', 'generate', 'verify')
PREFLIGHT_STDOUT = {
    'catalog': f'STATIC_POSE_CATALOG_VERIFIED known_families={KNOWN} generated=0\n'.encode('ascii'),
    'smoke': b'C_U_ISOLATED_SYNTHETIC_SMOKE_OK: 2 families, 16 camera frames, no persisted data\n',
}


def valid_screen(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9]+\.' + re.escape(SCREEN), value) is not None


def require_host(*, writer=False):
    from v4_f0_worker import THREAD_ENV

    require(sys.executable == PY, 'Use the registered shuangxing environment')
    require(not writer or valid_screen(os.environ.get('STY')), f'Use the dedicated screen {SCREEN}')
    require(all(os.environ.get(k) == '1' for k in THREAD_ENV), 'Use one numerical thread for the public engineering checks')


def _private(info):
    return info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0


def regular_artifact(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path.resolve() == path


@contextmanager
def batch_guard(run, *, write, create=False):
    """Serialize all stages; a verifier never makes a directory or lock file."""
    require(not create or write, 'Cannot create an execution lock for a read-only stage')
    require(run.parent.is_dir() and run.resolve() == run, 'Noncanonical engineering output directory')
    if create:
        run.mkdir(mode=0o700, exist_ok=True)
    require(os.path.lexists(run), 'Missing execution directory; run engineering preflight first')
    flags = os.O_NOFOLLOW | os.O_NONBLOCK
    dir_fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | flags)
    try:
        require(_private(os.fstat(dir_fd)), 'Execution directory must be private and owned by this user')
        access = os.O_RDWR if write else os.O_RDONLY
        try:
            info = os.stat(EXECUTION_LOCK, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            require(create and not os.listdir(dir_fd), 'Missing execution lock (will not recreate it over evidence)')
            fd = os.open(EXECUTION_LOCK, access | flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=dir_fd)
        else:
            require(stat.S_ISREG(info.st_mode), 'Execution lock must be a private regular file')
            fd = os.open(EXECUTION_LOCK, access | flags, dir_fd=dir_fd)
        try:
            def check_lock():
                locked = os.fstat(fd)
                require(stat.S_ISREG(locked.st_mode) and locked.st_nlink == 1 and locked.st_size == 0 and _private(locked),
                        'Execution lock must be an empty, private, single-link regular file')
                visible = os.stat(EXECUTION_LOCK, dir_fd=dir_fd, follow_symlinks=False)
                require(os.path.samestat(locked, visible) and os.path.samestat(os.fstat(dir_fd), run.lstat()),
                        'Execution lock or its directory was replaced')

            fcntl.flock(fd, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            check_lock()
            if create:
                os.fsync(dir_fd)
            yield
            check_lock()
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)


def artifact_tree(root):
    """Hash a canonical tree, including empty directories, without following links."""
    directories, files = [], {}

    def walk(directory):
        require(stat.S_ISDIR(directory.lstat().st_mode) and directory.resolve() == directory,
                f'Invalid artifact directory: {directory}')
        for path in sorted(directory.iterdir()):
            name = path.relative_to(root).as_posix()
            if stat.S_ISDIR(path.lstat().st_mode):
                directories.append(name)
                walk(path)
            else:
                require(regular_artifact(path), f'Invalid artifact tree entry: {path}')
                files[name] = digest(path)

    walk(root)
    return {'directories': sorted(directories), 'files_sha256': files}


def contract():
    return {**previous.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [['UA', 'UAB'] if i % 2 == 0 else ['UAB', 'UA'] for _, i, _ in SLOTS]}


def _affine_receipt(blob):
    receipt = json.loads(blob)
    previous._check_receipt(receipt, previous.ID, previous.KNOWN)
    require(receipt['registration_sha256'] == PINS['generation_registration.json'],
            'Affine generation receipt is not bound to the pinned registration')
    return receipt


def _known(design):
    base = previous._known(design)
    receipt = _affine_receipt(cu.catalog_audit.pinned(cu.FROZEN / AFFINE_RECEIPT, PINS['generation_receipt.json']))
    cu._require_private_mount(AFFINE_META, gen.CU_META_FILES, 'Affine provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(AFFINE_META, receipt)
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(lineage['batch_id'] == previous.ID and lineage['namespace'] == previous.NAMESPACE
            and lineage['coordinates'] == COORDINATES and len(base.rows) == previous.KNOWN
            and len(rows) == len(previous.SLOTS) and len(base.rows) + len(rows) == KNOWN,
            'Affine lineage identity or count differs')
    with gen._bind(cu, BATCH=previous.ID, SLOTS=previous.SLOTS, NAMESPACE=previous.NAMESPACE):
        checks = cu._check_plan(base, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup'], 'Affine exclusion replay differs')
    return replace(base, rows=base.rows + rows, reserved_ids=base.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*base.seeds, id_seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment, preflight):
    # Only the affine generation commitments are used, not its prediction or score artifacts.
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(previous.RUN / name, expected) for name, expected in PINS.items()}
    _affine_receipt(blobs['generation_receipt.json'])
    ref = json.loads(blobs['generation_registration.json'])
    numpy = version('numpy')
    require(ref['contract'] == previous.contract() and ref['known_exclusion_families'] == previous.KNOWN
            and ref['python'] == sys.version and ref['numpy'] == numpy
            and ref['full_source_catalog_coverage'] is False
            and ref['formal_payload_scores_or_key_mounted'] is False, 'Affine generation registration differs')
    snapshot = previous.RUN / 'generation_snapshot'
    pinned(snapshot / cu.NEW_REGISTRATION.name, PINS['generation_registration.json'])
    frozen = ref['frozen_sha256']
    require(all(Path(name).as_posix() == name and name != '.' and not Path(name).is_absolute()
                and '..' not in Path(name).parts for name in frozen)
            and not {APP, PROTOCOL_SNAPSHOT, AFFINE_RECEIPT, cu.NEW_REGISTRATION.name}.intersection(frozen),
            'Unsafe or colliding frozen source path')
    # The host command builders must agree with the sources imported inside /frozen.
    uf = previous.previous
    full = uf.prior
    append = full.prior
    factorial = append.factorial
    for module in (previous, uf, full, append, factorial, factorial.prev, gen, cu, cu.catalog_audit, cu.renderer):
        name = f'scripts/{module.__name__}.py'
        path = ROOT / name
        require(Path(module.__file__).resolve() == path and name in frozen, 'Unexpected live generation source')
        pinned(path, frozen[name])
    sources = {name: pinned(snapshot / name, expected) for name, expected in frozen.items()}
    for name, target in ((APP, APP), (PROTOCOL, PROTOCOL_SNAPSHOT)):
        path = ROOT / name
        require(path.is_file() and path.resolve() == path, f'Missing or noncanonical generation input: {name}')
        sources[target] = path.read_bytes()
    sources[AFFINE_RECEIPT] = blobs['generation_receipt.json']
    hashes = {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': numpy,
           'frozen_sha256': hashes, 'previous_generation_sha256': dict(PINS), 'known_exclusion_families': KNOWN,
           'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
           'worker_timeouts_s': ref['worker_timeouts_s']}
    if experiment is not None:
        require(isinstance(preflight, dict) and preflight and experiment['generation_contract'] == reg['contract']
                and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes[PROTOCOL_SNAPSHOT], 'Experiment or preflight differs')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    require(mode in MODES and (stage is None) == (mode in ('catalog', 'smoke')), 'Invalid generation worker stage')
    args = previous._command(snapshot, mode, stage)
    old = str(cu.FROZEN / previous.APP)
    require(args.count(old) == 1, 'Missing frozen affine generator entrypoint')
    args[args.index(old)] = str(cu.FROZEN / APP)
    if mode != 'smoke':
        mounts = ['--dir', str(AFFINE_META)]
        for name in gen.CU_META_FILES:
            path = previous.DATA / 'private' / name
            info = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_mode & 0o077 == 0, 'Affine provenance not private and regular')
            mounts += ['--ro-bind', str(path), str(AFFINE_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = mounts
    return args


def _scope(bound_inputs=None):
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,
                     PROTOCOL=PROTOCOL, APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN,
                     contract=contract, _known=_known, _bound_inputs=bound_inputs or _inputs, _command=_command)


def _stdout_evidence(mode, stdout):
    require(stdout == PREFLIGHT_STDOUT[mode], f'Unexpected isolated {mode} stdout: {stdout[:512]!r}')
    return {'stdout': stdout.decode('ascii'), 'stdout_sha256': sha256(stdout).hexdigest()}


def check_preflight_evidence(evidence):
    require(isinstance(evidence, dict) and evidence.keys() == PREFLIGHT_STDOUT.keys(),
            'Missing isolated generation probes')
    for mode, probe in evidence.items():
        require(isinstance(probe, dict) and isinstance(probe.get('stdout'), str), 'Malformed generation probe')
        require(probe == _stdout_evidence(mode, probe['stdout'].encode('utf-8')),
                f'Isolated {mode} stdout hash differs')


def _no_sampling():
    require(not any(os.path.lexists(p) for p in (DATA, STAGE)), 'Generation preflight must not create a new batch or stage')


def preflight(experiment):
    """Capture the actual catalog and renderer worker output, without a batch write area."""
    require(sys.executable == PY, 'Use the registered shuangxing environment')
    _no_sampling()
    sources, registration = _inputs('engineering_preflight', experiment=None, preflight=None)
    hashes = registration['frozen_sha256']
    require(registration['contract'] == experiment['generation_contract']
            and hashes[APP] == experiment['source_sha256'][APP]
            and hashes[PROTOCOL_SNAPSHOT] == experiment['protocol_sha256'], 'Generator preflight contract differs')
    evidence = {}
    try:
        with TemporaryDirectory(prefix='v4-ua-bridge-pair-preflight-') as folder:
            snapshot = Path(folder) / 'snapshot'
            cu._snapshot(snapshot, sources, registration)
            for mode in PREFLIGHT_STDOUT:
                completed = subprocess.run(_command(snapshot, mode), check=True,
                                           timeout=registration['worker_timeouts_s'][mode],
                                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
                evidence[mode] = _stdout_evidence(mode, completed.stdout)
                _no_sampling()
    finally:
        _no_sampling()
    return evidence


def _generation_state(registration):
    """Validate write-once metadata and the only states in which resume is permitted."""
    require(not any(os.path.lexists(p.with_name(p.name + '.pending')) for p in (DATA, STAGE)),
            'Unexpected pending generation output; preserve it and refuse recovery')
    live, staged = os.path.lexists(DATA), os.path.lexists(STAGE)
    require(not (live and staged), 'Ambiguous generation: both data and stage exist')
    active = DATA if live else STAGE
    if live or staged:
        info = active.lstat()
        require(stat.S_ISDIR(info.st_mode) and _private(info) and active.resolve() == active,
                'Generation output/stage is not a private canonical directory')
    reg_path, snapshot, receipt_path = (RUN / p for p in (GEN_REG, GEN_SNAPSHOT, GEN_RECEIPT))
    pending = [p for p in (reg_path, receipt_path) if os.path.lexists(p.with_suffix(p.suffix + '.pending'))]
    require(not pending, f'Pending generation receipt; preserve it and refuse recovery: {[p.name for p in pending]}')
    if not os.path.lexists(reg_path):
        require(not (live or staged or os.path.lexists(snapshot) or os.path.lexists(receipt_path)),
                'Generation artifacts exist without a generation registration')
        return None

    require(regular_artifact(reg_path), 'Invalid generation registration path')
    saved = load(reg_path)
    require(isinstance(saved, dict) and valid_screen(saved.get('screen'))
            and reg_path.read_bytes() == cu._bytes({**registration, 'screen': saved['screen']}),
            'Generation registration differs from the verified inputs')
    reg_hash = digest(reg_path)
    require(os.path.lexists(snapshot), 'Missing frozen generation snapshot; will not restart the draw')
    file_hashes = {**registration['frozen_sha256'], cu.NEW_REGISTRATION.name: reg_hash}
    dirs = sorted({p.as_posix() for name in file_hashes for p in Path(name).parents if p != Path('.')})
    require(artifact_tree(snapshot) == {'directories': dirs, 'files_sha256': file_hashes}, 'Generation snapshot differs')
    require(live or staged, 'Missing generation stage after registration; will not restart the draw')
    if not os.path.lexists(receipt_path):
        return None

    require(live and regular_artifact(receipt_path), 'Invalid generation receipt/publication state')
    receipt = load(receipt_path)
    previous._check_receipt(receipt, ID, KNOWN)
    require(receipt_path.read_bytes() == cu._bytes(receipt) and receipt['registration_sha256'] == reg_hash
            and receipt['data_path'] == DATA.relative_to(ROOT).as_posix()
            and receipt['anonymous_root'] == PUBLIC.relative_to(ROOT).as_posix()
            and receipt['anonymous_manifest_sha256'] == digest(DATA / 'anonymous_manifest.json')
            and receipt['public_roster_sha256'] == digest(DATA / 'public_roster.json'),
            'Committed generation differs from its registration or public manifests')
    return receipt


def generate(experiment, preflight_receipt):
    """Commit one registered roster or resume its verification, without resampling.

    The receipt argument is the full engineering replay result, not an authorization
    supplied by the caller. The live gate and the generation state are checked under
    the same execution lock before the historical rendering chain is reachable.
    """
    # Host-only import: the isolated renderer does not need or mount the runner.
    import run_v4_ua_bridge_pair as runner

    require_host(writer=True)
    require((ROOT, RUN, DATA, PUBLIC) == (runner.ROOT, runner.RUN, runner.DATA, runner.PUBLIC),
            'Generation and experiment paths differ')
    with batch_guard(RUN, write=True):
        experiment = runner._checked_experiment(experiment)
        verified_experiment, pins, checked_preflight = runner._verified_presampling(experiment)
        require(cu._bytes(verified_experiment) == cu._bytes(experiment),
                'Generation experiment differs from its reconstructed presampling contract')
        require(isinstance(preflight_receipt, dict) and cu._bytes(preflight_receipt) == cu._bytes(checked_preflight),
                'Caller preflight receipt differs from the verified engineering receipt')
        screen = os.environ['STY']
        sources, registration = _inputs(screen, experiment=experiment, preflight=pins)
        check_hashes(ROOT, experiment['source_sha256'])
        check_hashes(RUN, pins)
        committed = _generation_state(registration)
        if committed is not None:
            return committed

        def bound_inputs(worker_screen, *, experiment, preflight):
            require(worker_screen == screen and experiment == registration['experiment_contract'] and preflight == pins,
                    'Generation inputs changed after verification')
            return sources, registration

        with _scope(bound_inputs):
            receipt = gen.generate(experiment, pins)
        check_hashes(ROOT, experiment['source_sha256'])
        check_hashes(RUN, pins)
        committed = _generation_state(registration)
        require(committed is not None and cu._bytes(receipt) == cu._bytes(committed), 'Generator did not publish the checked receipt')
        return committed


def _worker(mode):
    require(mode in MODES and Path(__file__).resolve() == cu.FROZEN / APP, 'Use the isolated generation worker')
    if mode == 'smoke':
        uf = previous.previous
        full = uf.prior
        append = full.prior
        factorial = append.factorial
        require(not any(p.exists() for p in (AFFINE_META, previous.ARCHIVED_META, uf.PREV_META, full.M_META,
                    append.FACTORIAL_META, factorial.PREV_META, factorial.prev.PILOT_META)),
                'Renderer smoke received prior provenance')
    # Do not bind the UF geometry-stratified planner or verifier for this batch.
    with _scope():
        gen._worker(mode)


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker', 'Use the isolated generation worker')
    _worker(sys.argv[2])
