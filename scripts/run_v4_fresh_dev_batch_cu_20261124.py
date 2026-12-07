"""Lock and render the isolated C/U synthetic development batch."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import audit_v4_cu_fresh_dev_catalog_20261124 as cu_catalog
import audit_v4_fresh_dev_catalog_20261123 as catalog_audit
import run_v4_fresh_dev_batch_cl_20261124 as renderer


ROOT = Path(__file__).resolve().parents[1]
BATCH = '20261124_v4_fresh_dev_cu_v1'
SCREEN = 'shuangxing_v4_fresh_dev_batch_cu_20261124'
NAMESPACE = 'shuangxing/v4/fresh-dev/cu/v1'
SLOTS = tuple((n, i, 0.3 if i < 8 else 3.0) for n in (6, 8) for i in range(16))
TIMES = tuple(float(t) for t in range(0, 121, 2))
SIDES = ('A', 'B')
DOMAINS = ('base', 'shot_a', 'read_a', 'local_id_a', 'shot_b', 'read_b', 'local_id_b')
FLAGS = {'release_authorized': False, 'scoring_authorized': False, 'solver_invoked': False}
LIMIT_AS = 2**31
LIMIT_FILE = 64 * 2**20
LIMIT_PAYLOAD = 2 * 2**30
POSITION_M, VELOCITY_M_S = 10., .01
SMOKE_KEY = bytes(32)
STATUS = 'FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED'
PROTOCOL = Path('docs/审查附件/v4统一局部重拟合独立开发验证规格_v0.1.md')
APP = 'scripts/run_v4_fresh_dev_batch_cu_20261124.py'
CL_APP = 'scripts/run_v4_fresh_dev_batch_cl_20261124.py'
FIRST_DATA = ROOT / 'data/v4_fresh_dev/20261123_v4_fresh_dev_v1'
CL_DATA = ROOT / 'data/v4_fresh_dev/20261124_v4_fresh_dev_cl_v1'
CL_RUN = ROOT / 'runs/20261124_v4_fresh_dev_cl_v1'
FIRST_RUN = ROOT / 'runs/20261123_v4_fresh_dev_v1'
CATALOG_APP = cu_catalog.APP
CATALOG_APP_SHA = 'f7265c3b036ec6ca6b1e7474be434b01c0a5111485c9f41c45162651407d7f15'
CATALOG_RECEIPT = Path('cu_catalog_preflight.json')
CATALOG_RECEIPT_PATH = ROOT / cu_catalog.OUTPUT
CATALOG_RECEIPT_SHA = 'f5922be54119c644b1329788b7dda06e75a3fde278d4b7fc94b54585ed29c9be'
CL_REG_SHA = 'e30730f767543971cba40a6739338cecc516d5c31629bd970474860fef880e07'
CL_RECEIPT_SHA = '6e5b4e73f4b30da174f21420418e5ada73d5ebfd1533982cf38995468e20557c'
FROZEN = Path('/frozen')
NEW_STAGE = Path('/new_generation_stage')
NEW_REGISTRATION = Path('/new_generation_registration.json')
PROVENANCE = Path('/provenance')
PREVIOUS = Path('/previous_provenance')
CONSUMED = Path('/consumed_provenance')
require = catalog_audit.require


# The C/L renderer is frozen source code. Its batch-dependent globals are bound
# only around calls that generate or verify this C/U batch.
_RENDERER_FIELDS = (
    'BATCH', 'NAMESPACE', 'SLOTS', 'TIMES', 'SIDES', 'DOMAINS', 'FLAGS',
    'LIMIT_AS', 'LIMIT_FILE', 'LIMIT_PAYLOAD', 'POSITION_M', 'VELOCITY_M_S',
    'SMOKE_KEY', 'STATUS', 'FROZEN', 'STAGE', 'PROVENANCE', 'PREVIOUS',
)


def contract():
    return {'batch_id': BATCH, 'scope': 'synthetic_control_development_only', 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS], 'times_s': list(TIMES),
            'first_arms_in_slot_order': ['C' if i % 2 == 0 else 'U' for _, i, _ in SLOTS],
            'seed_derivation': 'HMAC-SHA256 from one new 32-byte key; family domains keyed by (n,index)',
            'family_stream_domains': list(DOMAINS), 'batch_stream_domain': 'opaque_ids', 'no_replacement': True,
            'orbit_thresholds': {'position_m': POSITION_M, 'velocity_m_s': VELOCITY_M_S},
            'payload_limit_bytes': LIMIT_PAYLOAD, 'worker_address_space_bytes': LIMIT_AS,
            'worker_file_size_bytes': LIMIT_FILE, 'numeric_threads': 1, **FLAGS}


def _bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _sha(path):
    with path.open('rb') as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
        return h.hexdigest()


def _create(path, data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha256(data).hexdigest()


def _record(path, data):
    return _create(path, _bytes(data))


@contextmanager
def _renderer_batch_binding():
    old = {name: getattr(renderer, name) for name in _RENDERER_FIELDS}
    current = {
        'BATCH': BATCH, 'NAMESPACE': NAMESPACE, 'SLOTS': SLOTS, 'TIMES': TIMES,
        'SIDES': SIDES, 'DOMAINS': DOMAINS, 'FLAGS': FLAGS, 'LIMIT_AS': LIMIT_AS,
        'LIMIT_FILE': LIMIT_FILE, 'LIMIT_PAYLOAD': LIMIT_PAYLOAD, 'POSITION_M': POSITION_M,
        'VELOCITY_M_S': VELOCITY_M_S, 'SMOKE_KEY': SMOKE_KEY, 'STATUS': STATUS,
        'FROZEN': FROZEN, 'STAGE': NEW_STAGE, 'PROVENANCE': PROVENANCE, 'PREVIOUS': PREVIOUS,
    }
    try:
        for name, value in current.items():
            setattr(renderer, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(renderer, name, value)


def _seed(key, domain, *slot):
    with _renderer_batch_binding():
        return renderer._seed(key, domain, *slot)


def _job(design, key, slot, sid):
    with _renderer_batch_binding():
        return renderer._job(design, key, slot, sid)


def _check_plan(known, rows, id_seed):
    with _renderer_batch_binding():
        return renderer._check_plan(known, rows, id_seed)


def _plan(design, known, key):
    with _renderer_batch_binding():
        return renderer._plan(design, known, key)


def _payload(root):
    with _renderer_batch_binding():
        return renderer._payload(root)


def _render_one(design, job, payload, times):
    with _renderer_batch_binding():
        return renderer._render_one(design, job, payload, times)


def _generate(design, known, registration_sha):
    with _renderer_batch_binding():
        return renderer._generate(design, known, registration_sha)


def _verify(design, known, registration_sha):
    with _renderer_batch_binding():
        return renderer._verify(design, known, registration_sha)


def _known_catalog(design=None):
    require(renderer.BATCH == '20261124_v4_fresh_dev_cl_v1'
            and renderer.NAMESPACE == 'shuangxing/v4/fresh-dev/cl/v1',
            'C/L renderer configuration was not restored before catalog replay')
    expected = json.loads(catalog_audit.pinned(FROZEN / CATALOG_RECEIPT, CATALOG_RECEIPT_SHA))
    require(expected['audit_source_sha256'] == CATALOG_APP_SHA
            and expected['status'] == cu_catalog.STATUS
            and expected['known_exclusion_families'] == 156
            and expected['new_samples_generated'] is False
            and expected['prior_batch_root_keys_mounted'] is False
            and expected['frames_labels_or_scores_mounted'] is False,
            'C/U exclusion catalog commitment differs')
    catalog, checks = cu_catalog._catalog()
    require(checks == expected['consumed_development_dedup_replay']
            and len(catalog.rows) == expected['known_exclusion_families']
            and len(catalog.reserved_ids) == expected['reserved_id_entries']
            and len(catalog.seeds) == expected['reserved_stream_entries'],
            'C/U known lineage replay differs')
    commitments = expected['source_commitments']
    require(commitments['consumed_development_registration_sha256'] == CL_REG_SHA
            and commitments['consumed_development_generation_receipt_sha256'] == CL_RECEIPT_SHA,
            'Consumed C/L lineage commitment differs')
    return catalog


def _experiment_registration():
    import v4_fresh_dev_cu as experiment

    experiment_contract = experiment.execution_contract()
    require(isinstance(experiment_contract, dict) and experiment_contract,
            'C/U execution contract is missing')
    _bytes(experiment_contract)
    evidence = experiment.preflight_evidence(experiment_contract)
    require(isinstance(evidence, dict) and evidence,
            'C/U engineering preflight evidence is missing')
    _bytes(evidence)
    return {'experiment_contract': experiment_contract,
            'engineering_preflight_sha256': evidence}


def _inputs(screen, *, with_experiment):
    from importlib.metadata import version

    cl_registration_bytes = catalog_audit.pinned(CL_RUN / 'registration.json', CL_REG_SHA)
    cl_receipt_bytes = catalog_audit.pinned(CL_RUN / 'generation_receipt.json', CL_RECEIPT_SHA)
    cl_registration = json.loads(cl_registration_bytes)
    cl_receipt = json.loads(cl_receipt_bytes)
    require(cl_registration['contract']['batch_id'] == renderer.BATCH
            and cl_receipt['batch_id'] == renderer.BATCH
            and cl_receipt['families'] == 32 and cl_receipt['frames'] == 3904,
            'Consumed C/L generation is not the registered 32-family batch')
    sources = {
        name: catalog_audit.pinned(CL_RUN / 'source_snapshot' / name, expected)
        for name, expected in cl_registration['frozen_sha256'].items()
    }
    sources.update({
        'fresh_registration.json': catalog_audit.pinned(
            CL_RUN / 'source_snapshot' / 'fresh_registration.json', CL_REG_SHA),
        'consumed_receipt.json': cl_receipt_bytes,
        CATALOG_RECEIPT.as_posix(): catalog_audit.pinned(CATALOG_RECEIPT_PATH, CATALOG_RECEIPT_SHA),
        CATALOG_APP: catalog_audit.pinned(ROOT / CATALOG_APP, CATALOG_APP_SHA),
        APP: (ROOT / APP).read_bytes(),
        'cu_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes(),
    })
    experiment_fields = _experiment_registration() if with_experiment else {}
    registration = {
        'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
        'frozen_sha256': {name: sha256(data).hexdigest() for name, data in sources.items()},
        'previous_provenance_sha256': {
            name: _sha(FIRST_DATA / 'private' / name) for name in ('generation_qa.json', 'lineage.json')},
        'consumed_provenance_sha256': {
            name: _sha(CL_DATA / 'private' / name) for name in ('generation_qa.json', 'lineage.json')},
        'consumed_registration_sha256': CL_REG_SHA,
        'consumed_receipt_sha256': CL_RECEIPT_SHA,
        'catalog_replay_receipt_sha256': CATALOG_RECEIPT_SHA,
        'catalog_replay_script_sha256': CATALOG_APP_SHA,
        'full_source_catalog_coverage': False,
        'formal_payload_scores_or_key_mounted': False,
        'worker_timeouts_s': {'smoke': 45, 'generation': 600, 'read_only_verifier': 120},
    }
    registration.update(experiment_fields)
    return sources, registration


def _snapshot(path, sources, registration):
    path.mkdir(mode=0o700)
    for name, data in sources.items():
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _create(file, data)
    _create(path / NEW_REGISTRATION.name, _bytes(registration))


def _require_private_mount(path, names, reason):
    require(os.statvfs(path).f_flag & os.ST_RDONLY
            and path.is_dir() and {p.name for p in path.iterdir()} == set(names), reason)
    for name in names:
        file = path / name
        st = file.lstat()
        require(file.resolve() == file and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                and st.st_mode & 0o077 == 0, reason)


def _worker(mode):
    import design
    import numpy as np
    from threadpoolctl import threadpool_info
    from v4_1_g1_rendering import CONTROL_TIMES
    from v4_candidate_artifacts import load

    require(os.statvfs(FROZEN).f_flag & os.ST_RDONLY and not Path('/home/DATA').exists()
            and all(not Path(p).exists() for p in
                    ('/stage', '/payload', '/input', '/solver', '/private_truth', '/scores',
                     '/frozen/legacy/data')),
            'Worker isolation differs')
    require(resource.getrlimit(resource.RLIMIT_AS) == (LIMIT_AS, LIMIT_AS)
            and resource.getrlimit(resource.RLIMIT_FSIZE) == (LIMIT_FILE, LIMIT_FILE)
            and {p['num_threads'] for p in threadpool_info()} == {1}
            and TIMES == CONTROL_TIMES,
            'Worker limits or full-control schedule differ')
    reg_path = FROZEN / NEW_REGISTRATION.name
    reg = load(reg_path)
    require(reg['contract'] == contract() and reg['numpy'] == np.__version__
            and reg['python'] == sys.version,
            'C/U generation registration differs')
    if mode in ('generate', 'verify'):
        require(isinstance(reg.get('experiment_contract'), dict) and reg['experiment_contract']
                and isinstance(reg.get('engineering_preflight_sha256'), dict)
                and reg['engineering_preflight_sha256'],
                'C/U engineering preflight evidence is required for generation')
    for name, expected in reg['frozen_sha256'].items():
        catalog_audit.pinned(FROZEN / name, expected)
    if mode == 'smoke':
        require(not PROVENANCE.exists() and not PREVIOUS.exists() and not CONSUMED.exists()
                and not NEW_STAGE.exists(),
                'Smoke may not mount batch data, lineage, or a new stage')
        with TemporaryDirectory(prefix='v4-cu-smoke-', dir='/tmp') as temp:
            payload = Path(temp) / 'payload'
            _payload(payload)
            for slot, sid in zip((SLOTS[0], SLOTS[-1]), ('S0001', 'S0002'), strict=True):
                frames, _, _ = _render_one(
                    design, _job(design, SMOKE_KEY, slot, sid), payload, (0., 44., 60., 76.))
                require(frames == 8, 'Smoke read-back frame count differs')
        print('C_U_ISOLATED_SYNTHETIC_SMOKE_OK: 2 families, 16 camera frames, no persisted data', flush=True)
        return

    _require_private_mount(PROVENANCE, catalog_audit.PRIVATE_FILES, 'Sealed provenance mount differs')
    _require_private_mount(PREVIOUS, ('generation_qa.json', 'lineage.json'),
                           'Previous development provenance mount differs')
    _require_private_mount(CONSUMED, ('generation_qa.json', 'lineage.json'),
                           'Consumed C/L provenance mount differs')
    known = _known_catalog(design)
    if mode == 'catalog':
        require(not NEW_STAGE.exists(), 'Catalog preflight cannot mount the new stage')
        print('C_U_READ_ONLY_CATALOG_VERIFIED: 156 known families; new samples=0', flush=True)
    elif mode == 'generate':
        _generate(design, known, _sha(reg_path))
    elif mode == 'verify':
        sys.stdout.buffer.write(_bytes(_verify(design, known, _sha(reg_path))))


def _command(snapshot, mode, stage=None):
    cmd = ['/usr/bin/bwrap', '--die-with-parent', '--unshare-all', '--unshare-user', '--cap-drop', 'ALL', '--clearenv']
    for path in ('/usr', '/lib', '/lib64'):
        cmd += ['--ro-bind', path, path]
    cmd += ['--ro-bind', str(Path(sys.prefix).resolve()), '/runtime', '--ro-bind', str(snapshot), '/frozen']
    if stage is not None:
        cmd += ['--bind' if mode == 'generate' else '--ro-bind', str(stage), str(NEW_STAGE)]
    if mode != 'smoke':
        cmd += ['--dir', str(PROVENANCE), '--dir', str(PREVIOUS), '--dir', str(CONSUMED)]
        for name in catalog_audit.PRIVATE_FILES:
            path = ROOT / catalog_audit.SEALED_ROOT / 'bundle/private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0, 'Invalid allowlisted sealed provenance file')
            cmd += ['--ro-bind', str(path), str(PROVENANCE / name)]
        for source, target, reason in (
            (FIRST_DATA, PREVIOUS, 'Invalid previous development provenance file'),
            (CL_DATA, CONSUMED, 'Invalid consumed C/L provenance file'),
        ):
            for name in ('generation_qa.json', 'lineage.json'):
                path = source / 'private' / name
                st = path.lstat()
                require(path.is_file() and path.resolve() == path and st.st_nlink == 1
                        and st.st_mode & 0o077 == 0, reason)
                cmd += ['--ro-bind', str(path), str(target / name)]
    cmd += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--remount-ro', '/', '--chdir', '/tmp']
    env = {**catalog_audit.THREADS, 'PYTHONPATH': '/frozen/scripts:/frozen/package:/frozen/legacy/src',
           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    for key, value in env.items():
        cmd += ['--setenv', key, value]
    return cmd + ['/usr/bin/prlimit', f'--as={LIMIT_AS}:{LIMIT_AS}', f'--fsize={LIMIT_FILE}:{LIMIT_FILE}', '--',
                  '/runtime/bin/python', '-B', f'/frozen/{APP}', '--worker', mode]


def _preflight():
    require(sys.executable == catalog_audit.PYTHON, 'Use the shuangxing environment')
    sources, registration = _inputs(os.environ.get('STY', 'engineering_preflight'), with_experiment=False)
    with TemporaryDirectory(prefix='v4-cu-generation-preflight-') as temp:
        snapshot = Path(temp) / 'snapshot'
        _snapshot(snapshot, sources, registration)
        subprocess.run(_command(snapshot, 'catalog'), check=True, timeout=45, stdin=subprocess.DEVNULL)
        subprocess.run(_command(snapshot, 'smoke'), check=True, timeout=45, stdin=subprocess.DEVNULL)
    print('C_U_GENERATION_PREFLIGHT_PASSED: catalog and artificial rendering verified', flush=True)


def _launch():
    screen = os.environ.get('STY', '')
    require(screen.partition('.')[2] == SCREEN and sys.executable == catalog_audit.PYTHON,
            'Use the dedicated screen and the shuangxing environment')
    run = ROOT / 'runs' / BATCH
    dest = ROOT / 'data/v4_fresh_dev' / BATCH
    stage = dest.with_name(f'.{BATCH}.incomplete')
    require(not any(os.path.lexists(path) for path in (run, dest, stage)),
            'C/U development output already exists')
    require(shutil.disk_usage(ROOT).free >= 2 * LIMIT_PAYLOAD, 'Insufficient development stage space')
    sources, registration = _inputs(screen, with_experiment=True)
    run.mkdir(mode=0o700)
    reg_file = run / 'registration.json'
    locked = _record(reg_file, registration)
    _create(run / 'protocol_snapshot.md', sources['cu_protocol_snapshot.md'])
    phase = 'isolated_catalog_preflight'
    try:
        snapshot = run / 'source_snapshot'
        _snapshot(snapshot, sources, registration)
        subprocess.run(_command(snapshot, 'catalog'), check=True, timeout=45, stdin=subprocess.DEVNULL)
        phase = 'isolated_smoke'
        subprocess.run(_command(snapshot, 'smoke'), check=True, timeout=45, stdin=subprocess.DEVNULL)
        phase = 'isolated_generation'
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        require(dest.parent.resolve() == dest.parent, 'Invalid development storage root')
        stage.mkdir(mode=0o700)
        subprocess.run(_command(snapshot, 'generate', stage), check=True, timeout=600, stdin=subprocess.DEVNULL)
        phase = 'isolated_read_only_verification'
        audit = subprocess.run(_command(snapshot, 'verify', stage), check=True, timeout=120,
                               stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        result = json.loads(audit.stdout)
        require(result['status'] == STATUS and result['batch_id'] == BATCH
                and result['registration_sha256'] == _sha(reg_file) == locked
                and result['families'] == 32 and result['frames'] == 3904
                and result['dedup']['known_families'] == 156
                and all(result[key] is False for key in FLAGS),
                'C/U development receipt differs')
        phase = 'commit_development_batch'
        require(not os.path.lexists(dest), 'Development destination already exists')
        stage.rename(dest)
        _record(run / 'generation_receipt.json', {
            **result, 'screen': screen, 'data_path': dest.relative_to(ROOT).as_posix(),
            'anonymous_root': (dest / 'payload/anonymous_stage').relative_to(ROOT).as_posix(),
        })
    except Exception:
        _record(run / 'stopped.json', {
            'status': 'FRESH_DEV_NOT_COMMITTED', 'phase': phase, 'registration_sha256': locked,
            'stage_retained': stage.is_dir(), 'destination_present': dest.is_dir(), **FLAGS,
        })
        raise
    print(f'{STATUS}: 32 development families and 3904 frames; no predictions or scoring', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in ('smoke', 'catalog', 'generate', 'verify'):
        _worker(sys.argv[2])
    elif sys.argv[1:] == ['--preflight']:
        _preflight()
    elif len(sys.argv) == 1:
        _launch()
    else:
        raise SystemExit('Unsupported invocation')
