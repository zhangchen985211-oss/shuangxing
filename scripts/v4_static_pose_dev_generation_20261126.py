"""Generate one new C/S development batch with the frozen C/U rendering chain."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import run_v4_fresh_dev_batch_cu_20261124 as cu
from v4_candidate_artifacts import ROOT, digest, load, require


ID = '20261126_v4_static_pose_dev_v1'
SCREEN = 'shuangxing_v4_static_pose_dev_20261126'
PY = '/home/ps/anaconda3/envs/shuangxing/bin/python'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
PROTOCOL = 'docs/审查附件/v4固定姿态候选扩展16族开发预登记_v1.0.md'
SLOTS = tuple((n, i, .3 if i < 4 else 3.) for n in (6, 8) for i in range(8))
APP = 'scripts/v4_static_pose_dev_generation_20261126.py'
NAMESPACE = 'shuangxing/v4/fresh-dev/static-pose/v1'
CU_RUN = ROOT / 'runs' / cu.BATCH
CU_DATA = ROOT / 'data/v4_fresh_dev' / cu.BATCH
CU_PINS = {'registration.json': 'c4dd49b675ec79d3b398ef7032c63b2041c90062bafe0ef4ba3166ecaefda416',
           'generation_receipt.json': 'dc7eafe51fc9f01bed39498b2123eb32f1e1a3847b713b3e7b4d8e385d8eea73'}
CU_META = Path('/cu_consumed_provenance')
CU_META_FILES = ('generation_qa.json', 'lineage.json')
KNOWN_N = 188
_parent_catalog = cu._known_catalog
_parent_identity = {key: getattr(cu, key) for key in ('BATCH', 'NAMESPACE', 'SLOTS', 'APP')}


def contract():
    return {**_parent_contract, 'batch_id': ID, 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS],
            'first_arms_in_slot_order': ['C' if i % 2 == 0 else 'S' for _, i, _ in SLOTS]}


_parent_contract = cu.contract()


@contextmanager
def _bind(module, **new):
    old = {name: getattr(module, name) for name in new}
    try:
        for name, value in new.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(module, name, value)


def _known(design):
    from v4_1_batch import Catalog, COORDINATES

    # Revalidate the original 156-family catalog, then replay checks for the
    # subsequent 32 C/U parents. Only committed provenance files are mounted.
    require(len(_parent_identity['SLOTS']) == 32, 'Wrong parent schedule')
    known = _parent_catalog(design)
    receipt = json.loads(cu.catalog_audit.pinned(cu.FROZEN / 'cs_consumed_receipt.json', CU_PINS['generation_receipt.json']))
    cu._require_private_mount(CU_META, CU_META_FILES, 'Consumed C/U provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(CU_META, receipt)
    require(lineage['batch_id'] == receipt['batch_id'] == _parent_identity['BATCH']
            and lineage['namespace'] == _parent_identity['NAMESPACE'] and lineage['coordinates'] == COORDINATES
            and receipt['registration_sha256'] == CU_PINS['registration.json'], 'Consumed C/U lineage differs')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    with _bind(cu, **_parent_identity):
        checks = cu._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup']
            and len(known.rows) == 156 and len(rows) == 32, 'Consumed C/U dedup replay differs')
    return Catalog(known.rows + rows, known.reserved_ids | {row['opaque_id'] for row in rows},
                   (*known.seeds, id_seed, *(row['seeds'][domain] for row in rows for domain in cu.DOMAINS)),
                   known.forbidden_root_values, {})


def _worker(mode):
    with _bind(cu, BATCH=ID, NAMESPACE=NAMESPACE, SLOTS=SLOTS, APP=APP, contract=contract, _known_catalog=_known):
        if mode == 'catalog':
            import design

            require(not cu.NEW_STAGE.exists() and not Path('/home/DATA').exists()
                    and os.statvfs(cu.FROZEN).f_flag & os.ST_RDONLY, 'Catalog preflight is not isolated')
            known = _known(design)
            require(len(known.rows) == KNOWN_N, '188-family catalog did not replay')
            print(f'STATIC_POSE_CATALOG_VERIFIED known_families={KNOWN_N} generated=0', flush=True)
        else:
            if mode == 'smoke':
                require(not CU_META.exists(), 'Smoke received prior metadata')
            cu._worker(mode)


def _bound_inputs(screen, *, experiment, preflight):
    commitments = {name: cu.catalog_audit.pinned(CU_RUN / name, h) for name, h in CU_PINS.items()}
    parent = json.loads(commitments['registration.json'])
    prior = json.loads(commitments['generation_receipt.json'])
    require(parent['contract'] == _parent_contract and prior['dedup']['known_families'] == 156
            and prior['registration_sha256'] == CU_PINS['registration.json']
            and prior['families'] == 32 and prior['status'] == cu.STATUS, 'C/U predecessor differs')
    sources = {name: cu.catalog_audit.pinned(CU_RUN / 'source_snapshot' / name, expected)
               for name, expected in parent['frozen_sha256'].items()}
    sources.update({'cs_consumed_receipt.json': commitments['generation_receipt.json'],
                    APP: (ROOT / APP).read_bytes(), 'cs_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes()})
    # Reuse the actual frozen C/U inputs (including its rendering module),
    # not a live rebuild from the C/L predecessor. Do not copy its experiment.
    registration = {
        'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
        'frozen_sha256': {name: sha256(data).hexdigest() for name, data in sources.items()},
        'known_exclusion_families': KNOWN_N, 'parent_cu_sha256': CU_PINS,
        'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
        'worker_timeouts_s': {'catalog': 60, 'smoke': 60, 'generation': 600, 'read_only_verifier': 120},
    }
    if experiment is not None:
        registration.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, registration


def _command(snapshot, mode, stage=None):
    with _bind(cu, APP=APP):
        args = cu._command(snapshot, mode, stage)
    if mode != 'smoke':
        mounts = ['--dir', str(CU_META)]
        for name in CU_META_FILES:
            path = CU_DATA / 'private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0, 'Invalid allowlisted C/U provenance mount')
            mounts += ['--ro-bind', str(path), str(CU_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = mounts
    return args


def preflight():
    sources, registration = _bound_inputs('engineering_preflight', experiment=None, preflight=None)
    with TemporaryDirectory(prefix='v4-static-pose-rendering-smoke-') as folder:
        snapshot = Path(folder) / 'snapshot'
        cu._snapshot(snapshot, sources, registration)
        for mode in ('catalog', 'smoke'):
            subprocess.run(_command(snapshot, mode), check=True, timeout=60, stdin=subprocess.DEVNULL)
    print('STATIC_POSE_GENERATION_PREFLIGHT_PASSED', flush=True)


def generate(experiment, preflight_receipt):
    """Write once; an incomplete render is not replaced by a different seed."""
    require(os.environ.get('STY', '').partition('.')[2] == SCREEN and sys.executable == PY,
            'Use the registered screen and environment')
    receipt_path = RUN / 'generation_receipt.json'
    reg_path = RUN / 'generation_registration.json'
    snapshot = RUN / 'generation_snapshot'
    require(preflight_receipt and digest(ROOT / PROTOCOL) == experiment['protocol_sha256'], 'Missing preflight or changed protocol')
    sources, registration = _bound_inputs(os.environ['STY'], experiment=experiment, preflight=preflight_receipt)
    prior = reg_path.is_file()
    if prior:
        saved = load(reg_path)
        require({**registration, 'screen': saved['screen']} == saved, 'Generation inputs changed on resume')
    else:
        require(not os.path.lexists(DATA) and not os.path.lexists(STAGE)
                and shutil.disk_usage(ROOT).free >= 2 * cu.LIMIT_PAYLOAD, 'Generation roster already exists or insufficient space')
        cu._record(reg_path, registration)
        # Commit the source snapshot before any stochastic material is created.
        cu._snapshot(snapshot, sources, registration)
    locked = digest(reg_path)
    require(digest(snapshot / cu.NEW_REGISTRATION.name) == locked, 'Generator snapshot differs')
    require(all(digest(snapshot / name) == expected for name, expected in registration['frozen_sha256'].items()),
            'Generator snapshot source differs')
    if receipt_path.is_file():
        receipt = load(receipt_path)
        require(receipt['registration_sha256'] == locked and DATA.is_dir(), 'Committed generation differs')
        return receipt
    if not prior:
        STAGE.mkdir(mode=0o700)
        subprocess.run(_command(snapshot, 'generate', STAGE), check=True, timeout=600, stdin=subprocess.DEVNULL)
    stage = DATA if DATA.is_dir() else STAGE
    require(stage.is_dir() and not (DATA.is_dir() and STAGE.is_dir()), 'Missing or ambiguous generation stage')
    verified = subprocess.run(_command(snapshot, 'verify', stage), check=True, timeout=120,
                              stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    receipt = json.loads(verified.stdout)
    require(receipt['status'] == cu.STATUS and receipt['batch_id'] == ID and receipt['registration_sha256'] == locked
            and receipt['families'] == len(SLOTS) and receipt['frames'] == 2 * len(SLOTS) * len(cu.TIMES)
            and receipt['dedup']['known_families'] == KNOWN_N and all(receipt[k] is False for k in cu.FLAGS),
            'New development generation audit differs')
    if stage == STAGE:
        STAGE.rename(DATA)
    receipt.update(data_path=DATA.relative_to(ROOT).as_posix(), anonymous_root=PUBLIC.relative_to(ROOT).as_posix())
    cu._record(receipt_path, receipt)
    print(f'STATIC_POSE_GENERATION_VERIFIED parents={receipt["families"]} frames={receipt["frames"]}', flush=True)
    return receipt


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in ('catalog', 'smoke', 'generate', 'verify'):
        _worker(sys.argv[2])
    elif sys.argv[1:] == ['--preflight']:
        require(sys.executable == PY, 'Use shuangxing')
        preflight()
    else:
        raise SystemExit('Unsupported generation command')
