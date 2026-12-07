"""Isolated generation for the C/UA end-to-end development comparison."""

from dataclasses import replace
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
from types import SimpleNamespace

import v4_affine_replication_generation as prior
from v4_1_batch import COORDINATES
from v4_candidate_artifacts import require


ROOT, PY, gen, cu, bridge = prior.ROOT, prior.PY, prior.gen, prior.cu, prior.bridge
ID = 'v4_c_ua_pair_v1'
SCREEN = f'shuangxing_{ID}'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
ARMS = ('C', 'UA')
SLOTS = prior.SLOTS
KNOWN = prior.KNOWN + len(prior.SLOTS)
NAMESPACE = 'shuangxing/v4/fresh-dev/c-ua-pair/v1'
APP = 'scripts/v4_c_ua_pair_generation.py'
PROTOCOL = 'docs/审查附件/v4端到端C与UA配对开发协议_v1.0.md'
PROTOCOL_SNAPSHOT = 'c_ua_pair_protocol_snapshot.md'
PARENT_META = Path('/affine_replication_consumed_provenance')
PARENT_RECEIPT = 'affine_replication_consumed_generation_receipt.json'
PINS = {
    bridge.GEN_REG: '597e230b290ca543819a9ab6ba9c0ba06cfca91c983a79ce35bfec8b02c6bcf5',
    bridge.GEN_RECEIPT: '0c5c349e8377286bf259bc8aa33b21d0b5b868a0d12361126e00fd6b34a5711f',
}
PROBE_OUTPUT = {**prior.PROBE_OUTPUT,
                'catalog': f'STATIC_POSE_CATALOG_VERIFIED known_families={KNOWN} generated=0\n'.encode('ascii')}


def arm_order(index):
    return ARMS if index % 2 == 0 else ARMS[::-1]


def contract():
    return {**prior.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [list(arm_order(i)) for _, i, _ in SLOTS]}


def valid_screen(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9]+\.' + re.escape(SCREEN), value) is not None


def require_host(*, writer=False):
    prior.require_host()
    require(not writer or valid_screen(os.environ.get('STY')), f'Use the dedicated screen {SCREEN}')


def _parent_receipt(blob):
    receipt = json.loads(blob)
    prior._check_receipt(receipt, prior.ID, prior.KNOWN)
    require(receipt['registration_sha256'] == PINS[bridge.GEN_REG], 'Replication generation registration changed')
    return receipt


def _known(design):
    known = prior._known(design)
    receipt = _parent_receipt(cu.catalog_audit.pinned(cu.FROZEN / PARENT_RECEIPT, PINS[bridge.GEN_RECEIPT]))
    cu._require_private_mount(PARENT_META, gen.CU_META_FILES, 'Replication provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(PARENT_META, receipt)
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(lineage['batch_id'] == prior.ID and lineage['namespace'] == prior.NAMESPACE
            and lineage['coordinates'] == COORDINATES and len(known.rows) == prior.KNOWN
            and len(rows) == len(prior.SLOTS), 'Replication exclusion lineage differs')
    with gen._bind(cu, BATCH=prior.ID, SLOTS=prior.SLOTS, NAMESPACE=prior.NAMESPACE):
        checks = cu._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup'], 'Replication exclusions differ from the committed receipt')
    return replace(known, rows=known.rows + rows, reserved_ids=known.reserved_ids | {row['opaque_id'] for row in rows},
                   seeds=(*known.seeds, id_seed, *(row['seeds'][d] for row in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment=None, preflight=None):
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(prior.RUN / name, expected) for name, expected in PINS.items()}
    _parent_receipt(blobs[bridge.GEN_RECEIPT])
    parent = json.loads(blobs[bridge.GEN_REG])
    require(parent['contract'] == prior.contract() and parent['known_exclusion_families'] == prior.KNOWN
            and parent['python'] == sys.version and parent['numpy'] == version('numpy')
            and parent['full_source_catalog_coverage'] is False
            and parent['formal_payload_scores_or_key_mounted'] is False, 'Replication generator contract differs')
    snapshot = prior.RUN / bridge.GEN_SNAPSHOT
    pinned(snapshot / cu.NEW_REGISTRATION.name, PINS[bridge.GEN_REG])
    frozen = parent['frozen_sha256']
    added = {APP: ROOT / APP, PROTOCOL_SNAPSHOT: ROOT / PROTOCOL}
    require(not (set(added) | {PARENT_RECEIPT, cu.NEW_REGISTRATION.name}).intersection(frozen)
            and all(Path(name).as_posix() == name and name != '.' and not Path(name).is_absolute()
                    and '..' not in Path(name).parts for name in frozen), 'Invalid generator snapshot paths')
    sources = {name: pinned(snapshot / name, expected) for name, expected in frozen.items()}
    for name, expected in frozen.items():
        if name.startswith('scripts/'):
            pinned(ROOT / name, expected)
    require(all(path.is_file() and path.resolve() == path for path in added.values()), 'Invalid generator adapter path')
    sources.update({name: path.read_bytes() for name, path in added.items()})
    sources[PARENT_RECEIPT] = blobs[bridge.GEN_RECEIPT]
    hashes = {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
           'frozen_sha256': hashes, 'previous_generation_sha256': PINS, 'known_exclusion_families': KNOWN,
           'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
           'worker_timeouts_s': parent['worker_timeouts_s']}
    if experiment is not None:
        require(preflight and experiment['generation_contract'] == reg['contract']
                and hashes == experiment['generation_source_sha256']
                and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes[PROTOCOL_SNAPSHOT], 'Registered generator inputs differ')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    args = prior._command(snapshot, mode, stage)
    entry = str(cu.FROZEN / prior.APP)
    require(args.count(entry) == 1, 'Missing previous generator entry point')
    args[args.index(entry)] = str(cu.FROZEN / APP)
    if mode != 'smoke':
        mounts = ['--dir', str(PARENT_META)]
        for name in gen.CU_META_FILES:
            path = prior.DATA / 'private' / name
            info = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0, 'Invalid replication provenance file')
            mounts += ['--ro-bind', str(path), str(PARENT_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = mounts
    return args


def preflight(exp):
    require(not any(os.path.lexists(path) for path in (DATA, STAGE)), 'Preflight must precede sampling')
    sources, reg = _inputs('engineering_preflight')
    require(reg['contract'] == exp['generation_contract'] and reg['frozen_sha256'] == exp['generation_source_sha256'],
            'Preflight generator differs from the execution contract')
    evidence = {}
    with TemporaryDirectory(prefix='v4-c-ua-pair-preflight-') as folder:
        snapshot = Path(folder) / 'snapshot'
        cu._snapshot(snapshot, sources, reg)
        for mode, expected in PROBE_OUTPUT.items():
            result = subprocess.run(_command(snapshot, mode), check=True, timeout=reg['worker_timeouts_s'][mode],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            require(result.stdout == expected, f'Unexpected isolated {mode} probe result')
            evidence[mode] = expected.decode('ascii')
            print(evidence[mode], end='', flush=True)
    require(not any(os.path.lexists(path) for path in (DATA, STAGE)), 'Probe created a sampling stage')
    return evidence


def _check_receipt(receipt, batch_id, known):
    with gen._bind(prior, KNOWN=KNOWN):
        prior._check_receipt(receipt, batch_id, known)


def _state(reg):
    with gen._bind(bridge, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC, ID=ID, KNOWN=KNOWN,
                   valid_screen=valid_screen, previous=SimpleNamespace(_check_receipt=_check_receipt)):
        return bridge._generation_state(reg)


def verify_generation(exp, gate):
    _, reg = _inputs('engineering_preflight', experiment=exp, preflight=gate)
    receipt = _state(reg)
    require(receipt is not None, 'Generation has not committed a verified roster')
    return receipt


def _scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,
                     PROTOCOL=PROTOCOL, APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN,
                     contract=contract, _known=_known, _bound_inputs=_inputs, _command=_command)


def generate(exp, gate):
    require_host(writer=True)
    _, reg = _inputs(os.environ['STY'], experiment=exp, preflight=gate)
    committed = _state(reg)
    if committed is None:
        with _scope():
            receipt = gen.generate(exp, gate)
        committed = _state(reg)
        require(committed == receipt, 'Generation publication differs from the isolated receipt')
    return committed


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in bridge.MODES
            and Path(__file__).resolve() == cu.FROZEN / APP, 'Use the isolated C/UA generator')
    if sys.argv[2] == 'smoke':
        require(not any(path.exists() for path in (PARENT_META, prior.BRIDGE_META, bridge.AFFINE_META)),
                'Smoke received consumed provenance')
    with _scope():
        gen._worker(sys.argv[2])
