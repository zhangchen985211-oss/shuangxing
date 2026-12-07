"""Isolated generation adapter for the 32-family affine replication."""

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

import v4_ua_bridge_pair_generation as bridge
from v4_1_batch import COORDINATES
from v4_candidate_artifacts import require


ROOT, PY, gen, cu = bridge.ROOT, bridge.PY, bridge.gen, bridge.cu
ID = 'v4_affine_replication_v1'
SCREEN = f'shuangxing_{ID}'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
NAMESPACE = 'shuangxing/v4/fresh-dev/affine-width32-replication/v1'
SLOTS = tuple((n, i, .3 if i < 8 else 3.) for n in (6, 8) for i in range(16))
ARMS = ('UF', 'UA')
KNOWN = 412
BASE_RECEIPT_VALIDATOR = bridge.previous.previous.prior.prior
PROTOCOL = 'docs/审查附件/v4仿射选集32景复验协议_v1.0.md'
APP = 'scripts/v4_affine_replication_generation.py'
PROTOCOL_SNAPSHOT = 'affine_replication_protocol_snapshot.md'
BRIDGE_META = Path('/ua_bridge_consumed_provenance')
BRIDGE_RECEIPT = 'ua_bridge_consumed_generation_receipt.json'
PINS = {
    bridge.GEN_REG: '2bad825edbb1df1766503ef9df170a564fd696d639482386294c1ff4c7a7d925',
    bridge.GEN_RECEIPT: '3c99a5cc3dc8435191c7827a64fa0b0fe3e4b736fece988cdc08613648d487af',
}
PROBE_OUTPUT = {**bridge.PREFLIGHT_STDOUT,
                'catalog': f'STATIC_POSE_CATALOG_VERIFIED known_families={KNOWN} generated=0\n'.encode('ascii')}


def arm_order(index):
    return ARMS if index % 2 == 0 else ARMS[::-1]


def contract():
    return {**bridge.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS],
            'arms_in_slot_order': [list(arm_order(i)) for _, i, _ in SLOTS]}


def require_host(*, writer=False):
    from v4_f0_worker import THREAD_ENV

    require(sys.executable == PY and all(os.environ.get(key) == '1' for key in THREAD_ENV),
            'Use the frozen Python environment and a single numerical thread')
    require(not writer or valid_screen(os.environ.get('STY')), f'Use the dedicated screen {SCREEN}')


def valid_screen(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9]+\.' + re.escape(SCREEN), value) is not None


def _bridge_receipt(blob):
    receipt = json.loads(blob)
    bridge.previous._check_receipt(receipt, bridge.ID, bridge.KNOWN)
    require(receipt['registration_sha256'] == PINS[bridge.GEN_REG], 'Bridge generation registration changed')
    return receipt


def _known(design):
    base = bridge._known(design)
    receipt = _bridge_receipt(cu.catalog_audit.pinned(cu.FROZEN / BRIDGE_RECEIPT, PINS[bridge.GEN_RECEIPT]))
    cu._require_private_mount(BRIDGE_META, gen.CU_META_FILES, 'Bridge provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(BRIDGE_META, receipt)
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(lineage['batch_id'] == bridge.ID and lineage['namespace'] == bridge.NAMESPACE
            and lineage['coordinates'] == COORDINATES and len(base.rows) == bridge.KNOWN
            and len(rows) == len(bridge.SLOTS) and len(base.rows) + len(rows) == KNOWN,
            'Bridge lineage or known family count differs')
    with gen._bind(cu, BATCH=bridge.ID, SLOTS=bridge.SLOTS, NAMESPACE=bridge.NAMESPACE):
        checks = cu._check_plan(base, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup'], 'Bridge exclusion replay differs')
    return replace(base, rows=base.rows + rows, reserved_ids=base.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*base.seeds, id_seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment=None, preflight=None):
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(bridge.RUN / name, expected) for name, expected in PINS.items()}
    _bridge_receipt(blobs[bridge.GEN_RECEIPT])
    parent = json.loads(blobs[bridge.GEN_REG])
    numpy = version('numpy')
    require(parent['contract'] == bridge.contract() and parent['known_exclusion_families'] == bridge.KNOWN
            and parent['python'] == sys.version and parent['numpy'] == numpy
            and parent['full_source_catalog_coverage'] is False
            and parent['formal_payload_scores_or_key_mounted'] is False, 'Bridge generator contract differs')
    snapshot = bridge.RUN / bridge.GEN_SNAPSHOT
    pinned(snapshot / cu.NEW_REGISTRATION.name, PINS[bridge.GEN_REG])
    frozen = parent['frozen_sha256']
    added = {APP: ROOT / APP, PROTOCOL_SNAPSHOT: ROOT / PROTOCOL}
    require(not (set(added) | {BRIDGE_RECEIPT, cu.NEW_REGISTRATION.name}).intersection(frozen)
            and all(Path(p).as_posix() == p and p != '.' and not Path(p).is_absolute() and '..' not in Path(p).parts
                    for p in frozen), 'Invalid frozen generator snapshot names')
    sources = {}
    for name, expected in frozen.items():
        sources[name] = pinned(snapshot / name, expected)
        if name.startswith('scripts/'):
            pinned(ROOT / name, expected)
    require(all(p.is_file() and p.resolve() == p for p in added.values()), 'Missing or changed generator adapter path')
    sources.update({name: path.read_bytes() for name, path in added.items()})
    sources[BRIDGE_RECEIPT] = blobs[bridge.GEN_RECEIPT]
    hashes = {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': numpy,
           'frozen_sha256': hashes, 'previous_generation_sha256': PINS, 'known_exclusion_families': KNOWN,
           'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
           'worker_timeouts_s': parent['worker_timeouts_s']}
    if experiment is not None:
        require(preflight and experiment['generation_contract'] == reg['contract']
                and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes[PROTOCOL_SNAPSHOT], 'Replication generator inputs differ')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    args = bridge._command(snapshot, mode, stage)
    parent_entry = str(cu.FROZEN / bridge.APP)
    require(args.count(parent_entry) == 1, 'Missing frozen bridge render entrypoint')
    args[args.index(parent_entry)] = str(cu.FROZEN / APP)
    if mode != 'smoke':
        mounts = ['--dir', str(BRIDGE_META)]
        for name in gen.CU_META_FILES:
            path = bridge.DATA / 'private' / name
            info = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0, 'Invalid bridge provenance file')
            mounts += ['--ro-bind', str(path), str(BRIDGE_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = mounts
    return args


def preflight(exp):
    require(not any(os.path.lexists(path) for path in (DATA, STAGE)), 'Preflight must precede sampling')
    sources, reg = _inputs('engineering_preflight')
    require(reg['contract'] == exp['generation_contract'] and reg['frozen_sha256'][APP] == exp['source_sha256'][APP]
            and reg['frozen_sha256'][PROTOCOL_SNAPSHOT] == exp['protocol_sha256'], 'Preflight contract differs')
    evidence = {}
    with TemporaryDirectory(prefix='v4-affine-replication-preflight-') as folder:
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
    with gen._bind(BASE_RECEIPT_VALIDATOR, SLOTS=SLOTS):
        BASE_RECEIPT_VALIDATOR._check_receipt(receipt, batch_id, known)
    dedup = receipt['dedup']
    expected_cells = {str(n): {'0.3': 8, '3.0': 8} for n in (6, 8)}
    require(receipt['families_per_n_baseline_km'] == expected_cells
            and receipt['public_files'] == 3 * len(SLOTS) and receipt['private_truth_files'] == 2 * len(SLOTS)
            and dedup['archive_family_pairs'] == KNOWN * len(SLOTS)
            and dedup['within_batch_family_pairs'] == len(SLOTS) * (len(SLOTS) - 1) // 2
            and all(dedup[key] == 0 for key in ('recorded_id_conflicts', 'stream_conflicts', 'orbit_conflicts')),
            'Unexpected replication design or exclusion conflict')


def _state(reg):
    # The shared validator is read-only. Bind its fixed batch references locally.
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
            and Path(__file__).resolve() == cu.FROZEN / APP, 'Use the isolated replication generator')
    if sys.argv[2] == 'smoke':
        require(not BRIDGE_META.exists() and not bridge.AFFINE_META.exists(), 'Smoke received consumed provenance')
    with _scope():
        gen._worker(sys.argv[2])
