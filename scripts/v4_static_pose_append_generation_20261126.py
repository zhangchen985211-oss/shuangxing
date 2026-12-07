"""Generation-only adapter for the preregistered C/U/M development batch."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import sys

import run_v4_static_pose_factorial_20261126 as factorial
from v4_candidate_artifacts import digest, require


gen, cu = factorial.gen, factorial.cu
ROOT, PY = factorial.ROOT, factorial.PY
ID = '20261126_v4_static_pose_append_v1'
SCREEN = 'shuangxing_v4_static_pose_append_20261126'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
SLOTS = factorial.SLOTS
KNOWN = 268
PROTOCOL = 'docs/审查附件/v4候选追加U原池开发预登记_v1.0.md'
APP = 'scripts/v4_static_pose_append_generation_20261126.py'
NAMESPACE = 'shuangxing/v4/fresh-dev/static-pose-append/v1'
SCHEDULE = (('C', 'U', 'M'), ('C', 'M', 'U'), ('U', 'C', 'M'), ('U', 'M', 'C'),
            ('M', 'C', 'U'), ('M', 'U', 'C'), ('C', 'U', 'M'), ('M', 'U', 'C'))

FACTORIAL_META = Path('/cs_factorial_provenance')
FACTORIAL_RECEIPT = 'cs_factorial_generation_receipt.json'
FACTORIAL_PINS = {
    'generation_registration.json': '03adf9cedd2f07a98c5f251ddbc7501ac9ebf5490bb7098c63be81b4d9c83b15',
    'generation_receipt.json': '1401738f46bd3b105764b1a2c11ca7b479817331cbcb3d3a1ff3114d3a313609',
}
MODES = ('catalog', 'smoke', 'generate', 'verify')


def contract():
    """Keep the frozen rendering design and replace only identity and arm order."""
    return {**deepcopy(factorial.contract()), 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [list(SCHEDULE[i % 8]) for _, i, _ in SLOTS]}


def _check_receipt(receipt, batch_id, known):
    dedup = receipt['dedup']
    require(receipt['status'] == cu.STATUS and receipt['batch_id'] == batch_id
            and receipt['families'] == dedup['new_families'] == len(SLOTS)
            and receipt['frames'] == 2 * len(SLOTS) * len(cu.TIMES)
            and dedup['known_families'] == known and dedup['no_replacement'] is True
            and receipt['formal_payload_scores_or_key_mounted'] is False
            and receipt['unknown_history_excluded'] is False
            and all(receipt[k] is False for k in cu.FLAGS), 'Generation receipt differs')


def _known(design):
    from v4_1_batch import COORDINATES

    known = factorial._known(design)
    receipt = json.loads(cu.catalog_audit.pinned(
        cu.FROZEN / FACTORIAL_RECEIPT, FACTORIAL_PINS['generation_receipt.json']))
    _check_receipt(receipt, factorial.ID, factorial.KNOWN)
    require(receipt['registration_sha256'] == FACTORIAL_PINS['generation_registration.json'],
            'Four-arm generation registration differs')
    cu._require_private_mount(FACTORIAL_META, gen.CU_META_FILES, 'Four-arm provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(FACTORIAL_META, receipt)
    require(lineage['batch_id'] == factorial.ID and lineage['namespace'] == factorial.NAMESPACE
            and lineage['coordinates'] == COORDINATES, 'Four-arm lineage differs')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(len(known.rows) == factorial.KNOWN and len(rows) == len(factorial.SLOTS)
            and len(known.rows) + len(rows) == KNOWN, 'Four-arm exclusion count differs')
    with gen._bind(cu, BATCH=factorial.ID, SLOTS=factorial.SLOTS, NAMESPACE=factorial.NAMESPACE):
        checks = cu._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup'], 'Four-arm exclusion replay differs')
    return replace(known, rows=known.rows + rows, reserved_ids=known.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*known.seeds, id_seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment, preflight):
    # Pin the generation metadata only. In particular, do not invoke the four-arm
    # experiment contract or copy its prediction, score or replay artifacts.
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(factorial.RUN / name, expected) for name, expected in FACTORIAL_PINS.items()}
    parent = json.loads(blobs['generation_registration.json'])
    receipt = json.loads(blobs['generation_receipt.json'])
    _check_receipt(receipt, factorial.ID, factorial.KNOWN)
    numpy = version('numpy')
    require(parent['contract'] == factorial.contract() and parent['known_exclusion_families'] == factorial.KNOWN
            and receipt['registration_sha256'] == FACTORIAL_PINS['generation_registration.json']
            and parent['formal_payload_scores_or_key_mounted'] is False
            and parent['python'] == sys.version and parent['numpy'] == numpy, 'Four-arm generation base differs')
    frozen = parent['frozen_sha256']
    # The host command builders must match the modules that the worker imports
    # from /frozen/scripts. All other worker inputs come from the pinned snapshot.
    for module in (factorial, factorial.prev, gen, cu, cu.catalog_audit):
        name = f'scripts/{module.__name__}.py'
        path = ROOT / name
        require(Path(module.__file__).resolve() == path and digest(path) == frozen[name],
                f'Live four-arm generation source differs: {name}')
    require(all(not Path(name).is_absolute() and '..' not in Path(name).parts
                and Path(name).as_posix() == name for name in frozen), 'Noncanonical frozen source path')
    sources = {name: pinned(factorial.RUN / 'generation_snapshot' / name, expected)
               for name, expected in frozen.items()}
    protocol_snapshot = 'cs_append_protocol_snapshot.md'
    for name in (APP, PROTOCOL):
        path = ROOT / name
        require(path.is_file() and path.resolve() == path, f'Missing or noncanonical append source: {name}')
        sources[APP if name == APP else protocol_snapshot] = path.read_bytes()
    sources[FACTORIAL_RECEIPT] = blobs['generation_receipt.json']
    hashes = {name: sha256(data).hexdigest() for name, data in sources.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': numpy,
           'frozen_sha256': hashes, 'prior_factorial_sha256': dict(FACTORIAL_PINS),
           'known_exclusion_families': KNOWN, 'full_source_catalog_coverage': False,
           'formal_payload_scores_or_key_mounted': False, 'worker_timeouts_s': parent['worker_timeouts_s']}
    if experiment is not None:
        require(experiment.get('protocol_sha256') == hashes[protocol_snapshot]
                and experiment.get('generation_contract', reg['contract']) == reg['contract'],
                'Append experiment differs from the generation contract')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    require(mode in MODES and (stage is None) == (mode in ('catalog', 'smoke')), 'Invalid generation worker stage')
    with gen._bind(gen, APP=APP):
        args = factorial._command(snapshot, mode, stage)
    if mode != 'smoke':
        mounts = ['--dir', str(FACTORIAL_META)]
        for name in gen.CU_META_FILES:
            path = factorial.DATA / 'private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0, 'Invalid allowlisted four-arm provenance file')
            mounts.extend(('--ro-bind', str(path), str(FACTORIAL_META / name)))
        i = args.index('--remount-ro')
        args[i:i] = mounts
    return args


def _generation_scope():
    # Bind the exact generator shared by the frozen factorial and expansion
    # adapters; _bind restores the original state even on failure.
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC, PROTOCOL=PROTOCOL,
                     APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract, _known=_known,
                     _bound_inputs=_inputs, _command=_command)


def preflight():
    """Replay the exclusion catalog and run the isolated synthetic renderer smoke."""
    require(sys.executable == PY, 'Use the shuangxing environment')
    with _generation_scope():
        gen.preflight()


def generate(experiment, preflight_receipt):
    """Commit one roster, or verify/resume it without resampling."""
    require(isinstance(experiment, dict) and isinstance(preflight_receipt, dict) and preflight_receipt,
            'Registered experiment and engineering preflight are required')
    with _generation_scope():
        receipt = gen.generate(experiment, preflight_receipt)
    _check_receipt(receipt, ID, KNOWN)
    return receipt


def _worker(mode):
    require(Path(__file__).resolve() == cu.FROZEN / APP, 'Generation worker requires the isolated snapshot')
    if mode == 'smoke':
        require(all(not p.exists() for p in (FACTORIAL_META, factorial.PREV_META, factorial.prev.PILOT_META)),
                'Renderer smoke received prior provenance')
    with _generation_scope():
        gen._worker(mode)


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in MODES:
        _worker(sys.argv[2])
    elif sys.argv[1:] == ['--preflight']:
        preflight()
    else:
        raise SystemExit('Unsupported generation command')
