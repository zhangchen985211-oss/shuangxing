"""New 16-family render using the frozen v4 chain, extending its exclusion ledger."""

from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import sys

import v4_uf_stratified_batch_20261126 as previous
from v4_1_batch import COORDINATES
from v4_candidate_artifacts import require

ROOT, PY, gen, cu = previous.ROOT, previous.PY, previous.gen, previous.cu
ID = 'v4_affine_trial_v1'
SCREEN = 'shuangxing_v4_affine_trial_v1'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
PUBLIC = DATA / 'payload/anonymous_stage'
STAGE = DATA.with_name(f'.{ID}.incomplete')
SLOTS = tuple((n, i, .3 if i < 4 else 3.) for n in (6, 8) for i in range(8))
NAMESPACE = 'shuangxing/v4/fresh-dev/affine-width32/v1'
KNOWN = 380
PROTOCOL = 'docs/审查附件/v4仿射选集配对独立开发预登记_v1.0.md'
APP = 'scripts/v4_affine_trial_generation.py'
ARCHIVED_META = Path('/uf_stratified_consumed_provenance')
ARCHIVED_RECEIPT = 'uf_stratified_consumed_generation_receipt.json'
PINS = {'generation_registration.json': 'de9fed50a30449a64a677459d6d52a6579dc4fc966b8836a0c973a67f1cb607f',
        'generation_receipt.json': '5133fa3b8683f0d3b36cd13362ad8475af540f8c0b3b26816388121eda3fb9c2'}


def contract():
    contract = {k: v for k, v in previous.prior.contract().items() if k != 'first_arms_in_slot_order'}
    return {**contract, 'batch_id': ID, 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS],
            'arms_in_slot_order': [['UA', 'UF'] if i % 2 else ['UF', 'UA'] for _, i, _ in SLOTS],
            'observation_or_score_based_sampling': False}


def _known(design):
    base = previous._known(design)
    pinned = cu.catalog_audit.pinned
    receipt = json.loads(pinned(cu.FROZEN / ARCHIVED_RECEIPT, PINS['generation_receipt.json']))
    previous._check_receipt(receipt, previous.ID, previous.KNOWN)
    require(receipt['registration_sha256'] == PINS['generation_registration.json'], 'Archived UF registration differs')
    cu._require_private_mount(ARCHIVED_META, gen.CU_META_FILES, 'Archived lineage mount differs')
    lineage = cu.cu_catalog._read_lineage(ARCHIVED_META, receipt)
    rows, seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(lineage['batch_id'] == previous.ID and lineage['namespace'] == previous.NAMESPACE
            and lineage['coordinates'] == COORDINATES and len(base.rows) + len(rows) == KNOWN,
            'Archived lineage differs')
    with gen._bind(cu, BATCH=previous.ID, SLOTS=previous.SLOTS, NAMESPACE=previous.NAMESPACE):
        checks = cu._check_plan(base, rows, seed)
    require(checks == receipt['dedup'] == lineage['checks'], 'Archived exclusion replay differs')
    return replace(base, rows=base.rows + rows, reserved_ids=base.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*base.seeds, seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment, preflight):
    pinned = cu.catalog_audit.pinned
    ref = json.loads(pinned(previous.RUN / 'generation_registration.json', PINS['generation_registration.json']))
    require(ref['contract'] == previous.contract() and ref['known_exclusion_families'] == previous.KNOWN
            and ref['python'] == sys.version and ref['numpy'] == version('numpy')
            and ref['formal_payload_scores_or_key_mounted'] is False, 'Archived generator differs')
    frozen = ref['frozen_sha256']
    require(all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in frozen), 'Unsafe source path')
    # Chained mount dispatch on the host must match the archived code too.
    for module in (previous, previous.prior, previous.prior.prior, previous.prior.prior.factorial,
                   gen, cu, cu.catalog_audit, cu.renderer):
        path = Path(module.__file__).resolve()
        pinned(path, frozen[path.relative_to(ROOT).as_posix()])
    sources = {k: pinned(previous.RUN / 'generation_snapshot' / k, v) for k, v in frozen.items()}
    sources.update({APP: (ROOT / APP).read_bytes(), 'affine_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes(),
                    ARCHIVED_RECEIPT: pinned(previous.RUN / 'generation_receipt.json', PINS['generation_receipt.json'])})
    hashes = {k: sha256(v).hexdigest() for k, v in sources.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
           'frozen_sha256': hashes, 'previous_generation_sha256': PINS, 'known_exclusion_families': KNOWN,
           'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
           'worker_timeouts_s': ref['worker_timeouts_s']}
    if experiment is not None:
        require(experiment['generation_contract'] == reg['contract'] and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes['affine_protocol_snapshot.md'], 'Experiment changed')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, reg


def _command(snapshot, mode, stage=None):
    args = previous._command(snapshot, mode, stage)
    old = f'{cu.FROZEN}/{previous.APP}'
    require(args.count(old) == 1, 'Expected chained frozen renderer')
    args[args.index(old)] = f'{cu.FROZEN}/{APP}'
    if mode != 'smoke':
        bindings = ['--dir', str(ARCHIVED_META)]
        for name in gen.CU_META_FILES:
            path = previous.DATA / 'private' / name
            info = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_mode & 0o077 == 0, 'Archived provenance not private and regular')
            bindings += ['--ro-bind', str(path), str(ARCHIVED_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = bindings
    return args


def _scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,
                     PROTOCOL=PROTOCOL, APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN,
                     contract=contract, _known=_known, _bound_inputs=_inputs, _command=_command)


def preflight():
    with _scope():
        gen.preflight()


def _check_receipt(receipt, batch_id, known):
    original = previous.prior.prior
    with gen._bind(original, SLOTS=SLOTS):
        original._check_receipt(receipt, batch_id, known)
    require(all(receipt['dedup'][k] == 0 for k in ('recorded_id_conflicts', 'stream_conflicts', 'orbit_conflicts')),
            'New batch had exclusion conflicts')


def generate(experiment, preflight_receipt):
    with _scope():
        receipt = gen.generate(experiment, preflight_receipt)
    _check_receipt(receipt, ID, KNOWN)
    return receipt


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker'
            and sys.argv[2] in previous.prior.prior.MODES and Path(__file__).resolve() == cu.FROZEN / APP,
            'Use the isolated generator')
    with _scope():
        gen._worker(sys.argv[2])
