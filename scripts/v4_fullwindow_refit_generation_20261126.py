"""Render one fresh U/UF batch, extending the M batch exclusion catalog."""

from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import sys

import v4_static_pose_append_generation_20261126 as prior
from v4_candidate_artifacts import require


ROOT, PY, gen, cu, SLOTS = prior.ROOT, prior.PY, prior.gen, prior.cu, prior.SLOTS
ID = '20261126_v4_fullwindow_refit_v1'
SCREEN = 'shuangxing_v4_fullwindow_refit_20261126'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
KNOWN = 300
NAMESPACE = 'shuangxing/v4/fresh-dev/fullwindow-refit/v1'
PROTOCOL = 'docs/审查附件/v4全窗双源拟合成轨独立开发预登记_v1.0.md'
APP = 'scripts/v4_fullwindow_refit_generation_20261126.py'
M_META = Path('/m_consumed_provenance')
M_RECEIPT = 'm_consumed_generation_receipt.json'
M_PINS = {
    'generation_registration.json': '2de0acedd471e61902046fea9dfc79ee14ae9bf587ae84462983e3319a3ccfad',
    'generation_receipt.json': '468a9776979bbd64db4bcf05a621f90405b124b40d5ec8f4288eaa419f67cf20',
}


def contract():
    return {**prior.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [['UF', 'U'] if i % 2 else ['U', 'UF'] for _, i, _ in SLOTS]}


def _prior_receipt(data):
    receipt = json.loads(data)
    prior._check_receipt(receipt, prior.ID, prior.KNOWN)
    require(receipt['registration_sha256'] == M_PINS['generation_registration.json'], 'M generation binding differs')
    return receipt


def _known(design):
    from v4_1_batch import COORDINATES

    base = prior._known(design)
    receipt = _prior_receipt(cu.catalog_audit.pinned(cu.FROZEN / M_RECEIPT, M_PINS['generation_receipt.json']))
    cu._require_private_mount(M_META, gen.CU_META_FILES, 'M provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(M_META, receipt)
    require(lineage['batch_id'] == prior.ID and lineage['namespace'] == prior.NAMESPACE
            and lineage['coordinates'] == COORDINATES, 'Unexpected M parent lineage')
    rows, seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    with gen._bind(cu, BATCH=prior.ID, SLOTS=prior.SLOTS, NAMESPACE=prior.NAMESPACE):
        checks = cu._check_plan(base, rows, seed)
    require(checks == receipt['dedup'] == lineage['checks'] and len(base.rows) == prior.KNOWN
            and len(rows) == len(SLOTS) and len(base.rows) + len(rows) == KNOWN, 'M exclusion replay differs')
    return replace(base, rows=base.rows + rows, reserved_ids=base.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*base.seeds, seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment, preflight):
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(prior.RUN / name, expected) for name, expected in M_PINS.items()}
    _prior_receipt(blobs['generation_receipt.json'])
    ref = json.loads(blobs['generation_registration.json'])
    numpy = version('numpy')
    require(ref['contract'] == prior.contract() and ref['known_exclusion_families'] == prior.KNOWN
            and ref['python'] == sys.version and ref['numpy'] == numpy
            and ref['formal_payload_scores_or_key_mounted'] is False, 'M generation base differs')
    for module in (prior, prior.factorial, prior.factorial.prev, gen, cu, cu.catalog_audit):
        p = Path(module.__file__).resolve()
        relative = p.relative_to(ROOT).as_posix()
        pinned(p, ref['frozen_sha256'][relative])
    frozen = ref['frozen_sha256']
    require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in frozen), 'Invalid frozen path')
    src = {n: pinned(prior.RUN / 'generation_snapshot' / n, h) for n, h in frozen.items()}
    src.update({APP: (ROOT / APP).read_bytes(), 'fullwindow_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes(),
                M_RECEIPT: blobs['generation_receipt.json']})
    hashes = {n: sha256(data).hexdigest() for n, data in src.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': numpy,
           'frozen_sha256': hashes, 'prior_m_generation_sha256': M_PINS,
           'known_exclusion_families': KNOWN, 'full_source_catalog_coverage': False,
           'formal_payload_scores_or_key_mounted': False, 'worker_timeouts_s': ref['worker_timeouts_s']}
    if experiment is not None:
        require(experiment['generation_contract'] == reg['contract']
                and experiment['protocol_sha256'] == hashes['fullwindow_protocol_snapshot.md'],
                'New generation differs from the frozen protocol')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return src, reg


def _command(snapshot, mode, stage=None):
    require(mode in prior.MODES and (stage is None) == (mode in ('catalog', 'smoke')), 'Unexpected generation stage')
    args = prior._command(snapshot, mode, stage)
    # Replace only the Python entrypoint. The original read-only provenance
    # binds, renderer, resource limits and stage path are not rebuilt here.
    previous = f'{cu.FROZEN}/{prior.APP}'
    require(args.count(previous) == 1, 'Missing frozen generator entrypoint')
    args[args.index(previous)] = f'{cu.FROZEN}/{APP}'
    if mode != 'smoke':
        binds = ['--dir', str(M_META)]
        for name in gen.CU_META_FILES:
            p = prior.DATA / 'private' / name
            info = p.lstat()
            require(p.resolve() == p and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_mode & 0o077 == 0, 'Invalid allowlisted M provenance file')
            binds.extend(('--ro-bind', str(p), str(M_META / name)))
        i = args.index('--remount-ro')
        args[i:i] = binds
    return args


def _scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC, PROTOCOL=PROTOCOL,
                     APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract, _known=_known,
                     _bound_inputs=_inputs, _command=_command)


def preflight():
    require(sys.executable == PY, 'Use shuangxing')
    with _scope():
        gen.preflight()


def generate(experiment, preflight_receipt):
    require(isinstance(experiment, dict) and preflight_receipt, 'Freeze the experiment and pass preflight first')
    with _scope():
        receipt = gen.generate(experiment, preflight_receipt)
    _check_receipt(receipt, ID, KNOWN)
    return receipt


_check_receipt = prior._check_receipt


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in prior.MODES
            and Path(__file__).resolve() == cu.FROZEN / APP, 'Use the isolated generation worker')
    if sys.argv[2] == 'smoke':
        require(not any(p.exists() for p in (M_META, prior.FACTORIAL_META, prior.factorial.PREV_META,
                                             prior.factorial.prev.PILOT_META)), 'Renderer smoke received provenance')
    with _scope():
        gen._worker(sys.argv[2])
