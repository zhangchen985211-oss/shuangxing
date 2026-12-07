"""Isolated generator for a new-roster UA versus adaptive-UA comparison."""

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

import v4_ua_uac_adaptive_replication_generation_20261202 as prior
from v4_candidate_artifacts import check_hashes, require

ROOT, PY, gen, cu, bridge = prior.ROOT, prior.PY, prior.gen, prior.cu, prior.bridge
ID = 'v4_ua_uac_uaf_fallback_replication_v1_1'
SCREEN = f'shuangxing_{ID}'
RUN = ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1_1'
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
ARMS = ('UA', 'UAC', 'UAF')
SLOTS = prior.SLOTS
KNOWN = prior.KNOWN + len(prior.SLOTS)
NAMESPACE = 'shuangxing/v4/fresh-dev/ua-uac-uaf-fallback-replication/v1.1'
APP = 'scripts/v4_ua_uac_uaf_fallback_replication_generation_v1_1_20261202.py'
PROTOCOL = 'docs/审查附件/v4_UA_UAC不完全续算基线回退三臂独立复验预登记_v1.1.md'
PROTOCOL_SNAPSHOT = 'ua_uac_uaf_fallback_replication_protocol_snapshot.md'
PARENT_META = Path('/v4_uac_fallback_consumed_provenance')
PARENT_RECEIPT = 'v4_uac_adaptive_consumed_generation_receipt.json'
PINS = {
    'generation_registration.json': 'f7647079273cb29bc237520655d53c3ab9bf89bfd38ed1cb69683514a1122241',
    'generation_receipt.json': '9b96496ec1eafdecfbd2c1b0b52bbb34846c8fceff0050cdd0eae804d9770d37',
}
RUNNER_MODULE = None
PROBE_OUTPUT = {
    **prior.PROBE_OUTPUT,
    'catalog': f'STATIC_POSE_CATALOG_VERIFIED known_families={KNOWN} generated=0\n'.encode('ascii'),
}


def arm_order(index):
    offset = index % len(ARMS)
    return tuple(ARMS[(offset + step) % len(ARMS)] for step in range(len(ARMS)))


def contract():
    return {**prior.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'arms_in_slot_order': [list(arm_order(i)) for _, i, _ in SLOTS]}


def valid_screen(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9]+\.' + re.escape(SCREEN), value) is not None


def require_host(*, writer=False):
    # Reuse frozen interpreter/thread checks, but replace all inherited screen IDs.
    with gen._bind(prior, valid_screen=valid_screen), gen._bind(prior.prior, valid_screen=valid_screen):
        prior.require_host(writer=writer)
    require(not writer or valid_screen(os.environ.get('STY')), f'Use the dedicated screen {SCREEN}')


def _parent_receipt(blob):
    receipt = json.loads(blob)
    prior._check_receipt(receipt, prior.ID, prior.KNOWN)
    require(receipt['registration_sha256'] == PINS['generation_registration.json'],
            'UA/UAC generation receipt is not bound to its pinned registration')
    return receipt


def _known(design):
    # The parent adapter reconstructs 540 known families. Add the just-consumed
    # UA/UAC 32-family lineage as a read-only exclusion layer.
    known = prior._known(design)
    receipt = _parent_receipt(cu.catalog_audit.pinned(
        cu.FROZEN / PARENT_RECEIPT, PINS['generation_receipt.json']))
    cu._require_private_mount(PARENT_META, gen.CU_META_FILES, 'Current v4 provenance isolation differs')
    lineage = cu.cu_catalog._read_lineage(PARENT_META, receipt)
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    require(lineage['batch_id'] == prior.ID and lineage['namespace'] == prior.NAMESPACE
            and lineage['coordinates'] == prior.COORDINATES and len(known.rows) == prior.KNOWN
            and len(rows) == len(prior.SLOTS), 'Current v4 lineage identity or count differs')
    with gen._bind(cu, BATCH=prior.ID, SLOTS=prior.SLOTS, NAMESPACE=prior.NAMESPACE):
        checks = cu._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == receipt['dedup'],
            'Current v4 exclusion replay differs from its committed receipt')
    return replace(known, rows=known.rows + rows,
                   reserved_ids=known.reserved_ids | {row['opaque_id'] for row in rows},
                   seeds=(*known.seeds, id_seed,
                          *(row['seeds'][domain] for row in rows for domain in cu.DOMAINS)))


def _inputs(screen, *, experiment=None, preflight=None):
    pinned = cu.catalog_audit.pinned
    blobs = {name: pinned(prior.RUN / name, expected) for name, expected in PINS.items()}
    _parent_receipt(blobs['generation_receipt.json'])
    parent = json.loads(blobs['generation_registration.json'])
    require(parent['contract'] == prior.contract() and parent['known_exclusion_families'] == prior.KNOWN
            and parent['python'] == sys.version and parent['numpy'] == version('numpy')
            and parent['full_source_catalog_coverage'] is False
            and parent['formal_payload_scores_or_key_mounted'] is False,
            'Current v4 generation registration differs from the pinned contract')
    snapshot = prior.RUN / bridge.GEN_SNAPSHOT
    frozen = parent['frozen_sha256']
    added = {APP: ROOT / APP, PROTOCOL_SNAPSHOT: ROOT / PROTOCOL}
    require(not (set(added) | {PARENT_RECEIPT, cu.NEW_REGISTRATION.name}).intersection(frozen)
            and all(Path(name).as_posix() == name and name != '.' and not Path(name).is_absolute()
                    and '..' not in Path(name).parts for name in frozen),
            'Invalid or colliding parent generator snapshot path')
    sources = {name: pinned(snapshot / name, expected) for name, expected in frozen.items()}
    for name, expected in frozen.items():
        if name.startswith('scripts/'):
            pinned(ROOT / name, expected)
    require(all(path.is_file() and path.resolve() == path for path in added.values()),
            'Invalid new generator adapter or protocol path')
    sources.update({name: path.read_bytes() for name, path in added.items()})
    # Alias the parent receipt without overwriting inherited snapshot content.
    sources[PARENT_RECEIPT] = blobs['generation_receipt.json']
    hashes = {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    registration = {
        'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
        'frozen_sha256': hashes, 'previous_generation_sha256': dict(PINS),
        'known_exclusion_families': KNOWN, 'full_source_catalog_coverage': False,
        'formal_payload_scores_or_key_mounted': False,
        'worker_timeouts_s': parent['worker_timeouts_s'],
    }
    if experiment is not None:
        require(isinstance(preflight, dict) and preflight
                and experiment['generation_contract'] == registration['contract']
                and experiment['generation_source_sha256'] == hashes
                and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes[PROTOCOL_SNAPSHOT],
                'Experiment/preflight differs from frozen generation inputs')
        registration.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, registration


def _command(snapshot, mode, stage=None):
    args = prior._command(snapshot, mode, stage)
    old = str(cu.FROZEN / prior.APP)
    require(args.count(old) == 1, 'Missing frozen parent generation entry point')
    args[args.index(old)] = str(cu.FROZEN / APP)
    if mode != 'smoke':
        mounts = ['--dir', str(PARENT_META)]
        for name in gen.CU_META_FILES:
            path = prior.DATA / 'private' / name
            info = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0,
                    f'Invalid current v4 provenance file: {name}')
            mounts += ['--ro-bind', str(path), str(PARENT_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = mounts
    return args


def preflight(exp):
    require(not any(os.path.lexists(path) for path in (DATA, STAGE)),
            'Generation preflight must precede sampling')
    sources, registration = _inputs('engineering_preflight')
    require(registration['contract'] == exp['generation_contract']
            and registration['frozen_sha256'] == exp['generation_source_sha256'],
            'Preflight generator differs from the experiment contract')
    evidence = {}
    with TemporaryDirectory(prefix='v4-c-ua-independent-preflight-') as folder:
        snapshot = Path(folder) / 'snapshot'
        cu._snapshot(snapshot, sources, registration)
        for mode, expected in PROBE_OUTPUT.items():
            result = subprocess.run(_command(snapshot, mode), check=True,
                                    timeout=registration['worker_timeouts_s'][mode],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            require(result.stdout == expected, f'Unexpected isolated {mode} probe result')
            evidence[mode] = expected.decode('ascii')
            print(evidence[mode], end='', flush=True)
    require(not any(os.path.lexists(path) for path in (DATA, STAGE)),
            'Generation probe created a sampling stage')
    return evidence


def _check_receipt(receipt, batch_id, known):
    with gen._bind(prior, KNOWN=KNOWN):
        prior._check_receipt(receipt, batch_id, known)
    dedup = receipt['dedup']
    expected_cells = {str(n): {'0.3': 8, '3.0': 8} for n in (6, 8)}
    require(receipt['families_per_n_baseline_km'] == expected_cells
            and receipt['public_files'] == 3 * len(SLOTS)
            and receipt['private_truth_files'] == 2 * len(SLOTS)
            and dedup['known_families'] == KNOWN
            and dedup['archive_family_pairs'] == KNOWN * len(SLOTS)
            and dedup['within_batch_family_pairs'] == len(SLOTS) * (len(SLOTS) - 1) // 2
            and all(dedup[key] == 0 for key in ('recorded_id_conflicts', 'stream_conflicts', 'orbit_conflicts')),
            'Unexpected UA/UAC generation design or exclusion conflict')


def _state(registration):
    with gen._bind(bridge, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,
                   ID=ID, KNOWN=KNOWN, valid_screen=valid_screen,
                   previous=SimpleNamespace(_check_receipt=_check_receipt)):
        return bridge._generation_state(registration)


def verify_generation(exp, gate):
    _, registration = _inputs('engineering_preflight', experiment=exp, preflight=gate)
    receipt = _state(registration)
    require(receipt is not None, 'Generation has not committed a verified roster')
    return receipt


def _scope(bound_inputs=None):
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE,
                     PUBLIC=PUBLIC, PROTOCOL=PROTOCOL, APP=APP, SLOTS=SLOTS,
                     NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract,
                     _known=_known, _bound_inputs=bound_inputs or _inputs,
                     _command=_command)


def generate(exp, gate):
    runner = RUNNER_MODULE
    require(runner is not None and getattr(runner, 'ID', None) == ID
            and getattr(runner, 'NAMESPACE', None) == NAMESPACE,
            'Generation runner must be explicitly injected by the staged CLI')
    require_host(writer=True)
    require((ROOT, RUN, DATA, STAGE, PUBLIC, ID, NAMESPACE, KNOWN)
            == (runner.ROOT, runner.RUN, runner.DATA, runner.STAGE, runner.PUBLIC,
                runner.ID, runner.NAMESPACE, runner.KNOWN),
            'Generation and experiment paths differ')
    experiment = runner._checked_experiment(exp)
    verified_experiment, pins, checked_preflight = runner._verified_presampling(experiment)
    require(cu._bytes(verified_experiment) == cu._bytes(experiment),
            'Generation experiment differs from its reconstructed presampling contract')
    require(isinstance(gate, dict) and cu._bytes(gate) == cu._bytes(pins),
            'Caller preflight/presampling pin set differs from the verified gate')
    screen = os.environ['STY']
    sources, registration = _inputs(screen, experiment=experiment, preflight=pins)
    check_hashes(ROOT, experiment['source_sha256'])
    check_hashes(RUN, pins)
    committed = _state(registration)
    if committed is not None:
        return committed
    runner._no_prediction_artifacts()

    def bound_inputs(worker_screen, *, experiment, preflight):
        require(worker_screen == screen and experiment == registration['experiment_contract']
                and preflight == pins, 'Generation inputs changed after verification')
        return sources, registration

    with _scope(bound_inputs):
        receipt = gen.generate(experiment, pins)
    check_hashes(ROOT, experiment['source_sha256'])
    check_hashes(RUN, pins)
    committed = _state(registration)
    require(committed is not None and cu._bytes(receipt) == cu._bytes(committed),
            'Generator did not publish the verified receipt')
    return committed


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in bridge.MODES
            and Path(__file__).resolve() == cu.FROZEN / APP,
            'Use the isolated UA/UAC generator')
    if sys.argv[2] == 'smoke':
        modules, seen = [], set()
        current = prior
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            modules.append(current)
            current = getattr(current, 'prior', None)
        provenance_paths = [PARENT_META]
        for module in modules:
            for name in ('PARENT_META', 'BRIDGE_META', 'AFFINE_META'):
                value = getattr(module, name, None)
                if value is not None:
                    provenance_paths.append(Path(value))
            inherited_bridge = getattr(module, 'bridge', None)
            inherited_affine = getattr(inherited_bridge, 'AFFINE_META', None)
            if inherited_affine is not None:
                provenance_paths.append(Path(inherited_affine))
        require(not any(path.exists() for path in provenance_paths),
                'Smoke received consumed provenance')
    with _scope():
        gen._worker(sys.argv[2])
