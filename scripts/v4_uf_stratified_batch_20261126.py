"""Independent U/UF replication, sampling only on frozen noiseless geometry."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import v4_fullwindow_refit_generation_20261126 as prior
from v4_1_batch import COORDINATES, rng
from v4_1_g1_rendering import control_config, render_control_camera
from v4_candidate_artifacts import load, require


ROOT, PY, gen, cu = prior.ROOT, prior.PY, prior.gen, prior.cu
ID = '20261126_v4_uf_stratified_v1'
SCREEN = 'shuangxing_v4_uf_stratified_20261126'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
KNOWN = 332
NAMESPACE = 'shuangxing/v4/fresh-dev/uf-observation-strata/v1'
PROTOCOL = 'docs/审查附件/v4观测条件平衡开发复验协议_v1.0.md'
APP = 'scripts/v4_uf_stratified_batch_20261126.py'
PREV_META = Path('/uf_consumed_provenance')
PREV_RECEIPT = 'uf_consumed_generation_receipt.json'
PINS = {
    'generation_registration.json': 'b01573be4649eb21ea9ac01220cb15e45a4de4add43ecfabe2d32fa5b64f6b3c',
    'generation_receipt.json': '01e7a37eb60d4a6124ca56f74e3be1a4e205e1307efb3b650a1186d1f1976465',
}
FRAMES = tuple(range(22, 39))
TIMES = tuple(cu.TIMES[i] for i in FRAMES)
QUOTAS = {'both': 4, 'A_only': 2, 'B_only': 2, 'none': 4}
CLASS = {(True, True): 'both', (True, False): 'A_only', (False, True): 'B_only', (False, False): 'none'}
CELLS = tuple((n, b) for n in (6, 8) for b in (.3, 3.0))
SIDES = ('A', 'B')
CANDIDATE_CAP = 768
BASELINE_OFFSET = 1_000_000
DISTANCE_PX = 4.
PER_CELL = sum(QUOTAS.values())
SLOTS = tuple((n, j + (b == 3.) * PER_CELL, b) for n, b in CELLS for j in range(PER_CELL))
ENGINEERING_KEY = sha256(b'fullwindow-observation-feasibility-only-20261126').digest()
ENGINEERING_BATCH = 'geometry-feasibility-not-a-development-batch'
ENGINEERING_NAMESPACE = 'shuangxing/v4/engineering/geometry-feasibility/v1'
_frozen_verify = cu.renderer._verify


def cell_name(n, baseline):
    return f'N{n}/{baseline:.1f}km'


def contract():
    return {**prior.contract(), 'batch_id': ID, 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS],
            'arms_in_slot_order': [['UF', 'U'] if i % 2 else ['U', 'UF'] for _, i, _ in SLOTS],
            'seed_derivation': 'HMAC-SHA256; family streams keyed by n and proposal index, not public index',
            'observation_stratification': {
                'source': 'frozen noiseless visible_geometry and projected centroids at exposure midpoints',
                'zero_based_frames': list(FRAMES), 'times_s': list(TIMES), 'strictly_less_than_px': DISTANCE_PX,
                'quotas_per_n_baseline': QUOTAS, 'geometry_proposal_cap_per_cell': CANDIDATE_CAP,
                'proposal_index_baseline_offsets': [0, BASELINE_OFFSET],
                'selection': 'first eligible in each category; abort whole fixed attempt if any quota is short',
                'schedule': 'randomly assign balanced arm orders within category, permute within arm-order parity',
                'separate_N_and_baseline_cells': True, 'no_image_or_prediction_screening': True}}


def side_geometry(uv, visible, nearest):
    """Validate the frozen distance field and summarize the exact fitted frames."""
    uv, visible, nearest = map(np.asarray, (uv, visible, nearest))
    require(visible.ndim == 2 and visible.shape[0] == len(FRAMES) and visible.shape[1] >= 2
            and visible.dtype == np.bool_ and uv.shape == (*visible.shape, 2) and nearest.shape == visible.shape
            and np.isfinite(uv[visible]).all(), 'Invalid noiseless observation layout')
    eligible = visible[:, :, None] & visible[:, None, :] & ~np.eye(visible.shape[1], dtype=bool)[None]
    # Mask before subtracting so invisible projections cannot affect the outcome.
    finite_uv = np.where(visible[..., None], uv, 0.)
    sep = np.linalg.norm(finite_uv[:, :, None] - finite_uv[:, None, :], axis=-1)
    direct = np.where(eligible, sep, np.inf).min(axis=2)
    require(np.array_equal(direct, nearest), 'Frozen nearest visible pair distances differ')
    minimum = float(direct.min())
    return {'near_frames': [i for i, row in zip(FRAMES, direct, strict=True) if np.any(row < DISTANCE_PX)],
            'minimum_px': minimum if np.isfinite(minimum) else None}


def category(sides):
    require(set(sides) == set(SIDES), 'Expected both cameras')
    return CLASS[tuple(bool(sides[s]['near_frames']) for s in SIDES)]


def _side_from_labels(labels, subset):
    return side_geometry(*(labels[k][subset] for k in ('uv_px', 'visible_geometry', 'nearest_visible_px')))


def _observation(design, scene):
    camera, cfg = design.c.default_camera(), control_config()
    return {s: _side_from_labels(design.observe(scene, cfg, camera, s, TIMES), slice(None)) for s in SIDES}


def select_cell(proposals, *, exhaust=False):
    """First fixed quotas in an iterator; never sees rendered images or outcomes."""
    chosen = {k: [] for k in QUOTAS}
    seen = Counter()
    first_complete = None
    for count, (group, job) in enumerate(proposals, 1):
        seen[group] += 1
        if len(chosen[group]) < QUOTAS[group]:
            chosen[group].append(job)
        if first_complete is None and all(len(chosen[k]) == q for k, q in QUOTAS.items()):
            first_complete = count
            if not exhaust:
                break
    require(first_complete is not None, f'OBSERVATION_QUOTA_SHORT: {dict(seen)}; no resampling or partial score')
    return chosen, dict(seen), first_complete


def _proposals(design, key, n, b):
    for q in range(CANDIDATE_CAP):
        proposal_index = (b == 3.) * BASELINE_OFFSET + q
        row, scene = cu.renderer._job(design, key, (n, proposal_index, b), 'S0000')
        sides = _observation(design, scene)
        group = category(sides)
        yield group, ({**row, 'proposal_index': proposal_index, 'observation_group': group,
                       'observation_sides': sides}, scene)


def balanced_order(chosen, random):
    halves = [[], []]
    for k, quota in QUOTAS.items():
        for i, j in enumerate(random.permutation(quota)):
            halves[i % 2].append(chosen[k][j])
    require(len(halves[0]) == len(halves[1]) == PER_CELL // 2, 'Arm order is not balanced')
    a, b = ([h[j] for j in random.permutation(len(h))] for h in halves)
    return [job for pair in zip(a, b, strict=True) for job in pair]


def _plan(design, known, key):
    r = cu.renderer  # original renderer globals already bound to this experiment by C/U
    require(r.BATCH == ID and r.NAMESPACE == NAMESPACE and r.SLOTS == SLOTS and r.TIMES == cu.TIMES
            and key not in (r.SMOKE_KEY, ENGINEERING_KEY) and int.from_bytes(key, 'big') not in known.forbidden_root_values,
            'Wrong stratified renderer context or reserved development key')
    id_seed = r._seed(key, 'opaque_ids')
    random = rng(id_seed)
    available = [f'S{i:04d}' for i in range(10_000) if f'S{i:04d}' not in known.reserved_ids]
    ids = [available[i] for i in random.choice(len(available), len(SLOTS), replace=False, shuffle=True)]
    ordered, proposal_counts = [], {}
    for n, b in CELLS:
        chosen, seen, draws = select_cell(_proposals(design, key, n, b))
        ordered.extend(balanced_order(chosen, random))
        proposal_counts[cell_name(n, b)] = {'draws': draws, 'geometric_counts': seen}
    jobs = []
    for (row, scene), (n, i, b), sid in zip(ordered, SLOTS, ids, strict=True):
        require((row['n'], row['baseline_km']) == (n, b), 'Observation schedule crossed design cells')
        jobs.append(({**row, 'opaque_id': sid, 'index': i}, scene))
    rows = [j[0] for j in jobs]
    checks = r._check_plan(known, rows, id_seed)
    return jobs, {'namespace': NAMESPACE, 'batch_id': ID, 'coordinates': COORDINATES, 'opaque_id_seed': id_seed,
                  'rows': rows, 'checks': checks, 'private_geometry_proposals_by_cell': proposal_counts}


def check_strata(rows):
    require([(r['n'], r['index'], r['baseline_km']) for r in rows] == list(SLOTS), 'Stratum schedule differs')
    require(all(category(r['observation_sides']) == r['observation_group'] for r in rows), 'Invalid stratum label')
    for n, b in CELLS:
        for parity in (0, 1):
            selected = [r for r in rows if (r['n'], r['baseline_km'], r['index'] % 2) == (n, b, parity)]
            require(Counter(r['observation_group'] for r in selected) == {k: q//2 for k, q in QUOTAS.items()},
                    'Geometry or arm-first quota differs')
    return {'by_cell': {cell_name(n, b): dict(QUOTAS) for n, b in CELLS},
            'A_and_B_only_kept_separate': True, 'arm_order_balanced_within_each_group': True}


def _verify(design, known, registration_sha):
    receipt = _frozen_verify(design, known, registration_sha)
    stage = cu.renderer.STAGE
    rows = load(stage / 'private/lineage.json')['rows']
    strata = check_strata(rows)
    for row in rows:
        sides = {}
        for s in SIDES:
            path = stage / 'payload/private_truth' / row['opaque_id'] / f'{s}_truth.npz'
            with np.load(path, allow_pickle=False) as labels:
                require(np.array_equal(labels['time_s'][22:39], TIMES), 'Label frames do not match fit window')
                sides[s] = _side_from_labels(labels, slice(22, 39))
        require(sides == row['observation_sides'], 'Selected geometry differs from rendered label QA')
    return {**receipt, 'observation_strata_QA': {**strata, 'matching_rendered_camera_label_files': 2*len(rows)}}


def _prior_receipt(data):
    receipt = json.loads(data)
    prior._check_receipt(receipt, prior.ID, prior.KNOWN)
    require(receipt['registration_sha256'] == PINS['generation_registration.json'], 'Prior U/UF receipt not bound')
    return receipt


def _known(design):
    base = prior._known(design)
    cu._require_private_mount(PREV_META, gen.CU_META_FILES, 'Prior U/UF provenance mount differs')
    receipt = _prior_receipt(cu.catalog_audit.pinned(cu.FROZEN / PREV_RECEIPT, PINS['generation_receipt.json']))
    lineage = cu.cu_catalog._read_lineage(PREV_META, receipt)
    require(lineage['batch_id'] == prior.ID and lineage['namespace'] == prior.NAMESPACE
            and lineage['coordinates'] == COORDINATES, 'Unexpected prior U/UF lineage')
    rows, seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    with gen._bind(cu, BATCH=prior.ID, SLOTS=prior.SLOTS, NAMESPACE=prior.NAMESPACE):
        checks = cu._check_plan(base, rows, seed)
    require(checks == receipt['dedup'] == lineage['checks'] and len(base.rows) == prior.KNOWN
            and len(rows) == len(prior.SLOTS) and len(base.rows) + len(rows) == KNOWN, 'Prior U/UF exclusion replay differs')
    return replace(base, rows=base.rows + rows, reserved_ids=base.reserved_ids | {r['opaque_id'] for r in rows},
                   seeds=(*base.seeds, seed, *(r['seeds'][d] for r in rows for d in cu.DOMAINS)))


def _inputs(screen, *, experiment, preflight):
    pinned = cu.catalog_audit.pinned
    blobs = {k: pinned(prior.RUN / k, h) for k, h in PINS.items()}
    _prior_receipt(blobs['generation_receipt.json'])
    ref = json.loads(blobs['generation_registration.json'])
    numpy = version('numpy')
    require(ref['contract'] == prior.contract() and ref['known_exclusion_families'] == prior.KNOWN
            and ref['python'] == sys.version and ref['numpy'] == numpy
            and ref['formal_payload_scores_or_key_mounted'] is False, 'Wrong frozen U/UF generation inputs')
    frozen = ref['frozen_sha256']
    require(all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in frozen), 'Unsafe snapshot path')
    for module in (prior, prior.prior, prior.prior.factorial, prior.prior.factorial.prev, gen, cu, cu.catalog_audit, cu.renderer):
        path = Path(module.__file__).resolve()
        pinned(path, frozen[path.relative_to(ROOT).as_posix()])
    src = {n: pinned(prior.RUN / 'generation_snapshot' / n, h) for n, h in frozen.items()}
    src.update({APP: (ROOT / APP).read_bytes(), 'observation_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes(),
                PREV_RECEIPT: blobs['generation_receipt.json']})
    hashes = {n: sha256(blob).hexdigest() for n, blob in src.items()}
    reg = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': numpy, 'frozen_sha256': hashes,
           'prior_uf_generation_sha256': PINS, 'known_exclusion_families': KNOWN, 'full_source_catalog_coverage': False,
           'formal_payload_scores_or_key_mounted': False, 'worker_timeouts_s': ref['worker_timeouts_s']}
    if experiment is not None:
        require(experiment['generation_contract'] == reg['contract']
                and experiment['source_sha256'][APP] == hashes[APP]
                and experiment['protocol_sha256'] == hashes['observation_protocol_snapshot.md'], 'Protocol differs')
        reg.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return src, reg


def _command(snapshot, mode, stage=None):
    args = prior._command(snapshot, mode, stage)
    old = f'{cu.FROZEN}/{prior.APP}'
    require(args.count(old) == 1, 'Missing frozen renderer entrypoint')
    args[args.index(old)] = f'{cu.FROZEN}/{APP}'
    if mode != 'smoke':
        bindings = ['--dir', str(PREV_META)]
        for name in gen.CU_META_FILES:
            p = prior.DATA / 'private' / name
            st = p.lstat()
            require(p.resolve() == p and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0, 'Prior U/UF provenance not private and regular')
            bindings += ['--ro-bind', str(p), str(PREV_META / name)]
        start = args.index('--remount-ro')
        args[start:start] = bindings
    return args


def _scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,
                     PROTOCOL=PROTOCOL, APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract,
                     _known=_known, _bound_inputs=_inputs, _command=_command)


def _engineering_probe(design):
    coverage = {}
    with gen._bind(cu.renderer, BATCH=ENGINEERING_BATCH, NAMESPACE=ENGINEERING_NAMESPACE):
        for n, b in CELLS:
            chosen, seen, draws = select_cell(_proposals(design, ENGINEERING_KEY, n, b), exhaust=True)
            coverage[cell_name(n, b)] = {'probes': sum(seen.values()), 'geometric_counts': seen, 'draws_to_quota': draws}
            row, scene = chosen['both'][0]
            from v4_1_batch import streams_for
            for s in SIDES:
                _, labels, _ = render_control_camera(design, scene, s, (0., *TIMES, 120.), streams=streams_for(row, s))
                require(_side_from_labels(labels, slice(1, -1)) == row['observation_sides'][s], 'Probe render label mismatch')
    return coverage


def preflight():
    require(sys.executable == PY, 'Use shuangxing')
    sources, registration = _inputs('engineering_preflight', experiment=None, preflight=None)
    with TemporaryDirectory(prefix='v4-uf-strata-preflight-') as d:
        snapshot = Path(d) / 'snapshot'
        cu._snapshot(snapshot, sources, registration)
        catalog, smoke = (subprocess.run(_command(snapshot, mode), check=True, timeout=60, text=True,
                                        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout for mode in ('catalog', 'smoke'))
    print(catalog + smoke, end='', flush=True)
    require(f'known_families={KNOWN} generated=0' in catalog, 'Catalog probe did not show expected replay')
    prefix = 'UF_GEOMETRY_PROBE '
    lines = [line[len(prefix):] for line in smoke.splitlines() if line.startswith(prefix)]
    require(len(lines) == 1, 'Missing engineering geometry note')
    return json.loads(lines[0])


def _check_receipt(receipt, batch_id, known):
    original = prior.prior
    # Only the receipt-size check uses this binding; historical catalog replay never does.
    with gen._bind(original, SLOTS=SLOTS):
        prior._check_receipt(receipt, batch_id, known)
    require(receipt['observation_strata_QA'] == {
        'by_cell': {cell_name(n, b): QUOTAS for n, b in CELLS}, 'A_and_B_only_kept_separate': True,
        'arm_order_balanced_within_each_group': True, 'matching_rendered_camera_label_files': 2*len(SLOTS)},
        'Geometry QA coverage differs')


def generate(experiment, preflight_receipt):
    with _scope():
        receipt = gen.generate(experiment, preflight_receipt)
    _check_receipt(receipt, ID, KNOWN)
    return receipt


if __name__ == '__main__':
    os.umask(0o077)
    require(len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in prior.prior.MODES
            and Path(__file__).resolve() == cu.FROZEN / APP, 'Use the isolated generator')
    mode = sys.argv[2]
    if mode == 'smoke':
        require(not any(p.exists() for p in (PREV_META, prior.M_META, prior.prior.FACTORIAL_META,
                    prior.prior.factorial.PREV_META, prior.prior.factorial.prev.PILOT_META)), 'Smoke received old lineage')
    with _scope(), gen._bind(cu.renderer, _plan=_plan, _verify=_verify):
        gen._worker(mode)
        if mode == 'smoke':
            import design

            print('UF_GEOMETRY_PROBE', json.dumps(_engineering_probe(design), sort_keys=True), flush=True)
