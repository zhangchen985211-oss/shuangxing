"""Lock and render the expanded C/L-only synthetic development batch."""

from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import audit_v4_fresh_dev_catalog_20261123 as catalog_audit
import audit_v4_loo_expanded_catalog_20261123 as expanded_audit


ROOT = Path(__file__).resolve().parents[1]
BATCH = '20261124_v4_fresh_dev_cl_v1'
SCREEN = 'shuangxing_v4_fresh_dev_batch_cl_20261124'
NAMESPACE = 'shuangxing/v4/fresh-dev/cl/v1'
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
PROTOCOL = Path('docs/审查附件/v4留轨迹短名单扩大开发验证规格_v0.2.md')
PREFLIGHT_SHA = '72e4043219f4377621643fd93676bef630f4e86e1af619e241e81b7bc0934fd4'
AUDIT_SHA = 'b7153193473fcb14e5ed4e762bf8952c27a7c1770a2a1b2a0a2bf63f6d5889df'
AUDIT_MODULE = 'scripts/audit_v4_loo_expanded_catalog_20261123.py'
FIRST_AUDIT_MODULE = 'scripts/audit_v4_fresh_dev_catalog_20261123.py'
FIRST_APP = 'scripts/run_v4_fresh_dev_batch_20261123.py'
APP = 'scripts/run_v4_fresh_dev_batch_cl_20261124.py'
WRAPPER = 'scripts/run_v4_fresh_dev_batch_cl_screen_20261124.sh'
FIRST_DATA = ROOT / 'data/v4_fresh_dev/20261123_v4_fresh_dev_v1'
FIRST_RUN = ROOT / 'runs/20261123_v4_fresh_dev_v1'
FIRST_PREFLIGHT_SHA = 'aad93d4d3a0614e8a7348269817faf81ac0353fae3625d85b225d10db36422a0'
FIRST_REG_SHA = '30b690ff4f64729b6115cd95abf30457e21500a2730b3f0b7adc6fd361abde79'
FIRST_RECEIPT_SHA = '1bbfcdf0106fb6b0998f2bac27ab377a57677dc1df398e305aaa0df5e37ce63c'
FIRST_AUDIT_SHA = '98c1fb5c14e8f7f202efa808838f05b7ae81ff946086cbe5b04a2e04bea5404b'
PREVIOUS = Path('/previous_provenance')
FROZEN, STAGE, PROVENANCE = map(Path, ('/frozen', '/stage', '/provenance'))
require = catalog_audit.require


def contract():
    return {'batch_id': BATCH, 'scope': 'synthetic_control_development_only', 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS], 'times_s': list(TIMES),
            'first_arms_in_slot_order': ['C' if i % 2 == 0 else 'L' for _, i, _ in SLOTS],
            'seed_derivation': 'HMAC-SHA256 from one new 32-byte key; family domains keyed by (n,index)',
            'family_stream_domains': list(DOMAINS), 'batch_stream_domain': 'opaque_ids', 'no_replacement': True,
            'orbit_thresholds': {'position_m': POSITION_M, 'velocity_m_s': VELOCITY_M_S},
            'payload_limit_bytes': LIMIT_PAYLOAD, 'worker_address_space_bytes': LIMIT_AS,
            'worker_file_size_bytes': LIMIT_FILE, 'numeric_threads': 1, **FLAGS}


def _bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _sha(path):
    with path.open('rb') as f:
        return hashlib_file(f)


def hashlib_file(f):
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


def _seed(key, domain, *slot):
    require(type(key) is bytes and len(key) == 32, 'Invalid development key length')
    return int.from_bytes(hmac.digest(key, _bytes([NAMESPACE, BATCH, domain, *slot]), 'sha256'), 'big')


def _job(design, key, slot, sid):
    import numpy as np
    import v4_1_batch as batch
    from v4_1_g1_sampling import draw_elements

    n, index, baseline = slot
    seeds = {domain: _seed(key, domain, n, index) for domain in DOMAINS}
    c = design.c
    reference, targets = draw_elements(n, seeds['base'], c.RE)
    scene = {'reference': reference, 'targets': targets}
    design.set_observers(scene, baseline, 'transverse')
    scene.update(sun=c.AU * c.unit(c.rtn(reference, 0) @ np.array([.5, -1., .2])), radius_m=np.full(n, .5),
                 geometric_albedo=np.full(n, .2), irradiance=400., background_rate=20.)
    observers = {s: batch.state(design, scene['cameras'][s]) for s in SIDES}
    require(abs(np.linalg.norm(np.asarray(observers['A'][:3]) - observers['B'][:3]) - 1000 * baseline) < 1e-4,
            'Initial observer baseline differs from its declared stratum')
    row = {'n': n, 'index': index, 'baseline_km': baseline, 'opaque_id': sid, 'seeds': seeds,
           'reference_state': batch.state(design, reference), 'observer_states': observers,
           'target_states': [batch.state(design, target) for target in targets]}
    return row, scene


def _check_plan(known, rows, id_seed):
    import numpy as np
    from v4_1_batch import states
    from v4_1_g1_sampling import verify_separate_streams

    require(tuple((r['n'], r['index'], r['baseline_km']) for r in rows) == SLOTS, 'Fixed stratum roster changed')
    ids = {r['opaque_id'] for r in rows}
    require(len(ids) == len(SLOTS) and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in ids)
            and ids.isdisjoint(known.reserved_ids), 'Opaque ID conflict')
    require(all(r['seeds'].keys() == set(DOMAINS) for r in rows), 'Missing seed domain')
    seeds = (id_seed, *(r['seeds'][k] for r in rows for k in DOMAINS))
    verify_separate_streams(seeds, known.seeds)
    old, new = [states(r) for r in known.rows], [states(r) for r in rows]
    require(all(len(a) == r['n'] + 3 for a, r in zip(new, rows, strict=True)), 'Missing track state')
    tracks = 0
    for i, a in enumerate(new):
        for b in (*old, *new[:i]):
            delta = a[:, None] - b[None, :]
            pos, vel = np.linalg.norm(delta[..., :3], axis=-1), np.linalg.norm(delta[..., 3:], axis=-1)
            require(not np.any((pos <= POSITION_M) & (vel <= VELOCITY_M_S)), 'Orbit conflict; no replacement')
            tracks += pos.size
    return {'known_families': len(old), 'new_families': len(rows), 'archive_family_pairs': len(old) * len(rows),
            'within_batch_family_pairs': len(rows) * (len(rows) - 1) // 2, 'track_pairs': tracks,
            'new_effective_streams': len(seeds), 'reserved_stream_entries': len(known.seeds),
            'recorded_id_conflicts': 0, 'stream_conflicts': 0, 'orbit_conflicts': 0, 'no_replacement': True}


def _plan(design, known, key):
    import v4_1_batch as batch

    require(key != SMOKE_KEY and int.from_bytes(key, 'big') not in known.forbidden_root_values, 'Development key is reserved')
    id_seed = _seed(key, 'opaque_ids')
    available = [sid for i in range(10000) if (sid := f'S{i:04d}') not in known.reserved_ids]
    ids = batch.rng(id_seed).choice(len(available), len(SLOTS), replace=False, shuffle=True)
    jobs = [_job(design, key, slot, available[i]) for slot, i in zip(SLOTS, ids, strict=True)]
    rows = [row for row, _ in jobs]
    result = _check_plan(known, rows, id_seed)
    return jobs, {'namespace': NAMESPACE, 'batch_id': BATCH, 'coordinates': batch.COORDINATES,
                  'opaque_id_seed': id_seed, 'rows': rows, 'checks': result}


def _known_catalog(design):
    expected = json.loads(catalog_audit.pinned(FROZEN / 'expanded_catalog_preflight.json', PREFLIGHT_SHA))
    require(expected['audit_source_sha256'] == AUDIT_SHA
            and expected['status'] == expanded_audit.STATUS,
            'Expanded exclusion catalog commitment differs')
    catalog, checks = expanded_audit._catalog()
    require(checks == expected['first_development_dedup_replay']
            and len(catalog.rows) == expected['known_exclusion_families'] == 124
            and len(catalog.reserved_ids) == expected['reserved_id_entries']
            and len(catalog.seeds) == expected['reserved_stream_entries']
            and expected['source_commitments'] == {
                'first_catalog_preflight_sha256': FIRST_PREFLIGHT_SHA,
                'first_development_registration_sha256': FIRST_REG_SHA,
                'first_development_generation_receipt_sha256': FIRST_RECEIPT_SHA},
            'Expanded known lineage replay differs')
    require(all(os.statvfs(path).f_flag & os.ST_RDONLY for path in (PROVENANCE, PREVIOUS))
            and all(not Path(path).exists() for path in
                    ('/previous_provenance/root_key.bin', '/provenance/root_key.bin',
                     '/private_truth', '/solver', '/input', '/payload')),
            'Catalog inputs include unexpected data or writable metadata')
    return catalog


def _render_one(design, job, payload, times):
    import numpy as np
    from v4_1_batch import rng, streams_for
    from v4_1_g1_entry import _camera_doc, _write_anonymous, _write_private
    from v4_1_g1_entry_qa import check_fixture_scene
    from v4_1_g1_rendering import render_control_camera

    row, scene = job
    sid = row['opaque_id']
    public_root, truth_root = payload / 'anonymous_stage', payload / 'private_truth'
    camera, times = _camera_doc(design), np.asarray(times, dtype=np.float64)
    offsets, weights = design.c.gaussian_nodes(design.c.default_camera(), 5)
    streams = {s: streams_for(row, s) for s in SIDES}
    rendered = {s: render_control_camera(design, scene, s, times, streams=streams[s]) for s in SIDES}
    truth = _write_private(truth_root / sid, rendered)
    public = _write_anonymous(public_root / sid / 'algorithm_input', rendered, times, camera)
    frames = check_fixture_scene(public_root, truth_root / sid, sid, {'private': truth, 'anonymous': public},
                                 times=times, camera_doc=camera, offsets=offsets, weights=weights,
                                 proposal={'n': row['n'], 'targets': row['target_states'], 'observers': row['observer_states']},
                                 local_ids={s: rng(streams[s].local_id).permutation(row['n']).astype(np.int32) + off
                                            for s, off in zip(SIDES, (101, 201), strict=True)},
                                 frame_hashes={s: rendered[s][2]['frame_sha256_le_uint16'] for s in SIDES})
    files = {f'private_truth/{sid}/{name}': v for name, v in truth.items()} | {
        f'anonymous_stage/{sid}/algorithm_input/{name}': v for name, v in public.items()}
    # Descriptive QA only: no visibility, difficulty, or detection filter.
    visible = {s: rendered[s][1]['visible_geometry'].sum(axis=0).tolist() for s in SIDES}
    return frames, files, visible


def _payload(root):
    for p in (root, root / 'private_truth', root / 'anonymous_stage'):
        p.mkdir(mode=0o700)


def _public_roster(rows):
    return [{name: row[name] for name in ('opaque_id', 'n', 'index', 'baseline_km')} for row in rows]


def _generate(design, known, registration_sha):
    require(STAGE.is_dir() and not any(STAGE.iterdir()) and not os.statvfs(STAGE).f_flag & os.ST_RDONLY,
            'Development attempt is not a new writable stage')
    start = time.monotonic()
    private = STAGE / 'private'
    private.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    key_sha = _create(private / 'root_key.bin', key)
    jobs, lineage = _plan(design, known, key)
    lineage_sha = _record(private / 'lineage.json', lineage)
    print(f"Dedup passed before render: {lineage['checks']['known_families']} known, {len(jobs)} fixed new families", flush=True)
    payload = STAGE / 'payload'
    _payload(payload)
    files, visible, frames, payload_bytes = {}, {}, 0, 0
    for i, job in enumerate(jobs, 1):
        require(shutil.disk_usage(STAGE).free >= LIMIT_PAYLOAD, 'Development disk guard failed')
        checked, leaves, visibility = _render_one(design, job, payload, TIMES)
        files.update(leaves)
        visible[job[0]['opaque_id']] = visibility
        frames += checked
        payload_bytes += sum((payload / name).stat().st_size for name in leaves)
        require(payload_bytes <= LIMIT_PAYLOAD, 'Development payload exceeded budget')
        print(f'{i}/{len(jobs)} development families wrote and passed read-back QA', flush=True)
    public = {k: h for k, h in files.items() if k.startswith('anonymous_stage/')}
    public_sha = _record(STAGE / 'anonymous_manifest.json', public)
    _record(STAGE / 'public_roster.json', _public_roster(lineage['rows']))
    _record(private / 'generation_qa.json', {'registration_sha256': registration_sha, 'frames': frames,
             'lineage_sha256': lineage_sha, 'key_sha256': key_sha, 'anonymous_manifest_sha256': public_sha,
             'payload_files': files, 'payload_bytes': payload_bytes, 'visible_frames_by_track': visible,
             'generation_wall_s': round(time.monotonic() - start, 3), **FLAGS})


def _verify(design, known, registration_sha):
    from v4_1_g1_entry import _check_staging
    from v4_candidate_artifacts import load

    require(os.statvfs(STAGE).f_flag & os.ST_RDONLY, 'Verification requires a read-only new stage')
    dev, payload = STAGE / 'private', STAGE / 'payload'
    for p in (STAGE, *STAGE.rglob('*')):
        st = p.lstat()
        require((stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1))
                and st.st_mode & 0o077 == 0, 'Development stage contains a non-private or linked entry')
    require({p.name for p in STAGE.iterdir()} == {'private', 'payload', 'anonymous_manifest.json', 'public_roster.json'} and
            {p.name for p in dev.iterdir()} == {'root_key.bin', 'lineage.json', 'generation_qa.json'}, 'Unexpected development stage')
    qa = load(dev / 'generation_qa.json')
    jobs, lineage = _plan(design, known, (dev / 'root_key.bin').read_bytes())
    roster = [row['opaque_id'] for row, _ in jobs]
    require(load(STAGE / 'public_roster.json') == _public_roster(lineage['rows']),
            'Public roster disagrees with replayed generation')
    files, public = qa['payload_files'], load(STAGE / 'anonymous_manifest.json')
    require(qa['frames'] == 2 * len(TIMES) * len(SLOTS) and qa['registration_sha256'] == registration_sha
            and qa['key_sha256'] == _sha(dev / 'root_key.bin') and all(qa[k] is False for k in FLAGS)
            and qa['lineage_sha256'] == _sha(dev / 'lineage.json') == sha256(_bytes(lineage)).hexdigest()
            and qa['anonymous_manifest_sha256'] == _sha(STAGE / 'anonymous_manifest.json'), 'Lineage or QA commitment differs')
    require(public == {f'anonymous_stage/{sid}/algorithm_input/{name}': files[f'anonymous_stage/{sid}/algorithm_input/{name}']
                       for sid in roster for name in ('A.npz', 'B.npz', 'camera.json')} and
            set(files) == set(public) | {f'private_truth/{sid}/{s}_truth.npz' for sid in roster for s in SIDES},
            'Unexpected payload allowlist')
    _check_staging(payload, roster, files)
    require(qa['payload_bytes'] == sum((payload / k).stat().st_size for k in files) <= LIMIT_PAYLOAD, 'Payload budget mismatch')
    return {'status': STATUS, 'batch_id': BATCH, 'role': 'dev_only_control', 'families': len(SLOTS), 'frames': qa['frames'],
            'frames_each_camera_per_family': len(TIMES), 'camera_sequences': 2 * len(SLOTS),
            'families_per_n_baseline_km': {
                str(n): {str(b): sum(slot[0] == n and slot[2] == b for slot in SLOTS)
                         for b in (0.3, 3.0)} for n in (6, 8)},
            'payload_bytes': qa['payload_bytes'], 'public_files': len(public), 'private_truth_files': len(files) - len(public),
            'generation_wall_s': qa['generation_wall_s'], 'registration_sha256': registration_sha,
            'lineage_sha256': qa['lineage_sha256'], 'generation_qa_sha256': _sha(dev / 'generation_qa.json'),
            'anonymous_manifest_sha256': qa['anonymous_manifest_sha256'],
            'public_roster_sha256': _sha(STAGE / 'public_roster.json'), 'dedup': lineage['checks'],
            'formal_payload_scores_or_key_mounted': False, 'unknown_history_excluded': False, **FLAGS}


def _worker(mode):
    import design
    import numpy as np
    from threadpoolctl import threadpool_info
    from v4_1_g1_rendering import CONTROL_TIMES
    from v4_candidate_artifacts import load

    require(os.statvfs(FROZEN).f_flag & os.ST_RDONLY and not Path('/home/DATA').exists()
            and all(not Path(p).exists() for p in ('/payload', '/input', '/solver', '/frozen/legacy/data')),
            'Worker isolation differs')
    require(resource.getrlimit(resource.RLIMIT_AS) == (LIMIT_AS, LIMIT_AS)
            and resource.getrlimit(resource.RLIMIT_FSIZE) == (LIMIT_FILE, LIMIT_FILE)
            and {p['num_threads'] for p in threadpool_info()} == {1} and TIMES == CONTROL_TIMES,
            'Worker limits or full-control schedule differ')
    reg_path = FROZEN / 'fresh_registration.json'
    reg = load(reg_path)
    require(reg['contract'] == contract() and reg['numpy'] == np.__version__, 'Development registration differs')
    for name, expected in reg['frozen_sha256'].items():
        catalog_audit.pinned(FROZEN / name, expected)
    if mode == 'smoke':
        require(not PROVENANCE.exists() and not PREVIOUS.exists() and not STAGE.exists(),
                'Smoke may not mount batch data or lineage')
        with TemporaryDirectory(prefix='dev-smoke-', dir='/tmp') as temp:
            payload = Path(temp) / 'payload'
            _payload(payload)
            for slot, sid in zip((SLOTS[0], SLOTS[-1]), ('S0001', 'S0002'), strict=True):
                frames, _, _ = _render_one(design, _job(design, SMOKE_KEY, slot, sid), payload, (0., 44., 60., 76.))
                require(frames == 8, 'Smoke read-back frame count differs')
        print('ISOLATED_SYNTHETIC_SMOKE_OK: 2 families, 16 camera frames, no persisted data', flush=True)
    else:
        require(PREVIOUS.is_dir() and {p.name for p in PREVIOUS.iterdir()} == {'generation_qa.json', 'lineage.json'},
                'Expanded previous provenance mount differs')
        for name, expected in reg['previous_provenance_sha256'].items():
            catalog_audit.pinned(PREVIOUS / name, expected)
        known = _known_catalog(design)
        if mode == 'catalog':
            require(not STAGE.exists(), 'Catalog preflight cannot mount the new stage')
            print('C_L_READ_ONLY_CATALOG_VERIFIED: 124 known families; new samples=0', flush=True)
        elif mode == 'generate':
            _generate(design, known, _sha(reg_path))
        elif mode == 'verify':
            sys.stdout.buffer.write(_bytes(_verify(design, known, _sha(reg_path))))


def _command(snapshot, mode, stage=None):
    cmd = ['/usr/bin/bwrap', '--die-with-parent', '--unshare-all', '--unshare-user', '--cap-drop', 'ALL', '--clearenv']
    for p in ('/usr', '/lib', '/lib64'):
        cmd += ['--ro-bind', p, p]
    cmd += ['--ro-bind', str(Path(sys.prefix).resolve()), '/runtime', '--ro-bind', str(snapshot), '/frozen']
    if stage is not None:
        cmd += ['--bind' if mode == 'generate' else '--ro-bind', str(stage), str(STAGE)]
    if mode != 'smoke':
        cmd += ['--dir', str(PROVENANCE), '--dir', str(PREVIOUS)]
        for name in catalog_audit.PRIVATE_FILES:
            path = ROOT / catalog_audit.SEALED_ROOT / 'bundle/private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                    'Invalid allowlisted provenance file')
            cmd += ['--ro-bind', str(path), str(PROVENANCE / name)]
        for name in ('generation_qa.json', 'lineage.json'):
            path = FIRST_DATA / 'private' / name
            require(path.is_file() and path.resolve() == path and path.stat().st_nlink == 1
                    and path.stat().st_mode & 0o077 == 0, 'Invalid previous provenance file')
            cmd += ['--ro-bind', str(path), str(PREVIOUS / name)]
    cmd += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--remount-ro', '/', '--chdir', '/tmp']
    env = {**catalog_audit.THREADS, 'PYTHONPATH': '/frozen/scripts:/frozen/package:/frozen/legacy/src',
           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    for k, v in env.items():
        cmd += ['--setenv', k, v]
    return cmd + ['/usr/bin/prlimit', f'--as={LIMIT_AS}:{LIMIT_AS}', f'--fsize={LIMIT_FILE}:{LIMIT_FILE}', '--',
                  '/runtime/bin/python', '-B', f'/frozen/{APP}', '--worker', mode]


def _inputs(screen):
    from importlib.metadata import version

    official = ROOT / catalog_audit.SEALED_ROOT
    reg = catalog_audit.pinned(ROOT / catalog_audit.REG_PATH, catalog_audit.REG_SHA)
    upstream = json.loads(reg)
    receipt = catalog_audit.pinned(ROOT / catalog_audit.RECEIPT_PATH, catalog_audit.RECEIPT_SHA)
    first_reg = catalog_audit.pinned(FIRST_RUN / 'registration.json', FIRST_REG_SHA)
    first_receipt = catalog_audit.pinned(FIRST_RUN / 'generation_receipt.json', FIRST_RECEIPT_SHA)
    require(json.loads(first_reg)['contract']['batch_id'] == '20261123_v4_fresh_dev_v1'
            and json.loads(first_receipt)['families'] == 12
            and json.loads(first_receipt)['frames'] == 1464,
            'Previous development batch is not the registered 12-family source')
    first_registration = json.loads(first_reg)
    sources = {name: catalog_audit.pinned(official / 'snapshot' / name, exp)
               for name, exp in upstream['worker_snapshot_sha256'].items() if name != 'scripts/v4_1_batch_worker.py'}
    sources.update({'registration.json': reg, 'sealed_public_receipt.json': receipt,
                    'catalog_preflight.json': catalog_audit.pinned(ROOT / catalog_audit.OUTPUT, FIRST_PREFLIGHT_SHA),
                    'expanded_catalog_preflight.json': catalog_audit.pinned(ROOT / expanded_audit.OUTPUT, PREFLIGHT_SHA),
                    AUDIT_MODULE: catalog_audit.pinned(ROOT / AUDIT_MODULE, AUDIT_SHA),
                    FIRST_AUDIT_MODULE: catalog_audit.pinned(ROOT / FIRST_AUDIT_MODULE, FIRST_AUDIT_SHA),
                    FIRST_APP: catalog_audit.pinned(ROOT / FIRST_APP, first_registration['frozen_sha256'][FIRST_APP]),
                    'previous_registration.json': first_reg, 'previous_receipt.json': first_receipt,
                    APP: (ROOT / APP).read_bytes(),
                    WRAPPER: (ROOT / WRAPPER).read_bytes(), 'protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes()})
    import run_v4_fresh_dev_cl_20261124 as experiment

    registration = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
                    'frozen_sha256': {name: sha256(data).hexdigest() for name, data in sources.items()},
                    'previous_provenance_sha256': {name: _sha(FIRST_DATA / 'private' / name)
                                                   for name in ('generation_qa.json', 'lineage.json')},
                    'experiment_source_sha256': experiment._source_hashes(),
                    'experiment_arms': experiment.cl.arm_configurations(),
                    'experiment_jobs': experiment._jobs(),
                    'experiment_scoring': experiment.cl.configuration(),
                    'experiment_runtime': experiment._runtime(),
                    'previous_batch_registration_sha256': FIRST_REG_SHA,
                    'previous_batch_receipt_sha256': FIRST_RECEIPT_SHA,
                    'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
                    'worker_timeouts_s': {'smoke': 45, 'generation': 600, 'read_only_verifier': 120}}
    return sources, registration


def _snapshot(path, sources, registration):
    path.mkdir(mode=0o700)
    for name, data in sources.items():
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _create(file, data)
    _create(path / 'fresh_registration.json', _bytes(registration))


def _preflight():
    require(sys.executable == catalog_audit.PYTHON, 'Use the shuangxing environment')
    sources, registration = _inputs(os.environ.get('STY', 'engineering_preflight'))
    with TemporaryDirectory(prefix='v4-cl-generation-preflight-') as temp:
        snapshot = Path(temp) / 'snapshot'
        _snapshot(snapshot, sources, registration)
        subprocess.run(_command(snapshot, 'catalog'), check=True, timeout=45, stdin=subprocess.DEVNULL)
        subprocess.run(_command(snapshot, 'smoke'), check=True, timeout=45, stdin=subprocess.DEVNULL)
    print('C_L_GENERATION_PREFLIGHT_PASSED: catalog and artificial rendering verified', flush=True)


def _launch():
    screen = os.environ.get('STY', '')
    require(screen.partition('.')[2] == SCREEN and sys.executable == catalog_audit.PYTHON,
            'Use the dedicated screen and the shuangxing environment')
    run = ROOT / 'runs' / BATCH
    dest = ROOT / 'data/v4_fresh_dev' / BATCH
    stage = dest.with_name(f'.{BATCH}.incomplete')
    require(not any(os.path.lexists(path) for path in (run, dest, stage)),
            'Expanded development output already exists')
    require(shutil.disk_usage(ROOT).free >= 2 * LIMIT_PAYLOAD, 'Insufficient development stage space')
    sources, registration = _inputs(screen)
    import run_v4_fresh_dev_cl_20261124 as experiment
    registration['engineering_preflight_sha256'] = experiment._preflight_evidence(
        registration['experiment_source_sha256'])
    run.mkdir(mode=0o700)
    reg_file = run / 'registration.json'
    locked = _record(reg_file, registration)
    _create(run / 'protocol_snapshot.md', sources['protocol_snapshot.md'])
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
        require(result['status'] == STATUS and result['registration_sha256'] == _sha(reg_file) == locked
                and result['families'] == 32 and result['frames'] == 3904 and result['dedup']['known_families'] == 124
                and all(result[k] is False for k in FLAGS), 'Development receipt differs')
        phase = 'commit_development_batch'
        require(not os.path.lexists(dest), 'Development destination already exists')
        stage.rename(dest)
        _record(run / 'generation_receipt.json', {**result, 'screen': screen, 'data_path': dest.relative_to(ROOT).as_posix(),
                'anonymous_root': (dest / 'payload/anonymous_stage').relative_to(ROOT).as_posix()})
    except Exception:
        _record(run / 'stopped.json', {'status': 'FRESH_DEV_NOT_COMMITTED', 'phase': phase,
                'registration_sha256': locked, 'stage_retained': stage.is_dir(), 'destination_present': dest.is_dir(), **FLAGS})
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
