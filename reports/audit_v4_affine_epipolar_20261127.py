"""Artificial and anonymous-public gates; no historical scores or labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import resource
import statistics
import sys
import time

# Reuse the already audited checks for the source/staged manifest, worker snapshot,
# runtime, test hash only, and creation/verification of write-once receipts.
import audit_v4_motion_direction_20261127 as frozen

ROOT = frozen.ROOT
GATE_DIR = ROOT / 'runs/20261127_v4_affine_epipolar_gate_v1'
SOURCES = (
    'docs/审查附件/v4逐帧仿射极线匿名排序门规格_v1.0_20261127.md',
    'reports/v4_affine_epipolar_gate_20261127.py',
    'reports/audit_v4_affine_epipolar_20261127.py',
    'reports/test_v4_affine_epipolar_20261127.py',
    'reports/audit_v4_motion_direction_20261127.py',
)
FORMAL, FORMAL_SHA, CAP_BYTES = frozen.FORMAL, frozen.FORMAL_SHA, frozen.CAP_BYTES
require, digest = frozen.require, frozen.digest
SCENE_CAP_S = 2.
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')


def source_hashes():
    return {rel: digest(ROOT / rel) for rel in SOURCES}


def _number(value):
    return float(value) if math.isfinite(value) else None


def _project(xyz):
    import numpy as np
    require(np.all(xyz[..., 2] > 0.), 'Invalid synthetic cheirality')
    return xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)


def _measure(xyz, sigma, seed):
    import numpy as np
    from v4_affine_epipolar_gate_20261127 import chart

    def basis(rays):
        axes = np.eye(3)[np.argmin(np.abs(rays), axis=-1)]
        first = axes - np.sum(axes * rays, axis=-1, keepdims=True) * rays
        first /= np.linalg.norm(first, axis=-1, keepdims=True)
        return np.stack((first, np.cross(rays, first)), axis=-1)

    rays = _project(xyz)
    if seed is not None:
        rng = np.random.default_rng(seed)
        rays = _project(rays + (basis(rays) @ rng.normal(0., sigma, (*rays.shape[:-1], 2, 1)))[..., 0])
    cov = np.broadcast_to(np.eye(2) * sigma**2, (*rays.shape[:-1], 2, 2))
    return chart(rays, basis(rays), cov)


def _pinhole_fixture(n, seed, kind='lateral'):
    """Nonlinear target motion. Only lateral baseline + roll for the positive fixture."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from v4_affine_epipolar_gate_20261127 import TIMES

    rng = np.random.default_rng(seed)
    if kind == 'broad_depth':
        position = np.column_stack((rng.uniform(-8., 8., n), rng.uniform(-7., 7., n), rng.uniform(35., 150., n)))
        position[:2, 2] = (35., 150.)
    else:
        position = np.column_stack((rng.uniform(-1.5, 1.5, n), rng.uniform(-1.1, 1.1, n), rng.uniform(35., 65., n)))
        position[:2] = ((-1.0, 0., 50.), (1.0, 0., 52.))
    s = (np.array(TIMES) - 60.) / 16.
    first = rng.normal(0., .09, (n, 3))
    second = rng.normal(0., .08, (n, 3))
    first[:2, 1] = second[:2, 1] = 0.
    a = position[None, ...] + s[:, None, None] * first + s[:, None, None]**2 * second
    k = np.arange(len(s))
    if kind == 'broad_depth':
        centers = np.broadcast_to([12., 2., 9.], (len(k), 3))
        rv = np.column_stack((.24 * np.sin(.51*k), .30 * np.cos(.37*k), .17 * np.sin(.23*k)))
    else:
        # The three anchor frames see the same geometry, with two distinct rays
        # in the same epipolar plane. Lateral drift rotates the plane relation
        # at *other* times, while the epipoles stay at infinity within each frame.
        pulse = np.sin(np.pi * k / 8.)**2
        pulse[[0, 8, 16]] = 0.
        centers = np.column_stack((np.full(len(k), 5.), 1.7*pulse, np.zeros(len(k))))
        rv = np.column_stack((np.zeros(len(k)), np.zeros(len(k)), .21*pulse))
    rotations = Rotation.from_rotvec(rv).as_matrix()
    truth = np.roll(np.arange(n), 2)
    b = ((a - centers[:, None, :]) @ rotations.transpose(0, 2, 1))[:, np.argsort(truth)]
    return a, b, tuple(truth.tolist()), centers, rotations


def _pinhole_witness(a, b, maps, centers, rotations):
    """Evaluate known fixture poses, withheld from the candidate scorer."""
    import numpy as np
    a, b = _project(a), _project(b)
    anchor = (0, 8, 16)
    out = {}
    for label, mapping in maps.items():
        peak = 0.
        anchor_peak = 0.
        anchor_min_depth = math.inf
        for k, (center, rot) in enumerate(zip(centers, rotations, strict=True)):
            c = center / np.linalg.norm(center)
            a_basis, b_basis = a[k], b[k, list(mapping)] @ rot
            residual = float(np.max(np.abs(np.sum(b_basis * np.cross(c, a_basis), axis=1))))
            peak = max(peak, residual)
            if k in anchor:
                anchor_peak = max(anchor_peak, residual)
                for ra, rb in zip(a_basis, b_basis, strict=True):
                    depths, *_ = np.linalg.lstsq(np.column_stack((ra, -rb)), center, rcond=None)
                    anchor_min_depth = min(anchor_min_depth, float(np.min(depths)))
        out[label] = {'max_abs_epipolar_at_anchors': anchor_peak, 'min_depth_at_anchors': anchor_min_depth,
                      'max_abs_epipolar_all_17': peak}
    return out


def _score_fixture(a, b, sigma, noise_seed=None):
    from v4_affine_epipolar_gate_20261127 import costs
    return costs(*_measure(a, sigma, noise_seed), *_measure(b, sigma, None if noise_seed is None else noise_seed + 1))


def _score_for(result, mapping):
    import numpy as np
    [index] = np.flatnonzero(np.all(result.maps == mapping, axis=1))
    return float(result.score[index])


def _positive(n, seed):
    import numpy as np
    from v4_affine_epipolar_gate_20261127 import FIT_CEILING, TIE
    a, b, true, centers, rotations = _pinhole_fixture(n, seed)
    swap = (true[1], true[0], *true[2:])
    checks = _pinhole_witness(a, b, {'true': true, 'swap': swap}, centers, rotations)
    witnesses_pass = (all(x['max_abs_epipolar_at_anchors'] < 1.e-12 and x['min_depth_at_anchors'] > 0.
                          for x in checks.values())
                      and checks['true']['max_abs_epipolar_all_17'] < 1.e-12
                      and checks['swap']['max_abs_epipolar_all_17'] > 1.e-5)
    rows = []
    for noise_seed in (None, seed + 71):
        result = _score_fixture(a, b, 2.e-5, noise_seed)
        t, w = _score_for(result, true), _score_for(result, swap)
        margin = float(np.partition(result.score, 1)[1] - t) if math.isfinite(t) else -math.inf
        rows.append({'noise_seed': noise_seed, 'n': n, 'mapping_count': len(result.maps),
                     'truth_score': _number(t), 'swap_score': _number(w), 'runner_up_margin': _number(margin),
                     'truth_rank': int(np.count_nonzero(result.score < t - TIE) + 1),
                     'support_status': result.summary()['state'],
                     'passed': bool(witnesses_pass and t <= FIT_CEILING < w and margin > TIE)})
    return {'preset_3d_fixture_only': checks, 'rows': rows}


def _exact_affine_control(*, planar=False):
    import numpy as np
    from v4_affine_epipolar_gate_20261127 import FIT_CEILING, TIE, TIMES, costs
    p = np.array([[-1., .2, .4], [1., .2, .4], [.2, -1.1, .7],
                  [.1, .8, -.9], [-.25, .3, 1.3], [.51, 1.2, .1]])
    if planar:
        p[:, 2] = 0.
    out_a, out_b = [], []
    for k in range(len(TIMES)):
        ma = np.array([[1. + .05*np.sin(k), 0., 0.], [.16, 1. + .04*np.cos(k), 0.]])
        # The row spaces of both cameras contain y; tracks 0 and 1 share y.
        mb = np.array([[.91, .28*np.sin(.2*k), -.16], [0., .87, 0.]])
        out_a.append(.04*p @ ma.T + [.0001*k, -.0002*k])
        out_b.append(.04*p @ mb.T + [-.0003*k, .00015*k])
    cov = np.broadcast_to(np.eye(2)*1.e-7, (len(TIMES), len(p), 2, 2))
    result = costs(out_a, cov, out_b, cov)
    true = _score_for(result, tuple(range(len(p))))
    swap = _score_for(result, (1, 0, 2, 3, 4, 5))
    return {'n': len(p), 'truth_score': _number(true), 'swap_score': _number(swap), 'common_2d_frames': result.frames_with_2d_spread,
            'passed': bool(not math.isfinite(true) if planar else max(true, swap) <= FIT_CEILING and abs(true-swap) <= TIE)}


def artificial_gate():
    from v4_affine_epipolar_gate_20261127 import FIT_CEILING
    positive = [_positive(6, 202611276), _positive(8, 202611278)]
    ambiguity = _exact_affine_control()
    planar = _exact_affine_control(planar=True)
    a, b, true, _, _ = _pinhole_fixture(8, 202611279, kind='broad_depth')
    stress = _score_for(_score_fixture(a, b, 2.e-5, 202611319), true)
    # Only the true mapping is required to be rejected, not every false mapping.
    pressure = {'truth_score': _number(stress), 'passed': bool(stress > FIT_CEILING)}

    a, b, _, _, _ = _pinhole_fixture(8, 202611278)
    # Time the core plus candidate summary with prepared artificial measurements.
    from v4_affine_epipolar_gate_20261127 import costs
    inputs = (*_measure(a, 2.e-5, 202611349), *_measure(b, 2.e-5, 202611350))
    resources = []
    for repeat in range(1, 4):
        start = time.monotonic()
        result = costs(*inputs)
        summary = result.summary()
        resources.append({'repeat': repeat, 'wall_s': time.monotonic()-start,
                          'mappings': len(result.maps), 'supported': summary['maps_supported']})
    numerical_passed = (all(row['passed'] for case in positive for row in case['rows'])
                        and ambiguity['passed'] and planar['passed'] and pressure['passed'])
    resource_passed = all(r['wall_s'] < SCENE_CAP_S and r['mappings'] == math.factorial(8) for r in resources)
    decision = ('PASS_ARTIFICIAL_RESOURCE' if numerical_passed and resource_passed
                else 'STOP_ARTIFICIAL' if not numerical_passed else 'STOP_ARTIFICIAL_RESOURCE')
    return {'phase': 'artificial_and_resource', 'decision': decision, 'positive': positive,
            'exact_affine_ambiguity': ambiguity, 'planar': planar, 'broad_depth': pressure,
            'resource_passed': resource_passed, 'resources': resources}


def verified_public():
    roster, job, lock, manifest, snapshot = frozen._public_bindings()
    sys.path.insert(0, str(frozen.APP / 'dualstar_assoc'))
    from dualstar.io import v4_candidate, v4_reader, v4_tracklets
    require(all(Path(m.__file__).resolve().is_relative_to(frozen.APP) for m in (v4_tracklets, v4_candidate, v4_reader)),
            'Public adapter must be loaded from the verified frozen snapshot')
    return roster, job, lock, manifest, snapshot


def _anonymous_scene(sid, job, lock, manifest):
    """Consume only public tracking/admission fields, not the old solver outputs."""
    from dualstar.io.v4_candidate import admit_candidate, canonical_json
    from dualstar.io.v4_reader import _camera
    from dualstar.io.v4_tracklets import adapt_result
    require(re.fullmatch(r'S[0-9]{4}', sid) is not None, 'Invalid opaque ID')
    rel = 'payload/result.json'
    result_sha = lock['scene_artifacts']['UF'][sid][rel]
    result = frozen._read(frozen.PRED / 'UF' / sid / rel, result_sha)
    track, admission = result['tracking'], result['admission']
    require(result['failure'] is None and result['arm'] == 'UF' and result['opaque_id'] == track['opaque_id'] == sid
            and result['job_sha256'] == frozen.BINDINGS['predictions/UF_job.json'], 'Unexpected frozen result source')
    if admission['admitted'] is False:
        return {'opaque_id': sid, 'result_sha256': result_sha, 'state': 'original_refusal',
                'refusal': admission['primary_reason']}, None
    require(admission['admitted'] is True, 'Invalid admission state')
    rel_camera = f'{sid}/algorithm_input/camera.json'
    camera_sha = manifest['files'][rel_camera]
    camera_path = frozen.PUBLIC_CAMERA / rel_camera
    require(digest(camera_path) == camera_sha, 'Camera metadata differs from the lock')
    camera = _camera(camera_path)
    track_sha = sha256(canonical_json(track)).hexdigest()
    [view] = adapt_result(track, camera, job['adapter'], track_sha)
    batch, replay = admit_candidate(view, scene_id=sid, tracking_sha256=track_sha)
    require(batch is not None and replay == admission and batch.input_hash == admission['raw_batch_sha256'],
            'Endpoint admission replay differs from original')
    return {'opaque_id': sid, 'n': len(batch.ids_a), 'result_sha256': result_sha,
            'camera_sha256': camera_sha, 'input_sha256': batch.input_hash}, (track, batch, camera, view['threshold'])


def _frame_chart(tracking, batch, camera, threshold):
    import numpy as np
    from dualstar.geometry.essential import tangent_basis
    from dualstar.io.v4_tracklets import _frame_lookup, _measurement, _reference
    from v4_affine_epipolar_gate_20261127 import TIMES, chart
    frames = _frame_lookup(tracking['frames'])
    require(all(tuple(f['timestamp_s'] for f in frames[c].values()) == TIMES for c in ('A', 'B')),
            'Not the same 17 original synchronized slots on both sides')
    inv_k = np.linalg.inv(camera.intrinsics)
    [variant] = tracking['variants']
    require(variant['threshold'] == threshold, 'Unexpected frozen track variant')
    out, missing = [], []
    for side, ids, endpoints in (('A', batch.ids_a, batch.rays_a), ('B', batch.ids_b, batch.rays_b)):
        n = len(ids)
        bearing, cov = np.full((len(TIMES), n, 3), np.nan), np.full((len(TIMES), n, 2, 2), np.nan)
        occupied = set()
        for col, tid in enumerate(ids):
            track = variant['tracking'][side]['tracks'][tid]
            require(track['stable'] is True and track['track_id'] == tid, 'Changing track identity/provenance')
            slots = []
            for ref in track['observations']:
                iframe, peak_id, frame, peak = _reference(frames[side], ref, threshold)
                slot = TIMES.index(frame['timestamp_s'])
                require((iframe, peak_id) not in occupied and (not slots or slot > slots[-1]),
                        'Repeated peak or nonmonotonic track observation')
                slots.append(slot)
                occupied.add((iframe, peak_id))
                bearing[slot, col], cov[slot, col], *_ = _measurement(peak, camera, inv_k)
            if len(slots) != len(TIMES):
                missing.append({'side': side, 'track': tid, 'observations': len(slots)})
        require(np.array_equal(bearing[[0, -1]].reshape((-1, 3)), endpoints.bearing)
                and np.array_equal(cov[[0, -1]].reshape((-1, 2, 2)), endpoints.covariance), 'Endpoints differ from frozen input')
        out.append((bearing, cov))
    if missing:
        return None, missing
    return tuple(item for b, c in out for item in chart(b, tangent_basis(b), c)), []


def public_gate():
    from v4_affine_epipolar_gate_20261127 import SIZES, costs
    roster, job, lock, manifest, snapshot = verified_public()
    rows = []
    for sid in roster:
        start = time.monotonic()
        row, inputs = _anonymous_scene(sid, job, lock, manifest)
        if inputs is not None:
            measured, missing = _frame_chart(*inputs)
            if row['n'] not in SIZES:
                row['state'] = 'unsupported_n'
            elif missing:
                row.update(state='incomplete_17_frames', missing=missing)
            else:
                row.update(costs(*measured).summary())
        row['wall_s'] = time.monotonic() - start
        rows.append(row)
        print(f"AFFINE_PUBLIC {len(rows)}/48 {sid} {row['state']} {row.get('maps_supported', '')}", flush=True)
    available = [r for r in rows if r['state'] == 'affine_available']
    available_n = Counter(r['n'] for r in available)
    resource_passed = all(r['wall_s'] < SCENE_CAP_S for r in rows)
    enough = len(available) >= 3 and {6, 8} <= available_n.keys()
    decision = ('ELIGIBLE_TO_LOCK_COVERAGE_SCREEN' if enough and resource_passed
                else 'STOP_PUBLIC_RESOURCE' if not resource_passed else 'STOP_PUBLIC_AFFINE_SUPPORT')
    return {'phase': 'anonymous_public_input_and_affine_support', 'decision': decision,
            'source_run_id': frozen.RUN_ID, 'source_receipt_sha256': frozen.BINDINGS,
            'roster_count': len(rows), 'states': dict(Counter(r['state'] for r in rows)),
            'available_n_counts': dict(available_n), 'available_scene_count': len(available),
            'resource_passed': resource_passed, 'public_wall_s_median': statistics.median(r['wall_s'] for r in rows),
            'public_wall_s_max': max(r['wall_s'] for r in rows), 'rows': rows,
            'snapshot_source_sha256': snapshot}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('artificial', 'public'))
    args = parser.parse_args()
    out = GATE_DIR / f'{args.phase}.json'
    require(not out.exists() and not out.with_suffix('.json.sha256').exists(), 'Refusing to overwrite a sealed result')
    formal, sources = digest(FORMAL), source_hashes()
    require(formal == FORMAL_SHA, 'Formal test receipt differs')
    runtime = frozen._registered_runtime()
    require(all(os.environ.get(k) == '1' for k in THREADS), 'Set the single-thread environment before importing NumPy')
    resource.setrlimit(resource.RLIMIT_AS, (CAP_BYTES, CAP_BYTES))
    from threadpoolctl import threadpool_info, threadpool_limits
    import numpy as np
    import scipy
    import scipy.linalg
    import scipy.optimize
    artificial_sha = None
    if args.phase == 'public':
        path = GATE_DIR / 'artificial.json'
        artificial = frozen._load_locked(path)
        require(artificial['decision'] == 'PASS_ARTIFICIAL_RESOURCE' and artificial['source_sha256'] == sources,
                'Artificial/resource gate did not pass for the current sources')
        artificial_sha = digest(path)
    with threadpool_limits(limits=1):
        result = artificial_gate() if args.phase == 'artificial' else public_gate()
        pools = threadpool_info()
        require(pools and all(p['num_threads'] == 1 for p in pools), 'Expected a single thread per native numerical pool')
    require(digest(FORMAL) == formal and source_hashes() == sources, 'Formal receipt or experiment sources changed')
    record = {**result, 'read_boundary': {'formal_test': 'sha256_only', 'scoring_or_identity_files_opened': 0,
                                         'truth_archives_opened': 0, 'private_state_or_pixels_opened': 0,
                                         'old_solver_outputs_used': False, 'new_end_to_end_predictions': 0},
              'formal_test_receipt_sha256_before_and_after': formal, 'source_sha256': sources,
              'artificial_receipt_sha256': artificial_sha,
              'environment': {'runtime': runtime, 'native_threads': [p['num_threads'] for p in pools],
                              'address_space_cap_bytes': CAP_BYTES,
                              'process_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    GATE_DIR.mkdir(exist_ok=True)
    print(result['decision'], frozen._save(out, frozen._encode(record)), flush=True)


if __name__ == '__main__':
    main()
