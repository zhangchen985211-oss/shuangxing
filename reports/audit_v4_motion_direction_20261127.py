"""Execute the isolated motion-direction gate; public mode never ranks UF or reads identity."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import resource
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261126_v4_uf_stratified_v1'
RUN = ROOT / 'runs' / RUN_ID
PRED = RUN / 'predictions'
APP = PRED / 'app'
PUBLIC_ROOT = ROOT / 'data/v4_fresh_dev' / RUN_ID
PUBLIC_CAMERA = PUBLIC_ROOT / 'payload/anonymous_stage'
SOURCE_MANIFEST = PUBLIC_ROOT / 'anonymous_manifest.json'
FORMAL = ROOT / 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'
GATE_DIR = ROOT / 'runs/20261127_v4_motion_direction_gate_v5'
SPEC = 'docs/审查附件/v4匿名运动方向夹角门规格_v1.0_20261127.md'
SOURCES = (SPEC, 'reports/v4_motion_direction_gate_20261127.py',
           'reports/audit_v4_motion_direction_20261127.py',
           'reports/test_v4_motion_direction_gate_20261127.py')
BINDINGS = {
    'prediction_registration.json': '278415084db134a6faea5fa099a61356e2a9db02236de41ce2084d0ee50b0f5e',
    'predictions/UF_job.json': 'aa70696b7fb2ddd8b11d6a81de3950e5fd600dc84ca3909fc59e8748d40b17cb',
    'predictions/predictions_frozen.json': '694fc3296fed87e28583e61a21611a735b2898dd073ac6045bf8cec79d296e32',
    'predictions/public_frozen.json': '3a71b0e8cc2fabe7a279c2207f63f6b06d0319d9cc364a651c79443efece8dff',
    'predictions/public_manifest.json': 'f499850f99591c67e75b585146322c962fad7b4031e0133a1f2acc05f3110602',
}
CAP_BYTES = 2 * 2**30
SCENE_CAP_S = 2.


def require(predicate, detail):
    if not predicate:
        raise ValueError(detail)


def digest(path):
    with path.open('rb') as handle:
        from hashlib import file_digest
        return file_digest(handle, 'sha256').hexdigest()


def _read(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f'Artifact digest mismatch: {path.name}')
    return json.loads(raw)


def _encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _save(path, data):
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    checksum = sha256(data).hexdigest()
    sidecar = path.with_suffix(path.suffix + '.sha256')
    with sidecar.open('x', encoding='utf-8') as handle:
        print(f'{checksum}  {path.relative_to(ROOT)}', file=handle)
    return checksum


def _load_locked(path):
    expected = path.with_suffix(path.suffix + '.sha256').read_text(encoding='utf-8').split()
    require(len(expected) == 2 and expected[1] == str(path.relative_to(ROOT)), 'Wrong audit checksum path')
    return _read(path, expected[0])


def _unit(vec):
    import numpy as np
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True)


def measurements(xyz, sigma, *, rng=None):
    """Synthetic observation helper; xyz/fixture truth never reaches the direction function."""
    import numpy as np
    rays = _unit(np.asarray(xyz, dtype=float))

    def basis(b):
        axes = np.eye(3)[np.argmin(np.abs(b), axis=-1)]
        e1 = _unit(axes - np.sum(axes * b, axis=-1, keepdims=True) * b)
        return np.stack((e1, np.cross(b, e1)), axis=-1)

    if rng is not None:
        rays = _unit(rays + (basis(rays) @ rng.normal(0., sigma, size=(*rays.shape[:-1], 2, 1)))[..., 0])
    return rays, basis(rays), np.broadcast_to(np.eye(2) * sigma**2, (*rays.shape[:-1], 2, 2))


def fixture(n=6, *, parallel=False):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from v4_motion_direction_gate_20261127 import TIMES
    # Tracks 0 and 1 always lie in the same epipolar plane through the x-axis.
    pos = np.array([[-.65, .24, 6.], [.85, .28, 7.], [1.1, -.75, 7.3], [-.8, 1.4, 8.2],
                    [.34, -1.45, 7.6], [1.45, 1.15, 9.], [-1.2, .52, 7.5], [1.2, .8, 8.2]])[:n]
    vel = np.array([[.8, .024, .6], [-.3, -.044, -1.1], [.34, .93, .37], [-.56, .27, .98],
                    [-.58, -.53, .12], [.21, -.62, -.97], [.71, -.44, .27], [.64, .43, -1.17]])[:n]
    if parallel:
        vel[:] = np.array([.46, -.38, .52])
    a = pos[:, None, :] + (np.asarray(TIMES)[None, :, None] - 60.) / 16. * vel[:, None, :]
    center_b = np.array([4., 0., 0.])
    rotation = Rotation.from_rotvec([.05, -.12, .08]).as_matrix()
    order = np.roll(np.arange(n)[::-1], 2)
    b = (a[order] - center_b) @ rotation.T
    return a, b, tuple(np.argsort(order)), rotation, center_b


def _fixture_fits(a, b, sigma, *, seed=None):
    import numpy as np
    from v4_motion_direction_gate_20261127 import TIMES, fit_direction
    rng = np.random.default_rng(seed) if seed is not None else None
    fits = [tuple(fit_direction(TIMES, bearing, tangent, cov)
                  for bearing, tangent, cov in zip(*measurements(arr, sigma, rng=rng), strict=True))
            for arr in (a, b)]
    return fits


def _artificial_epipolar(a, b, true, wrong, rotation, center):
    import numpy as np
    a, b = _unit(a), _unit(b) @ rotation
    out = {}
    for key, mapping in (('true', true), ('swap', wrong)):
        paired = b[list(mapping)]
        # b_A dot (C_B cross a_A) = 0, and solve positive two-ray depths in A.
        emax = float(np.max(np.abs(np.sum(paired * np.cross(center, a), axis=-1))))
        depth = [np.linalg.lstsq(np.column_stack((la, -lb)), center, rcond=None)[0]
                 for la, lb in zip(a.reshape(-1, 3), paired.reshape(-1, 3), strict=True)]
        out[key] = {'max_abs_epipolar': emax, 'min_depth': float(np.min(depth))}
    return out


def control_results():
    import numpy as np
    from v4_motion_direction_gate_20261127 import TIMES, TIE_DEG, _angles_deg, all_mapping_costs, fit_direction
    a, b, truth, r, c = fixture()
    wrong = (truth[1], truth[0], *truth[2:])
    epi = _artificial_epipolar(a, b, truth, wrong, r, c)
    pos = []
    for noise_seed in (None, 41273):
        left, right = _fixture_fits(a, b, 1.e-4, seed=noise_seed)
        maps, costs = all_mapping_costs(left, right)
        ti, wi = [int(np.flatnonzero(np.all(maps == mapping, axis=1))[0]) for mapping in (truth, wrong)]
        # Triangle-inequality margin over the sampled profile directions, not all noise/model uncertainty.
        angles_a, angles_b = [np.array([f.witness_max_angle_deg for f in side]) for side in (left, right)]
        ii, jj = np.triu_indices(len(truth), 1)

        def envelope(index):
            vector = angles_a[ii] + angles_a[jj] + angles_b[maps[index, ii]] + angles_b[maps[index, jj]]
            return float(np.linalg.norm(vector) / math.sqrt(len(vector)))

        second = float(np.partition(costs, 1)[1])
        disagreement = _angles_deg(np.array([f.unit for f in left]) @ r.T,
                                   np.array([right[j].unit for j in truth]))
        pos.append({'noise_seed': noise_seed, 'n': len(truth), 'mappings': len(maps),
                    'truth_rank': int(np.count_nonzero(costs < costs[ti] - TIE_DEG) + 1),
                    'best_tied': int(np.count_nonzero(costs <= costs.min() + TIE_DEG)),
                    'truth_RMS_deg': float(costs[ti]), 'swap_RMS_deg': float(costs[wi]), 'second_RMS_deg': second,
                    'sampled_profile_swap_margin_deg': float(costs[wi] - envelope(wi) - costs[ti] - envelope(ti)),
                    'max_sampled_direction_angle_deg': max(f.witness_max_angle_deg for f in (*left, *right)),
                    'maximum_true_direction_disagreement_deg': float(np.max(disagreement))})
    a, b, _, _, _ = fixture(parallel=True)
    left, right = _fixture_fits(a, b, 1.e-4)
    _, tie_cost = all_mapping_costs(left, right)
    t = (np.asarray(TIMES) - 60.) / 16.
    points = {
        'stationary': np.tile([.1, .2, 1.], (len(TIMES), 1)),
        'weak_perspective': np.column_stack((.1 + .00035*t, .2 + 0*t, 1 + 0*t)),
        'nonlinear_motion': np.column_stack((.1 + .12*t, .2 + .08*t*t, 1 + 0*t)),
    }
    neg = {key: asdict(fit_direction(TIMES, *measurements(arr, 7.e-5))) for key, arr in points.items()}
    passed = (all(q['max_abs_epipolar'] < 1.e-12 and q['min_depth'] > 0 for q in epi.values())
              and all(row['truth_rank'] == row['best_tied'] == 1 and row['sampled_profile_swap_margin_deg'] > 0 for row in pos)
              and np.ptp(tie_cost) <= TIE_DEG
              and [f['status'] for f in neg.values()] == ['low_endpoint_motion', 'ambiguous_direction', 'linear_motion_misfit'])
    return {'passed': bool(passed), 'fixture_epipolar_checks': epi, 'positive': pos,
            'parallel': {'all_tied': bool(np.ptp(tie_cost) <= TIE_DEG), 'n': len(tie_cost),
                         'range_deg': float(np.ptp(tie_cost))}, 'negative': neg}


def artificial_gate():
    from v4_motion_direction_gate_20261127 import all_mapping_costs
    toy = control_results()
    rows = []
    for i in range(3):
        start = time.monotonic()
        a, b, truth, _, _ = fixture(8)
        left, right = _fixture_fits(a, b, 1.e-4, seed=41273)
        maps, costs = all_mapping_costs(left, right)
        elapsed = time.monotonic() - start
        rows.append({'repeat': i + 1, 'wall_s': elapsed, 'mappings': len(maps),
                     'minimizer_is_fixture_truth': tuple(maps[costs.argmin()]) == truth})
    passed = toy['passed'] and all(row['wall_s'] < SCENE_CAP_S and row['minimizer_is_fixture_truth']
                                   and row['mappings'] == math.factorial(8) for row in rows)
    return {'phase': 'artificial_and_resource', 'decision': 'PASS_ARTIFICIAL_RESOURCE' if passed else 'STOP_ARTIFICIAL_RESOURCE',
            'controls': toy, 'resources': rows}


def _registered_runtime():
    reg = _read(RUN / 'prediction_registration.json', BINDINGS['prediction_registration.json'])
    expected = reg['runtime']
    actual = {'python': sys.version.split()[0]}
    for package in expected:
        if package != 'python':
            actual[package] = importlib.metadata.version(package)
    require(actual == expected, f'Frozen runtime differs: expected {expected}, got {actual}')
    return actual


def _public_bindings():
    data = {key: _read(RUN / key, value) for key, value in BINDINGS.items()}
    reg, job, lock, seal, manifest = [data[key] for key in BINDINGS]
    source_manifest = _read(SOURCE_MANIFEST, reg['public_manifest_sha256'])
    roster = lock['roster']
    manifest_sha = digest(PRED / 'public_manifest.json')
    seal_sha = digest(PRED / 'public_frozen.json')
    staged_files = manifest['files']
    require(reg['batch_id'] == RUN_ID and lock['registration_sha256'] == BINDINGS['prediction_registration.json']
            and lock['terminal_rows'] == 96 and lock['truth_opened'] is False
            and reg['roster'] == manifest['roster'] == roster and len(roster) == len(set(roster)) == 48
            and set(roster) == set(lock['scene_artifacts']['UF']) and not reg['may_open_truth'] and not reg['may_score']
            and not reg['release_authorized'] and manifest['role'] == reg['role'] == 'fresh_dev_only'
            and job == reg['jobs']['UF'] and reg['threads'] == 1 and reg['memory_bytes'] == CAP_BYTES
            and seal['registration_sha256'] == BINDINGS['prediction_registration.json']
            and seal['manifest_sha256'] == manifest_sha
            and manifest_sha == BINDINGS['predictions/public_manifest.json']
            and all(source_manifest.get(f'anonymous_stage/{rel}') == file_sha
                    for rel, file_sha in staged_files.items())
            and seal_sha == lock['public_frozen_sha256'], 'Frozen public binding differs')
    # Check every Python module actually present in the isolated adapter package.
    package = APP / 'dualstar_assoc/dualstar'
    modules = sorted(package.rglob('*.py'))
    require(len(modules) > 20, 'Frozen adapter source binding missing')
    sources = {}
    for path in modules:
        rel = path.relative_to(APP).as_posix()
        expected = reg['source_sha256'].get(rel)
        require(expected is not None and digest(path) == expected, f'Frozen adapter code differs: {rel}')
        sources[rel] = expected
    return roster, job, lock, manifest, sources


def _public_fits(tracking, batch, camera, threshold):
    import numpy as np
    from dualstar.geometry.essential import tangent_basis
    from dualstar.io.v4_tracklets import _frame_lookup, _measurement, _reference
    from v4_motion_direction_gate_20261127 import MIN_K, TIMES, fit_direction
    frames = _frame_lookup(tracking['frames'])
    require(all(tuple(f['timestamp_s'] for f in frames[c].values()) == TIMES for c in ('A', 'B')),
            'Expected same actual 17-frame exposure times on both sides')
    inv_k = np.linalg.inv(camera.intrinsics)
    variants = tracking['variants']
    require(len(variants) == 1 and variants[0]['threshold'] == threshold, 'Wrong frozen track variant')
    out = {}
    for side, ids, endpoint_rays in (('A', batch.ids_a, batch.rays_a), ('B', batch.ids_b, batch.rays_b)):
        out[side] = []
        for col, track_id in enumerate(ids):
            track = variants[0]['tracking'][side]['tracks'][track_id]
            require(track['stable'] and track['track_id'] == track_id, 'Track differs from admitted trajectory')
            times, bearings, bases, covariance, at_ends = [], [], [], [], []
            for ref in track['observations']:
                _, _, frame, peak = _reference(frames[side], ref, threshold)
                bearing, cov, _, _, _ = _measurement(peak, camera, inv_k)
                ti = frame['timestamp_s']
                times.append(ti)
                bearings.append(bearing)
                # Make the exact same basis/covariance convention as the solver's endpoint adapter.
                bases.append(tangent_basis(bearing))
                covariance.append(cov)
                if ti in (TIMES[0], TIMES[-1]):
                    at_ends.append(len(times)-1)
            require(len(at_ends) == 2 and times[0] == TIMES[0] and times[-1] == TIMES[-1]
                    and np.array_equal(np.array(bearings)[at_ends], endpoint_rays.bearing[[col, col + len(ids)]])
                    and np.array_equal(np.array(covariance)[at_ends], endpoint_rays.covariance[[col, col + len(ids)]]),
                    'Full window does not retain the original admitted endpoint measurements')
            if len(times) < MIN_K:
                fit = {'status': 'insufficient_observations', 'observations': len(times)}
            else:
                fit = asdict(fit_direction(times, bearings, bases, covariance))
            out[side].append({'anonymous_track': track_id, **fit})
    return out


def public_gate():
    roster, job, lock, manifest, snapshot = _public_bindings()
    sys.path.insert(0, str(APP / 'dualstar_assoc'))
    from dualstar.io.v4_candidate import admit_candidate, canonical_json
    from dualstar.io.v4_reader import _camera
    from dualstar.io import v4_tracklets
    require(Path(v4_tracklets.__file__).resolve().is_relative_to(APP), 'Adapter not loaded from original snapshot')
    rows = []
    for sid in roster:
        start = time.monotonic()
        require(bool(re.fullmatch(r'S[0-9]{4}', sid)), 'Invalid UF opaque scene id')
        rel = 'payload/result.json'
        source_sha = lock['scene_artifacts']['UF'][sid][rel]
        observed = _read(PRED / 'UF' / sid / rel, source_sha)
        tracking, admission = observed['tracking'], observed['admission']
        require(observed['failure'] is None and observed['arm'] == 'UF' and observed['opaque_id'] == tracking['opaque_id'] == sid
                and observed['job_sha256'] == BINDINGS['predictions/UF_job.json'], 'Unexpected UF observation source')
        result = {'opaque_id': sid, 'result_sha256': source_sha}
        if admission['admitted'] is True:
            camera_rel = f'{sid}/algorithm_input/camera.json'
            camera_sha = manifest['files'][camera_rel]
            camera_path = PUBLIC_CAMERA / camera_rel
            require(digest(camera_path) == camera_sha, 'Camera public manifest differs')
            camera = _camera(camera_path)
            track_sha = sha256(canonical_json(tracking)).hexdigest()
            [view] = v4_tracklets.adapt_result(tracking, camera, job['adapter'], track_sha)
            batch, replay = admit_candidate(view, scene_id=sid, tracking_sha256=track_sha)
            require(batch is not None and replay == admission and batch.input_hash == admission['raw_batch_sha256'],
                    'Original UF admission differs')
            fits = _public_fits(tracking, batch, camera, view['threshold'])
            ns = {c: sum(f['status'] == 'usable' for f in fits[c]) for c in ('A', 'B')}
            result.update(n=len(batch.ids_a), state='direction_usable' if all(k == len(batch.ids_a) for k in ns.values())
                          else 'direction_unavailable', tracks_usable=ns, fits=fits, camera_sha256=camera_sha,
                          input_sha256=batch.input_hash)
        else:
            require(admission['admitted'] is False, 'Unknown admission state')
            result.update(n=None, state='original_refusal', refusal=admission['primary_reason'])
        rows.append({**result, 'wall_s': time.monotonic() - start})
        print(f"MOTION_PROFILE_PUBLIC {len(rows)}/48 {sid} {result['state']} {result.get('tracks_usable', '')}", flush=True)
    resource_passed = all(row['wall_s'] < SCENE_CAP_S for row in rows)
    passes = [row for row in rows if row['state'] == 'direction_usable']
    totals = Counter(f['status'] for row in rows for side in row.get('fits', {}).values() for f in side)
    seen_n = {row['n'] for row in passes}
    enough = len(passes) >= 3 and {6, 8} <= seen_n
    decision = ('ELIGIBLE_TO_REGISTER_POSTLOCK_COVERAGE_SCREEN' if enough else 'STOP_INSUFFICIENT_DIRECTION_OBSERVABILITY'
                ) if resource_passed else 'STOP_PUBLIC_RESOURCE'
    return {'phase': 'anonymous_public_input_feasibility', 'decision': decision,
            'source_run_id': RUN_ID, 'source_receipt_sha256': BINDINGS, 'snapshot_source_sha256': snapshot,
            'full_roster': len(rows), 'states': dict(Counter(row['state'] for row in rows)), 'track_states': dict(totals),
            'scene_pass_n_counts': dict(Counter(row['n'] for row in passes)), 'scene_gate_passed': enough,
            'resource_passed': resource_passed, 'public_wall_s_median': statistics.median(row['wall_s'] for row in rows),
            'public_wall_s_max': max(row['wall_s'] for row in rows), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('artificial', 'public'))
    args = parser.parse_args()
    out = GATE_DIR / (args.phase + '.json')
    require(not out.exists() and not out.with_suffix('.json.sha256').exists(), 'Refusing to overwrite a sealed result')
    GATE_DIR.mkdir(exist_ok=True)
    formal_before = digest(FORMAL)
    require(formal_before == FORMAL_SHA, 'Formal test receipt differs')
    runtime = _registered_runtime()
    sources = {rel: digest(ROOT / rel) for rel in SOURCES}
    require(all(os.environ.get(key) == '1' for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')), 'Set single-thread env before imports')
    resource.setrlimit(resource.RLIMIT_AS, (CAP_BYTES, CAP_BYTES))
    from threadpoolctl import threadpool_info, threadpool_limits
    # Import all backend dependencies before limiting/recording their pools.
    import numpy as np
    import scipy
    import scipy.linalg
    import scipy.optimize
    artificial_sha = None
    if args.phase == 'public':
        artificial_path = GATE_DIR / 'artificial.json'
        before = _load_locked(artificial_path)
        require(before['decision'] == 'PASS_ARTIFICIAL_RESOURCE' and before['source_sha256'] == sources,
                'Artificial/resource gate is not passed for the current sources')
        artificial_sha = digest(artificial_path)
    with threadpool_limits(limits=1):
        phase = artificial_gate() if args.phase == 'artificial' else public_gate()
        pools = threadpool_info()
        require(pools and all(p['num_threads'] == 1 for p in pools), 'Observed more than one native thread')
    require(digest(FORMAL) == formal_before and sources == {rel: digest(ROOT / rel) for rel in SOURCES},
            'Formal receipt or experiment sources changed during experiment')
    data = {**phase, 'read_boundary': {'formal_test': 'sha256_only', 'scoring_files_opened': 0,
                                     'truth_archives_opened': 0, 'pixels_opened': 0, 'new_uf_match_predictions': 0,
                                     'ephemerides_or_absolute_attitudes_opened': 0},
            'formal_test_receipt_sha256_before_and_after': formal_before, 'source_sha256': sources,
            'artificial_receipt_sha256': artificial_sha,
            'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                            'registered_runtime': runtime,
                            'native_threads': [p['num_threads'] for p in pools], 'address_space_cap_bytes': CAP_BYTES,
                            'process_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    print(phase['decision'], _save(out, _encode(data)), flush=True)


if __name__ == '__main__':
    main()
