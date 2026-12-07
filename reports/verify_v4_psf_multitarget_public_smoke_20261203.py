"""Independent public-smoke artifact/geometry/covariance recount.

Does not import the adapter, fitter, bridge, tracker, solver, or scoring code.
Canonical correlations use independent symmetric-root whitening, rather than
the bridge's Cholesky whitening. No project labels or private geometry enter.
"""

from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261203_v4_psf_multitarget_public_smoke_v1'
BASE = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
PUBLIC = ROOT / 'data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def public_only(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        require(not {'scoring', 'labels', 'private_truth', 'evaluation_only'} & set(path.parts),
                'The independent check does not read labels, scores or private geometry')


def point(peak):
    loc = peak.get('location')
    if isinstance(loc, dict) and all(type(loc.get(k)) in (int, float) and math.isfinite(loc[k]) for k in ('u', 'v')):
        return [float(loc['u']), float(loc['v'])]


def independent_regions(peaks):
    anchors = {}
    for i, peak in enumerate(peaks):
        score = peak.get('score')
        if type(score) not in (int, float) or not math.isfinite(score) or score < 5:
            continue
        positions = [point(peak)]
        if all(type(peak.get(k)) is int for k in ('seed_u', 'seed_v')):
            positions.append([peak['seed_u'], peak['seed_v']])
        positions = [p for p in positions if p is not None]
        if positions:
            anchors[i] = positions
    parent = {i: i for i in anchors}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in permutations(anchors, 2):
        if i < j and any(math.dist(a, b) <= 4. for a in anchors[i] for b in anchors[j]):
            parent[root(j)] = root(i)
    groups = {}
    for i in anchors:
        groups.setdefault(root(i), []).append(i)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def relative_minimum(c, b):
    scale = max(np.max(np.abs(c)), np.max(np.abs(b)))
    c, b = c / scale, b / scale
    spectral = max(np.linalg.eigvalsh(c)[-1], np.linalg.eigvalsh(b)[-1])
    return float(np.linalg.eigvalsh((b-c + (b-c).T) / (2*spectral))[0])


def verify_pair(attempt, updated, inverse, scale, width, height):
    slots = attempt['peak_indices']
    require(len(slots) == 2 and attempt['fit']['accepted'], 'Accepted region does not contain two supported points')
    fit = attempt['fit']
    points = np.asarray(fit['points_px'])
    inputs = np.asarray(attempt['fit_inputs_px'])
    order = min(permutations((0, 1)), key=lambda p: (sum(np.linalg.norm(a-points[j])**2
                 for a, j in zip(inputs, p)), p))
    require(list(order) == attempt['component_assignment'], 'Component assignment differs')
    indices = [2*j+k for j in order for k in (0, 1)]
    c = scale * np.asarray(fit['joint_center_covariance_px2'])[np.ix_(indices, indices)]
    bridge = attempt['covariance_bridge']
    require(np.array_equal(c, bridge['joint_covariance_px2']), 'Permuted calibrated joint covariance differs')
    require(np.linalg.eigvalsh(c)[0] > 0 and np.array_equal(c, c.T), 'Non-SPD joint covariance')
    roots = []
    for start in (0, 2):
        values, axes = np.linalg.eigh(c[start:start+2, start:start+2])
        roots.append((axes / np.sqrt(values)) @ axes.T)
    rho = np.linalg.svd(roots[0] @ c[:2, 2:] @ roots[1], compute_uv=False)[0]
    require(abs(rho - bridge['rho']) <= 2e-12, 'Independent canonical correlation differs')
    alpha = bridge['alpha']
    require(1. <= alpha <= 2.+1e-14 and abs(alpha-(1.+rho)) <= 2e-12, 'Incorrect covariance inflation')
    b = np.zeros((4, 4))
    for start in (0, 2):
        b[start:start+2, start:start+2] = alpha * c[start:start+2, start:start+2]
    require(np.array_equal(b, bridge['exported_block_covariance_px2']), 'Block covariance export differs')
    pixel_min = relative_minimum(c, b)
    require(pixel_min >= -32*np.finfo(float).eps, 'Pixel covariance export is not conservative')
    g = np.zeros((4, 4))
    for ordinal, slot in enumerate(slots):
        location = updated[slot]['location']
        require(location == {**bridge['locations'][ordinal], 'residual_rms_adu': fit['residual_rms_adu']},
                'Published location differs from its receipt')
        xy = points[order[ordinal]]
        require(np.array_equal(xy, [location['u'], location['v']]), 'Published position differs from assigned component')
        require(0 <= xy[0] < width and 0 <= xy[1] < height, 'Point outside the camera')
        ray = inverse @ [*xy, 1.]
        bearing = ray / np.linalg.norm(ray)
        basis = np.asarray(location['tangent_basis'])
        require(np.allclose(bearing, location['bearing'], rtol=0, atol=1e-14), 'Bearing provenance differs')
        require(np.allclose(basis.T @ basis, np.eye(2), rtol=0, atol=1e-14)
                and np.allclose(np.cross(*basis.T), bearing, rtol=0, atol=1e-14), 'Invalid tangent basis')
        block = slice(2*ordinal, 2*ordinal+2)
        g[block, block] = basis.T @ (np.eye(3)-np.outer(bearing, bearing)) @ inverse[:, :2] / np.linalg.norm(ray)
        require(math.isfinite(location['residual_rms_adu']) and location['residual_rms_adu'] >= 0, 'Invalid RMS')
    ct, bt = g @ c @ g.T, g @ b @ g.T
    for actual, expected in ((ct, bridge['joint_covariance_tangent_rad2']),
                             (bt, bridge['exported_block_covariance_tangent_rad2'])):
        require(np.allclose(actual, expected, rtol=3e-12, atol=np.max(np.abs(actual))*2e-14),
                'Independent full tangent covariance differs')
    tangent_min = relative_minimum(ct, bt)
    require(tangent_min >= -32*np.finfo(float).eps, 'Tangent covariance export is not conservative')
    for i, slot in enumerate(slots):
        actual = updated[slot]['location']['covariance_tangent_rad2']
        require(np.allclose(actual, bt[2*i:2*i+2, 2*i:2*i+2], rtol=3e-12, atol=0), 'Individual tangent export differs')
    return {'rho': float(rho), 'alpha': alpha, 'pixel_min': pixel_min, 'tangent_min': tangent_min}


def main():
    sys.addaudithook(public_only)
    reg = read(OUT / 'registration.json')
    reg_sha = digest(OUT / 'registration.json')
    for relative, expected in reg['input_sha256'].items():
        require(digest(ROOT / relative) == expected, f'Frozen input changed: {relative}')
    for relative, expected in reg['public_files_sha256'].items():
        require(digest(PUBLIC / relative) == expected, f'Public input changed: {relative}')
    for phase in ('initial', 'replay'):
        lock = read(OUT / f'{phase}_lock.json')
        require(lock['registration_sha256'] == reg_sha, 'Registration binding differs')
        for relative, expected in lock['artifacts_sha256'].items():
            require(digest(OUT / phase / relative) == expected, f'Locked result changed: {phase}/{relative}')
    summary = read(OUT / 'initial/summary.json')
    require(summary == read(OUT / 'replay/summary.json'), 'Replayed summary differs')
    require(not summary['failures'] and summary['scenes_completed'] == 32, 'Smoke workers did not all finish')
    rows, covariance, reasons, stages, memory = [], [], {}, [], []
    frames_checked = modified = strict = 0
    for sid in reg['roster']:
        original = read(BASE / f'predictions/WA/{sid}/payload/result.json')
        result_path = OUT / 'initial' / sid / 'result.json'
        result = read(result_path)
        require(result_path.read_bytes() == (OUT / 'replay' / sid / 'result.json').read_bytes(), 'Scene replay differs')
        require(result['registration_sha256'] == reg_sha and result['admission_before'] == original['admission'],
                'Baseline binding/admission differs')
        camera = read(PUBLIC / sid / 'algorithm_input/camera.json')
        inverse = np.linalg.inv(camera['K'])
        updated = result['tracking']
        require(updated['windows'] == original['tracking']['windows'] and updated['opaque_id'] == sid,
                'Window or scene provenance changed')
        require(len(updated['frames']) == len(original['tracking']['frames']) == len(result['frames']) == 34,
                'Full-window frames were lost or added')
        refs, accepted = [], 0
        for before, after, receipt in zip(original['tracking']['frames'], updated['frames'], result['frames'], strict=True):
            frames_checked += 1
            require({k: v for k, v in before.items() if k != 'peaks'} == {k: v for k, v in after.items() if k != 'peaks'},
                    'Frame metadata changed')
            require(len(before['peaks']) == len(after['peaks']), 'Detection count changed')
            require([a['peak_indices'] for a in receipt['attempts']] == independent_regions(before['peaks']),
                    'Regions differ from independently reconstructed public graph')
            allowed = set()
            for attempt in receipt['attempts']:
                if attempt['accepted']:
                    allowed.update(attempt['peak_indices'])
                    accepted += 1
                    covariance.append(verify_pair(attempt, after['peaks'], inverse, reg['variance_scale'],
                                                  camera['width'], camera['height']))
                else:
                    reasons[attempt['reason']] = reasons.get(attempt['reason'], 0) + 1
            changed = []
            for i, (old, new) in enumerate(zip(before['peaks'], after['peaks'], strict=True)):
                require({k: v for k, v in old.items() if k != 'location'} == {k: v for k, v in new.items() if k != 'location'},
                        'Nonlocation peak metadata changed')
                require(i in allowed or old == new, 'An unselected/refused point changed')
                if old != new:
                    changed.append(i)
                    refs.append([before['camera'], before['frame'], i])
            require(changed == receipt['changed_peak_indices'], 'Changed-peak receipt differs')
        require(refs == result['modified_peak_refs'] and len(refs) == result['strict_measurements_checked'],
                'Changed-peak or strict-measurement count differs')
        modified += len(refs)
        strict += result['strict_measurements_checked']
        rows.append({'opaque_id': sid, 'accepted_pairs': accepted, 'modified_peaks': len(refs),
                     'admitted_before': result['admission_before']['admitted'],
                     'admitted_after': result['admission_after']['admitted']})
        for phase in ('initial', 'replay'):
            resources = read(OUT / phase / sid / 'resources.json')
            require(resources['address_space_limits'] == [2**31, 2**31]
                    and all(p['threads'] == 1 for p in resources['numerical_pools']), 'Resource configuration differs')
            require(resources['new_stage_s'] <= 20. and resources['peak_rss_bytes'] < 2**31, 'Resource gate failed')
            stages.append(resources['new_stage_s'])
            memory.append(resources['peak_rss_bytes'])
    accepted = sum(r['accepted_pairs'] for r in rows)
    lost = [r['opaque_id'] for r in rows if r['admitted_before'] and not r['admitted_after']]
    gained = [r['opaque_id'] for r in rows if r['admitted_after'] and not r['admitted_before']]
    for key, expected in {'accepted_pairs': accepted, 'modified_peaks': modified, 'strict_measurements_checked': strict,
                          'admitted_before': sum(r['admitted_before'] for r in rows),
                          'admitted_after': sum(r['admitted_after'] for r in rows),
                          'lost_admission': lost, 'newly_admitted': gained}.items():
        require(summary[key] == expected, f'Summary recount differs: {key}')
    require(summary['engineering_gate_passed'] == (accepted > 0)
            and summary['route_gate_passed'] == (accepted > 0 and not lost), 'Gate recount differs')
    output = {'kind': 'independent_public_smoke_recount_v1', 'registration_sha256': reg_sha,
              'all_checks_passed': True, 'scenes_checked': len(rows), 'frames_checked': frames_checked,
              'accepted_pairs_checked': accepted, 'modified_peaks_checked': modified,
              'strict_measurements_count_checked': strict, 'refusal_reasons': reasons,
              'rho_range': [min(r['rho'] for r in covariance), max(r['rho'] for r in covariance)] if covariance else None,
              'alpha_range': [min(r['alpha'] for r in covariance), max(r['alpha'] for r in covariance)] if covariance else None,
              'minimum_relative_pixel_dominance': min((r['pixel_min'] for r in covariance), default=None),
              'minimum_relative_tangent_dominance': min((r['tangent_min'] for r in covariance), default=None),
              'maximum_stage_s_both_runs': max(stages), 'maximum_peak_rss_bytes_both_runs': max(memory),
              'newly_admitted': gained, 'lost_admission': lost, 'deterministic_results_byte_identical': True,
              'engineering_gate_passed': summary['engineering_gate_passed'],
              'route_gate_passed': summary['route_gate_passed'],
              'association_solver_runs': 0, 'formal_scores': 0, 'private_truth_access': False}
    with (OUT / 'independent_review.json').open('xb') as stream:
        stream.write((json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
