"""Audit parent-aware covariance intervention on cached UF development streams.

This is a diagnostic bridge.  It does not change the production tracker,
formal V4 results, or the public test data.  The cached refined stream may
contain two children for one baseline peak; ``doublefit_parent`` is used to
align those children before comparing measurements.
"""

from collections import Counter
from copy import deepcopy
import argparse
import json
from pathlib import Path
import time

import numpy as np

import dualstar.f0_tracking as tracker
from dualstar.f0 import _bearing
from dualstar.f0_tracking import TrackingConfig
import v4_1_full_dev_worker as full
import v4_psf_internal_covariance_conservative_path_pair_guard_20261204 as guard


ROOT = Path(__file__).resolve().parents[1]
ROOTS = (
    ROOT / 'runs/20261126_v4_fullwindow_refit_v1/predictions/UF',
    ROOT / 'runs/20261126_v4_uf_stratified_v1/predictions/UF',
)
THRESHOLD = 5.0
SCALE = 0.10
TARGETS = {
    ('S2749', 'B'), ('S8818', 'B'), ('S0878', 'B'), ('S3459', 'A'),
    ('S4854', 'A'), ('S5450', 'A'), ('S5450', 'B'), ('S6744', 'B'),
}


def _parent_map(base_peaks, refined_peaks):
    parents = []
    covered = set()
    exact_matches = []
    split_counts = Counter()
    for refined_index, refined in enumerate(refined_peaks):
        if 'doublefit_parent' in refined:
            parent = refined['doublefit_parent']
            if type(parent) is not int or not 0 <= parent < len(base_peaks):
                raise ValueError(f'bad doublefit_parent at refined peak {refined_index}')
            if refined.get('status') != 'ok':
                raise ValueError(f'split child is not ok at refined peak {refined_index}')
            parents.append(parent)
            covered.add(parent)
            split_counts[parent] += 1
            continue
        matches = [index for index, base in enumerate(base_peaks)
                   if index not in covered and refined == base]
        if len(matches) != 1:
            raise ValueError(
                f'unmatched unsplit peak at refined peak {refined_index}; '
                f'exact_matches={matches}')
        parent = matches[0]
        parents.append(parent)
        covered.add(parent)
        exact_matches.append({'refined_peak': refined_index, 'parent': parent})
    missing = sorted(set(range(len(base_peaks))) - covered)
    if missing:
        raise ValueError(f'baseline parents missing {missing}')
    return parents, {
        'split_counts': dict(sorted(split_counts.items())),
        'exact_matches': exact_matches,
        'covered_parent_count': len(covered),
        'baseline_peak_count': len(base_peaks),
        'refined_peak_count': len(refined_peaks),
    }


def _camera_input(sid, run):
    path = (ROOT / 'data/v4_fresh_dev' / run / 'payload/anonymous_stage'
            / sid / 'algorithm_input/camera.json')
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'missing camera input: {path}')
    return path


def _support_sources(receipt_frames, refined_frames):
    by_key = {(frame['camera'], frame['frame']): frame for frame in receipt_frames}
    sources = []
    for frame in refined_frames:
        receipt = by_key[(frame['camera'], frame['frame'])]
        sources.append({
            'frame': frame['frame'],
            'pair_fit_supported': any(
                attempt.get('accepted') is True
                for attempt in receipt.get('attempts', [])),
        })
    return sources


def _transition_mask(refined_frames, sources):
    supported = [source['pair_fit_supported'] for source in sources]
    return [bool(supported[index] and (
        (index > 0 and supported[index - 1] != supported[index])
        or (index + 1 < len(supported)
            and supported[index + 1] != supported[index])))
        for index in range(len(supported))]


def _augment(base_frames, refined_frames, sources, inverse_k):
    if not (len(base_frames) == len(refined_frames) == len(sources)) or not refined_frames:
        raise ValueError('frame stream lengths differ or are empty')
    output = deepcopy(refined_frames)
    mask = _transition_mask(refined_frames, sources)
    receipts = []
    counts = Counter()
    for base, refined, updated, apply in zip(
            base_frames, refined_frames, output, mask, strict=True):
        if ({key: value for key, value in base.items() if key != 'peaks'}
                != {key: value for key, value in refined.items() if key != 'peaks'}):
            raise ValueError('frame metadata differs')
        parents, mapping = _parent_map(base['peaks'], refined['peaks'])
        row = {
            'camera': refined['camera'],
            'frame': refined['frame'],
            'transition_applied': bool(apply),
            'parent_mapping': mapping,
            'peaks': [],
        }
        for refined_index, (refined_peak, output_peak, parent) in enumerate(
                zip(refined['peaks'], updated['peaks'], parents, strict=True)):
            base_peak = base['peaks'][parent]
            base_location = base_peak.get('location')
            refined_location = refined_peak.get('location')
            receipt = {'refined_peak': refined_index, 'parent': parent, 'applied': False}
            if not isinstance(base_location, dict) or not isinstance(refined_location, dict):
                if base_peak == refined_peak:
                    receipt['skip_reason'] = 'identical_locationless'
                elif ('doublefit_parent' in refined_peak
                      and isinstance(refined_location, dict)
                      and not isinstance(base_location, dict)):
                    receipt['skip_reason'] = 'baseline_parent_locationless_split'
                    counts['baseline_parent_locationless_split'] += 1
                else:
                    raise ValueError(
                        f'true locationless mismatch at refined peak {refined_index}, '
                        f'parent {parent}')
                row['peaks'].append(receipt)
                continue

            delta = (np.asarray([refined_location['u'], refined_location['v']], dtype=float)
                     - np.asarray([base_location['u'], base_location['v']], dtype=float))
            receipt['delta_xy_px'] = delta.tolist()
            if not apply:
                receipt['skip_reason'] = 'outside_transition_mask'
                row['peaks'].append(receipt)
                continue

            covariance = np.asarray(refined_location['covariance_px2'], dtype=float)
            if (covariance.shape != (2, 2) or not np.isfinite(covariance).all()
                    or not np.array_equal(covariance, covariance.T)
                    or np.linalg.eigvalsh(covariance)[0] <= 0):
                raise ValueError(f'invalid refined covariance at {refined_index}')
            added = SCALE * np.outer(delta, delta)
            total = .5 * (covariance + added + covariance.T + added.T)
            if np.linalg.eigvalsh(total)[0] <= 0:
                raise ValueError(f'non-SPD augmented covariance at {refined_index}')
            bearing, basis, tangent = _bearing(
                float(refined_location['u']), float(refined_location['v']), total, inverse_k)
            tangent = .5 * (tangent + tangent.T)
            output_peak['location'].update(
                bearing=bearing.tolist(), tangent_basis=basis.tolist(),
                covariance_px2=total.tolist(), covariance_tangent_rad2=tangent.tolist())
            receipt.update(applied=True, added_covariance_px2=added.tolist())
            counts['applied_peaks'] += 1
            counts['nonzero_delta_peaks'] += int(np.linalg.norm(delta) > 1e-12)
            row['peaks'].append(receipt)
        receipts.append(row)
    return output, mask, receipts, counts


def audit(out_path):
    paths = sorted({path for root in ROOTS for path in root.glob('S*/payload/result.json')})
    configuration = TrackingConfig(**full.job_config()['tracking'])
    rows = []
    counts = Counter()
    started = time.monotonic()
    for path in paths:
        result = json.loads(path.read_text())
        sid = result['opaque_id']
        run = path.parents[4].name
        refined_all = result['tracking']['frames']
        base_all = result['frontend_refit']['baseline_frames']
        receipt_frames = result['frontend_refit']['frames']
        row = {'run': run, 'sid': sid, 'camera': {}}
        for camera in ('A', 'B'):
            refined = [frame for frame in refined_all if frame['camera'] == camera]
            base = [frame for frame in base_all if frame['camera'] == camera]
            sources = _support_sources(receipt_frames, refined)
            detail = {
                'support_true': sum(source['pair_fit_supported'] for source in sources),
                'supported_frames': [frame['frame'] for frame, source in
                                    zip(refined, sources, strict=True)
                                    if source['pair_fit_supported']],
            }
            try:
                camera_json = json.loads(_camera_input(sid, run).read_text())
                inverse_k = np.linalg.inv(np.asarray(camera_json['K'], dtype=float))
                effective, mask, receipts, local_counts = _augment(
                    base, refined, sources, inverse_k)
                guarded = guard.track_camera_window_guard(
                    refined, effective, THRESHOLD, configuration, tracker)
                selection = guarded['selection_receipt']
                raw = guarded['raw_effective_tracking']
                refined_tracking = guarded['refined_tracking']
                changed = raw != refined_tracking
                detail.update({
                    'status': 'ok',
                    'transition_frames': [frame['frame'] for frame, applied in
                                          zip(refined, mask, strict=True) if applied],
                    'transition_frame_count': sum(mask),
                    'applied_peaks': local_counts['applied_peaks'],
                    'nonzero_delta_peaks': local_counts['nonzero_delta_peaks'],
                    'baseline_parent_locationless_split': local_counts[
                        'baseline_parent_locationless_split'],
                    'raw_changed': changed,
                    'selected_source': selection['selected_source'],
                    'ambiguity_subset': selection['ambiguity_subset_passed'],
                    'paths_retained': selection['refined_paths_retained'],
                    'pairs_non_decrease': selection['track_pair_count_non_decrease'],
                    'refined_pairs': selection['refined_track_pair_count'],
                    'effective_pairs': selection['effective_track_pair_count'],
                    'refined_paths': selection['refined_complete_endpoint_path_count'],
                    'effective_paths': selection['effective_complete_endpoint_path_count'],
                    'mapping_summary': {
                        'frames': len(receipts),
                        'split_parent_events': sum(
                            sum(frame['parent_mapping']['split_counts'].values())
                            for frame in receipts),
                        'max_children_per_parent': max((
                            max(frame['parent_mapping']['split_counts'].values())
                            if frame['parent_mapping']['split_counts'] else 0)
                            for frame in receipts),
                    },
                })
                counts['ok'] += 1
                counts['selected_' + selection['selected_source']] += 1
                counts['raw_changed_' + str(changed)] += 1
                counts['transition_frames_' + str(sum(mask))] += 1
                counts['baseline_parent_locationless_split_' + str(bool(
                    local_counts['baseline_parent_locationless_split']))] += 1
                if (sid, camera) in TARGETS:
                    detail['target_mapping_receipts'] = receipts
            except Exception as exc:  # retain failure attribution for every stream
                detail.update({'status': 'error', 'error': repr(exc)})
                counts['error_' + type(exc).__name__] += 1
            row['camera'][camera] = detail
        rows.append(row)
    summary = {
        'kind': 'project_development_generalized_parent_mapping_compatibility_screen_v3',
        'scope': 'cached v4 UF development frame streams; parent-aware one-to-many mapping from existing doublefit_parent provenance; diagnostic only; no production wiring',
        'scene_count': len(paths),
        'camera_count': 2 * len(paths),
        'scale': SCALE,
        'proxy_support': 'any accepted full-window doublefit attempt in frame receipt',
        'method_changes_from_v1': [
            'align refined split children by doublefit_parent before comparing to baseline',
            'permit unchanged locationless unsplit peaks',
            'do not apply covariance displacement when a split parent has no baseline location; preserve refined measurement and record reason',
        ],
        'counts': dict(sorted(counts.items())),
        'rows': rows,
        'elapsed_s': time.monotonic() - started,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/20261204_project_development_generalized_parent_mapping_screen_v3.json')
    args = parser.parse_args()
    summary = audit(args.out.resolve())
    print(json.dumps({
        'artifact': str(args.out.resolve()),
        'scene_count': summary['scene_count'],
        'camera_count': summary['camera_count'],
        'counts': summary['counts'],
        'elapsed_s': summary['elapsed_s'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
