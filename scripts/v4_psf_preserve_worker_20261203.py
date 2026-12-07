"""Pixel-only paired predictions for preserving-measurement refinement."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_info

import v4_joint_psf_predict_20261203 as frozen
from dualstar.f0 import F0Config, _peaks
from v4_psf_preserve_measurements_20261203 import select_result


ARMS = ('frozen_two_psf', 'legacy_refinement_policy', 'preserve_measurements_policy')
MODES = frozen.MODES


def forbidden(path):
    resolved = Path(path).resolve()
    return ('labels' in resolved.parts or 'private_truth' in str(resolved)
            or resolved.name.endswith('_truth.json'))


def predict_image(image, scales):
    prior = frozen.predict_image(image, scales)
    raw = _peaks(image.astype(np.float32), F0Config(thresholds=(5.,)))
    noise = float(np.median([p['noise_adu'] for p in raw])) if raw else None
    natural = select_result(image, prior['natural']['arms']['shared_shape'], noise, scales['shared_shape'])
    result = {}
    for mode, row in prior.items():
        control = row['arms']['shared_shape']
        legacy = control
        if mode == 'natural':
            preserve = natural
        elif natural['measurement_support'] == 'accepted_joint_model':
            preserve = {**deepcopy(natural), 'selection': 'preserve_supported_natural_measurements',
                        'extra_proposal_status': 'natural_solution_already_supported'}
        elif control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
            preserve = {**deepcopy(control), 'selection': 'accept_image_supported_extra_proposal',
                        'measurement_support': 'accepted_joint_model',
                        'extra_proposal_status': 'accepted_by_unchanged_joint_model'}
        else:
            preserve = {**deepcopy(natural), 'selection': 'retain_natural_measurements_after_extra_proposal_rejection',
                        'extra_proposal_status': control.get('joint_rejection_reason', 'no_supported_extra_pair')}
        for candidate in (legacy, preserve):
            if candidate['final_detection_count'] != len(candidate['final_points_px']):
                raise ValueError('Selection changed the number of detections')
        preserve = {**preserve, 'published_source': ('supported_alternative_image_proposal'
                    if preserve['selection'] == 'accept_image_supported_extra_proposal'
                    else 'natural_image_measurements_or_supported_refinement')}
        result[mode] = {**{k: v for k, v in row.items() if k != 'arms'},
            'proposal_metadata_scope': 'attempted seeds only; published coordinates and source are arm-specific', 'arms': {
            'frozen_two_psf': row['arms']['frozen_two_psf'],
            'legacy_refinement_policy': legacy,
            'preserve_measurements_policy': preserve}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    public, cfg_path = args.public.resolve(), args.config.resolve()

    def restriction(event, values):
        if event != 'open' or not isinstance(values[0], (str, bytes)):
            return
        path = Path(os.fsdecode(values[0]))
        if forbidden(path):
            raise RuntimeError('Prediction worker cannot open label/truth paths')
        if path.suffix == '.npz' and path.resolve() != public:
            raise RuntimeError('Unexpected image archive')

    sys.addaudithook(restriction)
    config_bytes = cfg_path.read_bytes()
    config = json.loads(config_bytes)
    scales = config['variance_scales']
    if set(scales) != set(frozen.ARMS) or any(not np.isfinite(v) or not 1 <= v <= 4 for v in scales.values()):
        raise ValueError('Unregistered calibration scales')
    threads = [p['num_threads'] for p in threadpool_info()]
    if not threads or set(threads) != {1}:
        raise ValueError('Expected numerical thread limit of one')
    public_sha = sha256(public.read_bytes()).hexdigest()
    with np.load(public, allow_pickle=False) as archive:
        if set(archive.files) != {'images', 'case_ids'}:
            raise ValueError('Worker accepts only pixels and opaque IDs')
        images, ids = archive['images'], archive['case_ids'].tolist()
    if len(ids) != len(set(ids)) or len(ids) != len(images):
        raise ValueError('Prediction roster mismatch')
    rows = []
    for i, (sid, image) in enumerate(zip(ids, images, strict=True), 1):
        rows.append({'case_id': sid, 'modes': predict_image(image, scales)})
        if i % 80 == 0:
            print(f'PRESERVE_PIXEL_PREDICTIONS {i}/{len(ids)}', flush=True)
    if sha256(public.read_bytes()).hexdigest() != public_sha or cfg_path.read_bytes() != config_bytes:
        raise ValueError('Input changed during prediction')
    report = {'kind': 'preserve_measurements_pixel_predictions_v1', 'public_sha256': public_sha,
              'config_sha256': sha256(config_bytes).hexdigest(), 'labels_opened': False,
              'project_truth_opened': False, 'threads': threads, 'rows': rows}
    with args.output.open('xb') as stream:
        stream.write(frozen.encode(report))
    print(f'PRESERVE_PIXEL_PREDICTIONS_COMPLETE n={len(rows)} sha256={sha256(frozen.encode(report)).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
