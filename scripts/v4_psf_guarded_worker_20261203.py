"""Pixel-only paired predictions for the guarded-fallback synthetic study."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_info

from dualstar.f0 import F0Config, _peaks
import v4_joint_psf_predict_20261203 as frozen
from v4_psf_guarded_fallback_20261203 import select_result


ARMS = ('frozen_two_psf', 'legacy_fallback', 'guarded_fallback')
MODES = frozen.MODES


def forbidden_input_path(path):
    resolved = Path(path).resolve()
    return ('labels' in resolved.parts or 'private_truth' in str(resolved)
            or resolved.name.endswith('_truth.json'))


def predict_image(image, scales):
    original = frozen.predict_image(image, scales)
    raw = _peaks(image.astype(np.float32), F0Config(thresholds=(5.,)))
    noise = float(np.median([p['noise_adu'] for p in raw])) if raw else None
    output = {}
    for mode in MODES:
        row = original[mode]
        control = row['arms']['shared_shape']
        if control['final_detection_count'] == 2 and noise is None:
            raise ValueError('A fallback pair has no source image detection')
        output[mode] = {**{k: v for k, v in row.items() if k != 'arms'}, 'arms': {
            'frozen_two_psf': row['arms']['frozen_two_psf'], 'legacy_fallback': control,
            'guarded_fallback': select_result(image, control, noise, scales['shared_shape'])}}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    public, cfg_path = args.public.resolve(), args.config.resolve()

    def restrict(event, parameters):
        if event != 'open' or not isinstance(parameters[0], (str, bytes)):
            return
        path = Path(os.fsdecode(parameters[0]))
        if forbidden_input_path(path):
            raise RuntimeError('Synthetic prediction cannot open labels or project truth')
        if path.suffix == '.npz' and path.resolve() != public:
            raise RuntimeError('Unexpected image archive')

    sys.addaudithook(restrict)
    config_bytes = cfg_path.read_bytes()
    config = json.loads(config_bytes)
    scales = config['variance_scales']
    if set(scales) != set(frozen.ARMS) or any(not np.isfinite(v) or not 1 <= v <= 4 for v in scales.values()):
        raise ValueError('Covariance scales differ from the frozen configuration')
    pools = [p['num_threads'] for p in threadpool_info()]
    if not pools or set(pools) != {1}:
        raise ValueError('Single numerical thread per library is required')
    public_sha = sha256(public.read_bytes()).hexdigest()
    with np.load(public, allow_pickle=False) as archive:
        if set(archive.files) != {'images', 'case_ids'}:
            raise ValueError('Prediction input must contain only pixels and opaque IDs')
        images, ids = archive['images'], archive['case_ids'].tolist()
    if len(images) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Prediction roster is inconsistent')
    rows = []
    for index, (sid, image) in enumerate(zip(ids, images, strict=True), 1):
        rows.append({'case_id': sid, 'modes': predict_image(image, scales)})
        if index % 80 == 0:
            print(f'GUARDED_PIXEL_PREDICTIONS {index}/{len(ids)}', flush=True)
    if cfg_path.read_bytes() != config_bytes or sha256(public.read_bytes()).hexdigest() != public_sha:
        raise ValueError('Prediction input/configuration changed during computation')
    report = {'kind': 'guarded_fallback_paired_pixel_predictions_v1', 'public_sha256': public_sha,
              'config_sha256': sha256(config_bytes).hexdigest(), 'label_files_opened': False,
              'project_truth_opened': False, 'numerical_threads': pools, 'rows': rows}
    with args.output.open('xb') as stream:
        stream.write(frozen.encode(report))
    print(f'GUARDED_PREDICTIONS_COMPLETE n={len(rows)} sha256={sha256(frozen.encode(report)).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
