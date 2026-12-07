"""Pixel-only prediction process for the synthetic joint-PSF mechanism study."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from threadpoolctl import threadpool_info

from dualstar.f0 import F0Config, _localize, _peaks
from v4_cu_f0_doublefit_full_tracking_worker_20261124 import refit_frame
from v4_cu_f0_doublefit_worker_20261124 import TOY_FILENAME, _fit_from_frozen_source
from v4_joint_psf_model_20261203 import SHAPES, predict_pair


ARMS = ('independent_f0', 'frozen_two_psf', *SHAPES)
MODES = ('natural', 'second_proposal_stress')


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def proposals(image, raw_peaks, mode, cfg):
    if mode == 'natural' or len(raw_peaks) > 2 or not raw_peaks:
        return raw_peaks
    first = raw_peaks[0]
    background = median_filter(image.astype(np.float32), cfg.background_window, mode='reflect')
    response = gaussian_filter(image.astype(np.float32) - background, cfg.filter_sigma_px, mode='reflect')
    v, u = np.mgrid[:image.shape[0], :image.shape[1]]
    allowed = ((u - first['seed_u'])**2 + (v - first['seed_v'])**2 > cfg.nms_radius_px**2)
    allowed &= ((u >= cfg.edge_margin_px) & (v >= cfg.edge_margin_px)
                & (u < image.shape[1] - cfg.edge_margin_px) & (v < image.shape[0] - cfg.edge_margin_px))
    ranked = np.where(allowed, response, -np.inf)
    y, x = np.unravel_index(np.argmax(ranked), ranked.shape)
    score = float(response[y, x] / first['noise_adu'])
    if score < 5.:
        return [first]
    second = {'seed_u': int(x), 'seed_v': int(y), 'score': score, 'noise_adu': first['noise_adu'],
              'peak_adu': float(image[y, x]), 'local_background_adu': float(background[y, x]),
              'filtered_peak_adu': float(response[y, x]), 'nms_suppressed_peaks': 0}
    return [first, second]


def independent_f0(localizations):
    usable = [p for p in localizations if p['status'] == 'ok' and p['score'] >= 5. and not any(p['flags'].values())]
    evidence = {'final_detection_count': len(usable),
                'final_points_px': [[p['location']['u'], p['location']['v']] for p in usable],
                'localization_statuses': [p['status'] for p in localizations]}
    if len(localizations) != 2:
        return {**evidence, 'accepted': False, 'reason': 'not_two_localizations'}
    if len(usable) != 2:
        return {**evidence, 'accepted': False, 'reason': 'invalid_or_flagged_single_fit'}
    covariance = np.zeros((4, 4))
    for i, p in enumerate(localizations):
        covariance[2*i:2*i+2, 2*i:2*i+2] = p['location']['covariance_px2']
    return {**evidence, 'accepted': True, 'reason': None,
            'points_px': [[p['location']['u'], p['location']['v']] for p in localizations],
            'joint_center_covariance_px2': covariance.tolist(),
            'covariance_limitation': 'block_diagonal_approximation_for_overlapping_single_source_fits'}


def frozen_frontend(image, localizations, inv_k, model):
    updated, attempts = refit_frame(image, localizations, inv_k, model)
    result = independent_f0(updated)
    result['frontend_attempts'] = attempts
    result['fit_path'] = 'frozen_two_psf' if any(a['accepted'] for a in attempts) else 'unchanged_f0'
    return result


def predict_image(image, scales):
    cfg = F0Config(thresholds=(5.,))
    raw_peaks = _peaks(image.astype(np.float32), cfg)
    inv_k = np.array([[.001, 0, -.018], [0, .001, -.018], [0, 0, 1.]])
    frozen_model = SimpleNamespace(**_fit_from_frozen_source(Path(__file__).with_name(TOY_FILENAME)).__globals__)
    localized = {}
    outputs = {}
    for mode in MODES:
        peaks = proposals(image, raw_peaks, mode, cfg)
        for peak in peaks:
            key = json.dumps(peak, sort_keys=True)
            if key not in localized:
                localized[key] = _localize(image.astype(np.float32), peak, inv_k, cfg)
        singles = [localized[json.dumps(p, sort_keys=True)] for p in peaks]
        seeds = [[p['seed_u'], p['seed_v']] for p in peaks]
        eligible = len(peaks) == 2 and math.dist(*seeds) <= 4.
        eligible &= all(p['score'] >= 5 for p in peaks)
        row = {'detected_seed_count': len(raw_peaks), 'proposal_count': len(peaks),
               'seed_positions_px': seeds, 'eligible_seed_pair': eligible,
               'single_fit_statuses': [p['status'] for p in singles], 'arms': {}}
        row['arms']['independent_f0'] = independent_f0(singles)
        row['arms']['frozen_two_psf'] = frozen_frontend(image, singles, inv_k, frozen_model)
        for arm in SHAPES:
            # Preserve the existing single-peak split path and unchanged good
            # detections. The experimental difference is a two-seed joint fit.
            if eligible:
                result = predict_pair(image, seeds, float(np.median([p['noise_adu'] for p in peaks])), arm)
                if result['accepted']:
                    result['fit_path'] = 'new_two_seed_joint_fit'
                    result['final_detection_count'] = 2
                    result['final_points_px'] = result['points_px']
                else:
                    result = {**row['arms']['frozen_two_psf'], 'fit_path': 'frozen_fallback_after_joint_rejection',
                              'joint_rejection_reason': result['reason']}
            else:
                result = {**row['arms']['frozen_two_psf'], 'fit_path': 'frozen_fallback_no_seed_pair'}
            row['arms'][arm] = result
        for arm, result in row['arms'].items():
            if result['accepted']:
                covariance = np.asarray(result['joint_center_covariance_px2'])
                result['calibrated_joint_center_covariance_px2'] = (scales[arm] * covariance).tolist()
                result['calibration_variance_scale'] = scales[arm]
        outputs[mode] = row
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    public, config_path = args.public.resolve(), args.config.resolve()

    def restrict(event, parameters):
        if event != 'open' or not isinstance(parameters[0], (str, bytes)):
            return
        path = Path(os.fsdecode(parameters[0]))
        text = path.as_posix()
        if '/labels/' in text or 'private_truth' in text or path.name.endswith('_truth.json'):
            raise RuntimeError('Prediction process cannot access labels or project truth')
        if path.suffix == '.npz' and path.resolve() != public:
            raise RuntimeError('Unexpected image archive in the pixel-only prediction process')

    sys.addaudithook(restrict)
    config_bytes = config_path.read_bytes()
    config_sha = sha256(config_bytes).hexdigest()
    config = json.loads(config_bytes)
    if set(config['variance_scales']) != set(ARMS) or any(not 1 <= x <= 4 for x in config['variance_scales'].values()):
        raise ValueError('Unregistered covariance scale')
    threads = [r['num_threads'] for r in threadpool_info()]
    if not threads or set(threads) != {1}:
        raise ValueError('Numerical library thread count differs')
    initial_sha = sha256(public.read_bytes()).hexdigest()
    with np.load(public, allow_pickle=False) as archive:
        if set(archive.files) != {'images', 'case_ids'}:
            raise ValueError('Only images and opaque IDs may enter prediction')
        images, ids = archive['images'], archive['case_ids'].tolist()
    if len(images) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Prediction roster differs')
    rows = []
    for index, (sid, image) in enumerate(zip(ids, images, strict=True), 1):
        rows.append({'case_id': sid, 'modes': predict_image(image, config['variance_scales'])})
        if index % 80 == 0:
            print(f'PIXEL_PREDICTIONS {index}/{len(ids)}', flush=True)
    if sha256(public.read_bytes()).hexdigest() != initial_sha:
        raise ValueError('Public images changed during prediction')
    if config_path.read_bytes() != config_bytes:
        raise ValueError('Worker configuration changed during prediction')
    report = {'kind': 'synthetic_joint_psf_pixel_predictions_v1', 'public_sha256': initial_sha,
              'config_sha256': config_sha,
              'private_truth_opened': False, 'label_files_opened': False,
              'numerical_library_threads': threads, 'rows': rows}
    with args.output.open('xb') as stream:
        stream.write(encode(report))
    print(f'PIXEL_PREDICTIONS_LOCKABLE cases={len(rows)} sha256={sha256(encode(report)).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
