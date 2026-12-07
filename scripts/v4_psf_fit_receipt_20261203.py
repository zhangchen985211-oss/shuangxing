"""Observe the selected frozen numerical fit to retain its pixel RMS.

The private module executes the unchanged fitter and all its gates. The
least-squares observer returns the same results and only records them;
it does not add starts, alter the objective or refit the selected solution.
"""

import importlib.util
from pathlib import Path

import numpy as np


def predict_pair(image, inputs, noise, shape_model='shared_shape'):
    source = Path(__file__).with_name('v4_joint_psf_model_20261203.py')
    spec = importlib.util.spec_from_file_location('_psf_receipt_private_fitter', source)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    original = model.least_squares
    observed = []

    def observe(*args, **kwargs):
        fit = original(*args, **kwargs)
        observed.append(fit)
        return fit

    model.least_squares = observe
    result = model.predict_pair(image, inputs, noise, shape_model)
    if not result['accepted']:
        return result
    chosen = observed[1 + result['selected_start']]
    center = np.rint(np.mean(np.asarray(inputs, dtype=float), axis=0)).astype(int)
    x, y = map(int, center)
    expected_points = np.array([chosen.x[:2], chosen.x[3:5]]) + center
    if not np.array_equal(expected_points, np.asarray(result['points_px'])):
        raise ValueError('Observed numerical solution differs from the frozen selected fit')
    expected, _ = model.model_and_jacobian(chosen.x, shape_model)
    pixels = image[y-5:y+6, x-5:x+6].astype(float).ravel()
    return {**result, 'residual_rms_adu': float(np.sqrt(np.mean((expected-pixels)**2))),
            'residual_provenance': 'same_frozen_selected_solution; no_additional_fit'}
