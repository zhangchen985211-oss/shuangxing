"""Lower covariance multipliers for a calibration-aware tradeoff study."""

from v4_psf_transition_conditioned_scale_20261204 import (
    augment as _augment,
    configuration as _base_configuration,
)


SCALES = [0.05, 0.10, 0.20, 0.25]


def configuration():
    return {
        **_base_configuration(),
        'name': 'supported_transition_refined_marginal_low_scale_tradeoff_v1',
        'scales': SCALES,
        'scale_selection': 'fixed_before_generation; no_per_scale_post_score_tuning',
        'purpose': 'association_behavior_and_marginal_calibration_tradeoff_screen',
    }


def augment(baseline_frames, refined_frames, measurement_sources, inverse_k, *, scale):
    return _augment(baseline_frames, refined_frames, measurement_sources,
                    inverse_k, scale=scale)
