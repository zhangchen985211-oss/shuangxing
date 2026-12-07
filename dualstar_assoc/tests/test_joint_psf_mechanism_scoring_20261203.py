"""Independent hand-solvable checks of image errors and joint coverage."""

from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import run_v4_joint_psf_mechanism_20261203 as study
import v4_joint_psf_predict_20261203 as predictor
from v4_joint_psf_fixtures_20261203 import plan, render


def prediction():
    covariance = [[2., 0., 1., 0.], [0., 1., 0., .25],
                  [1., 0., 2., 0.], [0., .25, 0., 1.]]
    return {'accepted': True, 'points_px': [[1., 0.], [4., 0.]],
            'joint_center_covariance_px2': covariance,
            'calibrated_joint_center_covariance_px2': (2 * np.asarray(covariance)).tolist()}


def test_joint_nees_uses_correlation_and_variance_scale_without_changing_points():
    p = prediction()
    original = deepcopy(p)
    row = study.score_pair(p, [[0., 0.], [3., 0.]])
    # Error [1,0,1,0] lies along the common x eigenmode of variance 3.
    assert row['raw_nees4'] == pytest.approx(2/3)
    assert row['calibrated_nees4'] == pytest.approx(1/3)
    assert row['rms_error_px'] == row['max_error_px'] == 1.
    assert not row['resolved'] and p == original


def test_ground_truth_order_has_no_effect_on_unordered_pair_scoring():
    a = study.score_pair(prediction(), [[0., 0.], [3., 0.]])
    b = study.score_pair(prediction(), [[3., 0.], [0., 0.]])
    assert a == b


def test_rejection_and_wrong_source_count_do_not_create_covariance_observations():
    assert study.score_pair({'accepted': False}, [[0., 0.], [3., 0.]]) is None
    assert study.score_pair(prediction(), [[0., 0.]]) is None


def test_joint_coverage_counts_images_not_individual_coordinate_components():
    row = {'raw_nees4': 12., 'calibrated_nees4': 6.}
    coverage = study.coverage([row] * 50)
    assert coverage['n'] == 50
    assert coverage['raw_coverage95'] == 0.
    assert coverage['coverage95'] == coverage['coverage90'] == 1.
    assert .9 < coverage['coverage95_wilson95'][0] < 1.
    assert study.coverage([])['coverage95'] is None


def test_single_seed_preserves_existing_frozen_split_path():
    raw, _ = render(plan('smoke')[0])
    output = predictor.predict_image(raw, {a: 1. for a in predictor.ARMS})['natural']
    assert output['proposal_count'] == 1
    frozen = output['arms']['frozen_two_psf']
    assert frozen['accepted']
    for arm in ('fixed_width', 'shared_shape'):
        assert output['arms'][arm]['points_px'] == frozen['points_px']
        assert output['arms'][arm]['fit_path'] == 'frozen_fallback_no_seed_pair'


def test_joint_quality_rejection_preserves_frozen_result_and_marks_the_fallback(monkeypatch):
    raw, _ = render(plan('smoke')[0])
    monkeypatch.setattr(predictor, 'predict_pair', lambda *args: {'accepted': False, 'reason': 'model_residual'})
    output = predictor.predict_image(raw, {a: 1. for a in predictor.ARMS})['second_proposal_stress']
    for arm in ('fixed_width', 'shared_shape'):
        assert output['arms'][arm]['points_px'] == output['arms']['frozen_two_psf']['points_px']
        assert output['arms'][arm]['fit_path'] == 'frozen_fallback_after_joint_rejection'
        assert output['arms'][arm]['joint_rejection_reason'] == 'model_residual'


def test_three_outputs_on_single_source_are_not_hidden_by_pair_rejection():
    peaks = [{'status': 'ok', 'score': 8., 'flags': {'merged': False},
              'location': {'u': float(x), 'v': 0., 'covariance_px2': np.eye(2).tolist()}}
             for x in (1, 2, 3)]
    result = predictor.independent_f0(peaks)
    assert not result['accepted'] and result['final_detection_count'] == 3
    assert study.multiple_source_claim_is_wrong(result, [[1., 0.]])
    assert not study.multiple_source_claim_is_wrong(result, [[1., 0.], [2., 0.], [3., 0.]])


def test_worker_refuses_changed_config_instead_of_relabeling_used_scales(tmp_path):
    public, config, output = (tmp_path / name for name in ('public.npz', 'config.json', 'output.json'))
    np.savez(public, images=np.zeros((1, 37, 37), dtype=np.uint16), case_ids=np.array(['X0001']))
    config.write_text(json.dumps({'variance_scales': {a: 1. for a in predictor.ARMS}}))
    code = '''
import json,sys
from pathlib import Path
import v4_joint_psf_predict_20261203 as worker
def changed_config(image,scales):
    cfg=Path(sys.argv[4])
    cfg.write_text(json.dumps({'variance_scales': {a:2. for a in worker.ARMS}}))
    return {}
worker.predict_image=changed_config
sys.argv=['worker','--public',sys.argv[1],'--config',sys.argv[2],'--output',sys.argv[3]]
worker.main()
'''
    env = dict(os.environ)
    env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['PYTHONPATH'] = os.pathsep.join((str(Path(predictor.__file__).parent.parent / 'dualstar_assoc'),
                                       str(Path(predictor.__file__).parent)))
    process = subprocess.run([sys.executable, '-c', code, str(public), str(config), str(output)],
                             env=env, capture_output=True, text=True)
    assert process.returncode != 0 and 'configuration changed during prediction' in process.stderr
    assert not output.exists()
