"""Tests for the corrected ID-keyed label scoring adapter."""

from copy import deepcopy

from v4_psf_mode_disagreement_fixtures_20261203 import plan,render
from v4_psf_mode_disagreement_20261203 import augment
from score_v4_psf_mode_disagreement_20261203 import score_rows,evaluate_rows
from v4_psf_temporal_guard_20261203 import ARMS,private_tracker


def test_scores_id_keyed_labels_only_after_prediction_map_is_complete():
    public,labels=render(plan()[8])
    augmented,_=augment(public['baseline_frames'],public['refined_frames'],
                        __import__('v4_psf_mode_disagreement_fixtures_20261203').mechanism.INVERSE)
    tracker=private_tracker(ARMS[1])
    predictions={public['id']:{}}
    for arm,frames,source in (('baseline',public['baseline_frames'],'baseline'),
                              ('refined',public['refined_frames'],'refined'),
                              ('disagreement_augmented',augmented,'refined')):
        predictions[public['id']][arm]={'source':source,'tracking':tracker.track_camera(frames,5.,tracker.TrackingConfig())}
    before=(deepcopy(public),deepcopy(labels),deepcopy(predictions))
    rows=score_rows([public],{public['id']:predictions[public['id']]},{public['id']:labels})
    assert len(rows)==1 and rows[0]['id']==public['id']
    assert rows[0]['refined']['point_counts']==rows[0]['disagreement_augmented']['point_counts']
    assert (public,labels,predictions)==before
    evaluation=evaluate_rows(rows, registration_sha256='unit', prediction_lock_sha256='unit')
    assert evaluation['cases']==1 and evaluation['project_metrics_updated'] is False
