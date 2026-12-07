"""Score the sealed exploratory bridge replay with the existing compact UA metric schema."""

import argparse
from pathlib import Path

import run_v4_ua_bridge_review as trial
from v4_candidate_artifacts import digest, load, require, write


SELF = Path(__file__).resolve()
SCORING_REG = trial.OUT / 'scoring_registration.json'
_original_score = trial.scene_score


def compact_scene_score(*args, **kwargs):
    # The frozen UA summary stores only counts, whereas score_scene returns
    # additional detailed edge fields. Keep its track details for the identity
    # audit and project its edges to the three published counts before equality.
    score = _original_score(*args, **kwargs)
    score['edges'] = {name: score['edges'][name] for name in ('TP', 'FP', 'FN')}
    return score


def scoring_registration():
    return {'kind': 'used_dev_bridge_compact_existing_metrics_v1',
            'prediction_lock_sha256': digest(trial.OUT / trial.PREDICTIONS),
            'trial_registration_sha256': digest(trial.OUT / trial.REGISTRATION),
            'scorer_sha256': digest(SELF),
            'prior_metric_sha256': digest(trial.ROOT / 'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py'),
            'projection': ['TP', 'FP', 'FN'], 'identity_checks_retain_full_track_details': True,
            'formal_truth_permitted': False}


def authorize():
    trial.verify_prediction_lock()
    require(not SCORING_REG.exists(), 'Scoring registration already exists')
    write(SCORING_REG, scoring_registration())
    trial.authorize()


def check_scoring_registration():
    require(load(SCORING_REG) == scoring_registration(), 'Scoring registration changed')


def score():
    check_scoring_registration()
    trial.scene_score = compact_scene_score
    trial.score()


def verify():
    check_scoring_registration()
    trial.scene_score = compact_scene_score
    trial.verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('authorize', 'score', 'verify'))
    args = parser.parse_args()
    {'authorize': authorize, 'score': score, 'verify': verify}[args.step]()
