"""Truth-free, deterministic policy view for the preregistered G28 rule."""

import hashlib
import json
import math
import re


POLICY_ID = 'UA_G28'
THRESHOLD = 28.0
RULE = 'refuse UA candidate iff finite top2_gap < 28.0; preserve equality and non-candidates'
KIND = 'v4_c_ua_gap_policy_lock_v1'


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def sha256_value(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _gap(prediction, sid):
    _require(isinstance(prediction, dict) and prediction.get('state') == 'candidate_only',
             f'Candidate {sid} is missing a candidate-only prediction')
    gap = prediction.get('top2_gap')
    error = f'Candidate {sid} has an invalid top2_gap'
    _require(type(gap) in (int, float), error)
    try:
        gap = float(gap)
    except OverflowError as exc:
        raise ValueError(error) from exc
    _require(math.isfinite(gap) and gap >= 0, error)
    return gap


def decision(terminal, prediction, sid):
    """Return only a policy disposition; never inspect truth or mapping labels."""
    if terminal == 'candidate':
        gap = _gap(prediction, sid)
        if gap < THRESHOLD:
            return {'opaque_id': sid, 'raw_terminal': terminal, 'policy_terminal': 'refused',
                    'action': 'shadow_refused', 'top2_gap': gap}
        return {'opaque_id': sid, 'raw_terminal': terminal, 'policy_terminal': 'candidate',
                'action': 'preserve_candidate', 'top2_gap': gap}
    _require(prediction is None, f'Non-candidate {sid} has a saved prediction')
    _require(isinstance(terminal, str) and terminal in {
        'refused', 'undetermined', 'worker_error', 'wall_timeout', 'solver_timeout'
    }, f'Unexpected raw terminal for {sid}: {terminal!r}')
    return {'opaque_id': sid, 'raw_terminal': terminal, 'policy_terminal': terminal,
            'action': 'preserve_non_candidate', 'top2_gap': None}


def make_policy_lock(*, batch_id, roster, raw_prediction_lock_sha256,
                     registration_sha256, rows):
    """Create a byte-stable policy lock from already verified public predictions.

    ``rows`` must be in registered roster order and contain only ``opaque_id``,
    ``terminal`` and ``prediction``. It is intentionally independent of labels.
    """
    _require(isinstance(batch_id, str) and batch_id, 'Missing batch id')
    _require(isinstance(raw_prediction_lock_sha256, str) and re.fullmatch('[0-9a-f]{64}', raw_prediction_lock_sha256),
             'Invalid raw prediction lock digest')
    _require(isinstance(registration_sha256, str) and re.fullmatch('[0-9a-f]{64}', registration_sha256),
             'Invalid registration digest')
    _require(isinstance(roster, list) and all(isinstance(sid, str) and sid for sid in roster)
             and len(roster) == len(set(roster)), 'Invalid roster')
    _require(isinstance(rows, list) and len(rows) == len(roster), 'Policy rows do not cover the roster')
    decisions = []
    for sid, row in zip(roster, rows, strict=True):
        _require(isinstance(row, dict) and set(row) == {'opaque_id', 'terminal', 'prediction'},
                 f'Unexpected policy input fields: {sid}')
        _require(row['opaque_id'] == sid, 'Policy rows differ from the registered roster order')
        decisions.append(decision(row['terminal'], row['prediction'], sid))
    shadow_refused = [row['opaque_id'] for row in decisions if row['action'] == 'shadow_refused']
    preserved = [row['opaque_id'] for row in decisions if row['action'] == 'preserve_candidate']
    policy_refused = [row['opaque_id'] for row in decisions if row['policy_terminal'] == 'refused']
    return {
        'kind': KIND,
        'batch_id': batch_id,
        'policy_id': POLICY_ID,
        'rule': RULE,
        'threshold': THRESHOLD,
        'raw_prediction_lock_sha256': raw_prediction_lock_sha256,
        'registration_sha256': registration_sha256,
        'roster': list(roster),
        'rows': decisions,
        'counts': {
            'registered': len(roster),
            'raw_candidates': sum(row['raw_terminal'] == 'candidate' for row in decisions),
            'policy_candidates': len(preserved),
            'policy_refused': len(policy_refused),
            'shadow_refused': len(shadow_refused),
            'raw_non_candidates': sum(row['raw_terminal'] != 'candidate' for row in decisions),
        },
        'truth_opened': False,
        'solver_rerun': False,
        'output_policy': 'candidate_only',
    }


def verify_policy_lock(lock, *, batch_id, roster, raw_prediction_lock_sha256, registration_sha256, rows):
    """Replay verified raw rows supplied by the caller, never the lock's own rows."""
    expected = make_policy_lock(
        batch_id=batch_id, roster=roster,
        raw_prediction_lock_sha256=raw_prediction_lock_sha256,
        registration_sha256=registration_sha256,
        rows=rows,
    )
    _require(_canonical(lock) == _canonical(expected), 'Policy lock is not bound to the verified raw rows')
    return True
