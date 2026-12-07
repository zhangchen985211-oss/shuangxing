import pytest

from v4_c_ua_gap_policy_20261130 import make_policy_lock, verify_policy_lock


def candidate(sid, gap):
    return {'opaque_id': sid, 'terminal': 'candidate',
            'prediction': {'state': 'candidate_only', 'top2_gap': gap}}


def refused(sid):
    return {'opaque_id': sid, 'terminal': 'refused', 'prediction': None}


def test_gap_rule_is_strict_and_equality_is_preserved():
    roster = ['S0001', 'S0002', 'S0003', 'S0004']
    lock = make_policy_lock(batch_id='new', roster=roster,
                            raw_prediction_lock_sha256='a' * 64,
                            registration_sha256='b' * 64,
                            rows=[candidate('S0001', 27.999), candidate('S0002', 28.0),
                                  candidate('S0003', 28.001), refused('S0004')])
    assert lock['rows'] == [
        {'opaque_id': 'S0001', 'raw_terminal': 'candidate', 'policy_terminal': 'refused',
         'action': 'shadow_refused', 'top2_gap': 27.999},
        {'opaque_id': 'S0002', 'raw_terminal': 'candidate', 'policy_terminal': 'candidate',
         'action': 'preserve_candidate', 'top2_gap': 28.0},
        {'opaque_id': 'S0003', 'raw_terminal': 'candidate', 'policy_terminal': 'candidate',
         'action': 'preserve_candidate', 'top2_gap': 28.001},
        {'opaque_id': 'S0004', 'raw_terminal': 'refused', 'policy_terminal': 'refused',
         'action': 'preserve_non_candidate', 'top2_gap': None},
    ]
    assert lock['counts'] == {
        'registered': 4, 'raw_candidates': 3, 'policy_candidates': 2,
        'policy_refused': 2, 'shadow_refused': 1, 'raw_non_candidates': 1,
    }


@pytest.mark.parametrize('gap', [-1.0, float('nan'), float('inf'), None, '28', True, 10**400])
def test_invalid_candidate_gap_is_rejected(gap):
    with pytest.raises(ValueError, match='invalid top2_gap'):
        make_policy_lock(batch_id='new', roster=['S0001'],
                         raw_prediction_lock_sha256='a' * 64,
                         registration_sha256='b' * 64,
                         rows=[candidate('S0001', gap)])


def test_non_candidate_cannot_carry_prediction():
    with pytest.raises(ValueError, match='saved prediction'):
        make_policy_lock(batch_id='new', roster=['S0001'],
                         raw_prediction_lock_sha256='a' * 64,
                         registration_sha256='b' * 64,
                         rows=[{'opaque_id': 'S0001', 'terminal': 'refused',
                                'prediction': {'state': 'candidate_only', 'top2_gap': 29.0}}])


def test_policy_lock_replay_is_bound_to_raw_lock_and_registration():
    roster = ['S0001', 'S0002']
    raw = 'a' * 64
    reg = 'b' * 64
    inputs = dict(batch_id='new', roster=roster, raw_prediction_lock_sha256=raw, registration_sha256=reg)
    genuine = [candidate('S0001', 27.5), refused('S0002')]
    lock = make_policy_lock(**inputs, rows=genuine)
    assert verify_policy_lock(lock, **inputs, rows=genuine)
    with pytest.raises(ValueError, match='bound'):
        verify_policy_lock(lock, **{**inputs, 'raw_prediction_lock_sha256': 'c' * 64}, rows=genuine)

    fabricated = make_policy_lock(**inputs, rows=[candidate('S0001', 29.0), refused('S0002')])
    with pytest.raises(ValueError, match='verified raw rows'):
        verify_policy_lock(fabricated, **inputs, rows=genuine)

    with pytest.raises(ValueError, match='roster order'):
        make_policy_lock(**inputs, rows=genuine[::-1])
