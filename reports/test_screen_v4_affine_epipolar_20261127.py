import pytest

import screen_v4_affine_epipolar_20261127 as screen


def test_coverage_must_restore_at_least_one_and_lose_none():
    def check(*pairs):
        return screen.coverage_summary([
            {'opaque_id': f'S{i:04d}', 'baseline_covered': before, 'selected_covered': after}
            for i, (before, after) in enumerate(pairs, 1)])
    positive = check((True, True), (False, True), (False, False))
    assert positive['decision'] == 'PASS_AFFINE_COVERAGE_ONLY'
    assert positive['net_gain'] == 1 and positive['rescued'] == ['S0002'] and not positive['lost']
    assert check((True, True), (False, False))['decision'] == 'STOP_AFFINE_COVERAGE'
    trade = check((True, False), (False, True), (False, True))
    assert trade['decision'] == 'STOP_AFFINE_COVERAGE' and trade['net_gain'] == 1 and trade['lost'] == ['S0001']


def test_no_order_selection_for_refused_scene():
    previous = {'rows': [{'opaque_id': 'S0001', 'state': 'original_refusal', 'result_sha256': 'abc'}]}
    row = {'opaque_id': 'S0001', 'public_state': 'original_refusal', 'result_sha256': 'abc',
           'selection': 'original_refusal', 'selected_original_ranks': []}
    screen._validate_lists(previous, [row])
    with pytest.raises(ValueError, match='preserve original refusal'):
        screen._validate_lists(previous, [{**row, 'selected_original_ranks': list(screen.ORIGINAL)}])


def test_fixed_width_restoration_validated_not_just_set_membership():
    previous = {'rows': [{'opaque_id': 'S0001', 'state': 'affine_available', 'n': 6}]}
    row = {'opaque_id': 'S0001', 'public_state': 'affine_available', 'n': 6,
           'selection': 'replaced', 'original_prefix_exact': True, 'mappings_replayed': 720,
           'novel_original_ranks': [69], 'selected_original_ranks': [*range(1, 25), 69, *range(25, 32)]}
    screen._validate_lists(previous, [row])
    with pytest.raises(ValueError, match='restore rule'):
        screen._validate_lists(previous, [{**row, 'selected_original_ranks': [*range(1, 25), 69, *range(26, 33)]}])


def test_score_rejects_unmatched_lock_before_touching_truth_rank(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail('Reached historical truth rank before candidate lock verified')
    monkeypatch.setattr(screen.frozen, '_load_locked', lambda path: {})
    monkeypatch.setattr(screen.frozen, '_read', forbid)
    monkeypatch.setattr(screen, 'digest', lambda path: 'b' * 64)
    with pytest.raises(ValueError, match='Shortlist is not bound'):
        screen.lookup_coverage({}, 'a' * 64, {})
