from audit_v4_static_pose_append_replay_20261126 import _edges, _merge


def test_replay_uses_only_new_su_fits_with_u_fits_kept():
    a, b, c = (0, 1, 2), (1, 0, 2), (1, 2, 0)
    additions, fits, winner = _merge((a, b), {a: 4.0, b: 2.0}, (a, c), {a: 0.5, c: 1.0})
    assert additions == (c,)
    assert fits == {a: 4.0, b: 2.0, c: 1.0}
    assert winner == c


def test_exact_cost_tie_uses_the_same_mapping_order():
    a, b = (1, 0), (0, 1)
    _, _, winner = _merge((a,), {a: 1.0}, (b,), {b: 1.0})
    assert winner == b


def test_a_changed_winner_needs_an_existing_score_or_full_known_mapping_for_edge_counts():
    u, su, added, true = (0, 1, 2), (1, 2, 0), (1, 0, 2), (2, 0, 1)
    base_edges = {'TP': 0, 'FP': 3, 'FN': 3}
    static_edges = {'TP': 0, 'FP': 3, 'FN': 3}
    assert _edges(added, u, su, None, base_edges, static_edges) is None
    assert _edges(added, u, su, true, base_edges, static_edges) == {'TP': 1, 'FP': 2, 'FN': 2}
    assert _edges(su, u, su, None, base_edges, static_edges) is static_edges
