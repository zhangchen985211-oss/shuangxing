from itertools import permutations

import audit_v4_cu_swap_neighbor_coverage_20261124 as audit


def test_swap_distance_counts_two_swaps_and_four_cycle_differently():
    a = (0, 1, 2, 3)
    assert audit._swap_distance(a, a) == 0
    assert audit._swap_distance(a, (0, 3, 2, 1)) == 1
    assert audit._swap_distance(a, (1, 0, 3, 2)) == 2
    assert audit._swap_distance(a, (1, 2, 3, 0)) == 3


def test_fixed_width_and_unique_neighbors_from_protected_list():
    ranked = list(enumerate(permutations(range(5))))
    original = [p for _, p in ranked[:32]]
    selected, promoted, neighbors = audit._select(ranked)
    assert selected[:28] == original[:28]
    assert selected[28:] == promoted
    assert len(selected) == len(set(selected)) == 32
    assert len(promoted) == 4 and not (set(promoted) & set(original))
    assert promoted == [p for _, p in ranked[32:] if p in neighbors][:4]
    for p in promoted:
        assert neighbors[p] and neighbors[p] <= set(original[:28])
        assert all(audit._swap_distance(p, parent) == 1 for parent in neighbors[p])


def test_missing_neighbors_preserve_original_beam():
    ranked = list(enumerate(permutations(range(5))))[:32]
    selected, promoted, _ = audit._select(ranked)
    assert not promoted
    assert selected == [p for _, p in ranked]


def test_gate_rejects_expelling_existing_exact_mapping_even_with_net_gain():
    def row(batch, sid, old, new, u_exact):
        return {"batch": batch, "opaque_id": sid, "mapping_scope": "full_common_set",
                "original_position": old, "neighbor_position": new,
                "saved_U_scene_exact": u_exact, "gained": old is None and new is not None,
                "lost": old is not None and new is None, "minimum_swaps_to_original_top32": 1}

    data = {"pilot/a": row("pilot", "a", 1, 1, True), "fresh/b": row("fresh", "b", 29, None, True),
            "fresh/c": row("fresh", "c", None, 29, False), "fresh/d": row("fresh", "d", None, 30, False)}
    summary = audit._summary(data)
    assert summary["batches"]["fresh"]["neighbor_correct_mappings_in_top32"] == 2
    assert not summary["gate_passed"] and summary["stop_reasons"] == ["fresh_saved_U_exact_mapping_removed"]
