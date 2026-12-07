from f16_mapping_obstruction_bridge_20261122 import bridge_summary


def test_mapping_obstruction_bridge_preserves_ambiguous_n5():
    result = bridge_summary()
    assert result["bridge"]["input_match"] is True
    assert result["bridge"]["incumbent_in_survivors"] is True
    assert result["bridge"]["competition"]["upper"] == 5
    assert result["bridge"]["competition"]["forbidden_edge_upper"] == [5, 5, 5, 5, 5]
    assert result["bridge"]["closed_below_five"] is False


def test_old_rotated_positive_control_remains_separate():
    result = bridge_summary()
    control = result["old_rotated_positive_control"]
    assert control["competition"]["upper"] == 4
    assert control["identity"] == "excluded"
    assert "separate rotated_full input" in control["note"]
