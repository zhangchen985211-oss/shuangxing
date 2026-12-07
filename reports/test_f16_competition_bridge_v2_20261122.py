from f16_competition_bridge_v2_20261122 import (
    ARMS,
    INCUMBENT,
    METHOD,
    ROSTER,
    SWAP,
    load_trials,
)


def test_registered_pair_has_same_budget_and_four_epochs():
    trials = load_trials()
    assert set(trials) == set(ROSTER)
    assert METHOD == "f16-artificial-n5-competition-bridge-v2"
    assert ARMS == {"local_only": 0, "prefix_12": 12, "full_120": 120}
    for trial in trials.values():
        assert trial.case.shape == (5, 5)
        assert len(tuple(trial.case.epochs)) == 4
        assert trial.case.mode == "all_epochs"
        assert (trial.rotations, trial.probes, trial.sphere_splits, trial.rotation_depth) == (10, 96, 0, 10)


def test_repeated_control_keeps_the_two_registered_bijections():
    repeated = load_trials()["repeated_fourth"].case
    assert all(repeated.bearing_a[k][0] == repeated.bearing_a[k][1] for k in repeated.epochs)
    assert all(repeated.bearing_b[k][2] == repeated.bearing_b[k][4] for k in repeated.epochs)
    assert INCUMBENT != SWAP


def test_separated_control_changes_only_the_registered_fourth_epoch_pair():
    repeated = load_trials()["repeated_fourth"].case
    separated = load_trials()["separated_fourth"].case
    assert separated.bearing_a[:3] == repeated.bearing_a[:3]
    assert separated.bearing_b[:3] == repeated.bearing_b[:3]
    assert separated.bearing_a[-1][0] == repeated.bearing_a[-1][0]
    assert separated.bearing_a[-1][1] != repeated.bearing_a[-1][1]
    assert separated.bearing_b[-1][2] == repeated.bearing_b[-1][2]
    assert separated.bearing_b[-1][4] != repeated.bearing_b[-1][4]
    assert separated.bearing_a[-1][1] == tuple(
        x + (4 if axis == 1 else 0) for axis, x in enumerate(repeated.bearing_a[-1][1]))
    assert separated.bearing_b[-1][4] == tuple(
        x + (4 if axis == 1 else 0) for axis, x in enumerate(repeated.bearing_b[-1][4]))
