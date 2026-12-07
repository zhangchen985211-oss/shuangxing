from itertools import permutations, product

import pytest

from dualstar.evaluation.f16_local_replay import verify_witness
from f16_competition_bridge_v2_20261122 import combine_bounds
from f16_competition_family2_20261122 import INCUMBENT, ROSTER, SHIFT, SWAP, load_trials


def test_registered_family_changes_only_the_declared_tracks():
    trials = load_trials()
    assert tuple(trials) == ROSTER
    for trial in trials.values():
        assert len(trial.case.epochs) == 4 and trial.case.shape == (5, 5)
        assert (trial.rotations, trial.probes, trial.sphere_splits, trial.rotation_depth) == (10, 96, 0, 10)
    repeat, split, partial = (trials[name].case for name in ROSTER)
    assert repeat.bearing_a[:3] == split.bearing_a[:3]
    assert repeat.bearing_b[:3] == split.bearing_b[:3]
    assert repeat.bearing_a[3][:4] == split.bearing_a[3][:4]
    assert repeat.bearing_a[3][4] != split.bearing_a[3][4]
    assert partial.bearing_a == split.bearing_a
    for a, b, edited, missing in zip(repeat.bearing_a, repeat.bearing_b, split.bearing_b, partial.bearing_b):
        assert any(a[1][j] * a[4][k] != a[1][k] * a[4][j] for j, k in product(range(3), repeat=2))
        assert b[1] == tuple(2 * x for x in b[0])
        assert all(missing[j] == edited[j] for j in (0, 2, 3, 4))


@pytest.mark.parametrize("name,mappings", [(ROSTER[0], (INCUMBENT, SWAP)), (ROSTER[1], (INCUMBENT,)),
                                           (ROSTER[2], (INCUMBENT[:4],))])
def test_registered_lower_witnesses_at_one_pose_for_every_epoch(name, mappings):
    case = load_trials()[name].case
    for epoch in case.epochs:
        for mapping in mappings:
            for i, j in enumerate(mapping):
                a, b = case.bearing_a[epoch][i], case.bearing_b[epoch][j]
                assert verify_witness(a, b, (1, 0, 0, 0), SHIFT, case.epsilon_rad, a)


def test_all_full_obstructions_preserve_the_partial_witness():
    graph = frozenset(product(range(5), repeat=2))
    four = frozenset(enumerate(INCUMBENT[:4]))
    none, full = set(), set(permutations(range(5)))
    result = combine_bounds((5, 5), [graph], {"witness": four}, {"before": none, "after": full})
    assert result["arms"]["before"]["interval"] == [4, 5]
    assert result["arms"]["after"]["interval"] == [4, 4]
    assert result["arms"]["after"]["identity"] == "not_applicable"
    assert result["arms"]["after"]["competition"] is None
    with pytest.raises(ValueError, match="contradicts a verified pose witness"):
        combine_bounds((5, 5), [graph], {"witness": four | {(4, INCUMBENT[4])}}, {"bad": full})
