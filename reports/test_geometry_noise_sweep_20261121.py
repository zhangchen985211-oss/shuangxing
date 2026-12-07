"""Check the sweep anchors and the exact threshold test."""

from fractions import Fraction as F

import pytest

from audit_geometry_identifiability_20261121 import _rows as base_rows
from audit_geometry_noise_sweep_20261121 import AMPLITUDES, _rows
from replay_geometry_identifiability_20261121 import _bareiss_positive_definite


def test_zero_and_weak_perturbation_match_parent_cases():
    assert _rows(AMPLITUDES[0]) == base_rows("generic_unique_exact_k3", 3)
    assert _rows(AMPLITUDES[1]) == base_rows("generic_unique_weak_perturb_k3", 3)


@pytest.mark.parametrize("amplitude", AMPLITUDES[1:])
def test_only_the_registered_ray_changes(amplitude):
    original = _rows(F(0))
    changed = _rows(amplitude)
    (a, b), = [(a,b) for a,b in zip(original, changed, strict=True) if a != b]
    assert {key for key in a if a[key] != b[key]} == {"bearing"}
    assert (b["epoch"], b["camera"], b["tracklet"]) == (1, "B", 102)
    x, y, z = map(F, b["bearing"])
    assert x/z == F(19, 98) and y/z == (1+amplitude)*F(8, 49)


def test_strict_threshold_separates_conservative_proposal_from_relaxation_failure():
    gram = [[F(int(i == j)) for j in range(9)] for i in range(9)]
    vmax = F(2)
    quarter_lower = F(1,4)
    upper = F(3,4)
    assert quarter_lower <= upper
    assert _bareiss_positive_definite(gram, vmax*upper/2)[0]
    assert not _bareiss_positive_definite(gram, vmax/2)[0]  # equality is not strict
