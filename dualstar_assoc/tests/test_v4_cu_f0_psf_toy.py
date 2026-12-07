import numpy as np
import pytest

import probe_v4_cu_f0_psf_toy_20261124 as toy


@pytest.mark.parametrize(("p", "two"), [([.2, -.1, .8, 1., .8, .2, 100.], False),
                                        ([.2, -.1, .8, 1.3, 1.2, .5, 100.], True)])
def test_psf_jacobian_matches_finite_differences(p, two):
    p = np.asarray(p)
    h = 1e-6
    numeric = np.column_stack([(toy._model(p+d, two, False) - toy._model(p-d, two, False)) / (2*h)
                               for d in np.eye(p.size)*h])
    np.testing.assert_allclose(toy._model(p, two, True), numeric, rtol=1e-7, atol=5e-7)


def test_gate_requires_zero_spurious_splits_and_good_per_spacing_recovery():
    spacings = {str(d): {"n": 10, "resolved": 8} for d in toy.SEPARATIONS}
    singles = {k: {"n": 1, "false_splits": 0} for k in toy.SINGLES}
    assert toy._gate(spacings, singles)
    singles[toy.SINGLES[0]]["false_splits"] = 1
    assert not toy._gate(spacings, singles)
    singles[toy.SINGLES[0]]["false_splits"] = 0
    spacings["1.5"]["resolved"] = 5
    assert not toy._gate(spacings, singles)


def test_two_centers_are_compared_as_an_unordered_pair():
    assert toy._resolved({"accepted": True, "points": [[1., 2.], [3., 4.]]}, [[3., 4.], [1., 2.]])
    assert not toy._resolved({"accepted": True, "points": [[1., 2.], [1., 2.]]}, [[3., 4.], [1., 2.]])
