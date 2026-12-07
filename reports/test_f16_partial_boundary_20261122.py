import subprocess
import sys

import pytest

from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.f16_adaptation_contract import full_mappings
from f16_partial_boundary_contract_20261122 import METHOD, load_partial_trials


def test_new_partial_family_is_outside_full_mapping_scope():
    trials = load_partial_trials()
    assert set(trials) == {"partial_shifted_full_cover", "partial_shifted_cutoff"}
    assert METHOD == "f16-artificial-partial-boundary-v1"
    for trial in trials.values():
        assert trial.case.shape == (3, 5)
        assert trial.case.mode == "all_epochs"
        assert len(tuple(trial.case.epochs)) == 2
        assert trial.case.epsilon_rad == 0.02
        assert trial.rotations == trial.sphere_splits == trial.rotation_depth == 0
        with pytest.raises(ValueError, match="1 to 5 tracks per side"):
            full_mappings(trial.case)


def test_shifted_family_has_exact_same_pose_witnesses_at_both_epochs():
    case = load_partial_trials()["partial_shifted_full_cover"].case
    for epoch in case.epochs:
        for i in range(3):
            a, b = case.bearing_a[epoch][i], case.bearing_b[epoch][i]
            assert verify_witness(a, b, (1, 0, 0, 0), (1, -1, 1), case.epsilon_rad, a)


def test_verifier_imports_no_numerical_proposer_in_a_clean_process():
    subprocess.run([sys.executable, "-B", "-c", "import f16_partial_boundary_worker_20261122, sys; "
                    "assert not any(n.startswith(('numpy', 'scipy', 'dualstar.baselines', "
                    "'f16_bound_search_n5_producer')) for n in sys.modules)"], check=True)
