from f16_rotation_upper_split_contract_20261122 import (
    CASE_NAME, METHOD, PROBES, ROTATION_DEPTH, ROTATIONS, SOURCE_CASE, SOURCE_FIXTURE,
    SPHERE_SPLITS, contract, load_rotation_trial,
)


def test_rotation_split_contract_is_artificial_and_frozen():
    trial = load_rotation_trial()
    assert METHOD == "f16-artificial-rotation-upper-split-n5-v1"
    assert SOURCE_FIXTURE == "configs/f16_artificial_adaptation_v1.json"
    assert SOURCE_CASE == "ambiguous_full"
    assert trial.case.name == CASE_NAME
    assert trial.case.shape == (5, 5)
    assert len(tuple(trial.case.epochs)) == 3
    assert trial.case.mode == "all_epochs"
    assert (trial.rotations, trial.probes, trial.sphere_splits, trial.rotation_depth) == (10, 96, 0, 10)
    assert (ROTATIONS, PROBES, SPHERE_SPLITS, ROTATION_DEPTH) == (10, 96, 0, 10)
    assert contract(trial)["expected"]["rotation_upper_levels"] == [4, 5]


def test_rotation_split_input_hash_is_stable():
    trial = load_rotation_trial()
    assert trial.contract()["input_sha256"] == "6aea3d536fd304b5b5d90ff843a922c5a0b8e8981b28054978ada49c4d398780"
