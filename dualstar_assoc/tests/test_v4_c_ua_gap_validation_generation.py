from collections import Counter

import v4_c_ua_gap_validation_generation_20261130 as generation


def test_generation_contract_is_fresh_and_matches_registered_four_cells():
    contract = generation.contract()
    assert contract['batch_id'] == 'v4_c_ua_gap_validation_v1'
    assert contract['namespace'] == 'shuangxing/v4/fresh-dev/c-ua-gap-validation/v1'
    assert contract['batch_id'] != generation.prior.ID
    assert contract['namespace'] != generation.prior.NAMESPACE
    assert len(generation.SLOTS) == 32
    assert Counter((n, baseline) for n, _, baseline in generation.SLOTS) == {
        (n, baseline): 8 for n in (6, 8) for baseline in (0.3, 3.0)
    }
    assert generation.KNOWN == 476
    assert len(contract['arms_in_slot_order']) == 32
    for n, index, baseline in generation.SLOTS:
        slot_index = generation.SLOTS.index((n, index, baseline))
        assert contract['arms_in_slot_order'][slot_index] in (['C', 'UA'], ['UA', 'C'])


def test_arm_order_is_counterbalanced_within_each_registered_cell():
    for n in (6, 8):
        for baseline in (0.3, 3.0):
            first = Counter(generation.arm_order(index)[0]
                            for slot_n, index, slot_baseline in generation.SLOTS
                            if slot_n == n and slot_baseline == baseline)
            assert first == {'C': 4, 'UA': 4}


def test_generation_outputs_are_disjoint_from_historical_batch_and_sampling_absent():
    assert generation.RUN == generation.ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1'
    assert generation.DATA == generation.ROOT / 'data/v4_fresh_dev/v4_c_ua_gap_validation_v1'
    assert not generation.DATA.exists()
    assert not generation.STAGE.exists()
