import json
from collections import Counter
from hashlib import sha256

import pytest

import v4_c_ua_independent_replication_generation_20261130 as generation
from v4_1_batch import Catalog


def test_contract_is_new_c_raw_ua_and_counterbalanced_after_g28():
    contract = generation.contract()
    assert generation.ID == 'v4_c_ua_independent_replication_v1'
    assert generation.KNOWN == generation.prior.KNOWN + 32 == 508
    assert contract['batch_id'] == generation.ID
    assert contract['namespace'] == generation.NAMESPACE
    assert len(generation.SLOTS) == 32
    assert Counter((n, baseline) for n, _, baseline in generation.SLOTS) == {
        (n, baseline): 8 for n in (6, 8) for baseline in (0.3, 3.0)
    }
    for n in (6, 8):
        for baseline in (0.3, 3.0):
            first = Counter(generation.arm_order(index)[0]
                            for slot_n, index, slot_baseline in generation.SLOTS
                            if (slot_n, slot_baseline) == (n, baseline))
            assert first == {'C': 4, 'UA': 4}
    assert {arm for pair in contract['arms_in_slot_order'] for arm in pair} == {'C', 'UA'}
    assert all(set(pair) == {'C', 'UA'} for pair in contract['arms_in_slot_order'])


def test_generator_inherits_g28_receipt_without_overwriting_cua_receipt():
    sources, registration = generation._inputs('engineering_preflight')
    frozen = registration['frozen_sha256']
    assert registration['known_exclusion_families'] == 508
    assert registration['full_source_catalog_coverage'] is False
    assert generation.PARENT_RECEIPT in sources
    assert frozen[generation.PARENT_RECEIPT] == sha256(sources[generation.PARENT_RECEIPT]).hexdigest()
    old_receipt_alias = 'c_ua_pair_consumed_generation_receipt.json'
    assert old_receipt_alias in sources and old_receipt_alias != generation.PARENT_RECEIPT
    assert frozen[old_receipt_alias] != frozen[generation.PARENT_RECEIPT]
    assert not generation.DATA.exists() and not generation.STAGE.exists()


def test_known_replays_and_appends_only_g28_lineage(monkeypatch):
    receipt_path = generation.prior.RUN / generation.bridge.GEN_RECEIPT
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    lineage_path = generation.prior.DATA / 'private/lineage.json'
    lineage = json.loads(lineage_path.read_bytes())
    known = Catalog(tuple({'known_index': i} for i in range(generation.prior.KNOWN)),
                    frozenset(), (), (), {})
    monkeypatch.setattr(generation.prior, '_known', lambda design: known)
    monkeypatch.setattr(generation.cu.catalog_audit, 'pinned', lambda *_: receipt_bytes)
    monkeypatch.setattr(generation.cu, '_require_private_mount', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generation.cu.cu_catalog, '_read_lineage', lambda *_: lineage)
    monkeypatch.setattr(generation.cu, '_check_plan', lambda *_: lineage['checks'])

    combined = generation._known(object())
    assert len(combined.rows) == 508
    assert len(combined.rows[-32:]) == 32
    assert combined.reserved_ids == frozenset(row['opaque_id'] for row in lineage['rows'])
    assert combined.seeds == (*known.seeds, lineage['opaque_id_seed'],
                              *(row['seeds'][domain] for row in lineage['rows']
                                for domain in generation.cu.DOMAINS))


def test_g28_parent_receipt_must_match_its_generation_registration():
    receipt = json.loads((generation.prior.RUN / generation.bridge.GEN_RECEIPT).read_bytes())
    receipt['registration_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='pinned generation registration'):
        generation._parent_receipt(json.dumps(receipt).encode())
