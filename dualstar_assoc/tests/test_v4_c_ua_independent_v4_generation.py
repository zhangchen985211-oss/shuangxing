import json
from collections import Counter
from hashlib import sha256

import pytest

import v4_c_ua_independent_replication_generation_v4_20261201 as generation
from v4_1_batch import Catalog


def test_contract_is_new_c_raw_ua_and_counterbalanced_after_g28():
    contract = generation.contract()
    assert generation.ID == 'v4_c_ua_independent_replication_v4'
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


def test_generate_accepts_the_verified_pin_map_passed_by_the_base_runner(monkeypatch):
    from contextlib import nullcontext

    import run_v4_c_ua_independent_replication_v4_20261201 as runner

    exp = {'kind': 'fixed-test-contract', 'source_sha256': {}}
    pins = {'engineering_preflight.json': 'a' * 64, 'presampling_registration.json': 'b' * 64}
    preflight_receipt = {'status': 'PASS_ENGINEERING_PREFLIGHT', 'fresh_roster_drawn': False}
    expected_registration = {'experiment_contract': exp}
    generated_receipt = {'status': 'GENERATED_FIXTURE'}
    calls = []
    monkeypatch.setattr(generation, 'require_host', lambda **_: None)
    monkeypatch.setattr(generation, 'RUNNER_MODULE', runner)
    monkeypatch.setattr(runner, '_checked_experiment', lambda got: exp)
    monkeypatch.setattr(runner, '_verified_presampling', lambda got: (exp, pins, preflight_receipt))
    monkeypatch.setattr(runner, 'batch_guard', lambda *a, **k: nullcontext())
    monkeypatch.setattr(runner, '_no_prediction_artifacts', lambda: None)
    monkeypatch.setattr(generation, '_inputs', lambda *a, **k: ({}, expected_registration))
    monkeypatch.setattr(generation, 'check_hashes', lambda *a, **k: None)
    monkeypatch.setattr(generation, '_state', lambda reg: None if not calls else generated_receipt)
    monkeypatch.setattr(generation.gen, 'generate', lambda got, gate: calls.append((got, gate)) or generated_receipt)
    monkeypatch.setenv('STY', f'123.{generation.SCREEN}')

    result = generation.generate(exp, pins)

    assert result == generated_receipt
    assert calls == [(exp, pins)]



def test_generation_state_binds_the_actual_adapter_bridge(monkeypatch):
    from contextlib import nullcontext

    seen = []
    token = {'status': 'NOT_GENERATED'}
    monkeypatch.setattr(generation.gen, '_bind', lambda module, **kwargs: seen.append(module) or nullcontext())
    monkeypatch.setattr(generation.bridge, '_generation_state', lambda registration: token)
    assert generation._state({'kind': 'test-registration'}) is token
    assert seen == [generation.bridge]
