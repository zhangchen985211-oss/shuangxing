"""Regression probes for the isolated UA/WA adapter; never draw a real roster."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import v4_white_acceleration_validation_generation_20261203 as generation
from v4_1_batch import Catalog, COORDINATES


LOW_LEVEL_GENERATE = generation.gen.generate


@pytest.fixture
def parent_receipt():
    return json.loads(generation.cu.catalog_audit.pinned(
        generation.prior.RUN / 'generation_receipt.json',
        generation.PINS['generation_receipt.json']))


@pytest.fixture
def receipt(parent_receipt):
    value = deepcopy(parent_receipt)
    value['batch_id'] = generation.ID
    value['dedup'].update(known_families=604, archive_family_pairs=19328)
    return value


def test_contract_registers_32_new_families_with_balanced_ua_wa_arms():
    contract = generation.contract()
    assert contract['batch_id'] == 'v4_white_acceleration_validation_v2'
    assert contract['namespace'] != generation.prior.NAMESPACE
    assert Counter((slot['n'], slot['baseline_km']) for slot in contract['slots']) == {
        (6, .3): 8, (6, 3.): 8, (8, .3): 8, (8, 3.): 8,
    }
    for n in (6, 8):
        for baseline in (.3, 3.):
            orders = Counter(tuple(order) for slot, order in zip(
                contract['slots'], contract['arms_in_slot_order'], strict=True)
                if (slot['n'], slot['baseline_km']) == (n, baseline))
            assert orders == {('UA', 'WA'): 4, ('WA', 'UA'): 4}


def test_inputs_preserve_all_pinned_parent_sources_and_add_a_distinct_receipt():
    sources, registration = generation._inputs('engineering_preflight')
    parent = json.loads(generation.cu.catalog_audit.pinned(
        generation.prior.RUN / 'generation_registration.json',
        generation.PINS['generation_registration.json']))
    hashes = registration['frozen_sha256']
    assert {name: hashes[name] for name in parent['frozen_sha256']} == parent['frozen_sha256']
    assert generation.PARENT_RECEIPT not in parent['frozen_sha256']
    assert hashes[generation.PARENT_RECEIPT] == generation.PINS['generation_receipt.json']
    assert hashes == {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    assert registration['known_exclusion_families'] == 604
    assert registration['worker_timeouts_s']['toy'] == registration['worker_timeouts_s']['catalog']


def test_parent_receipt_rejects_a_different_registration(parent_receipt):
    parent_receipt['registration_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='pinned registration'):
        generation._parent_receipt(json.dumps(parent_receipt).encode())


@pytest.fixture
def lineage_replay(monkeypatch, parent_receipt):
    # Only allowlisted provenance is read. No payload or root key is opened.
    lineage = json.loads((generation.prior.DATA / 'private/lineage.json').read_bytes())
    known = Catalog(tuple({'historical_index': i} for i in range(572)),
                    frozenset({'reserved-before-parent'}), (17,), (), {})
    monkeypatch.setattr(generation.prior, '_known', lambda _: known)
    monkeypatch.setattr(generation, '_parent_receipt', lambda _: parent_receipt)
    monkeypatch.setattr(generation.cu.catalog_audit, 'pinned', lambda *_: b'provenance-fixture')
    monkeypatch.setattr(generation.cu, '_require_private_mount', lambda *_: None)
    monkeypatch.setattr(generation.cu.cu_catalog, '_read_lineage', lambda *_: lineage)

    def check_plan(got_known, rows, seed):
        assert got_known is known
        assert generation.cu.BATCH == generation.prior.ID
        assert generation.cu.NAMESPACE == generation.prior.NAMESPACE
        assert tuple(rows) == tuple(lineage['rows'])
        assert seed == lineage['opaque_id_seed']
        return parent_receipt['dedup']

    monkeypatch.setattr(generation.cu, '_check_plan', check_plan)
    return known, lineage


def test_known_appends_parent_ids_and_every_stream_without_parent_coordinate_alias(lineage_replay):
    known, lineage = lineage_replay
    assert not hasattr(generation.prior, 'COORDINATES')  # Original AttributeError.
    combined = generation._known(object())
    assert lineage['coordinates'] == COORDINATES
    assert combined.rows[:572] == known.rows
    assert combined.rows[572:] == tuple(lineage['rows'])
    assert len(combined.rows) == 604
    assert combined.reserved_ids - known.reserved_ids == {row['opaque_id'] for row in lineage['rows']}
    new_streams = {lineage['opaque_id_seed'],
                   *(seed for row in lineage['rows'] for seed in row['seeds'].values())}
    assert len(combined.seeds) - len(known.seeds) == len(new_streams) == 225
    assert set(combined.seeds) - set(known.seeds) == new_streams


@pytest.mark.parametrize('field', ['batch_id', 'namespace', 'coordinates', 'rows', 'checks'])
def test_known_refuses_changed_parent_lineage(lineage_replay, field):
    _, lineage = lineage_replay
    if field == 'rows':
        lineage[field] = lineage[field][:-1]
    elif field == 'checks':
        lineage[field] = {**lineage[field], 'known_families': 571}
    else:
        lineage[field] = 'altered-provenance'
    with pytest.raises(ValueError, match='lineage|exclusion replay'):
        generation._known(object())


def test_receipt_works_inside_state_binding_without_rebinding_ancestor_counts(monkeypatch, receipt):
    original_previous = generation.bridge.previous
    original_slots = generation.receipt_base.SLOTS
    monkeypatch.setattr(generation.receipt_base, 'SLOTS', original_slots[:16])
    ancestor_counts = []
    current = generation.prior
    while current is not None:
        ancestor_counts.append((current, current.KNOWN))
        current = getattr(current, 'prior', None)

    def inherited_check(*_):
        pytest.fail('Current receipt must not depend on mutable ancestor KNOWN values')

    monkeypatch.setattr(generation.prior, '_check_receipt', inherited_check)

    def generation_state(_):
        assert generation.bridge.ID == generation.ID
        assert generation.bridge.RUN == generation.RUN
        generation.bridge.previous._check_receipt(receipt, generation.ID, 604)
        return receipt

    monkeypatch.setattr(generation.bridge, '_generation_state', generation_state)
    assert generation._state({}) is receipt
    assert generation.bridge.previous is original_previous
    assert generation.receipt_base.SLOTS == original_slots[:16]
    assert all(module.KNOWN == count for module, count in ancestor_counts)


@pytest.mark.parametrize(('section', 'field', 'value'), [
    (None, 'batch_id', 'old-batch'),
    (None, 'families', 31),
    (None, 'frames', 3903),
    (None, 'public_files', 95),
    (None, 'private_truth_files', 63),
    (None, 'scoring_authorized', True),
    (None, 'families_per_n_baseline_km', {'6': {'0.3': 7, '3.0': 9}, '8': {'0.3': 8, '3.0': 8}}),
    ('dedup', 'known_families', 572),
    ('dedup', 'archive_family_pairs', 19327),
    ('dedup', 'within_batch_family_pairs', 495),
    ('dedup', 'recorded_id_conflicts', 1),
    ('dedup', 'stream_conflicts', 1),
    ('dedup', 'orbit_conflicts', 1),
    ('dedup', 'no_replacement', False),
])
def test_receipt_rejects_incomplete_or_conflicting_32_family_generation(receipt, section, field, value):
    target = receipt if section is None else receipt[section]
    target[field] = value
    original_slots = generation.receipt_base.SLOTS
    with pytest.raises(ValueError, match='Generation receipt|generation design'):
        generation._check_receipt(receipt, generation.ID, 604)
    assert generation.receipt_base.SLOTS is original_slots


def test_receipt_uses_explicit_known_count(receipt):
    receipt['dedup'].update(known_families=572, archive_family_pairs=18304)
    generation._check_receipt(receipt, generation.ID, 572)
    with pytest.raises(ValueError):
        generation._check_receipt(receipt, generation.ID, 604)


def test_host_keeps_frozen_python_threads_and_requires_current_screen(monkeypatch):
    generation.require_host()
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    with pytest.raises(ValueError, match='thread|environment'):
        generation.require_host()
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.delenv('STY', raising=False)
    with pytest.raises(ValueError, match='dedicated screen'):
        generation.require_host(writer=True)
    assert generation.valid_screen(f'123.{generation.SCREEN}')
    assert not generation.valid_screen(f'123.{generation.prior.SCREEN}')
    assert not generation.valid_screen(generation.SCREEN)


@pytest.mark.parametrize('mode', ['smoke', 'catalog', 'toy'])
def test_read_only_command_refuses_any_sampling_stage(mode, tmp_path):
    with pytest.raises(ValueError, match='cannot mount a sampling stage'):
        generation._command(tmp_path / 'snapshot', mode, tmp_path / 'stage')


@pytest.mark.parametrize('mode', ['generate', 'verify'])
def test_scoped_worker_command_keeps_32_family_entry_and_correct_stage_access(mode, tmp_path):
    stage = tmp_path / 'stage'
    with generation._scope():
        command = generation.gen._command(tmp_path / 'snapshot', mode, stage)
    assert command[-3:] == [str(generation.cu.FROZEN / generation.APP), '--worker', mode]
    index = command.index(str(stage))
    assert command[index - 1] == ('--bind' if mode == 'generate' else '--ro-bind')
    assert command[index + 1] == str(generation.cu.NEW_STAGE)
    assert not stage.exists()  # Building a command must not start a renderer.


def test_generate_requires_explicit_runner():
    assert generation.RUNNER_MODULE is None
    with pytest.raises(ValueError, match='explicitly injected'):
        generation.generate({}, {})


@pytest.fixture
def stubbed_runner(monkeypatch):
    # These tests run inside a real dedicated screen; STY is never fabricated.
    if not generation.valid_screen(os.environ.get('STY')):
        pytest.skip('Run in the real dedicated screen to exercise the writer host gate')
    exp = {'kind': 'public-only-test-contract', 'source_sha256': {},
           'protocol_sha256': sha256((generation.ROOT / generation.PROTOCOL).read_bytes()).hexdigest()}
    pins = {'engineering_preflight.json': 'a' * 64, 'presampling_registration.json': 'b' * 64}
    preflight = {'status': 'PASS_ENGINEERING_PREFLIGHT', 'fresh_roster_drawn': False}
    events = []
    runner = SimpleNamespace(**{name: getattr(generation, name) for name in
                               ('ROOT', 'RUN', 'DATA', 'STAGE', 'PUBLIC', 'ID', 'NAMESPACE', 'KNOWN')})
    runner._checked_experiment = lambda got: exp
    runner._verified_presampling = lambda got: (exp, pins, preflight)
    runner._no_prediction_artifacts = lambda: events.append('no-predictions')
    registration = {'experiment_contract': exp}
    committed = {'status': 'UNIT_TEST_STUB_ONLY'}
    monkeypatch.setattr(generation, 'RUNNER_MODULE', runner)
    monkeypatch.setattr(generation, '_inputs', lambda *_args, **_kwargs: ({}, registration))
    monkeypatch.setattr(generation, 'check_hashes', lambda root, hashes: events.append(('hashes', root, hashes)))
    monkeypatch.setattr(generation, '_state', lambda _: committed if 'stub-generator' in events else None)

    def stub_generator(got, gate):
        assert got is exp and gate is pins
        assert generation.gen.ID == generation.ID
        assert generation.gen.KNOWN_N == 604 and len(generation.gen.SLOTS) == 32
        assert generation.gen._known is generation._known
        assert generation.gen._command is generation._command
        assert generation.gen._bound_inputs(os.environ['STY'], experiment=exp, preflight=pins) == ({}, registration)
        events.append('stub-generator')
        return committed

    monkeypatch.setattr(generation.gen, 'generate', stub_generator)
    return exp, pins, preflight, committed, events


def test_generate_passes_verified_pins_to_frozen_generator_and_restores_scope(stubbed_runner):
    exp, pins, _, committed, events = stubbed_runner
    old_id = generation.gen.ID
    assert generation.generate(exp, pins) is committed
    assert events.index('no-predictions') < events.index('stub-generator')
    assert [event for event in events if isinstance(event, tuple)] == [
        ('hashes', generation.ROOT, exp['source_sha256']), ('hashes', generation.RUN, pins),
        ('hashes', generation.ROOT, exp['source_sha256']), ('hashes', generation.RUN, pins),
    ]
    assert generation.gen.ID == old_id


def test_real_low_level_entry_needs_no_bridge_guard_and_stops_before_first_write(stubbed_runner, monkeypatch):
    exp, pins, _, _, events = stubbed_runner
    artifact_paths = (generation.RUN / 'generation_registration.json', generation.DATA, generation.STAGE)
    assert not any(os.path.lexists(path) for path in artifact_paths)

    class BeforeFirstWrite(Exception):
        pass

    def record(path, registration):
        assert path == artifact_paths[0]
        assert registration['experiment_contract'] is exp
        events.append('before-first-write')
        raise BeforeFirstWrite

    def unexpected_guard(*_args, **_kwargs):
        pytest.fail('The runner owns its flock; no inherited bridge guard is required')

    monkeypatch.setattr(generation.gen, 'generate', LOW_LEVEL_GENERATE)
    monkeypatch.setattr(generation.cu, '_record', record)
    monkeypatch.setattr(generation.bridge, 'batch_guard', unexpected_guard)
    with pytest.raises(BeforeFirstWrite):
        generation.generate(exp, pins)
    assert 'stub-generator' not in events
    assert events.index('no-predictions') < events.index('before-first-write')
    assert not any(os.path.lexists(path) for path in artifact_paths)


@pytest.mark.parametrize('gate_kind', ['preflight-receipt', 'changed-pins'])
def test_generate_refuses_unverified_gate_before_any_generator_call(stubbed_runner, gate_kind):
    exp, pins, preflight, _, events = stubbed_runner
    gate = preflight if gate_kind == 'preflight-receipt' else {**pins, 'extra.json': 'c' * 64}
    with pytest.raises(ValueError, match='pin set differs'):
        generation.generate(exp, gate)
    assert events == []


# Installed inside each real bwrap worker before its frozen entry point runs.
# A successful probe proves it did not open even a temporary truth archive/key,
# nor invoke the stochastic roster writer. The normal frozen source hashes remain checked.
AUDITED_WORKER = """
import os, runpy, sys
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = os.fsdecode(args[0]).lower()
        if ('truth' in name and name.endswith('.npz')) or name.endswith(('root_key.bin', '.pem', '.key')):
            raise AssertionError('Forbidden truth/private-key open during preflight')
sys.addaudithook(audit)
import run_v4_fresh_dev_batch_cu_20261124 as cu
def no_sampling(*args, **kwargs):
    raise AssertionError('Real sampling is forbidden during read-only preflight')
cu._generate = cu.renderer._generate = no_sampling
cu.renderer.secrets.token_bytes = no_sampling
entry, mode = sys.argv[1:]
sys.argv = [entry, '--worker', mode]
runpy.run_path(entry, run_name='__main__')
"""


def test_full_preflight_replays_real_604_family_lineage_without_sampling_or_truth(monkeypatch):
    _, registration = generation._inputs('engineering_preflight')
    experiment = {'generation_contract': registration['contract'],
                  'generation_source_sha256': registration['frozen_sha256']}
    original_run = generation.subprocess.run
    modes = []
    original_metadata = {name: (generation.RUN / name).read_bytes()
                         for name in ('registration.json', 'registration.sha256')}
    assert not os.path.lexists(generation.DATA) and not os.path.lexists(generation.STAGE)

    def audited_run(command, **kwargs):
        mode = command[-1]
        assert mode in ('smoke', 'catalog', 'toy')
        assert '--bind' not in command
        assert str(generation.cu.NEW_STAGE) not in command
        mounts = [(command[i + 1], command[i + 2]) for i, value in enumerate(command) if value == '--ro-bind']
        for source, target in mounts:
            if source.startswith(str(generation.ROOT) + '/'):
                assert Path(source).name in ('generation_qa.json', 'lineage.json')
                assert mode != 'smoke'
        parent_mount = (str(generation.prior.DATA / 'private/lineage.json'),
                        str(generation.PARENT_META / 'lineage.json'))
        assert (parent_mount in mounts) == (mode != 'smoke')
        python_index = command.index('/runtime/bin/python')
        entry = str(generation.cu.FROZEN / generation.APP)
        command = command[:python_index + 1] + ['-B', '-c', AUDITED_WORKER, entry, mode]
        result = original_run(command, **kwargs)
        modes.append(mode)
        return result

    monkeypatch.setattr(generation.subprocess, 'run', audited_run)
    evidence = generation.preflight(experiment)
    assert set(modes) == {'catalog', 'smoke', 'toy'} and len(modes) == 3
    assert evidence['catalog'] == 'STATIC_POSE_CATALOG_VERIFIED known_families=604 generated=0\n'
    assert evidence['toy'].endswith(
        'WHITE_ACCELERATION_TOY_PLAN_VERIFIED known_families=604 new_families=32 '
        'archive_family_pairs=19328 within_batch_family_pairs=496 generated=0\n')
    assert not os.path.lexists(generation.DATA) and not os.path.lexists(generation.STAGE)
    assert {name: (generation.RUN / name).read_bytes() for name in original_metadata} == original_metadata
