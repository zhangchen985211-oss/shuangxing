"""Verify the C/U exclusion extension, its pins, and the real isolated replay."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import audit_v4_cu_fresh_dev_catalog_20261124 as cu
import run_v4_fresh_dev_batch_cl_20261124 as cl
from test_v4_fresh_dev_batch import _row
from v4_1_batch import Catalog, COORDINATES


@pytest.fixture
def consumed():
    old = tuple(_row(6, 0, .3, i) for i in range(200, 324))
    known = Catalog(old, frozenset(r['opaque_id'] for r in old), (50000, 50001), (1,), {})
    rows = [_row(n, i, baseline, j) for j, (n, i, baseline) in enumerate(cl.SLOTS)]
    checks = cl._check_plan(known, rows, 60000)
    lineage = {'batch_id': cl.BATCH, 'namespace': cl.NAMESPACE, 'coordinates': COORDINATES,
               'opaque_id_seed': 60000, 'rows': rows, 'checks': deepcopy(checks)}
    return known, lineage, checks


def test_extend_adds_all_consumed_reservations(consumed):
    known, lineage, expected = consumed
    catalog, checks = cu._extend(known, lineage, expected, cl)
    rows = tuple(lineage['rows'])
    assert checks == expected
    assert len(catalog.rows) == 156 and catalog.rows == known.rows + rows
    assert catalog.reserved_ids == known.reserved_ids | {row['opaque_id'] for row in rows}
    assert catalog.seeds == (*known.seeds, lineage['opaque_id_seed'],
                             *(row['seeds'][domain] for row in rows for domain in cl.DOMAINS))
    assert catalog.forbidden_root_values == known.forbidden_root_values


@pytest.mark.parametrize(('change', 'message'), [
    ('id', 'ID conflict'), ('stream', 'stream conflict'), ('orbit', 'Orbit conflict'),
    ('roster', 'stratum roster'), ('namespace', 'provenance'), ('checks', 'checks differ'),
])
def test_replay_rejects_conflicting_or_changed_lineage(consumed, change, message):
    known, lineage, expected = consumed
    row = lineage['rows'][0]
    if change == 'id':
        row['opaque_id'] = known.rows[-1]['opaque_id']
    elif change == 'stream':
        lineage['opaque_id_seed'] = known.seeds[0]
    elif change == 'orbit':
        row['target_states'][0] = known.rows[-1]['observer_states']['B']
    elif change == 'roster':
        row['index'] += 1
    elif change == 'namespace':
        lineage['namespace'] += '/other'
    else:
        expected['track_pairs'] -= 1
    with pytest.raises(ValueError, match=message):
        cu._extend(known, lineage, expected, cl)


@pytest.mark.parametrize('change', [None, 'source', 'unmounted_source'])
def test_all_sources_are_pinned_but_only_replay_inputs_are_staged(tmp_path, monkeypatch, change):
    source, snapshot = tmp_path / 'source', tmp_path / 'snapshot'
    source.mkdir()
    snapshot.mkdir()
    monkeypatch.setattr(cu, 'REPLAY_FILES', ('numeric.py',))
    hashes = {}
    for name, content in [('numeric.py', b'# numerical source'), ('protocol.md', b'protocol')]:
        (source / name).write_bytes(content)
        hashes[name] = sha256(content).hexdigest()
    if change:
        (source / ('numeric.py' if change == 'source' else 'protocol.md')).write_bytes(b'changed')
        with pytest.raises(ValueError, match='commitment differs'):
            cu._snapshot_sources(source, snapshot, hashes)
    else:
        cu._snapshot_sources(source, snapshot, hashes)
        assert {p.name for p in snapshot.iterdir()} == {'numeric.py'}
        assert (snapshot / 'numeric.py').read_bytes() == b'# numerical source'


@pytest.mark.parametrize(('change', 'message'), [
    ('qa', 'commitment differs'), ('qa_binding', 'QA provenance differs'), ('lineage', 'commitment differs'),
    ('extra_file', 'mount differs'), ('writable', 'mount differs'),
])
def test_private_provenance_rejects_changes(tmp_path, monkeypatch, change, message):
    monkeypatch.setattr(cu.os, 'statvfs',
                        lambda _: SimpleNamespace(f_flag=0 if change == 'writable' else os.ST_RDONLY))
    lineage = b'{}'
    receipt = {'frames': 3904, 'registration_sha256': 'registration', 'anonymous_manifest_sha256': 'manifest',
               'lineage_sha256': sha256(lineage).hexdigest(), **cl.FLAGS}
    qa = cu.first._bytes({**receipt, 'frames': 0} if change == 'qa_binding' else receipt)
    receipt['generation_qa_sha256'] = sha256(qa).hexdigest()
    (tmp_path / 'generation_qa.json').write_bytes(qa + b' ' if change == 'qa' else qa)
    (tmp_path / 'lineage.json').write_bytes(b'[]' if change == 'lineage' else lineage)
    if change == 'extra_file':
        (tmp_path / 'unexpected').touch()
    with pytest.raises(ValueError, match=message):
        cu._read_lineage(tmp_path, receipt)


def test_write_entry_passes_replay_bytes_to_exclusive_writer(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cu.archive, 'ROOT', tmp_path)
    monkeypatch.setattr(cu.os, 'umask', lambda _: None)
    data = b'catalog receipt\n'
    monkeypatch.setattr(cu, '_audit', lambda: data)
    (tmp_path / 'runs').mkdir()
    output = tmp_path / cu.OUTPUT
    created = []
    monkeypatch.setattr(cu.first, '_create', lambda path, body: created.append((path, body)))

    cu.main(['write'])

    assert created == [(output, data)] and not output.exists()
    assert '156 recorded families, new samples=0' in capsys.readouterr().out


def test_verify_entry_rejects_changed_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(cu.archive, 'ROOT', tmp_path)
    monkeypatch.setattr(cu.os, 'umask', lambda _: None)
    data = b'catalog receipt\n'
    monkeypatch.setattr(cu, '_audit', lambda: data)
    output = tmp_path / cu.OUTPUT
    output.parent.mkdir(parents=True)
    output.write_bytes(data)
    cu.main(['verify'])
    output.write_bytes(data + b' ')
    with pytest.raises(ValueError, match='commitment differs'):
        cu.main(['verify'])
    assert output.read_bytes() == data + b' '


@pytest.mark.skipif(sys.executable != cu.archive.PYTHON or not Path('/usr/bin/bwrap').is_file()
                    or not (cu.archive.ROOT / 'runs' / cu.BATCH / 'registration.json').is_file(),
                    reason='requires the registered shuangxing environment and local provenance')
def test_real_isolated_catalog_without_writing_receipt():
    result = json.loads(cu._audit())
    assert result['status'] == cu.STATUS
    assert (result['previous_known_families'], result['added_consumed_development_families'],
            result['known_exclusion_families']) == (124, 32, 156)
    assert (result['reserved_id_entries'], result['reserved_stream_entries']) == (506, 1057)
    old_checks = result['first_development_dedup_replay']
    assert (old_checks['known_families'], old_checks['new_families'], old_checks['archive_family_pairs']) == (
        112, 12, 1344)
    checks = result['consumed_development_dedup_replay']
    assert (checks['archive_family_pairs'], checks['within_batch_family_pairs'], checks['track_pairs']) == (
        3968, 496, 500784)
    assert all(result[key] is False for key in ('new_samples_generated', 'prior_batch_root_keys_mounted',
                                                'frames_labels_or_scores_mounted', *cl.FLAGS))
    assert result['source_commitments']['expanded_catalog_preflight_sha256'] == cl.PREFLIGHT_SHA
    assert result['source_commitments']['consumed_development_generation_receipt_sha256'] == cu.CL_RECEIPT_SHA
