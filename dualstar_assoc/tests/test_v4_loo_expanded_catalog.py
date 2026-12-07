"""Check that catalog extension keeps all prior reservations and fails closed."""

from copy import deepcopy

import pytest

from test_v4_fresh_dev_batch import _row
import audit_v4_loo_expanded_catalog_20261123 as expanded
import run_v4_fresh_dev_batch_20261123 as first
from v4_1_batch import Catalog, COORDINATES


@pytest.fixture
def previous_batch():
    old_rows = tuple(_row(6, 0, .3, i) for i in range(100, 212))
    known = Catalog(old_rows, frozenset(r['opaque_id'] for r in old_rows), (50000, 50001), (1,), {})
    rows = [_row(n, i, baseline, j) for j, (n, i, baseline) in enumerate(first.SLOTS)]
    id_seed = 60000
    checks = first._check_plan(known, rows, id_seed)
    lineage = {'batch_id': first.BATCH, 'namespace': first.NAMESPACE, 'coordinates': COORDINATES,
               'opaque_id_seed': id_seed, 'rows': rows, 'checks': deepcopy(checks)}
    return known, lineage, checks


def test_extend_preserves_order_and_reserves_first_batch(previous_batch):
    known, lineage, frozen_checks = previous_batch
    result, checks = expanded._extend(known, lineage, frozen_checks)
    rows = tuple(lineage['rows'])
    assert checks == frozen_checks
    assert len(result.rows) == 124 and result.rows == known.rows + rows
    assert result.reserved_ids == known.reserved_ids | {r['opaque_id'] for r in rows}
    assert result.forbidden_root_values == known.forbidden_root_values
    assert result.seeds == (*known.seeds, lineage['opaque_id_seed'],
                            *(r['seeds'][domain] for r in rows for domain in first.DOMAINS))


@pytest.mark.parametrize('conflict,match', [('id', 'ID conflict'), ('stream', 'stream conflict'),
                                           ('orbit', 'Orbit conflict'), ('namespace', 'provenance'),
                                           ('committed_checks', 'checks differ')])
def test_conflicting_or_changed_catalog_fails_closed(previous_batch, conflict, match):
    known, lineage, frozen_checks = previous_batch
    row = lineage['rows'][0]
    if conflict == 'id':
        row['opaque_id'] = known.rows[-1]['opaque_id']
    elif conflict == 'stream':
        lineage['opaque_id_seed'] = known.seeds[0]
    elif conflict == 'orbit':
        row['target_states'][0] = known.rows[-1]['observer_states']['B']
    elif conflict == 'namespace':
        lineage['namespace'] += '/other'
    else:
        frozen_checks['archive_family_pairs'] -= 1
    with pytest.raises(ValueError, match=match):
        expanded._extend(known, lineage, frozen_checks)
