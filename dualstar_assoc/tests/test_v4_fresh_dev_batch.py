"""Regression tests for the fixed fresh-development roster and dedup gates."""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_v4_fresh_dev_batch_20261123 as fresh


def _state(position):
    return [float(position), 0., 0., 0., 0., 0.]


def _row(n, index, baseline, ordinal):
    position = (ordinal + 1) * 10000
    return {'n': n, 'index': index, 'baseline_km': baseline, 'opaque_id': f'S{ordinal:04d}',
            'seeds': {name: 100 + len(fresh.DOMAINS) * ordinal + i for i, name in enumerate(fresh.DOMAINS)},
            'reference_state': _state(position), 'observer_states': {'A': _state(position + 100), 'B': _state(position + 200)},
            'target_states': [_state(position + 300 + 100 * j) for j in range(n)]}


@pytest.fixture
def fixture_plan():
    rows = [_row(n, index, baseline, i) for i, (n, index, baseline) in enumerate(fresh.SLOTS)]
    known_row = _row(6, 0, .3, 50)
    known = SimpleNamespace(rows=(known_row,), reserved_ids={known_row['opaque_id']}, seeds=(9000, 9001))
    return known, rows


def test_contract_fixes_balanced_order_and_full_time_grid():
    assert len(fresh.SLOTS) == 12
    for n in (6, 8):
        assert [b for count, _, b in fresh.SLOTS if count == n] == [.3] * 3 + [3.] * 3
    assert fresh.TIMES == tuple(range(0, 121, 2))
    assert fresh.contract()['no_replacement'] is True


def test_namespaced_family_seeds_are_deterministic_and_distinct():
    key = bytes(range(32))
    assert fresh._seed(key, 'base', 6, 0) == fresh._seed(key, 'base', 6, 0)
    seeds = {fresh._seed(key, domain, n, i) for n, i, _ in fresh.SLOTS for domain in fresh.DOMAINS}
    assert len(seeds) == len(fresh.SLOTS) * len(fresh.DOMAINS)
    assert fresh._seed(key, 'opaque_ids') not in seeds


def test_exclusion_checks_all_families_and_tracks(fixture_plan):
    known, rows = fixture_plan
    result = fresh._check_plan(known, rows, 8000)
    assert result['archive_family_pairs'] == 12
    assert result['within_batch_family_pairs'] == 66
    assert result['new_effective_streams'] == 1 + 12 * len(fresh.DOMAINS)
    assert result['track_pairs'] > 0


def test_rejects_known_id_without_replacement(fixture_plan):
    known, rows = fixture_plan
    rows[0]['opaque_id'] = next(iter(known.reserved_ids))
    with pytest.raises(ValueError, match='ID conflict'):
        fresh._check_plan(known, rows, 8000)


def test_rejects_known_effective_rng_stream(fixture_plan):
    known, rows = fixture_plan
    rows[0]['seeds']['shot_a'] = known.seeds[0]
    with pytest.raises(ValueError, match='stream conflict'):
        fresh._check_plan(known, rows, 8000)


def test_rejects_shared_track_even_if_family_rosters_differ(fixture_plan):
    known, rows = fixture_plan
    rows[-1]['target_states'][-1] = copy.deepcopy(known.rows[0]['observer_states']['B'])
    with pytest.raises(ValueError, match='Orbit conflict'):
        fresh._check_plan(known, rows, 8000)


def test_rejects_changed_slot_or_baseline(fixture_plan):
    known, rows = fixture_plan
    rows[0]['baseline_km'] = 3.
    with pytest.raises(ValueError, match='stratum roster'):
        fresh._check_plan(known, rows, 8000)
