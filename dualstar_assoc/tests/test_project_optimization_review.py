"""Exercise only the frozen derived audit and synthetic rank receipts."""

from copy import deepcopy
import importlib.util
from itertools import islice, permutations
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'scripts/audit_project_optimization_20261130.py'
SPEC = importlib.util.spec_from_file_location('project_optimization_review', SRC)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def rank_fixture():
    rows = [{'mapping_columns': list(p)} for p in islice(permutations(range(5)), 40)]
    selected = [*range(1, 25), 37, *range(25, 32)]
    beam = [rows[i - 1] for i in selected]
    return {'timed_out': False, 'affine_shortlist': {'selected_original_ranks': selected,
                                                    'original_beam': rows[:32]},
            'ranked_beam': beam, 'candidates': [beam[24], beam[0]],
            'uniform_refit': {'state': 'complete'}}


def test_rank_is_not_slot_after_replacement():
    assert audit.original_rank_of_winner(rank_fixture(), 25, 5) == 37
    diag = rank_fixture()
    diag['candidates'].reverse()
    assert audit.original_rank_of_winner(diag, 1, 5) == 1


@pytest.mark.parametrize('modified', ['not_winner', 'timed_out', 'duplicate_rank', 'membership_mismatch'])
def test_rejects_unsupported_counterfactual(modified):
    diag, slot = rank_fixture(), 25
    if modified == 'not_winner':
        slot = 1
    if modified == 'timed_out':
        diag['timed_out'] = True
    if modified == 'duplicate_rank':
        diag['affine_shortlist']['selected_original_ranks'][24] = 1
    if modified == 'membership_mismatch':
        diag = deepcopy(diag)
        diag['affine_shortlist']['selected_original_ranks'][24] = 32
    with pytest.raises(ValueError):
        audit.original_rank_of_winner(diag, slot, 5)


def test_conditional_tp_ceiling_does_not_count_upstream_losses():
    losses = {'front_end': 1, 'admission': 2, 'association_misses': 5, 'extra_edges': 4}
    counts = {'TP': 10, 'FP': 4, 'FN': 8}
    result = audit.edge_accounting(counts, losses)
    assert result['ideal_postadmission_only_tp_at_most'] == 15
    assert result['reference_edges'] == 18
    with pytest.raises(ValueError, match='do not reconcile'):
        audit.edge_accounting(counts, {**losses, 'front_end': 2})
    with pytest.raises(ValueError, match='do not reconcile'):
        audit.edge_accounting(counts, {**losses, 'front_end': -1, 'admission': 4})


def test_changed_receipt_is_rejected(tmp_path, monkeypatch):
    p = tmp_path / 'a.json'
    p.write_bytes(b'{}\n')
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='Digest mismatch'):
        audit.checked_json('a.json', '0' * 64)


def test_full_derived_output_replay_and_evidence_classes():
    saved = ROOT / 'runs/20261130_project_optimization_review_v1/result.json'
    replay = subprocess.check_output([sys.executable, '-I', '-B', SRC], cwd=ROOT)
    assert replay == saved.read_bytes()
    r = json.loads(replay)
    assert r['formal_test']['tp_fp_fn'] == [101, 30, 39]
    assert r['formal_test']['ideal_postadmission_only_exact_at_most'] == 18
    bridge = r['bridge_coverage_audit']
    assert bridge['uf_scores_available'] is False
    assert bridge['new_truth_coverage_from_replacement'] == 2
    assert set(row['original_rank_of_true_mapping'] for row in bridge['changed_lists']) == {71, 147}
    assert r['bridge_endpoint_audit']['missing_endpoints'] == 7
    assert r['bridge_endpoint_audit']['image_resolvability'] == 'not_determined'


@pytest.fixture
def preflight_module(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC.parent))
    import preflight_v4_affine_replication_20261130 as preflight
    return preflight


def cohort_fixture(preflight):
    plan = json.loads((ROOT / preflight.DRAFT).read_text())
    prior = tuple(json.loads((ROOT / p).read_text()) for p in (preflight.OLD_GENERATION, preflight.BRIDGE_GENERATION))
    return plan, prior


def test_presampling_design_keeps_balanced_slots_and_history(preflight_module):
    plan, prior = cohort_fixture(preflight_module)
    assert preflight_module.planned_cohort(plan, prior) == (32, 412)


@pytest.mark.parametrize(('key', 'value'), [('uf_first_per_cell', 3), ('minimum_known_exclusion_families', 396),
                                           ('allow_redraw_or_replace', True)])
def test_rejects_drift_in_presampling_draft(preflight_module, key, value):
    plan, prior = cohort_fixture(preflight_module)
    plan['cohort'][key] = value
    with pytest.raises(ValueError):
        preflight_module.planned_cohort(plan, prior)
