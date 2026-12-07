#!/usr/bin/env python3
"""Project the registered fields of one frozen score into anonymous counts.

Do not run an evaluator or use this output for selecting parameters on test.
Default mode verifies the existing projection; --write creates it once.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REG = 'reports/20261126_v41_test_retrospective_failure_attribution_registration.json'
REG_SHA = '70c683a14bceac6734782530f4a3404c2f3d98c7899d370e76e167b646d592d6'
OUTPUT = 'reports/20261126_v41_test_retrospective_failure_attribution_v1.json'
STAGES = ('front_end', 'admission', 'association_misses', 'extra_edges')
EDGES = ('TP', 'FP', 'FN')
BINS = ('exact', *STAGES, 'unresolved_no_recorded_stage')
ROW_FIELDS = ('n', 'terminal', 'reason_codes', 'score.admitted', 'score.prediction_present',
              'score.scene_exact', 'score.declared_edges', 'score.edges.mapping_invalid',
              *(f'score.losses.{x}' for x in STAGES), *(f'score.edges.{x}' for x in EDGES))
ALL_FIELDS = ('families', 'scene_exact', 'candidate_outputs', 'admitted', 'terminal_counts', 'reason_counts',
              *(f'attributed_losses.{x}' for x in (*STAGES, 'family_denominator')),
              *(f'edge_counts.{x}' for x in (*EDGES, 'family_denominator')))


def require(ok, check):
    if not ok:
        raise ValueError(check)


def pinned(path, sha, size=None):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == sha and (size is None or len(blob) == size),
            'Registered input does not match its pin')
    return blob


def project(obj, fields):
    """Dereference only named paths; never traverse unnamed branches."""
    result = {}
    for field in fields:
        value = obj
        for key in field.split('.'):
            if value is None:  # A missing measurement can have a null parent.
                break
            value = value[key]
        result[field] = value
    return result


def counts(items, names):
    return {name: items[name] for name in names}


def nonnegative_ints(values):
    return all(type(x) is int and x >= 0 for x in values)


def summarize(rows, frozen):
    strata = {n: {'families': 0, 'scene_exact': 0, 'admitted': 0, 'candidate_outputs': 0,
                  'first_stage': Counter(), 'with_stage': Counter()} for n in (6, 8)}
    terminal_counts, reason_counts, loss_totals, edge_totals = (Counter() for _ in range(4))
    edge_den = loss_den = multistage = 0
    for row in rows:
        n = row['n']
        require(type(n) is int and n in strata, 'Unexpected stratum')
        group = strata[n]
        exact, admitted, present = (row[f'score.{k}'] for k in ('scene_exact', 'admitted', 'prediction_present'))
        require(all(type(x) is bool for x in (exact, admitted, present)), 'Unexpected row flag type')
        terminal, reasons = row['terminal'], row['reason_codes']
        require(terminal in ('candidate', 'refused', 'undetermined', 'wall_timeout', 'solver_timeout', 'worker_error'),
                'Unknown terminal')
        require(isinstance(reasons, list) and all(type(r) is str for r in reasons), 'Invalid reason codes')
        require(present == (terminal == 'candidate') and (not present or admitted), 'Inconsistent candidate/admission flags')
        require(not exact or present, 'Exact without a candidate')
        terminal_counts[terminal] += 1
        reason_counts.update(reasons)
        group['families'] += 1
        group['scene_exact'] += exact
        group['admitted'] += admitted
        group['candidate_outputs'] += present

        measured_edges = {k: row[f'score.edges.{k}'] for k in EDGES}
        measured_losses = {k: row[f'score.losses.{k}'] for k in STAGES}
        invalid, declared = row['score.edges.mapping_invalid'], row['score.declared_edges']
        require(nonnegative_ints([declared]) and (present or not declared), 'Invalid declared edge count')
        has_edges = any(x is not None for x in measured_edges.values())
        if has_edges:
            require(nonnegative_ints(measured_edges.values()) and type(invalid) is bool, 'Invalid edge measurements')
            tp, fp, fn = (measured_edges[k] for k in EDGES)
            require(tp + fp == declared and tp + fn <= n, 'Nonconserving edges')
            require(not exact or (tp > 0 and not invalid and fn == fp == 0), 'Exact row has missing or extra edges')
            edge_den += 1
            edge_totals.update(measured_edges)
        else:
            require(invalid is None and not exact, 'Absent edges have an outcome flag')

        positive = []
        if any(x is not None for x in measured_losses.values()):
            require(has_edges and nonnegative_ints(measured_losses.values()), 'Invalid stage measurements')
            fe, gate, assoc, extra = (measured_losses[k] for k in STAGES)
            require(fe + gate + assoc == fn and extra == fp, 'Nonconserving stage counts')
            require((not gate or not admitted) and (not assoc or admitted), 'Stage disagrees with admission flag')
            loss_den += 1
            loss_totals.update(measured_losses)
            positive = [k for k in STAGES if measured_losses[k] > 0]
        require(not exact or (not positive and has_edges), 'Exact row has a measured loss')
        first = 'exact' if exact else (positive[0] if positive else 'unresolved_no_recorded_stage')
        group['first_stage'][first] += 1
        group['with_stage'].update(positive)
        multistage += len(positive) > 1

    merged = {f: sum(group[f] for group in strata.values())
              for f in ('families', 'scene_exact', 'admitted', 'candidate_outputs')}
    partitions = sum((group['first_stage'] for group in strata.values()), Counter())
    presences = sum((group['with_stage'] for group in strata.values()), Counter())
    require(sum(partitions.values()) == merged['families'] and partitions['exact'] == merged['scene_exact'],
            'Scene partition does not conserve families')
    require(all(merged[k] == frozen[k] for k in merged), 'Mismatch with frozen aggregate family counts')
    require(terminal_counts == frozen['terminal_counts'] and reason_counts == frozen['reason_counts'],
            'Mismatch with frozen aggregate terminal or reason counts')
    for totals, keys, den, name in ((loss_totals, STAGES, loss_den, 'attributed_losses'),
                                   (edge_totals, EDGES, edge_den, 'edge_counts')):
        require(all(totals[k] == frozen[f'{name}.{k}'] for k in keys)
                and den == frozen[f'{name}.family_denominator'], 'Mismatch with frozen aggregate ' + name)
    require(merged['families'] == 20 and merged['scene_exact'] == 7
            and tuple(g['families'] for g in strata.values()) == (10, 10)
            and tuple(g['scene_exact'] for g in strata.values()) == (2, 5)
            and tuple(loss_totals[k] for k in STAGES) == (4, 5, 30, 30)
            and tuple(edge_totals[k] for k in EDGES) == (101, 30, 39), 'Historical formal totals disagree')
    for group in strata.values():
        group['first_stage'] = counts(group['first_stage'], BINS)
        group['with_stage'] = counts(group['with_stage'], STAGES)
    return {'overall': {**merged, 'nonexact': merged['families'] - merged['scene_exact'],
                        'first_stage': counts(partitions, BINS), 'with_stage': counts(presences, STAGES),
                        'more_than_one_positive_stage': multistage,
                        'attributed_losses': {**counts(loss_totals, STAGES), 'family_denominator': loss_den},
                        'edge_counts': {**counts(edge_totals, EDGES), 'family_denominator': edge_den},
                        'terminal_counts': dict(terminal_counts), 'reason_counts': dict(reason_counts)},
            'by_n': strata}


def build():
    reg = json.loads(pinned(ROOT / REG, REG_SHA))
    preflight, src = reg['preflight_registration'], reg['source']
    pre = json.loads(pinned(ROOT / preflight['path'], preflight['sha256']))
    require((src['path'], src['sha256'], src['bytes']) == (pre['source_path'], pre['source_sha256'], pre['source_bytes']),
            'Retrospective source disagrees with schema preflight')
    allowed = {f'$.rows[*].{key}' for key in ROW_FIELDS} | {f'$.aggregate.all.{key}' for key in ALL_FIELDS}
    require(allowed == set(reg['allowed_fields']) and len(allowed) == len(reg['allowed_fields']),
            'Projection and registered allowlist disagree')
    doc = json.loads(pinned(ROOT / src['path'], src['sha256'], src['bytes']))
    result = summarize((project(row, ROW_FIELDS) for row in doc['rows']),
                       project(doc['aggregate']['all'], ALL_FIELDS))
    return {'registration': REG, 'registration_sha256': REG_SHA, 'source_sha256': src['sha256'],
            'scope': 'retrospective_aggregate_projection_only_not_an_untouched_blind_test',
            'pool_membership_or_ranking': 'not_observable',
            'scene_or_track_identifiers_exported': False,
            'new_solver_run': False, 'new_scoring': False, 'formal_test_rerun': False, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Create the registered output without overwriting it')
    args = parser.parse_args()
    content = json.dumps(build(), sort_keys=True, indent=2) + '\n'
    out = ROOT / OUTPUT
    if args.write:
        with out.open('x', encoding='utf-8') as handle:
            handle.write(content)
    else:
        require(out.read_text(encoding='utf-8') == content, 'Saved output and recomputation disagree')
    print('PASS_RETROSPECTIVE_COUNTS_RECONCILED')


if __name__ == '__main__':
    main()
