"""Compare stored local fits for U and the non-overlapping additions from SU."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from v4_candidate_artifacts import ROOT, check_hashes, load, require, write


BATCH = '20261126_v4_static_pose_factorial_v1'
RUN = ROOT / 'runs' / BATCH
PINS = {
    'predictions/predictions_frozen.json': 'e44e5e59b04dab513544ce0e0d6dadf4273f62746c8837c5e62d3b8ae9c80123',
    'evaluation.json': 'e651d768a149dd494881fc08cfa9c23f6705580296a39fa61b46f9d14458187d',
    'evaluation_replay.json': '6b6849d6a802702ec3391db37af425c4f640b5dacbb320c82bf0be286ef9c8b3',
}


def _mapping(row):
    return tuple(row['mapping_columns'])


def _pool(prediction):
    diagnostics = prediction['diagnostics']
    beam = tuple(map(_mapping, diagnostics['ranked_beam']))
    fits = {_mapping(row): row['J'] for row in diagnostics['candidates']}
    require(len(beam) == len(set(beam)) == diagnostics['mappings_completed'] == 32
            and len(fits) == len(diagnostics['candidates']) and fits.keys() <= set(beam) and bool(fits)
            and all(math.isfinite(value) for value in fits.values())
            and not diagnostics['timed_out'] and diagnostics['uniform_refit']['state'] == 'complete'
            and prediction['confirmation_policy'] == prediction['state'] == 'candidate_only'
            and min(fits.values()) == prediction['J'], 'Expected a complete frozen candidate pool')
    return beam, fits


def _merge(base_beam, base_fits, static_beam, static_fits):
    additions = tuple(mapping for mapping in static_beam if mapping not in base_beam)
    require(len(additions) <= 4, 'More than four unexpected new candidates')
    merged_fits = {**base_fits, **{mapping: static_fits[mapping] for mapping in additions if mapping in static_fits}}
    return additions, merged_fits, _winner(merged_fits)


def _winner(fits):
    return min(fits, key=lambda mapping: (fits[mapping], mapping))


def _covered_truth(row, beam):
    position = row['truth_shortlist_position']
    if position is None:
        require(row['covers_truth'] is False, 'Missing position for covered bijection')
        return None
    require(row['covers_truth'] is True and row['mapping_scope'] == 'full_common_set'
            and 1 <= position <= len(beam), 'Invalid position for covered bijection')
    return beam[position - 1]


def _edges(winner, base_winner, static_winner, known_truth, base_edges, static_edges):
    if winner == base_winner:
        return base_edges
    if winner == static_winner:
        return static_edges
    if known_truth is None:
        return None
    tp = sum(left == right for left, right in zip(winner, known_truth, strict=True))
    return {'TP': tp, 'FP': len(winner) - tp, 'FN': base_edges['TP'] + base_edges['FN'] - tp}


def _candidate_replay(base_row, static_row, base_prediction, static_prediction):
    base_beam, base_fits = _pool(base_prediction)
    static_beam, static_fits = _pool(static_prediction)
    require(base_prediction['input_hash'] == static_prediction['input_hash']
            and tuple(map(tuple, static_prediction['diagnostics']['static_pose']['original_beam'])) == base_beam,
            'U and SU did not start from the same original data and pool')
    additions, merged_fits, winner = _merge(base_beam, base_fits, static_beam, static_fits)
    base_winner, static_winner = _winner(base_fits), _winner(static_fits)
    base_truth, static_truth = _covered_truth(base_row, base_beam), _covered_truth(static_row, static_beam)
    require((base_truth is None or base_truth not in static_beam or static_truth == base_truth)
            and (static_truth is None or static_truth not in base_beam or base_truth == static_truth),
            'Frozen positions disagree on the full true mapping')
    truth = base_truth or static_truth
    require(base_row['score']['scene_exact'] == (base_winner == truth)
            and static_row['score']['scene_exact'] == (static_winner == truth), 'Frozen winners disagree with scores')
    return {'additions': len(additions), 'additions_with_saved_pose': sum(m in static_fits for m in additions),
            'truth_covered': truth is not None, 'truth_added': truth in additions,
            'truth_fit_saved': truth in merged_fits, 'winner_changed': winner != base_winner,
            'scene_exact': winner == truth, 'base_winner_J': base_fits[base_winner],
            'merged_winner_J': merged_fits[winner],
            'edges': _edges(winner, base_winner, static_winner, truth, base_row['score']['edges'],
                            static_row['score']['edges'])}


def audit():
    check_hashes(RUN, PINS)
    lock = load(RUN / 'predictions/predictions_frozen.json')
    evaluation = load(RUN / 'evaluation.json')
    replay = load(RUN / 'evaluation_replay.json')
    roster = lock['roster']
    require(len(roster) == len(set(roster)) == 32 and evaluation['roster'] == roster
            and lock['terminal_rows'] == replay['paired_runs_verified'] == 128 and replay['replayed_equal'] is True
            and replay['byte_bound_evaluation_sha256'] == PINS['evaluation.json']
            and replay['prediction_lock_sha256'] == PINS['predictions/predictions_frozen.json']
            == evaluation['prediction_lock_sha256']
            and set(lock['shared_tracking_sha256']) == set(roster) and all(lock['shared_tracking_sha256'].values())
            and evaluation['output_policy'] == 'candidate_only'
            and evaluation['paired']['decision'] == 'STOP_COMBINED_VARIANT', 'Frozen four-arm evaluation differs')

    rows = []
    base, static = (evaluation['rows'][arm] for arm in ('U', 'SU'))
    for sid, u, su in zip(roster, base, static, strict=True):
        require(sid == u['opaque_id'] == su['opaque_id'] and u['mapping_scope'] == su['mapping_scope']
                and u['terminal'] == su['terminal'] in ('refused', 'candidate'), 'Unmatched row or terminal')
        if u['terminal'] == 'candidate':
            predictions = []
            for arm in ('U', 'SU'):
                folder = RUN / 'predictions' / arm / sid
                artifact = 'payload/result.json'
                check_hashes(folder, {artifact: lock['scene_artifacts'][arm][sid][artifact]})
                predictions.append(load(folder / artifact)['prediction'])
            result = _candidate_replay(u, su, *predictions)
        else:
            require(u['score'] == su['score'] and not u['covers_truth'], 'Refused rows differ')
            result = {'additions': 0, 'additions_with_saved_pose': 0, 'truth_covered': False,
                      'truth_added': False, 'truth_fit_saved': False, 'winner_changed': False,
                      'scene_exact': False, 'edges': u['score']['edges']}
        rows.append({'opaque_id': sid, 'design_n': u['n'], 'baseline_km': u['baseline_km'],
                     'terminal': u['terminal'], 'mapping_scope': u['mapping_scope'],
                     'base_exact': u['score']['scene_exact'], **result})

    gained = [row['opaque_id'] for row in rows if row['scene_exact'] and not row['base_exact']]
    lost = [row['opaque_id'] for row in rows if row['base_exact'] and not row['scene_exact']]
    changed = [row['opaque_id'] for row in rows if row['winner_changed']]
    unknown_edges = [row['opaque_id'] for row in rows if row['edges'] is None]
    paired_delta = Counter()
    for row, u in zip(rows, base, strict=True):
        if row['edges'] is not None:
            paired_delta.update({name: row['edges'][name] - count for name, count in u['score']['edges'].items()})
    return {'batch': BATCH, 'role': 'post_hoc_stored_fit_replay', 'verified_sha256': PINS,
            'rule': 'keep all U fits and add only stored SU fits whose maps are absent from the U shortlist',
            'families': len(rows), 'admitted': sum(row['terminal'] == 'candidate' for row in rows),
            'full_common_truth_bijection': sum(row['mapping_scope'] == 'full_common_set' for row in rows),
            'true_mapping_coverage': {'U': sum(row['covers_truth'] for row in base),
                                      'merged': sum(row['truth_covered'] for row in rows)},
            'exact': {'U': sum(row['base_exact'] for row in rows), 'merged': sum(row['scene_exact'] for row in rows)},
            'gained': gained, 'lost': lost, 'changed_winners': changed, 'unknown_edge_families': unknown_edges,
            'edge_delta_reconciled_families': dict(paired_delta),
            'total_added_candidates': sum(row['additions'] for row in rows),
            'total_added_with_saved_pose': sum(row['additions_with_saved_pose'] for row in rows),
            'rows': rows, 'new_solver_runs': 0, 'label_files_opened': 0, 'online_wall_s_measured': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    output = parser.parse_args().out
    result = audit()
    if output is None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        write(output, result)
