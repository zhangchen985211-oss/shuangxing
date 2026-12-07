"""Read-only fate and timing audit of the locked four-arm development experiment."""

import argparse
from collections import Counter
import os
from statistics import median

from dualstar.io.v4_reader import _camera
import run_v4_fresh_dev_arms_20261123 as runner
import run_v4_fresh_dev_arms_scoring_v2_20261123 as scorer
from v4_candidate_artifacts import digest, load, require, write
from v4_fresh_dev_arms import ARMS

OUTPUT = runner.ROOT / 'reports/20261123_v4_fresh_dev_arms_v1_diagnostics.json'
REPLAY_LOG = runner.ROOT / 'runs/logs/20261123_v4_fresh_dev_arms_score_fix_v2_screen.log'


def target_mapping(score, batch):
    if batch is None:
        return None, 'not_admitted'
    common = set(score['common_ids'])
    labels = {side: {row['track_id']: row['stable_id'] for row in score['tracks'][side]
                     if row['front_end_stable']} for side in ('A', 'B')}
    a = [labels['A'].get(tid) for tid in batch.ids_a]
    b = [labels['B'].get(tid) for tid in batch.ids_b]
    if not (set(a) == set(b) <= common and len(set(a)) == len(a) and len(set(b)) == len(b)):
        return None, 'no_bijection_between_admitted_tracks'
    return tuple(b.index(tid) for tid in a), 'full_common_set' if set(a) == common else 'admitted_subset_only'


def fate(terminal, prediction, mapping, *, scope, scene_exact):
    if terminal != 'candidate':
        return {'state': terminal}
    require(prediction is not None and not prediction['diagnostics']['timed_out'], 'Missing completed candidate')
    d = prediction['diagnostics']
    beam = [tuple(row['mapping_columns']) for row in d['ranked_beam']]
    fits = {tuple(row['mapping_columns']): row for row in d['candidates']}
    winner = tuple(d['candidates'][0]['mapping_columns'])
    require(len(fits) == len(d['candidates']) and len(beam) == len(set(beam))
            and set(fits) <= set(beam) and fits[winner]['J'] == prediction['J'], 'Malformed saved candidate pool')
    if mapping is None:
        state = 'no_bijection_between_admitted_tracks'
    elif mapping not in beam:
        state = 'outside_shortlist'
    elif mapping not in fits:
        require(d['mappings_completed'] == len(beam), 'Shortlist was not completely evaluated')
        state = 'no_saved_feasible_pose'
    elif mapping == winner:
        state = 'selected'
    else:
        state = 'not_selected_after_feasible_fit'
    require(scene_exact == (scope == 'full_common_set' and state == 'selected'), 'Fate and scoring disagree')
    return {'state': state, 'shortlist_position': beam.index(mapping) + 1 if mapping in beam else None,
            'truth_mapping_fit_J': fits[mapping]['J'] if mapping in fits else None,
            'winner_J': prediction['J'], 'winner_source': fits[winner]['source'],
            'shortlist_size': len(beam), 'feasible_mappings': len(fits),
            'mappings_completed': d['mappings_completed'], 'refinement_errors': d['refinement_errors'],
            'rank_wall_s': d['rank_wall_s'], 'loo_state': d.get('loo_state'),
            'loo_mappings_evaluated': d.get('loo_mappings_evaluated'),
            'k2_incumbents_positive_on_three_epochs': d.get('incumbents_positive')}


def _time_summary(values):
    return {'count': len(values), 'median_s': median(values) if values else None,
            'max_s': max(values) if values else None}


def audit():
    runner._verify()
    reg = load(runner.REG)
    predictions = digest(runner.RUN / runner.LOCK)
    registration = digest(runner.REG)
    repair = digest(scorer.REGISTRATION)
    eval_lock_file = scorer.REPAIR / 'evaluation_lock.json'
    eval_file = scorer.REPAIR / 'evaluation.json'
    evaluation_hash = digest(eval_file)
    eval_lock = load(eval_lock_file)
    contacts = {p.name: digest(p) for p in (scorer.REPAIR / 'label_access').glob('*.json')}
    require((REPLAY_LOG.parent / (REPLAY_LOG.name + '.exit')).read_text().strip() == '0'
            and f'FOUR_ARM_REPAIRED_EVALUATION_REPLAY_VERIFIED: {evaluation_hash}' in REPLAY_LOG.read_text()
            and eval_lock['evaluation_sha256'] == evaluation_hash
            and eval_lock['prediction_lock_sha256'] == predictions
            and eval_lock['registration_sha256'] == registration
            and eval_lock['repair_registration_sha256'] == repair
            and eval_lock['authorization_sha256'] == digest(scorer.REPAIR / 'score_authorization.json')
            and eval_lock['contact_sha256'] == contacts
            and set(contacts) == {f'{i:03}_{sid}.json' for i, sid in enumerate(reg['roster'], 1)},
            'Missing verified score or its locked provenance')
    evaluation = load(eval_file)
    require(evaluation['prediction_lock_sha256'] == predictions
            and evaluation['registration_sha256'] == registration
            and all([r['opaque_id'] for r in evaluation['rows'][arm]] == reg['roster'] for arm in ARMS),
            'Scored roster or prediction binding differs')
    rows, equal_j_r = {}, []
    for index, sid in enumerate(reg['roster']):
        terminals, results = scorer._public_receipts(sid)
        case = reg['scenes'][index]
        public_camera = _camera(runner.PUBLIC / sid / 'algorithm_input/camera.json')
        row = rows[sid] = {'design_n': case['n'], 'baseline_km': case['baseline_km'], 'arms': {}}
        for arm in ARMS:
            term, result, item = terminals[arm], results[arm], evaluation['rows'][arm][index]
            score = item['score']
            require(item['terminal'] == term['status'], 'Terminal differs from evaluation')
            batch = None
            admission = None
            if result is not None:
                batch, admission = runner.dev.admitted(result['tracking'], public_camera, reg['jobs'][arm])
                require(admission == result['admission'], 'Audit admission replay differs')
            mapping, scope = target_mapping(score, batch)
            row['arms'][arm] = {'terminal': term['status'], 'scene_exact': score['scene_exact'],
                                'actual_n': len(batch.ids_a) if batch else None, 'mapping_scope': scope,
                                'admission_reasons': admission['reasons'] if admission is not None else None,
                                'admission_complete_tracks': admission.get('complete_track_counts') if admission else None,
                                'losses': score['losses'], 'commit_wall_s': term['verified_commit_wall_s'],
                                'phase_s': result['phase_s'] if result is not None else None,
                                'fate': fate(term['status'], result['prediction'] if result else None, mapping,
                                             scope=scope, scene_exact=score['scene_exact'])}
        if terminals['J']['status'] == terminals['R']['status'] == 'candidate':
            if results['J']['prediction']['predicted_mapping'] == results['R']['prediction']['predicted_mapping']:
                equal_j_r.append(sid)
    timings = {}
    for arm in ARMS:
        arm_rows = [row['arms'][arm] for row in rows.values()]
        timings[arm] = {'commit_wall': _time_summary([r['commit_wall_s'] for r in arm_rows
                                                      if r['commit_wall_s'] is not None]),
                        'worker_solver': _time_summary([r['phase_s']['solver'] for r in arm_rows
                                                         if r['terminal'] == 'candidate']),
                        'actual_n8_commit_wall': _time_summary([r['commit_wall_s'] for r in arm_rows
                                                                if r['actual_n'] == 8 and r['commit_wall_s'] is not None]),
                        'refinement_errors': sum(r['fate'].get('refinement_errors', 0) for r in arm_rows),
                        'loo_states': dict(Counter(r['fate']['loo_state'] for r in arm_rows
                                                   if r['fate'].get('loo_state') is not None))}
    return {'scope': 'post_lock_fresh_development_diagnostics_only', 'method_rerun': False,
            'truth_archives_reopened': False, 'formal_assets_accessed': False,
            'registration_sha256': registration, 'prediction_lock_sha256': predictions,
            'evaluation_sha256': evaluation_hash, 'evaluation_lock_sha256': digest(eval_lock_file),
            'score_replay_log_sha256': digest(REPLAY_LOG), 'timings': timings,
            'J_and_R_same_candidate_mapping': equal_j_r,
            'L_rescues': evaluation['primary_comparisons']['L_vs_C']['gained'], 'scenes': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('write', 'verify'))
    mode = parser.parse_args().mode
    os.umask(0o077)
    document = audit()
    if mode == 'write':
        write(OUTPUT, document)
    else:
        require(load(OUTPUT) == document, 'Diagnostic replay differs')
    print(f'DEVELOPMENT_DIAGNOSTICS_{mode.upper()}: {OUTPUT.name}; sha256={digest(OUTPUT)}')
