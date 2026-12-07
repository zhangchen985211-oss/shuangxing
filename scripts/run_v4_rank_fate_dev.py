"""One-off ranking/pose diagnostic on exactly the already consumed train and dev artifacts."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
import math
import os
import sys
from time import monotonic

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_rank as method
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import CandidateBatch, admit_candidate
from dualstar.io.v4_reader import _camera, sequence_id
from evaluate_v4_candidate_train import _preflight
from evaluate_v4_rank_train import _check_prediction, _score_edges
import run_v4_1_full_dev as dev
from run_v4_1_sealed_batch import PYTHON, dump, sync_dir
import run_v4_1_select as select
import run_v4_rank_train as prior
import v4_1_select_chain as cold
from v4_1_select_inputs import Inputs, checked_file, pinned_document
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

ID = '20261121_v4_rank_fate_dev_v1'
SCREEN = 'shuangxing_v4_rank_fate_dev_v1_20261121'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
SPEC = 'docs/审查附件/v4关联失效分解开发复算规格_v1.0.md'
SOURCES = ('scripts/run_v4_rank_fate_dev.py', 'scripts/run_v4_rank_fate_dev_screen.sh', SPEC,
           'dualstar_assoc/tests/test_v4_rank_fate_dev.py')
LOCK = cold.LOCK
TRAIN_LOCK_SHA = '06e881d7c1d7c75e5dfa1edfc29c77f70a0287cd05682cfc057f7a8ebfd58394'
DEV_LOCK_SHA = 'd1daad12eb80b98a788f64c9e4ebd491c6996a671c4e0f95105f8bbdca16c1f2'
PUBLIC_PINS = {prior.REG: 'a2d85c412735ad49eaa70a34ee4f1b2952037f2f852532e26736db982f29768c',
               prior.RUN / LOCK: TRAIN_LOCK_SHA, prior.BASE_REG: prior.BASE_REG_SHA, prior.BASE_RUN / LOCK: prior.BASE_LOCK_SHA,
               select.DEV_RUN / LOCK: DEV_LOCK_SHA, select.REG: 'f9639e34454ac03da2c0a38a8cc9c80220ff26c39db91f3d5ae767583ea17e01',
               select.DEV_RECEIPT: '115cdf61ea39a59d6e4eb5056861135be6d8dc546e28e0736dae0cdef70e3a8b'}
LABELS = prior.BASE_RUN / 'evaluation.json'
RANK_SCORE = prior.RUN / 'evaluation.json'
SEED_SCORE = prior.SEED_RUN / 'evaluation.json'
DEV_SCORE = select.DEV_RUN / 'score/evaluation.json'
POSE_DIAG = ROOT / 'reports/20261119_v4_candidate_g0_v1_failure_diagnostic.json'
AFTER_LOCK = {LABELS: prior.BASE_EVAL_SHA, RANK_SCORE: '6ec91b2dbb49b3ad88552ab93c229a620bb8cedaa9be3bb66fa221f393e2ca15',
              SEED_SCORE: '29699a52d460c78a62950ec719b4793fffbdbe70a59e6a381941dedea651db16',
              DEV_SCORE: '514d063df8a5aee6bb4412d6e68fdd0a6607e675aa45496c8fdb8dd0815d560d',
              POSE_DIAG: 'cd68920bccfd85cd0de1c0e311c4843fde305e7f4362ca2eddd907b795ab15dd'}
COUNTS = {'v4_train_control': 12, 'v4_1_dev_only': 2}
CFG = method.configuration('norm_r2', 1)
WIDTH = CFG['beam_width']
REPLAY_LIMIT_S = 60.


@dataclass(frozen=True)
class Case:
    cohort: str
    sid: str
    design_n: int
    batch: CandidateBatch | None
    pred: dict | None
    tracks: dict
    frozen_ids: dict

    @property
    def key(self):
        return f'{self.cohort}/{self.sid}'


def rel(path):
    return path.relative_to(ROOT).as_posix()


def registration():
    check_hashes(ROOT, {rel(p): h for p, h in PUBLIC_PINS.items()})
    registered_train, registered_dev = load(prior.REG), load(select.REG)
    require(registered_train['role'] == 'train_only_development'
            and registered_train['arms']['norm_r2']['configuration']['solver'] == CFG
            and registered_dev['frozen_worker_job']['solver'] == CFG and registered_dev['runtime'] == dev.versions(),
            'Original method or development runtime changed')
    from_train = {p: h for p, h in registered_train['artifact_sha256'].items() if p.startswith(('scripts/', 'dualstar_assoc/'))}
    from_dev = registered_dev['sources_sha256']
    require(all(from_dev[p] == from_train[p] for p in from_dev.keys() & from_train.keys()), 'Frozen source disagreement')
    source = {**from_train, **from_dev,
              **{p: digest(ROOT / p) for p in (*SOURCES, 'scripts/v4_1_select_chain.py', 'scripts/v4_1_select_inputs.py',
                                              'scripts/run_v4_1_sealed_batch.py', 'scripts/run_v4_1_select.py', 'scripts/run_v4_1_full_dev.py')}}
    check_hashes(ROOT, source)
    return {'id': ID, 'scope': 'already_used_train_control_and_dev_only', 'cohort_families': COUNTS,
            'source_sha256': source, 'runtime': registered_dev['runtime'], 'solver': CFG, 'ranking_budget_s': REPLAY_LIMIT_S,
            'public_registers_sha256': {rel(p): h for p, h in PUBLIC_PINS.items()},
            'prior_scores_allowed_only_after_rank_lock_sha256': {rel(p): h for p, h in AFTER_LOCK.items()},
            'oracle_policy': 'outside_beam_only_one_original_fit_not_a_prediction', 'formal_roles_allowed': False,
            'read_pixels_or_truth_archives': False, 'candidate_revision': False}


def require_registration():
    reg = load(checked_file(REG, 2**20))
    require(reg == registration(), 'Diagnostic registration drifted')
    return reg


def public_cases():
    """No raw pixels, evaluation archives, sealed lineage, or scores read here."""
    train_arm = prior.RUN / 'norm_r2'
    reg, lock = load(prior.REG), load(prior.RUN / LOCK)
    require(digest(train_arm / LOCK) == lock['arm_locks']['norm_r2'], 'Train rank arm lock changed')
    _, train = _preflight(prior.REG, train_arm)
    rows = []
    for r in train:
        sid = sequence_id(r['sid'])
        batch, decision = admit_candidate(load(train_arm / 'scenes' / sid / 'raw_view.json'), scene_id=sid,
                                          tracking_sha256=reg['inputs'][sid]['tracking_sha256'])
        require(r['terminal']['status'] == 'complete' and decision == r['admission']['decision']
                and (batch is not None) == r['admitted'] == (r['pred'] is not None), 'Not the prior admitted train input')
        rows.append(Case('v4_train_control', sid, r['design_n'], batch, r['pred'], r['tracks'], r['frozen_ids']))
    d = select.DEV_RUN  # Fixed dev-only path, never use SELECT_RUN or a formal role resolver.
    i = load(d / 'inputs.json')
    inputs = Inputs('dev_only', dev.RUN / 'public', dev.RUN / 'evaluation_only', i['scenes'])
    accept = load(select.DEV_RECEIPT)
    require(accept['status'] == 'G3_DEV_COLD_AND_LOCKED_SCORING_PASSED' and accept['no_formal_payload_opened'] is True
            and accept['prediction_lock_sha256'] == DEV_LOCK_SHA and accept['evaluation_sha256'] == AFTER_LOCK[DEV_SCORE]
            and i == inputs.document() and load(d / LOCK) == cold.prediction_document(d, inputs), 'Consumed dev lock or evidence differs')
    for sid, p in inputs.rows.items():
        sid = sequence_id(sid)
        name = f'{sid}/algorithm_input/camera.json'
        camera = checked_file(inputs.public / name, 2**20)
        require(digest(camera) == p['public_sha256'][name], 'Consumed dev camera changed')
        folder = d / 'cold' / sid
        r = load(folder / 'payload/result.json')
        batch, decision = dev.admitted(r['tracking'], _camera(camera), load(d / 'job.json'))
        require(load(folder / 'terminal.json')['status'] == 'candidate' and batch is not None
                and decision == r['admission'] and r['opaque_id'] == sid, 'Not the prior admitted dev input')
        tracks = {s: r['tracking']['variants'][0]['tracking'][s]['tracks'] for s in ('A', 'B')}
        rows.append(Case('v4_1_dev_only', sid, p['n'], batch, r['prediction'], tracks,
                         {s: {t['track_id'] for t in tracks[s]} for s in tracks}))
    require(Counter(r.cohort for r in rows) == COUNTS and len({r.sid for r in rows}) == len(rows), 'Wrong consumed roster')
    for r in rows:
        if r.batch is not None:
            require(r.pred['scene_id'] == r.sid and r.pred['input_hash'] == r.batch.input_hash
                    and r.pred['method'] == CFG['method'] and r.pred['objective_version'] == CFG['objective_version']
                    and r.pred['confirmation_policy'] == 'candidate_only' and not r.pred['diagnostics']['timed_out'], 'Candidate binding or completeness differs')
            _check_prediction(r.pred, r.batch, CFG)
    return rows


def record(case, costs):
    n = len(case.batch.ids_a) if case.batch else None
    return {'cohort': case.cohort, 'opaque_id': case.sid, 'admitted': n is not None, 'actual_n': n,
            'input_sha256': case.batch.input_hash if n is not None else None,
            'rank_j_by_lexicographic_permutation': costs}


def ranked_beam(n, costs, width=WIDTH):
    require(type(n) is int and 1 <= n <= 8 and len(costs) == math.factorial(n)
            and all(type(c) in (float, int) and math.isfinite(c) and c >= 0 for c in costs), 'Incomplete or invalid exhaustive cost table')
    best = sorted(zip(costs, permutations(range(n)), strict=True))[:width]
    return [{'rank_J': c, 'mapping_columns': list(p)} for c, p in best]


def scan(case):
    if case.batch is None:
        return record(case, [])
    n = len(case.batch.ids_a)
    deadline = monotonic() + REPLAY_LIMIT_S
    costs = []
    for (j, actual), expected in zip(method._rankings(case.batch, 'norm_r2', deadline), permutations(range(n)), strict=True):
        require(actual == expected, 'Exhaustive replay order changed')
        costs.append(float(j))
    require(ranked_beam(n, costs) == case.pred['diagnostics']['ranked_beam'], 'Sorting replay does not match the frozen beam')
    return record(case, costs)


def rank_lock(cases):
    reads = {}
    for r in cases:
        folder = RUN / r.cohort
        folder.mkdir(exist_ok=True, mode=0o700)
        path = folder / f'{r.sid}.json'
        data = scan(r)
        dump(path, data)
        reads[path.relative_to(RUN).as_posix()] = digest(path)
        print(f'{r.key}: {len(data["rank_j_by_lexicographic_permutation"])} costs, original beam replayed' if r.batch else f'{r.key}: original refusal retained', flush=True)
    require_registration()
    dump(RUN / LOCK, {'roster': [r.key for r in cases], 'files_sha256': reads, 'registration_sha256': digest(REG)})


def verify_rank_lock(cases):
    path = checked_file(RUN / LOCK, 2**20)
    sha = digest(path)
    doc = load(path)
    files = {f'{r.key}.json' for r in cases}
    require(doc['registration_sha256'] == digest(REG) and doc['roster'] == [r.key for r in cases]
            and set(doc['files_sha256']) == files, 'Invalid or incomplete ranking lock')
    check_hashes(RUN, doc['files_sha256'])
    tables = {}
    for r in cases:
        data = load(checked_file(RUN / f'{r.key}.json', 4 * 2**20))
        costs = data['rank_j_by_lexicographic_permutation']
        require(data == record(r, costs), 'Rank table differs from the frozen input')
        if r.batch is None:
            require(costs == [], 'Ranking without admission')
        else:
            require(ranked_beam(data['actual_n'], costs) == r.pred['diagnostics']['ranked_beam'], 'Table no longer matches the original beam')
        tables[r.key] = costs
    require(digest(path) == sha, 'Ranking lock changed on verification')
    return sha, tables


def stable_ids(case, scored):
    stable = {}
    for side in ('A', 'B'):
        track = {t['track_id']: t['stable'] for t in case.tracks[side]}
        labels = scored['tracks'][side]
        require(len(track) == len(labels) and track == {r['track_id']: r['front_end_stable'] for r in labels},
                'Scored stability/track roster differs from the frozen input')
        stable[side] = {r['track_id']: r['stable_id'] for r in labels if r['front_end_stable'] and r['stable_id'] is not None}
    return stable


def complete_mapping(ids_a, ids_b, labels, common):
    a = [labels['A'].get(t) for t in ids_a]
    b = [labels['B'].get(t) for t in ids_b]
    if not (len(a) == len(b) == len(set(a)) == len(set(b)) and set(a) == set(b) <= common and None not in a):
        return None
    return tuple(b.index(i) for i in a)


def exact_rank(mapping, costs):
    n = len(mapping)
    require(n > 0 and sorted(mapping) == list(range(n)) and len(costs) == math.factorial(n), 'No complete ranking for mapping')
    lex = list(permutations(range(n)))
    j = costs[lex.index(mapping)]
    require(math.isfinite(j) and j >= 0, 'Invalid correct cost')
    # Use the frozen tie-break, not a tolerance changing equal-cost order.
    return 1 + sum((c, p) < (j, mapping) for c, p in zip(costs, lex, strict=True)), j


def classify(rank, retained_j, winner_is_correct):
    if rank is None:
        return 'correct_bijection_not_identifiable'
    if rank > WIDTH:
        require(retained_j is None and not winner_is_correct, 'An unrefined mapping won or has a saved fit')
        return 'outside_beam'
    if retained_j is None:
        require(not winner_is_correct, 'Winner without a saved viable fit')
        return 'no_positive_depth_candidate'
    return 'selected' if winner_is_correct else 'positive_depth_not_selected'


def tie_comment(correct_j, winner_j):
    if winner_j is None:
        return 'no_original_candidate'
    if math.isclose(correct_j, winner_j, rel_tol=1e-12, abs_tol=1e-12):
        return 'numerically_indistinguishable'
    return 'lower_cost_feasible_witness' if correct_j < winner_j else 'higher_cost_feasible_witness'


def oracle(case, mapping, rank_j):
    """A labelled, single-mapping diagnostic, never a new production prediction."""
    diagnostic = {'mapping_seeds': [], 'refinement_attempts': 0, 'refinement_errors': 0}
    try:
        fit = method._fit_mapping(case.batch, mapping, rank_j, monotonic() + REPLAY_LIMIT_S, 1, diagnostic)
    except method.v1.DeadlineExceeded:
        return {'status': 'diagnostic_timeout', 'J': None, 'fit_trace': diagnostic}
    if fit is None:
        return {'status': 'no_positive_depth_witness_found', 'J': None, 'fit_trace': diagnostic}
    pose = fit['pose']
    obs = case.batch.observations(mapping)
    R, t = np.asarray(pose['R']), np.asarray(pose['t'])
    value = objective_v2(essential_from_pose(R, t), obs)
    require(check_positive_depth(R, t, obs)[0] and math.isclose(fit['J'], value.J, rel_tol=1e-12, abs_tol=1e-12),
            'Labelled diagnostic pose witness did not replay')
    return {'status': tie_comment(fit['J'], case.pred['J']), 'J': fit['J'], 'source': fit['source'],
            'local_stop_success': fit['local_stop_success'], 'fit_trace': diagnostic}


def stage_row(case, scored, costs, *, run_oracle):
    out = {'cohort': case.cohort, 'opaque_id': case.sid, 'design_n': case.design_n, 'admitted': case.batch is not None,
           'common_count': len(scored['common_ids']), 'scene_exact': scored['scene_exact'], 'losses': scored['losses'],
           'edges': {k: scored['edges'][k] for k in ('TP', 'FP', 'FN')}, 'actual_n': None, 'rank': None,
           'rank_proxy_j': None, 'beam_cutoff_j': None, 'winner_proxy_rank': None, 'winner_j': None,
           'correct_retained_j': None, 'correct_retained_source': None, 'diagnostic_fit': None}
    if case.batch is None:
        require(not scored['admitted'] and not scored['prediction_present'] and not scored['scene_exact'], 'Bad refused row')
        return {**out, 'fate': 'not_admitted', 'stage': 'front_end_or_admission', 'correct_bijection_identifiable': False}
    b = case.batch
    n = len(b.ids_a)
    labels = stable_ids(case, scored)
    mapping = complete_mapping(b.ids_a, b.ids_b, labels, set(scored['common_ids']))
    beam, fits = _check_prediction(case.pred, b, CFG)
    rank, rank_j = exact_rank(mapping, costs) if mapping is not None else (None, None)
    correct_fit = fits.get(mapping)
    winner = next(iter(fits), None)
    won = mapping is not None and mapping == winner
    retained = correct_fit['J'] if correct_fit is not None else None
    fate = classify(rank, retained, won)
    winner_rank = exact_rank(winner, costs)[0] if winner is not None else None
    seen_rank = next((i for i, (_, p) in enumerate(beam, 1) if p == mapping), None)
    require(seen_rank == (rank if rank is not None and rank <= WIDTH else None), 'Correct rank differs from recorded beam')
    require(scored['scene_exact'] == bool(won and n == out['common_count']), 'Correct association vs whole-scene accounting differs')
    stage = 'all_common_correct' if scored['scene_exact'] else 'selected_observed_subset_only' if won else fate
    return {**out, 'actual_n': n, 'rank': rank, 'rank_proxy_j': rank_j, 'beam_cutoff_j': beam[-1][0],
            'winner_proxy_rank': winner_rank, 'winner_j': case.pred['J'], 'correct_retained_j': retained,
            'correct_retained_source': correct_fit['source'] if correct_fit else None,
            'fate': fate, 'stage': stage, 'correct_bijection_identifiable': mapping is not None,
            'diagnostic_fit': oracle(case, mapping, rank_j) if run_oracle and fate == 'outside_beam' else None}


def comparison_receipts(cases, lock_sha, tables, *, run_oracle):
    train = pinned_document(LABELS, AFTER_LOCK[LABELS])
    rank = pinned_document(RANK_SCORE, AFTER_LOCK[RANK_SCORE])
    seed = pinned_document(SEED_SCORE, AFTER_LOCK[SEED_SCORE])
    prev_pose = pinned_document(POSE_DIAG, AFTER_LOCK[POSE_DIAG])
    dev_score = pinned_document(DEV_SCORE, AFTER_LOCK[DEV_SCORE])
    roster = [r.sid for r in cases if r.cohort == 'v4_train_control']
    require(train['status'] == 'scored_train_only_development' and train['prediction_lock_sha256'] == prior.BASE_LOCK_SHA
            and rank['status'] == 'scored_train_only_rank_ablation' and rank['prediction_lock_sha256'] == TRAIN_LOCK_SHA
            and seed['status'] == 'scored_train_only_seed_ablation' and seed['control_arm'] == 'norm_r2'
            and seed['paired_beam_and_seed_prefix_verified'] is True and roster == rank['roster'] == seed['roster']
            and rank['label_receipt_sha256'] == seed['label_receipt_sha256'] == AFTER_LOCK[LABELS]
            and prev_pose['parent_sha256']['evaluation'] == AFTER_LOCK[LABELS]
            and dev_score['prediction_lock_sha256'] == DEV_LOCK_SHA, 'Stored development scores are not the expected frozen receipts')
    inputs = {k: {r['opaque_id']: r for r in rows} for k, rows in
              [('labels', train['sequences']), ('norm_r2', rank['sequences']['norm_r2']),
               ('subsets1', seed['sequences']['subsets1']), ('subsets4', seed['sequences']['subsets4']),
               ('pose', prev_pose['sequences']), ('dev', dev_score['rows'])]}
    require(all(list(inputs[k]) == roster for k in ('labels', 'norm_r2', 'subsets1', 'subsets4', 'pose'))
            and list(inputs['dev']) == [r.sid for r in cases if r.cohort == 'v4_1_dev_only'], 'Incomplete consumed score roster')
    rows = []
    for r in cases:
        sid = r.sid
        if r.cohort == 'v4_train_control':
            target = inputs['labels'][sid]
            frozen = inputs['norm_r2'][sid]
            require(target['design_n'] == frozen['design_n'] == r.design_n and target['admitted'] == (r.batch is not None),
                    'Train labels do not belong to the frozen input')
        else:
            entry = inputs['dev'][sid]
            require(entry['n'] == r.design_n and entry['terminal'] == 'candidate', 'Dev score does not belong to the frozen input')
            target = frozen = entry['score']
        stable = stable_ids(r, target)
        scoring = _score_edges({'pred': r.pred, 'admitted': r.batch is not None, 'frozen_ids': r.frozen_ids}, target, stable)
        require(all(scoring[k] == frozen[k] for k in scoring), 'Frozen candidate scoring did not replay')
        item = stage_row(r, {**scoring, 'tracks': target['tracks']}, tables[r.key], run_oracle=run_oracle)
        if r.cohort == 'v4_train_control':
            diag = frozen['correct_mapping_search']
            if r.batch is not None:
                require(diag['fate'] == item['fate'] and diag['rank'] == (item['rank'] if item['rank'] <= WIDTH else None)
                        and diag['correct_pose_J'] == item['correct_retained_j'] and diag['winner_J'] == item['winner_j'], 'Replayed train fate differs')
            else:
                require(diag is None, 'Refusal not preserved')
            cmp = inputs['subsets4'][sid]
            require(inputs['subsets1'][sid] == frozen, 'One-subset archive does not match original rank arm')
            item['archived_four_subsets'] = {'scene_exact': cmp['scene_exact'], 'fate': (cmp['correct_mapping_search'] or {}).get('fate')}
            p = inputs['pose'][sid]['relative_pose_diagnostic']['fixed_center_correct_mapping']
            item['archived_center_pose_witness'] = (None if p is None else
                {'J': p['J'], 'positive_depth': p['positive_depth'], 'against_norm_r2': tie_comment(p['J'], item['winner_j'])})
        rows.append(item)
    require(digest(RUN / LOCK) == lock_sha, 'Ranking lock changed during labelled diagnosis')
    return rows


def summarize(rows):
    summary = {}
    for cohort, count in COUNTS.items():
        group = [x for x in rows if x['cohort'] == cohort]
        identifiable = [x for x in group if x['correct_bijection_identifiable']]
        require(len(group) == count, 'Cannot change denominators')
        summary[cohort] = {'families': count, 'scene_exact': sum(x['scene_exact'] for x in group),
                           'admitted': sum(x['admitted'] for x in group), 'rank_denominator': len(identifiable),
                           'correct_in_top32': sum(x['rank'] <= WIDTH for x in identifiable),
                           'fates': dict(sorted(Counter(x['fate'] for x in group).items())),
                           'full_scene_outcomes': dict(sorted(Counter(x['stage'] for x in group).items())),
                           'oracle_outcomes': dict(sorted(Counter(x['diagnostic_fit']['status'] for x in group if x['diagnostic_fit']).items())),
                           'edges': {k: sum(x['edges'][k] for x in group) for k in ('TP', 'FP', 'FN')}}
    return summary


def inspect_diagnosis(cases, *, calculate_oracle):
    sha, tables = verify_rank_lock(cases)  # Fail closed before any labelled files.
    rows = comparison_receipts(cases, sha, tables, run_oracle=calculate_oracle)
    out = {'status': 'RANK_AND_REFINEMENT_FATES_CLASSIFIED_DEVELOPMENT_ONLY', 'rank_lock_sha256': sha,
           'registration_sha256': digest(REG), 'formal_inputs_opened': False, 'training': False, 'solver_or_frontend_production_rerun': False,
           'raw_images_or_truth_archives_opened': False, 'cohorts': summarize(rows), 'rows': rows}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=('prepare', 'rank', 'diagnose', 'verify'))
    step = p.parse_args().step
    require(sys.executable == PYTHON and os.environ.get('STY', '').endswith('.' + SCREEN), 'Use the registered screen and original shuangxing environment')
    os.umask(0o077)
    cv2.setNumThreads(1)
    require(set(x['num_threads'] for x in threadpool_info()) == {1} and cv2.getNumThreads() == 1, 'Expected single-threaded replay')
    if step == 'prepare':
        require(not RUN.exists() and not RECEIPT.exists(), 'Existing diagnostic attempt')
        dump(REG, registration())
        return
    require_registration()
    cases = public_cases()
    if step == 'rank':
        RUN.mkdir(mode=0o700)
        sync_dir(RUN.parent)
        dump(RUN / 'launch.json', cold.context())
        rank_lock(cases)
        print('Complete public rank lock; no score opened', flush=True)
    elif step == 'diagnose':
        require(not (RUN / 'diagnostic.json').exists() and not RECEIPT.exists(), 'Diagnosis already recorded')
        out = inspect_diagnosis(cases, calculate_oracle=True)
        dump(RUN / 'diagnostic.json', out)
        print(out['cohorts'], flush=True)
    else:
        current = inspect_diagnosis(cases, calculate_oracle=True)
        expected = load(checked_file(RUN / 'diagnostic.json', 8 * 2**20))
        require(current == expected, 'Independent diagnostic replay differs')
        sha = digest(RUN / 'diagnostic.json')
        dump(RECEIPT, {**{k: v for k, v in current.items() if k != 'rows'}, 'diagnostic_sha256': sha,
                       'independent_replay_matched': True, 'screen': os.environ['STY']})
        print('Diagnostic replay matched; no formal role or raw image/truth archive contact', flush=True)


if __name__ == '__main__':
    main()
