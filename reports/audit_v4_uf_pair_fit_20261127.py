"""Post-hoc paired positive-depth fits on ten already diagnosed UF failures."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
import resource
import sys
import time

from audit_v4_uf_stratified_rank_20261126 import (
    APP, ATTR, ATTR_SHA, DATA, FORMAL, FORMAL_SHA, PRED, ROOT, RUN, RUN_ID, _true_columns,
)
from screen_v4_uf_shortlist_diversity_20261127 import RANK_AUDIT, RANK_AUDIT_SHA
from v4_candidate_artifacts import check_hashes, digest, load, require, write

SPEC = ROOT / 'docs/审查附件/v4冻结UF竞争映射代价事后诊断规格_v0.1.md'
SCREEN = ROOT / 'reports/20261127_v4_uf_shortlist_d24_64_coverage.json'
SCREEN_SHA = 'fb2c78331a2ceeb994f41308d5347663912198d86a8f07db7f69eaa6a25ec96c'
COVERAGE_STOP = 'STOP_FIXED_D24_64'
MEMORY_BYTES = 2 * 2**30
WALL_S = 60


def _same_cost(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)


def _compare(reference_J, incumbent_J):
    if reference_J is None:
        return 'no_feasible_reference'
    if _same_cost(reference_J, incumbent_J):
        return 'near_tie'
    return 'lower_J' if reference_J < incumbent_J else 'higher_J'


def _j(row):
    return None if row is None else row['J']


def _witness(batch, row, g0, np):
    pose = row['pose']
    obs = batch.observations(tuple(row['mapping_columns']))
    value, positive, _ = g0._evaluate(np.asarray(pose['R']), np.asarray(pose['t']), obs)
    require(positive and _same_cost(value.J, row['J']), f'Invalid positive-depth witness: {batch.scene_id}')
    return row


def _shared_starts(batch, fits, fixed, stop, g0, uniform, np):
    """Both competing mappings use exactly the same two centers and offsets."""
    centers = list(fits.values())
    require(len(centers) == 2 and all(row is not None for row in centers), 'Expected two feasible centers')
    result, attempts = {}, {}
    for m in fixed:
        best = fits[m]
        obs = batch.observations(m)
        attempts[m] = 0
        for i, center in enumerate(centers):
            for source, rotation, translation in uniform._offset_starts(center, f'diagnostic_common:{i}'):
                g0._check(stop)
                attempts[m] += 1
                value, feasible, depth = g0._evaluate(rotation, translation, obs)
                if feasible and math.isfinite(value.J) and value.J < best['J']:
                    best = g0._pose_row(rotation, translation, value, depth, source)
                fit = g0._refine(rotation, translation, obs, source, stop)
                if fit is not None and fit['J'] < best['J']:
                    best = fit
        result[m] = _witness(batch, {**best, 'mapping_columns': list(m)}, g0, np)
    require(all(n == uniform.STARTS_PER_MAPPING for n in attempts.values()), 'Shared starts are not paired')
    return result, [attempts[m] for m in fixed]


def _fit_pair(batch, pred, truth, old, stop, g0, rank, uniform, np):
    diag = pred['diagnostics']
    baseline = diag['uniform_refit']['baseline_candidates']
    saved = {tuple(r['mapping_columns']): r for r in diag['candidates']}
    winner = diag['candidates'][0]
    wrong = tuple(winner['mapping_columns'])
    positions = {tuple(r['mapping_columns']): i for i, r in enumerate(diag['ranked_beam'], 1)}
    in_pool = old['truth_rank'] <= 32
    require(diag['timed_out'] is False and diag['uniform_refit']['state'] == 'complete' and baseline
            and len(positions) == 32 and pred['state'] == pred['confirmation_policy'] == 'candidate_only'
            and truth != wrong and wrong in positions
            and positions.get(truth) == (old['truth_rank'] if in_pool else None)
            and _j(saved.get(truth)) == old['existing_truth_fit_J']
            and winner['J'] == pred['J'] == old['existing_winner_fit_J'], f'Frozen fit/rank evidence differs: {batch.scene_id}')
    _witness(batch, winner, g0, np)
    if in_pool:
        _witness(batch, saved[truth], g0, np)

    seed_diag = {'mapping_seeds': [], 'refinement_attempts': 0, 'refinement_errors': 0}
    own_row = None
    if not in_pool:
        own_row = rank._fit_mapping(batch, truth, old['truth_rank_J'], stop, uniform.configuration()['five_point_subsets'], seed_diag)
        if own_row is not None:
            baseline = [*baseline, {**own_row, 'mapping_columns': list(truth)}]
    fixed = (truth, wrong)
    summary = {'per_mapping': []}
    fits = {tuple(row['mapping_columns']): _witness(batch, row, g0, np) for row in uniform._expand(
        batch, [{'mapping_columns': list(m)} for m in fixed], baseline, stop, summary)}
    standard = {m: fits.get(m) for m in fixed}
    require(standard[wrong] is not None and _same_cost(standard[wrong]['J'], winner['J'])
            and (not in_pool or (standard[truth] is not None
                                 and _same_cost(standard[truth]['J'], saved[truth]['J']))), 'Frozen paired fits did not replay')
    starts = [row['starts'] for row in summary['per_mapping']]
    errors = [row['errors'] for row in summary['per_mapping']]
    require(starts == [uniform.STARTS_PER_MAPPING] * 2 and not any(errors) and seed_diag['refinement_errors'] == 0,
            'Standard fit starts or refinement errors differ')

    shared = None
    if in_pool:
        both, counts = _shared_starts(batch, standard, fixed, stop, g0, uniform, np)
        shared = {'starts_reference_winner': counts, 'reference': both[truth], 'winner': both[wrong],
                  'comparison': _compare(both[truth]['J'], both[wrong]['J']),
                  'J_reference_minus_winner': both[truth]['J'] - both[wrong]['J']}
    j_true, j_wrong = _j(standard[truth]), _j(standard[wrong])
    return {'opaque_id': batch.scene_id, 'input_sha256': batch.input_hash, 'fate': old['fate'],
            'truth_rank': old['truth_rank'], 'winner_rank': positions[wrong], 'truth_rank_J': old['truth_rank_J'],
            'reference_columns': list(truth), 'winner_columns': list(wrong),
            'standard': {'reference': standard[truth], 'winner': standard[wrong],
                         'frozen_winner_reproduced': True, 'starts_reference_winner': starts,
                         'additional_seed_refinement_attempts': seed_diag['refinement_attempts'],
                         'outside_reference_baseline_J': _j(own_row),
                         'comparison': _compare(j_true, j_wrong),
                         'J_reference_minus_winner': j_true - j_wrong if j_true is not None else None},
            'paired_shared_centers': shared}


def audit():
    for path, expected in ((FORMAL, FORMAL_SHA), (ATTR, ATTR_SHA), (SCREEN, SCREEN_SHA), (RANK_AUDIT, RANK_AUDIT_SHA)):
        require(digest(path) == expected, f'Input receipt differs: {path.name}')
    require(load(SCREEN)['decision'] == COVERAGE_STOP, 'Preceding coverage gate has not stopped')
    rank_audit, attribution = load(RANK_AUDIT), load(ATTR)
    lock_path, reg_path = PRED / 'predictions_frozen.json', RUN / 'prediction_registration.json'
    lock, reg = load(lock_path), load(reg_path)
    require(rank_audit['batch_id'] == attribution['batch_id'] == reg['batch_id'] == RUN_ID
            and rank_audit['prediction_lock_sha256'] == attribution['prediction_lock_sha256'] == digest(lock_path)
            and rank_audit['evaluation_sha256'] == attribution['evaluation_sha256'] == digest(RUN / 'evaluation.json')
            and rank_audit['attribution_sha256'] == ATTR_SHA and lock['registration_sha256'] == digest(reg_path)
            and lock['truth_opened'] is False and len(lock['roster']) == 48, 'Frozen run binding differs')
    manifest_path, job_path = PRED / 'public_manifest.json', PRED / 'UF_job.json'
    manifest, job = load(manifest_path), load(job_path)
    require(digest(manifest_path) == rank_audit['public_manifest_sha256']
            and digest(job_path) == rank_audit['UF_job_sha256'] and job == reg['jobs']['UF'], 'Frozen UF job differs')
    require(reg['memory_bytes'] == MEMORY_BYTES and reg['threads'] == 1 and reg['wall_s'] == WALL_S,
            'Unexpected resource contract')
    check_hashes(APP, rank_audit['frozen_source_sha256'])
    runtime = {key: (sys.version.split()[0] if key == 'python' else version(key)) for key in reg['runtime']}
    require(runtime == reg['runtime'], 'Runtime versions differ from UF')
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    sys.path.insert(0, str(APP / 'dualstar_assoc'))
    import numpy as np
    from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank, g0_v4_uniform_refit as uniform
    from dualstar.io.v4_candidate import admit_candidate, canonical_json
    from dualstar.io.v4_reader import _camera, sequence_id
    from dualstar.io.v4_tracklets import adapt_result
    from threadpoolctl import threadpool_info, threadpool_limits

    require(job['solver'] == uniform.configuration() and Path(uniform.__file__).resolve().is_relative_to(APP),
            'Solver not identical to frozen UF')
    wanted = {'outside_shortlist': 9, 'feasible_not_selected': 1}
    cases = [row for row in rank_audit['rows'] if row['fate'] in wanted]
    require(Counter(row['fate'] for row in cases) == wanted, 'Diagnostic cohort differs')
    rows = []
    with threadpool_limits(limits=1):
        require(all(pool['num_threads'] == 1 for pool in threadpool_info()), 'Diagnostic must be single-threaded')
        for row in cases:
            start = time.monotonic()
            stop = start + WALL_S
            sid = sequence_id(row['opaque_id'])
            rel = f'{sid}/algorithm_input/camera.json'
            camera_path = DATA / 'payload/anonymous_stage' / rel
            folder = PRED / 'UF' / sid
            result_rel = 'payload/result.json'
            check_hashes(folder, {result_rel: lock['scene_artifacts']['UF'][sid][result_rel]})
            result_path = folder / result_rel
            source = rank_audit['scene_input_sha256'][sid]
            require(digest(camera_path) == source['camera_json_sha256'] == manifest['files'][rel]
                    and digest(result_path) == source['result_sha256'], f'Input receipt differs: {sid}')
            frozen = load(result_path)
            track = frozen['tracking']
            track_sha = sha256(canonical_json(track)).hexdigest()
            [view] = adapt_result(track, _camera(camera_path), job['adapter'], track_sha)
            batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=track_sha)
            require(batch is not None and frozen['arm'] == 'UF' and frozen['opaque_id'] == sid
                    and decision == frozen['admission'] and frozen['failure'] is None
                    and batch.input_hash == source['raw_batch_sha256'] == frozen['prediction']['input_hash'],
                    f'Frozen UF track/adapter result differs: {sid}')
            truth = _true_columns(batch.ids_a, batch.ids_b, attribution['scene_rows'][sid]['UF']['complete_tracks'])
            reply = _fit_pair(batch, frozen['prediction'], truth, row, stop, g0, rank, uniform, np)
            elapsed = time.monotonic() - start
            require(elapsed < WALL_S, f'Diagnostic budget exceeded: {sid}')
            rows.append({**reply, 'wall_s': elapsed})
            print(f"UF_PAIR {sid} {row['fate']} {reply['standard']['comparison']} "
                  f"delta_J={reply['standard']['J_reference_minus_winner']} wall_s={elapsed:.4f}", flush=True)
    require(digest(FORMAL) == FORMAL_SHA, 'Official test receipt changed during audit')
    outside = [r for r in rows if r['fate'] == 'outside_shortlist']
    return {'kind': 'posthoc_specified_UF_development_mapping_cost_diagnostic_not_new_predictions',
            'scope': '9 outside + 1 inside from already scored UF complete truth bijections; oracle mapping not deployable',
            'batch_id': RUN_ID, 'spec_sha256': digest(SPEC), 'script_sha256': digest(Path(__file__).resolve()),
            'prior_rank_audit_sha256': RANK_AUDIT_SHA, 'prior_attribution_sha256': ATTR_SHA,
            'prior_screen_sha256': SCREEN_SHA, 'formal_test_receipt_sha256_only': FORMAL_SHA,
            'prediction_lock_sha256': digest(lock_path), 'runtime': runtime,
            'resources': {'thread_count': 1, 'address_space_limit_bytes': MEMORY_BYTES,
                          'per_family_wall_s_limit': WALL_S,
                          'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            'outside_comparisons': dict(Counter(r['standard']['comparison'] for r in outside)),
            'outside_lower_J_scenes': [r['opaque_id'] for r in outside if r['standard']['comparison'] == 'lower_J'],
            'reproduced_frozen_wrong_winners': len(rows), 'images_opened': 0, 'truth_archives_opened': 0,
            'new_samples_or_endpoint_scores': False, 'formal_config_or_results_modified': False, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out.resolve()
    require(not out.exists(), f'Refuse to overwrite: {out}')
    write(out, audit())
    print(f'UF_PAIR_DIAGNOSTIC_WRITTEN {digest(out)}', flush=True)


if __name__ == '__main__':
    main()
