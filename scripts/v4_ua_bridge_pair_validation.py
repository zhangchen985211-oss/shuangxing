"""Read-only verification of the frozen UA/UAB anonymous prediction receipts.

The runner owns artifact/commit checks and deadlines; this module never runs
localization, a PSF optimizer, or a solver, and never opens evaluation data.
"""

from hashlib import sha256
import math
from pathlib import PurePosixPath
from typing import NamedTuple

import numpy as np

from dualstar.baselines import g0_v4 as objective, g0_v4_uniform_refit as uniform
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_1_dev_public_probe import public_arrays
from v4_affine_trial_worker import ORIGINAL, SCENE_CAP_S
from v4_affine_epipolar_gate_20261127 import FIT_CEILING, MAX_SUPPORTED, SIZES, TIE
from v4_candidate_artifacts import digest, load, require
from v4_cu_f0_doublefit_full_tracking_worker_20261124 import digest_json
from v4_cu_f0_doublefit_worker_20261124 import BASE, _cluster, _point
from v4_f0_track_worker import track_windows
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, pair_windows
from v4_ua_bridge_pair_worker import (ARMS, FILE_BYTES, FRAME_ROSTER, MEMORY_BYTES, PAIRS, TIMESTAMPS,
                                      _audit_pose_seed_calls, job_config, prepare_effective_tracking)


_COMPLETE = {'candidate', 'undetermined', 'refused'}
_NO_RESULT = {'worker_error', 'wall_timeout'}
_RESULT_FIELDS = ('opaque_id arm job_sha256 isolation arrays resources phase_s source_tracking tracking '
                  'admission_before_bridge admission bridge_audit prediction randomness frontend_refit '
                  'failure output_policy')
_PHASES = 'setup_read_pair_and_digest f0 doublefit online_tracking admission_and_bridge solver'
_PREDICTION_FIELDS = ('scene_id input_hash method objective_version confirmation_policy state reason_codes '
                      'predicted_mapping J q pose top2_gap elapsed_s diagnostics')
_DIAGNOSTICS = ('timed_out last_phase mappings_possible mappings_ranked mappings_started mappings_completed '
                'refinement_attempts refinement_errors mapping_seeds rank_wall_s feasible_mappings ranked_beam '
                'candidates uniform_refit affine_shortlist')


def _fields(value, names, detail):
    require(isinstance(value, dict) and value.keys() == set(names.split()), detail)


def _same(left, right):
    return canonical_json(left) == canonical_json(right)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    return type(value) is int and value >= 0


def _seconds(value, ceiling=math.inf):
    return _number(value) and 0 <= value <= ceiling


def _check_isolation(sid, iso, host, app):
    _fields(iso, 'backend namespaces read_only writable unavailable mounts thread_environment',
            'Worker isolation schema differs')
    files = [str(path) for path in app]
    require(all(path != '.' and not PurePosixPath(path).is_absolute() and '..' not in PurePosixPath(path).parts
                and PurePosixPath(path).as_posix() == path for path in files)
            and len(files) == len(set(files)), 'Invalid worker source mount allowlist')
    ro = {'/', '/config.json', '/runtime', '/usr', '/lib', '/lib64', f'/input/{sid}',
          *(f'/app/{name}' for name in files)}
    rw = {'/dev', '/proc', '/tmp', '/output'}
    mounts = {}
    require(isinstance(iso['mounts'], list), 'Invalid worker mount ledger')
    for row in iso['mounts']:
        require(isinstance(row, (list, tuple)) and len(row) == 2 and all(isinstance(v, str) for v in row),
                'Invalid worker mount row')
        path, raw_options = row
        options = set(raw_options.split(','))
        require(path not in mounts and PurePosixPath(path).as_posix() == path
                and '..' not in PurePosixPath(path).parts
                and (path in ro | rw or path.startswith('/dev/'))
                and len(options & {'ro', 'rw'}) == 1, 'Unexpected or duplicate worker mount')
        mounts[path] = options
    ns = iso['namespaces']
    require(iso['backend'] == 'bwrap_unshare_all' and _same(iso['read_only'], dict.fromkeys(READ_ONLY, True))
            and _same(iso['writable'], {'/output': True, '/tmp': True})
            and _same(iso['unavailable'], dict.fromkeys(('/home/DATA', '/eval', f'/input/{sid}/evaluation_only'), True))
            and iso['thread_environment'] == dict.fromkeys(THREAD_ENV, '1')
            and isinstance(ns, dict) and isinstance(host, dict) and set(ns) == set(host) == set(NAMESPACES)
            and all(isinstance(ns[k], str) and ns[k] and isinstance(host[k], str) and host[k] and ns[k] != host[k]
                    for k in NAMESPACES)
            and ro | rw <= mounts.keys() and all('ro' in mounts[p] for p in ro)
            and all('rw' in mounts[p] for p in rw), 'Worker isolation differs')


def _check_resources(resources, phase, runtime):
    _fields(resources, 'address_space_limits file_size_limits library_threads opencv_threads versions worker_peak_rss_kib',
            'Worker resource schema differs')
    threads, rss = resources['library_threads'], resources['worker_peak_rss_kib']
    require(_same(resources['address_space_limits'], [MEMORY_BYTES] * 2)
            and _same(resources['file_size_limits'], [FILE_BYTES] * 2)
            and isinstance(threads, list) and threads and all(type(t) is int and t == 1 for t in threads)
            and type(resources['opencv_threads']) is int and resources['opencv_threads'] == 1
            and resources['versions'] == runtime
            and _count(rss) and 0 < rss <= MEMORY_BYTES // 1024, 'Worker resource receipt differs')
    _fields(phase, _PHASES, 'Worker phase roster differs')
    require(all(_seconds(t) for t in phase.values()), 'Invalid worker phase timing')


def _check_frames(fit, frames):
    _fields(fit, 'baseline_frames frames', 'Invalid F0 refit receipt')
    baseline, receipts = fit['baseline_frames'], fit['frames']
    for rows in (baseline, frames):
        require(isinstance(rows, list) and len(rows) == len(FRAME_ROSTER), 'Incomplete F0 frame roster')
        for row, expected in zip(rows, FRAME_ROSTER, strict=True):
            _fields(row, 'camera frame timestamp_s peaks', 'Invalid F0 frame schema')
            require(type(row['frame']) is int and _number(row['timestamp_s'])
                    and (row['camera'], row['frame'], row['timestamp_s']) == expected
                    and isinstance(row['peaks'], list), 'F0 frame roster differs')
    require(isinstance(receipts, list) and len(receipts) == len(frames), 'Incomplete full-window refit ledger')
    for base, frame, record in zip(baseline, frames, receipts, strict=True):
        _fields(record, 'camera frame baseline_peaks_sha256 attempts', 'Invalid refit frame receipt')
        old, new, attempts = base['peaks'], frame['peaks'], record['attempts']
        require(record['camera'] == base['camera'] and type(record['frame']) is int and record['frame'] == base['frame']
                and record['baseline_peaks_sha256'] == digest_json(old) and isinstance(attempts, list),
                'Refit frame provenance differs')
        # Replay the frozen eligibility rule (not the pixel fit) to catch missing/reordered attempts.
        usable = [i for i, p in enumerate(old) if p['status'] == 'ok' and p['score'] >= BASE]
        eligible = [g[0] for g in _cluster(old, usable) if len(g) == 1
                    and all(5 <= round(coord) < 507 for coord in _point(old[g[0]]))]
        for attempt in attempts:
            _fields(attempt, 'source_detection accepted reason weighted_loss_improvement fitted_separation_px',
                    'Invalid F0 refit attempt schema')
            accepted, reason = attempt['accepted'], attempt['reason']
            loss, sep = attempt['weighted_loss_improvement'], attempt['fitted_separation_px']
            require(type(attempt['source_detection']) is int and type(accepted) is bool
                    and (reason is None if accepted else isinstance(reason, str) and bool(reason))
                    and ((loss is None and sep is None and not accepted) or (_number(loss) and _seconds(sep))),
                    'Invalid F0 refit attempt')
        require([a['source_detection'] for a in attempts] == eligible, 'F0 refit attempt roster differs')
        split = {a['source_detection']: a for a in attempts if a['accepted']}
        require(len(new) == len(old) + len(split), 'F0 refit changed the peak count')
        cursor = 0
        for i, peak in enumerate(old):
            if i not in split:
                require(_same(new[cursor], peak), 'Unsplit F0 peak changed')
                cursor += 1
                continue
            pair = new[cursor:cursor + 2]
            for component in pair:
                _fields(component, 'doublefit_parent status score location flags', 'Invalid split peak schema')
                require(type(component['doublefit_parent']) is int and component['doublefit_parent'] == i
                        and component['score'] == peak['score'] and component['status'] == 'ok'
                        and _same(component['flags'], dict.fromkeys(('edge', 'saturated', 'merged'), False))
                        and all(_number(coord) for coord in _point(component)), 'Invalid split peak provenance')
                for key in ('covariance_px2', 'covariance_tangent_rad2'):
                    cov = np.asarray(component['location'][key], dtype=float)
                    require(cov.shape == (2, 2) and np.isfinite(cov).all() and np.array_equal(cov, cov.T)
                            and np.linalg.eigvalsh(cov)[0] > 0, 'Invalid split peak covariance')
            require(math.isclose(math.dist(*map(_point, pair)), split[i]['fitted_separation_px'],
                                 rel_tol=1e-11, abs_tol=1e-10)
                    and min(math.dist(_point(p), _point(peak)) for p in pair) <= 1.5 + 1e-10,
                    'Split peak geometry differs from its refit receipt')
            cursor += 2


def _source(result):
    return result['source_tracking'] if result['source_tracking'] is not None else result['tracking']


def _mapping(columns, n):
    require(isinstance(columns, list) and len(columns) == n and all(type(i) is int for i in columns)
            and sorted(columns) == list(range(n)), 'Solver mapping is not a permutation')
    return tuple(columns)


def _beam(rows, n):
    require(isinstance(rows, list) and len(rows) <= len(ORIGINAL), 'Invalid width-32 beam')
    keys = []
    for row in rows:
        _fields(row, 'mapping_columns rank_J', 'Invalid rank row')
        keys.append(_mapping(row['mapping_columns'], n))
        require(_number(row['rank_J']), 'Invalid rank cost')
    require(len(keys) == len(set(keys)), 'Repeated mapping in beam')
    return keys


def _rank_order(rows):
    return [(r['rank_J'], r['mapping_columns']) for r in rows]


def _check_affine(audit, diag, n, solver_s):
    _fields(audit, 'support wall_s selection selected_original_ranks original_beam', 'Invalid affine receipt schema')
    require(_seconds(audit['wall_s'], solver_s), 'Invalid affine phase timing')
    support, ranks, orig = (audit[k] for k in ('support', 'selected_original_ranks', 'original_beam'))
    selection, beam = audit['selection'], diag['ranked_beam']
    supported = support['supported']
    require(isinstance(supported, list) and len(supported) <= MAX_SUPPORTED, 'Invalid affine support roster')
    scores = {}
    for row in supported:
        _fields(row, 'mapping score', 'Invalid affine support row')
        key = _mapping(row['mapping'], n)
        require(key not in scores and _seconds(row['score'], FIT_CEILING), 'Invalid affine support mapping or score')
        scores[key] = row['score']
    has_support = support['state'] == 'affine_available'
    require(has_support == bool(scores) and (support['state'] == 'unsupported_n') == (n not in SIZES)
            and list(scores.items()) == sorted(scores.items(), key=lambda row: (row[1], row[0]))
            and support['state'] in ('affine_available', 'unsupported_n', 'incomplete_17_frames',
                                     'insufficient_2d_spread', 'no_affine_support', 'too_many_affine_hypotheses'),
            'Invalid affine support state')
    require(isinstance(ranks, list) and all(type(i) is int and 1 <= i <= diag['mappings_possible'] for i in ranks)
            and len(ranks) == len(set(ranks)), 'Invalid affine selected ranks')
    if not has_support or audit['wall_s'] >= SCENE_CAP_S:
        # A real over-budget fallback is valid evidence; the scorer separately fails its resource gate.
        require(selection == 'fallback_original_32' and ranks == list(ORIGINAL) and orig is None
                and _rank_order(beam) == sorted(_rank_order(beam)), 'Invalid affine fallback')
        return
    if selection == 'rank_incomplete':
        require(diag['timed_out'] and diag['last_phase'] == 'ranking' and not beam and not ranks and orig is None,
                'Invalid incomplete affine rank receipt')
        return
    orig_keys = set(_beam(orig, n))
    require(len(orig) == len(beam) == len(ORIGINAL) and _rank_order(orig) == sorted(_rank_order(orig)),
            'Invalid original beam in affine receipt')
    novel = {mapping: score for mapping, score in scores.items() if mapping not in orig_keys}
    values = sorted(novel.values())
    tied = len(values) > 8 and values[8] - values[7] <= TIE
    if not novel or tied:
        require(selection == ('tied_at_replacement_boundary' if tied else 'no_novel_support')
                and ranks == list(ORIGINAL) and _same(beam, orig), 'No-change affine selection changed its beam')
        return
    used = min(8, len(novel))
    require(selection == 'replaced' and len(ranks) == len(ORIGINAL)
            and ranks[:24] == list(range(1, 25)) and all(i > 32 for i in ranks[24:24 + used])
            and ranks[24 + used:] == list(range(25, 33 - used))
            and all(_same(beam[k], orig[i - 1]) for k, i in enumerate(ranks) if i <= 32),
            'Affine selection changed protected or restored slots')
    additions = [tuple(r['mapping_columns']) for r in beam[24:24 + used]]
    require(all(m in novel for m in additions) and [novel[m] for m in additions] == values[:used]
            and [(novel[m], r) for m, r in zip(additions, ranks[24:24 + used], strict=True)]
                == sorted((novel[m], r) for m, r in zip(additions, ranks[24:24 + used], strict=True)),
            'Affine replacement used unqualified or out-of-order mappings')


def _check_randomness(randomness, pred, batch, job):
    _fields(randomness, 'receipt pose_seed_calls pose_seed_call_count', 'Invalid randomness receipt schema')
    paired, calls, count = (randomness[k] for k in ('receipt', 'pose_seed_calls', 'pose_seed_call_count'))
    _fields(paired, 'protocol experiment_id scene_id actual_input_sha256 seed_anchor_sha256 seed_family global_seed',
            'Invalid paired RNG anchor schema')
    diag = pred['diagnostics']
    require(isinstance(calls, list) and _count(count) and count == len(calls), 'Invalid pose seed call count')
    for call in calls:
        _fields(call, 'mapping_columns actual_input_sha256 rng_input_sha256 global_seed seed_family '
                'five_point_subsets_requested subset_indices subset_seed five_point_subsets five_point_roots '
                'five_point_calls seed_count timed_out', 'Invalid observed pose seed call schema')
    _audit_pose_seed_calls(pred, paired, calls, batch)
    possible_subsets = job['solver']['five_point_subsets']
    n_rays = len(batch.rays_a.bearing)
    for call in calls:
        require(call['five_point_subsets'] <= possible_subsets
                and (call['timed_out'] or call['five_point_subsets'] == possible_subsets)
                and all(subset == sorted(set(subset)) and max(subset) < n_rays for subset in call['subset_indices']),
                'Invalid actual five-point subset ledger')
        for entry in call['five_point_calls']:
            _fields(entry, 'seed status', 'Invalid actual OpenCV seed entry')
            require(type(entry['seed']) is int, 'Invalid actual OpenCV seed type')
    for seed, beam in zip(diag['mapping_seeds'], diag['ranked_beam']):
        _fields(seed, 'mapping_columns rank_J linear_rank five_point_subsets roots seed_count subset_indices',
                'Invalid ordered mapping seed ledger row')
        require(seed['rank_J'] == beam['rank_J'] and
                (seed['linear_rank'] is None or (_count(seed['linear_rank']) and seed['linear_rank'] <= 9)),
                'Mapping seed ledger does not bind the ranked beam')
    attempts, errors = diag['refinement_attempts'], diag['refinement_errors']
    limit = sum(min(objective.REFINE_SEEDS, row['seed_count']) for row in diag['mapping_seeds'])
    require(_count(attempts) and _count(errors) and errors <= attempts <= limit, 'Invalid baseline refinement counts')


def _check_fits(rows, allowed, batch):
    require(isinstance(rows, list) and len(rows) <= len(allowed), 'Invalid solver fit ledger')
    values = {}
    for row in rows:
        _fields(row, 'mapping_columns pose J q source nfev local_stop_success depth', 'Invalid candidate fit row')
        mapping = _mapping(row['mapping_columns'], len(batch.ids_a))
        require(mapping in allowed and mapping not in values and _seconds(row['J']) and _seconds(row['q'])
                and _count(row['nfev']) and type(row['local_stop_success']) is bool
                and isinstance(row['source'], str) and row['source'] and isinstance(row['depth'], dict)
                and row['depth'].get('positive_depth') is True, 'Invalid candidate fit provenance')
        values[mapping] = row['J']
        pose = row['pose']
        _fields(pose, 'R t', 'Missing pose witness')
        R, t = (np.asarray(pose[k], dtype=float) for k in ('R', 't'))
        require(R.shape == (3, 3) and t.shape == (3,) and np.isfinite(R).all() and np.isfinite(t).all()
                and np.allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-10)
                and abs(np.linalg.det(R) - 1.) <= 1e-10 and abs(np.linalg.norm(t) - 1.) <= 1e-10,
                'Invalid candidate pose witness')
        value, positive, _ = objective._evaluate(R, t, batch.observations(mapping))
        require(positive and math.isclose(value.J, row['J'], rel_tol=1e-11, abs_tol=1e-9)
                and math.isclose(value.q, row['q'], rel_tol=1e-11, abs_tol=1e-9), 'Candidate pose replay failed')
    require(list(values.items()) == sorted(values.items(), key=lambda item: (item[1], item[0])),
            'Candidate fits are not in registered objective order')
    return values


def _check_uniform(pred, beam, batch, solver_s):
    diag = pred['diagnostics']
    extra = diag['uniform_refit']
    _fields(extra, 'state baseline_candidates baseline_solver_s per_mapping expected_starts '
            'extra_refinement_attempts extra_refinement_errors refit_s', 'Invalid uniform refit schema')
    require(_seconds(extra['baseline_solver_s'], pred['elapsed_s']) and _seconds(extra['refit_s'], pred['elapsed_s'])
            and extra['baseline_solver_s'] + extra['refit_s'] <= pred['elapsed_s'] + 1e-9
            and _seconds(pred['elapsed_s'], solver_s), 'Invalid uniform refit phase timing')
    state, rows = extra['state'], extra['per_mapping']
    width, starts = len(beam), uniform.STARTS_PER_MAPPING
    require(state in ('baseline_timeout', 'deadline_exceeded', 'no_baseline_pose', 'complete')
            and type(diag['timed_out']) is bool and diag['timed_out'] == (state in ('baseline_timeout', 'deadline_exceeded'))
            and _count(extra['expected_starts']) and extra['expected_starts'] == width * starts
            and isinstance(rows, list) and len(rows) <= width, 'Invalid uniform refit state or allocation')
    completed, ranked = diag['mappings_completed'], diag['mappings_ranked']
    require(_count(ranked) and _count(completed) and _count(diag['mappings_possible'])
            and diag['mappings_possible'] == math.factorial(len(batch.ids_a)), 'Invalid solver mapping counts')
    phase, rank_wall = diag['last_phase'], diag['rank_wall_s']
    if width:
        require(width == len(ORIGINAL) and ranked == diag['mappings_possible']
                and _seconds(rank_wall, extra['baseline_solver_s']), 'Invalid completed rank stage')
    else:
        require(state == 'baseline_timeout' and phase == 'ranking' and rank_wall is None,
                'Solver omitted its width-32 beam')
    baseline = _check_fits(extra['baseline_candidates'], set(beam[:completed]), batch)
    fits = _check_fits(diag['candidates'], set(beam), batch)
    require(_count(diag['feasible_mappings']) and diag['feasible_mappings'] == len(fits), 'Invalid fit count')
    for i, row in enumerate(rows):
        _fields(row, 'mapping_columns starts errors', 'Invalid uniform per-mapping row')
        require(_mapping(row['mapping_columns'], len(batch.ids_a)) == beam[i]
                and _count(row['starts']) and _count(row['errors']) and row['errors'] <= row['starts'] <= starts
                and (i == len(rows) - 1 or row['starts'] == starts), 'Invalid uniform per-mapping allocation')
    for field, key in (('extra_refinement_attempts', 'starts'), ('extra_refinement_errors', 'errors')):
        require(_count(extra[field]) and extra[field] == sum(row[key] for row in rows), 'Invalid uniform refinement totals')
    if state == 'baseline_timeout':
        require(phase == ('refinement' if width else 'ranking') and not rows and not fits,
                'Invalid partial baseline timeout')
    else:
        require(completed == diag['mappings_started'] == width, 'Uniform refit started without completed baseline')
        if state == 'complete':
            require(phase == 'complete' and baseline and fits and len(rows) == width
                    and all(row['starts'] == starts for row in rows)
                    and all(fits.get(m, math.inf) <= value for m, value in baseline.items()),
                    'Uniform refit did not preserve baseline fits or complete its allocation')
        elif state == 'deadline_exceeded':
            require(phase == 'uniform_refit' and baseline and not fits, 'Invalid partial uniform timeout')
        else:
            require(phase == 'complete' and not baseline and not fits and not rows, 'Invalid no-baseline result')
    return bool(fits)


def _validate_prediction(pred, randomness, batch, job, solver_s):
    _fields(pred, _PREDICTION_FIELDS, 'Invalid candidate schema')
    require(pred['confirmation_policy'] == 'candidate_only' and pred['objective_version'] == objective.VERSION
            and pred['method'] == job['solver']['method'] and pred['scene_id'] == batch.scene_id
            and pred['input_hash'] == batch.input_hash, 'Invalid candidate policy, method or actual input hash')
    diag = pred['diagnostics']
    _fields(diag, _DIAGNOSTICS, 'Invalid solver diagnostics schema')
    require(isinstance(pred['reason_codes'], list) and _seconds(pred['elapsed_s'], solver_s), 'Invalid solver receipt')
    beam = _beam(diag['ranked_beam'], len(batch.ids_a))
    _check_randomness(randomness, pred, batch, job)
    _check_affine(diag['affine_shortlist'], diag, len(batch.ids_a), solver_s)
    candidate = _check_uniform(pred, beam, batch, solver_s)
    reasons = (['SOLVER_TIMEOUT'] if diag['timed_out'] else []) + ([] if candidate else ['NO_FEASIBLE_CANDIDATE'])
    require(pred['reason_codes'] == reasons and pred['state'] == ('candidate_only' if candidate else 'undetermined'),
            'Candidate state differs from the fit ledger')
    if not candidate:
        require(pred['predicted_mapping'] == [] and all(pred[x] is None for x in ('J', 'q', 'pose', 'top2_gap')),
                'Undetermined prediction published a witness')
        return 'solver_timeout' if diag['timed_out'] else 'undetermined'
    fits = diag['candidates']
    best = fits[0]
    edges = [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, best['mapping_columns'], strict=True)]
    gap = fits[1]['J'] - best['J'] if len(fits) > 1 else None
    require(_same(pred['predicted_mapping'], edges) and _same(pred['top2_gap'], gap)
            and all(_same(pred[k], best[k]) for k in ('J', 'q', 'pose')), 'Published candidate differs from first fit')
    return 'candidate'


def validate_result(run, sid, result, scene, reg, arm, *, public, app) -> str:
    """Replay one worker result, or raise on a provenance/integrity mismatch."""
    sequence_id(sid)
    _fields(result, _RESULT_FIELDS, 'Invalid paired worker result schema')
    job, job_path = job_config(arm), run / f'{arm}_job.json'
    require(_same(reg['jobs'][arm], job) and _same(load(job_path), job) and result['job_sha256'] == digest(job_path)
            and result['opaque_id'] == sid and result['arm'] == arm and result['output_policy'] == 'candidate_only',
            'Worker scene, arm, output policy or frozen job differs')
    _check_isolation(sid, result['isolation'], load(run / 'launch.json')['host_namespaces'], app)
    _check_resources(result['resources'], result['phase_s'], reg['runtime'])
    sequence = read_public_sequence(public, sid)
    windows = pair_windows(sequence, job['exposures'])
    require(sequence.camera.width == sequence.camera.height == 512
            and all(exp.timestamps_s.tolist() == TIMESTAMPS for exp in (sequence.a, sequence.b))
            and len(windows) == 1 and windows[0]['pairs'] == PAIRS == scene['pairs']
            and _same(result['arrays'], scene['arrays']) and _same(result['arrays'], public_arrays(sequence)),
            'Worker anonymous arrays or frozen exposure schedule differs')
    source = _source(result)
    _fields(source, 'opaque_id frames windows variants', 'Invalid original tracking schema')
    require(source['opaque_id'] == sid and _same(source['windows'], windows), 'Original tracking input differs')
    _check_frames(result['frontend_refit'], source['frames'])
    require(_same(track_windows(source['frames'], windows, job), source['variants']), 'Online source tracker replay differs')
    # Do not replay the online tracker on the derived view. Recreate it from
    # the verified source only, then bind the effective batch to that output.
    effective, batch, before, admission, audit = prepare_effective_tracking(source, sequence.camera, job, arm)
    require((result['source_tracking'] is not None) == (audit['state'] == 'applied')
            and _same(audit, result['bridge_audit']) and _same(effective, result['tracking']),
            'Bridge tracking, state, hashes or measured references differ from replay')
    require(_same(before, result['admission_before_bridge']) and _same(admission, result['admission']),
            'Original or effective admission replay differs')
    pred, rng, failure = (result[k] for k in ('prediction', 'randomness', 'failure'))
    if batch is None:
        require(pred is rng is failure is None, 'Refused worker produced solver output')
        return 'refused'
    if failure is not None:
        require(failure == 'WORKER_ERROR' and pred is rng is None, 'Invalid admitted worker error receipt')
        return 'worker_error'
    return _validate_prediction(pred, rng, batch, job, result['phase_s']['solver'])


def _without_prediction_timing(pred):
    if pred is None:
        return None
    omit = {'elapsed_s', 'diagnostics.rank_wall_s', 'diagnostics.affine_shortlist.wall_s',
            'diagnostics.uniform_refit.baseline_solver_s', 'diagnostics.uniform_refit.refit_s'}

    def copy(value, prefix=''):
        if not isinstance(value, dict):
            return value
        return {k: copy(v, prefix + k + '.') for k, v in value.items() if prefix + k not in omit}

    return copy(pred)


class CheckedReceipt(NamedTuple):
    terminal: dict
    result: dict | None
    replayed_status: str | None


def check_terminal_status(receipt: CheckedReceipt, detail: str) -> None:
    """A nonprocess outcome needs a successful public result replay, not a file."""
    terminal, result, replayed = receipt
    status = terminal.get('status')
    if result is None:
        require(type(status) is str and status in _NO_RESULT and replayed is None,
                f'Missing replay for paired terminal receipt: {detail}')
    else:
        require(isinstance(result, dict) and type(replayed) is str
                and replayed in _COMPLETE | {'solver_timeout', 'worker_error'} and status == replayed,
                f'Replayed worker status differs from paired terminal receipt: {detail}')


def paired_receipts(receipts, roster) -> dict[str, str | None]:
    """Compare already verified results and return common original-track hashes."""
    roster = tuple(roster)
    require(len(set(roster)) == len(roster) and set(receipts) == set(ARMS)
            and all(set(receipts[arm]) == set(roster) for arm in ARMS), 'Paired receipt roster differs')
    anchors = {}
    for sid in roster:
        left, right = (receipts[arm][sid] for arm in ARMS)
        for arm, receipt in zip(ARMS, (left, right), strict=True):
            check_terminal_status(receipt, f'{arm}/{sid}')
        (ta, a, _), (tb, b, _) = left, right
        anchors[sid] = None
        if a is None or b is None:
            continue
        source = canonical_json(_source(a))
        require(source == canonical_json(_source(b))
                and all(_same(a[k], b[k]) for k in ('arrays', 'frontend_refit', 'admission_before_bridge')),
                f'Paired original inputs differ: {sid}')
        anchor = sha256(source).hexdigest()
        require(all(r['bridge_audit']['source_tracking_sha256'] == anchor for r in (a, b)),
                f'Paired original tracking hashes differ: {sid}')
        anchors[sid] = anchor
        if b['bridge_audit']['state'] == 'applied':
            continue
        require(all(_same(a[k], b[k]) for k in ('tracking', 'admission')), f'Unbridged effective inputs differ: {sid}')
        if ta['status'] in _COMPLETE and tb['status'] in _COMPLETE:
            require(ta['status'] == tb['status'] and _same(a['randomness'], b['randomness'])
                    and _same(*map(_without_prediction_timing, (a['prediction'], b['prediction']))),
                    f'Unbridged predictions or actual randomness differ: {sid}')
    return anchors
