"""Cold-start paired UA/UAB worker for adjacent-frame tracklet bridging.

Both arms independently read the same anonymous scene and run the frozen
full-window F0/PSF front end, online tracker, and original admission gate.
UAB may create a separate derived tracking view only after that gate refuses.
All solver outputs remain candidate-only; no identity labels are available here.
"""

from __future__ import annotations

from hashlib import sha256
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from importlib.metadata import version
from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_rank as rank
from dualstar.f0_exact import detect_frame
from dualstar.geometry import refinement
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_1_dev_public_probe import public_arrays
from v4_affine_trial_worker import job_config as affine_job_config, solve_affine
from v4_candidate_artifacts import digest, load, require, write
from v4_cu_f0_doublefit_worker_20261124 import TOY_FILENAME, _fit_from_frozen_source
from v4_fullwindow_refit_worker_20261126 import FRAME_ROSTER, FIT_SHA, fit_frames
from v4_paired_randomness import (PROTOCOL as PAIRED_RANDOMNESS_PROTOCOL, seed_anchor,
                                  solve_with_paired_randomness)
from v4_tracklet_bridge_probe_v2 import POLICY as BRIDGE_POLICY, apply_proposals
from v4_f0_worker import isolation_receipt, pair_windows
from v4_fresh_dev_arm_worker import FILE_BYTES
from v4_1_full_dev_worker import BUDGET_S, MEMORY_BYTES, PAIRS, SOLVER_RESERVE_S, TIMESTAMPS, admitted
import v4_f0_track_worker as frontend


ARMS = ('UA', 'UAB')
EXPERIMENT_ID = 'v4_ua_bridge_pair_v1'
GLOBAL_SEED = rank.v1.SEED
SEED_FAMILY = rank.v1.METHOD


def job_config(arm: str) -> dict:
    require(arm in ARMS, 'Unknown UA/UAB paired worker arm')
    baseline = affine_job_config('UA')
    if arm == 'UA':
        return baseline
    return {**baseline, 'arm': 'UAB', 'bridge': {
        'policy': BRIDGE_POLICY,
        'adjacent_frames_only': True,
        'reuse_actual_observations_only': True,
        'skip_if_originally_admitted': True,
        'candidate_only': True,
    }}


def _tracking_sha(tracking: dict) -> str:
    return sha256(canonical_json(tracking)).hexdigest()


def _bridge_rows(proposals: dict, mappings: dict) -> list[dict]:
    links = []
    for side in ('A', 'B'):
        for proposal in proposals[side]['links']:
            before, after = proposal['before_track_id'], proposal['after_track_id']
            require(before in mappings[side] and after in mappings[side],
                    'Bridge source ID is absent from the source-to-derived map')
            require(mappings[side][before] == mappings[side][after],
                    'Joined source segments do not share the derived track ID')
            links.append({**proposal, 'side': side, 'new_track_id': mappings[side][before]})
    return links


def prepare_effective_tracking(source: dict, camera, job: dict, arm: str):
    """Apply the original gate first; UAB bridges only originally refused scenes."""
    require(arm in ARMS and job['arm'] == arm, 'Unknown bridge-pair job or arm')
    source_hash = _tracking_sha(source)
    source_batch, source_decision = admitted(source, camera, job)
    bridge_receipt = {'state': 'control' if arm == 'UA' else None, 'links': [],
                      'proposals': None, 'source_to_trial_track_ids': None,
                      'source_tracking_sha256': source_hash, 'derived_tracking_sha256': None}
    effective, batch, final_decision = source, source_batch, source_decision

    if arm == 'UAB':
        if source_decision['admitted']:
            bridge_receipt['state'] = 'skipped_admitted'
        else:
            derived, mappings, proposals = apply_proposals(source, job)
            links = _bridge_rows(proposals, mappings)
            bridge_receipt.update(
                state='applied' if links else 'no_link', links=links, proposals=proposals,
                source_to_trial_track_ids={side: {str(k): v for k, v in mapping.items()}
                                           for side, mapping in mappings.items()},
                derived_tracking_sha256=_tracking_sha(derived),
            )
            if links:
                effective = derived
                batch, final_decision = admitted(effective, camera, job)
            else:
                # No accepted edge means the control view is byte-identical by
                # contract; do not let a replayed view alter the pair denominator.
                require(derived == source, 'No-link bridge changed the effective source tracking')
    require(source_hash == _tracking_sha(source), 'Branch mutated the original online tracking')
    bridge_receipt['effective_tracking_sha256'] = source_hash if effective is source else bridge_receipt['derived_tracking_sha256']
    return effective, batch, source_decision, final_decision, bridge_receipt


def _audit_pose_seed_calls(output: dict, paired: dict, calls: list[dict], batch) -> None:
    """Reconcile observed real seed calls with the solver ledger, including one timeout tail."""
    require(isinstance(output, dict) and output.get('scene_id') == batch.scene_id
            and output.get('input_hash') == batch.input_hash,
            'Solver prediction changed scene or actual candidate input provenance')
    require(isinstance(paired, dict)
            and paired.get('protocol') == PAIRED_RANDOMNESS_PROTOCOL
            and paired.get('experiment_id') == EXPERIMENT_ID
            and paired.get('scene_id') == batch.scene_id
            and paired.get('actual_input_sha256') == batch.input_hash
            and paired.get('seed_anchor_sha256') == seed_anchor(EXPERIMENT_ID, batch.scene_id)
            and paired.get('seed_family') == SEED_FAMILY
            and paired.get('global_seed') == GLOBAL_SEED,
            'Paired-randomness receipt differs from this scene or registered seed protocol')

    diagnostics = output.get('diagnostics')
    require(isinstance(diagnostics, dict), 'Solver omitted mapping-seed diagnostics')
    timed_out = diagnostics.get('timed_out')
    require(type(timed_out) is bool
            and ('SOLVER_TIMEOUT' in output.get('reason_codes', ())) == timed_out,
            'Solver timeout flag and terminal reason differ')
    ledger = diagnostics.get('mapping_seeds')
    beam = diagnostics.get('ranked_beam')
    require(isinstance(ledger, list) and isinstance(beam, list),
            'Solver omitted its ordered mapping or seed ledger')

    started, completed = diagnostics.get('mappings_started'), diagnostics.get('mappings_completed')
    possible, ranked = diagnostics.get('mappings_possible'), diagnostics.get('mappings_ranked')
    require(all(type(value) is int and value >= 0 for value in (started, completed, possible, ranked))
            and completed <= started <= len(beam) <= ranked <= possible
            and len(calls) == started
            and completed <= len(ledger) <= started,
            'Solver mapping counters do not bound the observed calls and ledger')
    require(all(isinstance(row, dict) and isinstance(row.get('mapping_columns'), list) for row in beam)
            and len({tuple(row['mapping_columns']) for row in beam}) == len(beam),
            'Solver ranked beam is malformed or repeats a mapping')
    require(len(ledger) <= len(beam)
            and all(isinstance(row, dict) and row.get('mapping_columns') == beam[i]['mapping_columns']
                    for i, row in enumerate(ledger)),
            'Mapping-seed ledger is not an ordered prefix of the actual solver beam')

    if timed_out:
        require(started - completed in (0, 1), 'Solver timeout left more than one started mapping incomplete')
        require(all(not call.get('timed_out') for call in calls[:len(ledger)]),
                'Timed-out pose-seed call was incorrectly committed to the mapping ledger')
        if len(calls) == len(ledger) + 1:
            partial = calls[-1]
            require(started == completed + 1 == len(ledger) + 1 and partial['timed_out'],
                    'Unledgered pose-seed call is not the single expected timeout tail')
        else:
            require(len(calls) == len(ledger), 'Solver call/ledger mismatch exceeds timeout boundary')
    else:
        require(started == completed == len(ledger) == len(calls)
                and all(not call.get('timed_out') for call in calls),
                'Non-timeout solver did not complete every observed mapping seed call')

    requested_subsets = job_config('UA')['solver']['five_point_subsets']
    for index, observed in enumerate(calls):
        mapping = beam[index]['mapping_columns']
        require(isinstance(observed, dict) and type(observed.get('timed_out')) is bool
                and observed.get('mapping_columns') == mapping
                and observed.get('actual_input_sha256') == batch.input_hash
                and observed.get('rng_input_sha256') == paired['seed_anchor_sha256']
                and observed.get('global_seed') == GLOBAL_SEED
                and observed.get('seed_family') == SEED_FAMILY
                and observed.get('five_point_subsets_requested') == requested_subsets,
                'Observed pose-seed call differs from its actual mapping or paired RNG configuration')
        subsets = observed.get('subset_indices')
        five_calls = observed.get('five_point_calls')
        subset_count = observed.get('five_point_subsets')
        require(isinstance(subsets, list) and isinstance(five_calls, list)
                and type(subset_count) is int and subset_count == len(subsets) == len(five_calls)
                and all(isinstance(subset, list) and len(subset) == 5
                        and all(type(item) is int and item >= 0 for item in subset) for subset in subsets),
                'Observed five-point subset ledger is malformed or incomplete')
        subset_seed = observed.get('subset_seed')
        if subset_seed is not None:
            require(subset_seed == refinement._sha_seed(
                        paired['seed_anchor_sha256'], mapping, GLOBAL_SEED, SEED_FAMILY,
                        'five_point_subset_table'),
                    'Observed subset-table seed does not derive from the shared anchor')
        else:
            require(observed['timed_out'] and not subsets,
                    'Subset-table seed is missing after five-point processing began')
        for subset, call in zip(subsets, five_calls, strict=True):
            expected_seed = refinement._sha_seed(
                paired['seed_anchor_sha256'], mapping, GLOBAL_SEED, SEED_FAMILY,
                f'five_point_opencv_{tuple(subset)}')
            require(isinstance(call, dict) and call.get('seed') == expected_seed
                    and isinstance(call.get('status'), str) and call['status'],
                    'Seed passed to the real five-point entry differs from paired RNG protocol')
        seed_count = observed.get('seed_count')
        roots = observed.get('five_point_roots')
        require(type(seed_count) is int and seed_count >= 0
                and (roots is None or (type(roots) is int and roots >= 0))
                and (roots is not None or (observed['timed_out'] and not subsets)),
                'Observed pose seed or root count is invalid')

        if index < len(ledger):
            recorded = ledger[index]
            require(not observed['timed_out']
                    and observed['five_point_subsets'] == recorded.get('five_point_subsets')
                    and observed['subset_indices'] == recorded.get('subset_indices')
                    and observed['five_point_roots'] == recorded.get('roots')
                    and observed['seed_count'] == recorded.get('seed_count'),
                    'Observed pose-seed call differs from solver subset, root, or seed-count ledger')


def solve_candidate(batch, tracking, camera, deadline):
    """Run the real affine solver and observe its actual rank fitter seed calls."""
    require(batch.scene_id == tracking['opaque_id'], 'Candidate scene differs from its online tracking source')
    original = rank.pose_seeds
    require(original is refinement.pose_seeds, 'Rank is not using the frozen pose-seed routine')
    five_point = refinement._five_point_matrix
    calls = []

    def observe_pose_seeds(observations, **kwargs):
        # Observe below the scoped RNG adapter: this is what the real routine
        # consumes, not a recomputed seed inferred from its final mapping.
        five_point_calls = []

        def observe_five_point(a, b, *, seed):
            roots, info = five_point(a, b, seed=seed)
            five_point_calls.append({'seed': seed, 'status': info['status']})
            return roots, info

        with patch.object(refinement, '_five_point_matrix', observe_five_point):
            seeds, info = original(observations, **kwargs)
        calls.append({
            'mapping_columns': list(observations.mapping),
            'actual_input_sha256': batch.input_hash,
            'rng_input_sha256': kwargs['input_hash'],
            'global_seed': kwargs['global_seed'],
            'seed_family': kwargs['seed_family'],
            'five_point_subsets_requested': kwargs['five_point_subsets'],
            'subset_indices': [row['subset'] for row in info.get('virtual_cameras', ())],
            'subset_seed': info.get('subset_seed'),
            'five_point_subsets': info.get('five_point_subsets', 0),
            'five_point_roots': info.get('five_point_roots'),
            'five_point_calls': five_point_calls,
            'seed_count': len(seeds),
            'timed_out': info.get('timed_out'),
        })
        return seeds, info

    with patch.object(rank, 'pose_seeds', observe_pose_seeds):
        output, paired = solve_with_paired_randomness(
            rank, batch, lambda: solve_affine(batch, tracking, camera, deadline),
            experiment_id=EXPERIMENT_ID, seed_family=SEED_FAMILY, global_seed=GLOBAL_SEED)
    _audit_pose_seed_calls(output, paired, calls, batch)
    return output, {'receipt': paired, 'pose_seed_calls': calls, 'pose_seed_call_count': len(calls)}


def run_scene(sequence, sid: str, arm: str, cfg: dict, deadline: float):
    started = time.monotonic()
    windows = pair_windows(sequence, cfg['exposures'])
    require(len(windows) == 1 and windows[0]['pairs'] == PAIRS and sequence.camera.width == sequence.camera.height == 512
            and all(e.timestamps_s.tolist() == TIMESTAMPS for e in (sequence.a, sequence.b)),
            'Public exposure grid differs from frozen paired contract')
    with patch.object(frontend, 'detect_frame', detect_frame):
        original = list(frontend.localize_continuous(sequence, cfg['exposures'], windows))
    localized = time.monotonic()
    model_path = Path(__file__).with_name(TOY_FILENAME)
    require(digest(model_path) == FIT_SHA, 'Frozen two-PSF fit source differs')
    model = SimpleNamespace(**_fit_from_frozen_source(model_path).__globals__)
    fitted, receipts = fit_frames(sequence, original, model, deadline)
    for frame in (*original, *fitted):
        frame.pop('f0_elapsed_s')
    refitted = time.monotonic()
    source = {'opaque_id': sid, 'frames': fitted, 'windows': windows,
              'variants': frontend.track_windows(fitted, windows, cfg)}
    tracked = time.monotonic()
    effective, batch, admission_before, admission, bridge_audit = prepare_effective_tracking(
        source, sequence.camera, cfg, arm)
    solver_start = time.monotonic()
    prediction = randomness = failure = None
    if batch is not None:
        try:
            prediction, randomness = solve_candidate(batch, effective, sequence.camera, deadline - SOLVER_RESERVE_S)
        except (MemoryError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            failure = 'WORKER_ERROR'
    solved = time.monotonic()
    return {
        'opaque_id': sid, 'arm': arm, 'source_tracking': source if effective is not source else None,
        'tracking': effective, 'admission_before_bridge': admission_before, 'admission': admission,
        'bridge_audit': bridge_audit, 'prediction': prediction, 'randomness': randomness,
        'frontend_refit': {'frames': receipts, 'baseline_frames': original}, 'failure': failure,
        'phase_s': {'f0': localized - started, 'doublefit': refitted - localized,
                    'online_tracking': tracked - refitted, 'admission_and_bridge': solver_start - tracked,
                    'solver': solved - solver_start},
    }


def main():
    start = time.monotonic()
    require(len(sys.argv) == 4, 'Usage: worker.py OPAQUE_ID DEADLINE ARM')
    sid, stop, arm = sequence_id(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    require(arm in ARMS, 'Unknown paired worker arm')
    cfg = job_config(arm)
    config_path = Path('/config.json')
    require(0 < stop - start <= BUDGET_S and load(config_path) == cfg,
            'Invalid paired worker deadline or frozen job')

    cv2.setNumThreads(1)
    isolation = isolation_receipt(sid)
    require(all(not Path(p).exists() for p in ('/legacy', '/evaluation_only', '/private_truth')),
            'Private inputs are mounted')
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    files = list(resource.getrlimit(resource.RLIMIT_FSIZE))
    pools = [pool['num_threads'] for pool in threadpool_info()]
    require(limits == [MEMORY_BYTES] * 2 and files == [FILE_BYTES] * 2 and pools and set(pools) == {1}
            and cv2.getNumThreads() == 1, 'Paired worker resource contract differs')

    sequence = read_public_sequence(Path('/input'), sid)
    arrays = public_arrays(sequence)
    prepared = time.monotonic()
    result = run_scene(sequence, sid, arm, cfg, stop)
    result['phase_s']['setup_read_pair_and_digest'] = prepared - start
    result.update({
        'job_sha256': digest(config_path), 'isolation': isolation, 'arrays': arrays,
        'resources': {'address_space_limits': limits, 'file_size_limits': files,
                      'library_threads': pools, 'opencv_threads': cv2.getNumThreads(),
                      'versions': {'python': sys.version.split()[0],
                                   **{name: version(name) for name in
                                      ('numpy', 'scipy', 'Pillow', 'threadpoolctl', 'opencv-python-headless')}},
                      'worker_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'output_policy': 'candidate_only',
    })
    pending = Path('/output/result.pending')
    write(pending, result)
    pending.rename(Path('/output/result.json'))


if __name__ == '__main__':
    main()
