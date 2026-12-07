"""Isolated UF/UA trial worker; only the width-32 mapping list changes."""

from pathlib import Path
from unittest.mock import patch
import math
import sys
import time

import v4_fullwindow_refit_worker_20261126 as full
from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank, g0_v4_uniform_refit as uniform
from v4_candidate_artifacts import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'reports'))
from audit_v4_affine_epipolar_20261127 import _frame_chart, SCENE_CAP_S
from v4_affine_epipolar_gate_20261127 import SIZES, costs, select_ranks

ARMS = ('UF', 'UA')
METHOD = 'g0-v4-uf-affine-width32-local-refit-v1'
ORIGINAL = tuple(range(1, 33))
RULE = 'keep_original_24_then_affine_support_outside_original_32_restore_unused_tail_v1'
_frozen_job = full.job_config


def job_config(arm):
    require(arm in ARMS, 'Unexpected affine development arm')
    job = _frozen_job('UF')
    if arm == 'UA':
        job.update(arm=arm, solver={**job['solver'], 'method': METHOD, 'affine_selection': RULE})
    return job


def support(batch, tracking, camera):
    start = time.monotonic()
    if len(batch.ids_a) not in SIZES:
        value = {'state': 'unsupported_n', 'supported': []}
    else:
        charts, missing = _frame_chart(tracking, batch, camera, threshold=5.)
        value = ({'state': 'incomplete_17_frames', 'supported': [], 'missing': missing}
                 if missing else costs(*charts).summary())
    return value, time.monotonic() - start


def _rank_with_affine(batch, arm, *, subsets, deadline, receipt):
    """Mirror only rank.solve's orchestration, reusing its actual fitter."""
    require(arm == 'norm_r2' and subsets == 1 and g0.BEAM_WIDTH == 32, 'Original fitting contract differs')
    start = time.monotonic()
    diag = dict(timed_out=False, last_phase='ranking', mappings_possible=math.factorial(len(batch.ids_a)),
                mappings_started=0, mappings_completed=0, refinement_attempts=0, refinement_errors=0,
                mapping_seeds=[], rank_wall_s=None)
    ranked, beam, fits = [], [], []
    try:
        ranked.extend(rank._rankings(batch, arm, deadline))
        ranked.sort()
        selected, reason = select_ranks([mapping for _, mapping in ranked], receipt['support']['supported'])
        beam = [ranked[i - 1] for i in selected]
        receipt.update(selection=reason, selected_original_ranks=list(selected),
                       original_beam=_beam_rows(ranked[:32]))
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            g0._check(deadline)
            diag['mappings_started'] += 1
            fit = rank._fit_mapping(batch, mapping, cost, deadline, subsets, diag)
            if fit is not None:
                fits.append({**fit, 'mapping_columns': list(mapping)})
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except g0.DeadlineExceeded:
        diag['timed_out'] = True
    # uniform.solve uses these baseline fits as its actual search centers;
    # the ordinal of a new shortlist entry never becomes a geometric cost.
    fits.sort(key=lambda x: (x['J'], x['mapping_columns']))
    diag.update(mappings_ranked=len(ranked), ranked_beam=_beam_rows(beam),
                feasible_mappings=len(fits), candidates=fits)
    return {'scene_id': batch.scene_id, 'input_hash': batch.input_hash,
            'objective_version': g0.VERSION, 'confirmation_policy': 'candidate_only', 'diagnostics': diag}


def _beam_rows(beam):
    return [{'mapping_columns': list(mapping), 'rank_J': cost} for cost, mapping in beam]


def solve_affine(batch, tracking, camera, deadline):
    observation, seconds = support(batch, tracking, camera)
    receipt = {'support': observation, 'wall_s': seconds, 'selection': 'fallback_original_32',
               'selected_original_ranks': list(ORIGINAL), 'original_beam': None}
    if observation['state'] != 'affine_available' or seconds >= SCENE_CAP_S:
        output = uniform.solve(batch, deadline=deadline)
    else:
        receipt.update(selection='rank_incomplete', selected_original_ranks=[])

        def select(batch, arm, *, subsets, deadline):
            return _rank_with_affine(batch, arm, subsets=subsets, deadline=deadline, receipt=receipt)

        # A cold one-scene process; restore the unchanged module on all exits.
        with patch.object(rank, 'solve', select):
            output = uniform.solve(batch, deadline=deadline)
    return {**output, 'method': METHOD,
            'diagnostics': {**output['diagnostics'], 'affine_shortlist': receipt}}


def main():
    requested = sys.argv[-1]
    require(requested in ARMS, 'Unknown affine arm')
    if requested == 'UF':
        return full.main()

    def solve(arm, batch, tracking, camera, deadline):
        require(arm == 'U', 'UF refiner handoff differs')
        return solve_affine(batch, tracking, camera, deadline), None

    # Reuse the complete frozen UF frontend, retaining its original tracking,
    # telemetry, deadline, read-only mounts, and atomic publication.
    with patch.object(full, 'ARMS', ARMS), patch.object(full, 'job_config', job_config), \
            patch.object(full.control, 'solve_arm', solve):
        full.main()


if __name__ == '__main__':
    main()
