"""Record the synthetic shortlist/fitter acceptance before any development input is opened."""

import os
from pathlib import Path
import sys

from test_v4_rank_cov import synthetic
from run_v4_pose_rerank_dev import EXTRA, TEST, method, check_shared
from v4_candidate_artifacts import ROOT, digest, write
from v4_candidate_worker import runtime_versions


def main(out):
    batch, truth = synthetic(0)
    results = []
    for arm in method.ARMS:
        pred, costs = method.solve(batch, arm)
        assert not pred['diagnostics']['timed_out'] and pred['diagnostics']['mappings_completed'] == method.BEAM_WIDTH
        results.append({'prediction': pred, 'rank_costs_lexicographic': costs})
    c, v = results
    assert c['rank_costs_lexicographic'] == v['rank_costs_lexicographic']
    vd = v['prediction']['diagnostics']
    costs = v['rank_costs_lexicographic']
    assert method.validate_trace(len(batch.ids_a), costs, vd)
    shared = check_shared(c, v)
    assert shared >= method.PROTECTED_WIDTH
    rec = {'status': 'ARTIFICIAL_ENGINEERING_ACCEPTANCE_PASSED',
           'fixture': 'fixed_seed0_heteroscedastic_geometry_smoke_not_a_retrieval_benchmark',
           'formal_or_development_inputs_read': False,
           'truth_original_rank': method._original_rank_map(costs, len(truth))[truth],
           'mappings_possible': len(costs), 'full_fits_per_arm': method.BEAM_WIDTH,
           'mappings_probed': vd['mappings_probed'], 'probe_residual_evaluations': vd['residual_evaluations'],
           'shared_completed_mappings': shared, 'runtime': runtime_versions(), 'screen': os.environ['STY'],
           'source_sha256': {p: digest(ROOT / p) for p in (*EXTRA, TEST, 'scripts/v4_pose_rerank_artificial.py')}}
    write(Path(out), rec)
    print('Artificial acceptance: original rank=%s, %s shared fits, %s probe evaluations' %
          (rec['truth_original_rank'], shared, rec['probe_residual_evaluations']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
