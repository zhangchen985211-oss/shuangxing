"""Make a trace-backed, synthetic-only engineering acceptance for Stage B."""

import os
from pathlib import Path
import sys

import run_v4_best_feasible_dev as run
from test_v4_rank_cov import synthetic
from v4_candidate_artifacts import ROOT, digest, write
from v4_candidate_worker import runtime_versions


def main(output):
    batch, _ = synthetic(0)
    outputs = []
    for arm in run.ARMS:
        p, costs, tr = run.METHODS[arm].solve(batch)
        run.fate._check_prediction(p, batch, run.CFG[arm])
        outputs.append({'prediction': p, 'rank_costs_lexicographic': costs, 'mapping_traces': tr})
    old, new = outputs
    proof = run.validate_path(batch, old, new)
    recovered = [s for m in new['mapping_traces'] for s in m['seeds'] if (a := s['refinement'])
                 and a['retained_iterate'] and run.stage_a.feasible(s['initial']) and not run.stage_a.feasible(a['endpoint'])
                 and a['retained_iterate']['pose_row']['J'] < s['initial']['J']]
    assert recovered and proof['path_retained_mapping'] > 0
    row = {'status': 'ARTIFICIAL_FEASIBLE_PATH_ACCEPTANCE_PASSED', 'formal_or_development_inputs_read': False,
           'fixture': 'fixed_seed0_heteroscedastic_geometry_not_an_accuracy_benchmark', 'runtime': runtime_versions(),
           'screen': os.environ['STY'], 'source_sha256': {p: digest(ROOT / p) for p in run.ART_SOURCES},
           'proof': proof, 'positive_start_nonpositive_endpoint_rescues': len(recovered)}
    write(Path(output), row)
    print(f"Artificial Stage B acceptance: {len(recovered)} positive-start rescues; {proof['attempts']} identical local solves; "
          f"{proof['residual_calls']} residual calls per arm", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
