"""Record baseline-prediction parity on a fixed synthetic geometry fixture."""

import os
from pathlib import Path
import sys

from test_v4_rank_cov import synthetic
from run_v4_seed_trace_dev import ART_SOURCES, _same_control, method, validate_trace
from v4_candidate_artifacts import ROOT, digest, write
from v4_candidate_worker import runtime_versions


def main(output):
    batch, truth = synthetic(0)
    baseline = method.base.solve(batch, method.ARM)
    prediction, costs, traces = method.solve(batch)
    expected_costs = [float(cost) for cost, _ in method.base._rankings(batch, method.ARM, float('inf'))]
    assert costs == expected_costs
    assert _same_control(baseline, prediction)
    assert not prediction['diagnostics']['timed_out']
    assert len(traces) == prediction['diagnostics']['mappings_completed'] == method.v1.BEAM_WIDTH
    counts = validate_trace(prediction, traces)
    assert counts['attempts'] == counts['finished']
    record = {'status': 'ARTIFICIAL_SEED_TRACE_PARITY_PASSED',
              'fixture': 'synthetic_heteroscedastic_geometry_seed0_not_a_retrieval_benchmark',
              'formal_or_development_inputs_read': False, 'trace_version': method.VERSION,
              'mappings': len(traces), 'full_ranking_costs': len(costs), 'correct_permutation': list(truth),
              'seed_rows': counts['seeds'], 'refinement_attempts': counts['attempts'],
              'runtime': runtime_versions(), 'screen': os.environ['STY'],
              'source_sha256': {p: digest(ROOT / p) for p in ART_SOURCES}}
    write(Path(output), record)
    print(f"Artificial parity passed: {len(traces)} mappings, {counts['seeds']} seeds, {counts['attempts']} refinements", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
