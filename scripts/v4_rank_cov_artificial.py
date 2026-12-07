"""Write an artificial-only rank stress receipt; cannot open project input data."""

import argparse
import os
from pathlib import Path

from test_v4_rank_cov import exhaustive_artificial, rank
from v4_candidate_artifacts import ROOT, digest, write
from v4_candidate_worker import runtime_versions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    out = p.parse_args().path
    batch, _, ranks = exhaustive_artificial()
    src = ('scripts/v4_rank_cov_artificial.py', 'scripts/v4_rank_cov_dev_worker.py',
           'dualstar_assoc/dualstar/baselines/g0_v4_rank_cov.py', 'dualstar_assoc/tests/test_v4_rank_cov.py')
    rec = {'status': 'ARTIFICIAL_COUNTEREXAMPLE_PASSED', 'fixture': 'seed0_two_high_variance_observations',
           'formal_or_development_inputs_read': False, 'mappings_possible': 720, 'actual_n': len(batch.ids_a),
           'ranks': ranks, 'beam_width': rank.base.v1.BEAM_WIDTH, 'runtime': runtime_versions(),
           'screen': os.environ['STY'], 'source_sha256': {p: digest(ROOT / p) for p in src}}
    write(out, rec)
    print('Artificial rank stress: ' + str(ranks) + f' / {rec["mappings_possible"]}', flush=True)


if __name__ == '__main__':
    main()
