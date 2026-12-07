from fractions import Fraction as F
import hashlib
from itertools import product
import json

import pytest

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.evaluation.exact_coverage_replay import DyadicPublicScene
from dualstar.evaluation.exact_joint_bound import replay_joint_cell
from dualstar.evaluation.joint_zero_witness import JointCornerScene, _normalized_sum_sign
from test_tca_joint_b1 import _public_case


def _scene(path):
    return JointCornerScene(path, expected_input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_exact_normalized_pair_sign_differs_from_raw_and_handles_ties():
    assert _normalized_sum_sign(3, 4, 2, 1, 1) == 1
    assert _normalized_sum_sign(3, 4, 2, 1, -1) == -1  # raw 3-2 is positive
    assert _normalized_sum_sign(6, 16, 2, 1, -1) == -1
    assert _normalized_sum_sign(2, 4, 3, 9, -1) == 0
    assert _normalized_sum_sign(0, 4, -3, 9, 1) == -1
    # Exhaust a small exact domain of signs and exact positive norm products.
    for left, right, a, b, s in product(range(-3,4), range(-3,4), range(1,4), range(1,4), (-1,1)):
        exact = F(left,a) + s*F(right,b)
        assert _normalized_sum_sign(left,a*a,right,b*b,s) == (exact>0)-(exact<0)


@pytest.mark.parametrize('kind,k,expect_zero', [('competition_only',2,False), ('zero_fallback',2,True),
                                               ('zero_fallback',3,True)])
def test_joint_zero_witness_matches_complete_exact_edge_envelope(tmp_path, kind, k, expect_zero):
    from audit_tca_joint_bound import _cell_record

    path, _ = _public_case(tmp_path, kind, k)
    cell = _cell_record(full_dimension=True)
    scene = _scene(path)
    incumbent = list(range(5))
    report = scene.zero_witness(cell, incumbent)
    full = replay_joint_cell(path, cell)
    assert report['local_competition_exact_zero'] is expect_zero
    assert report['ordinary_zero_witness']['integer_cost'] == 0
    assert not report['interval_certified']
    assert report['zero_edge_count'] == (25 if expect_zero else 5)
    for coordinate, edge in report['edge_witnesses'].items():
        i, j = map(int, coordinate.split(','))
        assert full.edge_lower[i][j] == 0
        assert len(edge['singles']) == k and len(edge['pairs']) == k*(k-1)//2
        assert all(0 <= idx < 32 for pair in edge['singles'] for idx in pair)
    if not expect_zero:
        old = DyadicPublicScene(path, expected_input_sha256=scene.scene['input_sha256'])
        assert old.zero_competition_witness({**cell, 'cell_id':'artificial'}, tuple(incumbent))['local_competition_exact_zero']
        costs = [[int(x*(1<<32)) for x in row] for row in full.edge_lower]
        assert assignment_dp(costs, exclude_mapping=incumbent)['integer_cost'] > 0


def test_joint_zero_witness_carries_exact_identity_and_rejects_bad_inputs(tmp_path):
    from audit_tca_joint_bound import _cell_record

    path, _ = _public_case(tmp_path, 'zero_fallback')
    with pytest.raises(ValueError, match='hash'):
        JointCornerScene(path, expected_input_sha256='0'*64)
    scene = _scene(path)
    cell = _cell_record(full_dimension=True)
    incumbent = list(range(5))
    got = scene.zero_witness(cell, incumbent, v_floor=2., scale_bits=24)
    assert got['v_floor_exact'] == '2' and got['scale_bits'] == 24
    assert got['cell']['lower_exact'][0] == '-1/64' and got['incumbent_mapping_columns'] == incumbent
    for wrong_mapping, config in (([0]*5, {}), (incumbent, {'v_floor':0.}), (incumbent, {'scale_bits':True})):
        with pytest.raises(ValueError):
            scene.zero_witness(cell, wrong_mapping, **config)
    with pytest.raises(ValueError):
        scene.zero_witness({**cell, 'translation_sign':0}, incumbent)


def test_corner_sign_witness_survives_near_unit_ray_rescaling(tmp_path):
    from audit_tca_joint_bound import _cell_record

    path, _ = _public_case(tmp_path, 'competition_only')
    cell = _cell_record(full_dimension=True)
    orig = _scene(path).zero_witness(cell, list(range(5)))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        multiplier = 1. + ((row['epoch'] + row['tracklet']) % 5 - 2)*2e-9
        row['bearing'] = [value*multiplier for value in row['bearing']]
    new = tmp_path / 'rescaled.jsonl'
    new.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    got = _scene(new).zero_witness(cell, list(range(5)))
    assert got['input_sha256'] != orig['input_sha256']
    assert not got['local_competition_exact_zero']
    assert got['edge_witnesses'].keys() == orig['edge_witnesses'].keys()


def test_joint_corner_cache_rejects_changed_public_bytes(tmp_path):
    from audit_tca_joint_bound import _cell_record

    path, _ = _public_case(tmp_path, 'competition_only')
    scene = _scene(path)
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError, match='changed'):
        scene.zero_witness(_cell_record(full_dimension=True), list(range(5)))
