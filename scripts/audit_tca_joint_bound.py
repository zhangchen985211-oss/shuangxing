"""Synthetic-only audit of the experimental two-epoch local bound.

Every public observation is generated here. Exact replay reconstructs the
normalized-ray objective from frozen JSONL bytes and chart endpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261121_tca_joint_artificial_v2'
RUN = ROOT / 'runs' / RUN_ID
REG = ROOT / 'reports' / f'{RUN_ID}_registration.json'
SCALE_BITS = 32
SQRT_BITS = 192
SOURCES = (
    'scripts/audit_tca_joint_bound.py', 'scripts/run_tca_joint_artificial_screen.sh',
    'dualstar_assoc/dualstar/search/joint_b1.py',
    'dualstar_assoc/dualstar/evaluation/exact_joint_bound.py',
    'dualstar_assoc/tests/test_tca_joint_b1.py', 'dualstar_assoc/tests/test_tca_b1.py',
    'dualstar_assoc/dualstar/search/b0.py', 'dualstar_assoc/dualstar/search/b1.py',
    'dualstar_assoc/dualstar/search/pose_charts.py', 'dualstar_assoc/dualstar/search/assignment.py',
    'dualstar_assoc/dualstar/evaluation/exact_bound_replay.py',
    'dualstar_assoc/dualstar/evaluation/assignment_verifier.py',
    'dualstar_assoc/dualstar/io/v3_reader.py', 'dualstar_assoc/dualstar/schema.py',
    'dualstar_assoc/dualstar/geometry/objective.py',
    'dualstar_assoc/dualstar/geometry/essential.py',
    'docs/审查附件/TCA双历元联合界设计草案_v0.1.md',
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, payload):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def _load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def _check_hashes(hashes):
    for name, expected in hashes.items():
        _assert(_sha(ROOT / name) == expected, f'Frozen file changed: {name}')


def artificial_observations(kind, k=2, n=5):
    """Return public observations generated independently of any dataset."""
    import numpy as np

    if kind == 'separated_zeroes':
        a = np.broadcast_to([0., 0., 1.], (k, n, 3)).copy()
        b = np.empty_like(a)
        b[0] = [.6, 0., .8]
        b[1] = [2/3, 2/3, 1/3]
        if k == 3:
            b[2] = [0., 0., 1.]
    elif kind == 'zero_fallback':
        a = np.broadcast_to([0., 0., 1.], (k, n, 3)).copy()
        b = a.copy()
    elif kind == 'seeded_varied':
        rng = np.random.default_rng(20261121)
        a, b = rng.normal(size=(2, k, n, 3))
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b /= np.linalg.norm(b, axis=-1, keepdims=True)
    elif kind == 'competition_only':
        a, b = np.empty((k, n, 3)), np.empty((k, n, 3))
        for epoch in range(k):
            for i in range(n):
                u = (-1)**epoch * (i-2)/8
                for target, vector in ((a, np.array([0., u, 1.])),
                                       (b, np.array([1., .5+u, 1.]))):
                    # A common dyadic scale preserves the exact raw ray ratios.
                    scale = round((1/np.linalg.norm(vector)) * 2**40) / 2**40
                    target[epoch, i] = vector * scale
    else:
        raise ValueError('Unknown artificial observation kind')
    rows = []
    for epoch in range(k):
        for camera, bearings, offset in (('A', a, 0), ('B', b, 100)):
            for i in range(n):
                rows.append({'epoch': epoch, 'camera': camera, 'tracklet': offset+i,
                             'bearing': bearings[epoch, i].tolist(), 'sigma_rad': .1,
                             'frame_time_s': float(epoch)})
    return rows


def _cell_record(chart=0, axis=0, sign=1, *, full_dimension=False):
    h = 1/64 if full_dimension else 0.
    return {'rotation_chart': chart, 'translation_axis': axis, 'translation_sign': sign,
            'lower': [-h, -h, -h, 0., -h], 'upper': [h, h, h, 1., h]}


def prepare():
    """Freeze code and the complete artificial catalogue before its audit."""
    _assert(not REG.exists() and not RUN.exists(), 'Run already exists')
    RUN.mkdir(parents=True)
    inputs = {}
    for kind, k in (('separated_zeroes', 2), ('separated_zeroes', 3),
                    ('zero_fallback', 2), ('seeded_varied', 3), ('competition_only', 2)):
        name = f'{kind}_k{k}.jsonl'
        path = RUN / name
        with path.open('x', encoding='utf-8') as handle:
            for row in artificial_observations(kind, k):
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        inputs[name] = _sha(path)
    cases = []

    def add(name, source, cell, *, floor=1e-24, expectation='dominates_baseline'):
        cases.append({'name': name, 'input': source, 'cell': cell, 'v_floor': floor,
                      'expectation': expectation, 'incumbent': list(range(5))})

    add('hand_geometry_k2', 'separated_zeroes_k2.jsonl', _cell_record(), expectation='positive_from_zero')
    full = _cell_record(full_dimension=True)
    add('full_dim_k2', 'separated_zeroes_k2.jsonl', full, expectation='positive_from_zero')
    add('full_dim_k3', 'separated_zeroes_k3.jsonl', full, expectation='positive_from_zero')
    add('full_dim_floor', 'separated_zeroes_k2.jsonl', full, floor=100., expectation='positive_from_zero')
    add('full_dim_zero_fallback', 'zero_fallback_k2.jsonl', full, expectation='all_zero')
    add('full_dim_varied_k3', 'seeded_varied_k3.jsonl', full)
    add('full_dim_competition_only', 'competition_only_k2.jsonl', full,
        expectation='positive_competition_only')
    # The split dimension is uniquely longest. Rebuild both child polynomials.
    for side, endpoints in (('left', (0., .5)), ('right', (.5, 1.))):
        child = {**full, 'lower': list(full['lower']), 'upper': list(full['upper'])}
        child['lower'][3], child['upper'][3] = endpoints
        add(f'full_dim_child_{side}', 'separated_zeroes_k2.jsonl', child)
    for chart in range(4):
        for axis in range(3):
            for sign in (-1, 1):
                root = {'rotation_chart': chart, 'translation_axis': axis, 'translation_sign': sign,
                        'lower': [-1.]*5, 'upper': [1.]*5}
                add(f'root_{chart}_{axis}_{sign}', 'competition_only_k2.jsonl', root,
                    expectation='all_zero')
    _write(RUN / 'cases.json', cases)
    input_hashes = {str((RUN / name).relative_to(ROOT)): value for name, value in inputs.items()}
    input_hashes[str((RUN / 'cases.json').relative_to(ROOT))] = _sha(RUN / 'cases.json')
    registration = {
        'run_id': RUN_ID, 'registered_at': _now(), 'scope': 'generated_artificial_local_cells_only',
        'supersedes': '20261121_tca_joint_artificial_v1',
        'revision': 'reject non-finite aggregation and bind exact replay identity to cell, floor and precision',
        'python': sys.executable, 'scale_bits': SCALE_BITS, 'sqrt_bits': SQRT_BITS,
        'cases': len(cases), 'n': 5, 'source_sha256': {p: _sha(ROOT / p) for p in SOURCES},
        'input_sha256': input_hashes,
        'plan_snapshot': {'path': '技术实施方案_从零实现_完整版_20261117.md',
                          'sha256': _sha(ROOT / '技术实施方案_从零实现_完整版_20261117.md'), 'version': 'v1.29'},
        'acceptance': ['all exact joint edge bounds dominate their exact B0+B1 baseline',
                       'declared positive-from-zero cases improve ordinary and competing local assignment',
                       'declared zero cases remain zero', 'old independent B0+B1 replay matches edge integers',
                       'competition-only cell retains zero ordinary cost and gains positive excluded-incumbent cost',
                       'Hungarian and independent DP agree for ordinary and excluded-incumbent assignment',
                       'fresh-process rational replay matches every saved exact result',
                       'source/config-only full regression passes'],
        'samples_per_cell': 34, 'sample_seed': 4613,
        'numerical_status': 'prototype_float64_noncertified',
        'exact_objective': 'objective_v1 on real normalization of fixed binary64 JSON rays',
        'root_policy': 'audit all 24 unsplit roots as local cells; no search ledger or global gap claim',
        'interpretation': 'Artificial local success alone does not establish a global competing gap.',
    }
    _write(REG, registration)
    print(f'Frozen {len(cases)} artificial cells and {len(inputs)} generated inputs', flush=True)


def _registered():
    registration = _load(REG)
    _check_hashes(registration['source_sha256'])
    _check_hashes(registration['input_sha256'])
    return registration, _load(RUN / 'cases.json')


def _exact_record(case, input_hash):
    from dualstar.evaluation.assignment_verifier import assignment_dp
    from dualstar.evaluation.exact_joint_bound import JointCellIdentity, replay_joint_cell

    cell = case['cell']
    expected = JointCellIdentity(input_hash, cell['rotation_chart'], cell['translation_axis'], cell['translation_sign'],
                                 tuple(map(Fraction, cell['lower'])), tuple(map(Fraction, cell['upper'])),
                                 Fraction(case['v_floor']), SQRT_BITS)
    got = replay_joint_cell(RUN / case['input'], case['cell'], v_floor=case['v_floor'],
                            sqrt_bits=SQRT_BITS, expected_input_sha256=input_hash, expected_identity=expected)
    matrices = {'baseline': got.baseline_edge_lower, 'joint': got.edge_lower}
    result = {'replay_identity': got.identity.record(), 'precision_mode': got.precision_mode,
              'scale_bits': SCALE_BITS, 'incumbent_mapping_columns': case['incumbent'],
              'cell_local_only': got.cell_local_only, 'interval_certified': got.interval_certified}
    for arm, matrix in matrices.items():
        costs = [[int(v * (1 << SCALE_BITS)) for v in row] for row in matrix]
        result[arm] = {'edge_lower_rational': [[str(v) for v in row] for row in matrix],
                       'edge_costs_integer': costs, 'positive_edges': sum(v > 0 for row in costs for v in row),
                       'ordinary': assignment_dp(costs),
                       'competition': assignment_dp(costs, exclude_mapping=case['incumbent'])}
    if case['expectation'] == 'positive_competition_only':
        result['zero_cost_witness'] = _zero_cost_witness(RUN / case['input'], case)
    _assert(all(n >= b for nr, br in zip(got.edge_lower, got.baseline_edge_lower, strict=True)
                for n, b in zip(nr, br, strict=True)), f'Exact envelope weakened at {case["name"]}')
    return result


def _zero_cost_witness(path, case):
    """Verify an exact zero residual without dividing by irrational ray norms."""
    cell = case['cell']
    _assert((cell['rotation_chart'], cell['translation_axis'], cell['translation_sign']) == (0, 0, 1),
            'Unexpected witness chart')
    coordinates = (0., 0., 0., .5, 0.)
    _assert(all(lo <= x <= hi for lo, x, hi in zip(cell['lower'], coordinates, cell['upper'], strict=True)),
            'Witness outside artificial cell')
    rows = _load_jsonl(path)
    rays = {(r['camera'], r['epoch'], r['tracklet']): tuple(map(Fraction, r['bearing'])) for r in rows}
    t = (Fraction(1), Fraction(1, 2), Fraction(0))
    checked = 0
    for epoch in range(2):
        for i, column in enumerate(case['incumbent']):
            a, b = rays['A', epoch, i], rays['B', epoch, 100+column]
            cross = (t[1]*a[2]-t[2]*a[1], t[2]*a[0]-t[0]*a[2], t[0]*a[1]-t[1]*a[0])
            _assert(sum(x*y for x, y in zip(b, cross, strict=True)) == 0,
                    'Artificial witness has a nonzero exact raw residual')
            _assert(sum(x*x for x in a) > 0 and sum(x*x for x in b) > 0, 'Zero raw ray')
            checked += 1
    return {'quaternion_wxyz': [1, 0, 0, 0], 'translation_unnormalized': ['1', '1/2', '0'],
            'observations_checked': checked, 'objective_upper_exact': '0',
            'method': 'exact raw residual zero survives positive real normalization'}


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def _check_expectation(case, exact):
    b, j = exact['baseline'], exact['joint']
    if case['expectation'] == 'positive_from_zero':
        _assert(b['positive_edges'] == 0 and j['positive_edges'] == 25,
                f'Expected 25 newly positive artificial edges at {case["name"]}')
        for key in ('ordinary', 'competition'):
            _assert(b[key]['integer_cost'] == 0 < j[key]['integer_cost'],
                    f'Expected local {key} improvement at {case["name"]}')
    if case['expectation'] == 'all_zero':
        _assert(b['positive_edges'] == j['positive_edges'] == 0, f'Expected zero fallback at {case["name"]}')
    if case['expectation'] == 'positive_competition_only':
        _assert(b['positive_edges'] == 0 and j['positive_edges'] == 20, 'Expected off-diagonal tightening')
        _assert(b['ordinary']['integer_cost'] == j['ordinary']['integer_cost'] == 0,
                'Artificial incumbent ordinary lower must remain zero')
        _assert(b['competition']['integer_cost'] == 0 < j['competition']['integer_cost'],
                'Expected positive local competing lower')
        _assert(exact['zero_cost_witness']['objective_upper_exact'] == '0', 'Missing zero upper witness')


def _sample_costs(batch, cell, x, floor):
    """Independent SciPy rotation and projected-gradient objective for diagnostics."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    q = np.ones(4)
    q[np.arange(4) != cell.rotation_chart] = x[:3]
    t = np.zeros(3)
    t[cell.translation_axis] = cell.translation_sign
    t[np.arange(3) != cell.translation_axis] = x[3:]
    rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t /= np.linalg.norm(t)
    ea = np.cross(t, batch.bearing_a @ rotation.T)
    etb = np.cross(batch.bearing_b, t) @ rotation
    residual = np.einsum('kic,kjc->kij', ea, batch.bearing_b)
    ga = etb[:, None] - residual[..., None] * batch.bearing_a[:, :, None]
    gb = ea[:, :, None] - residual[..., None] * batch.bearing_b[:, None]
    variance = batch.sigma_a_rad[:, :, None]**2 * np.sum(ga**2, axis=-1)
    variance += batch.sigma_b_rad[:, None, :]**2 * np.sum(gb**2, axis=-1)
    return (residual**2 / np.maximum(variance, floor)).sum(axis=0)


def audit():
    import numpy as np
    from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound
    from dualstar.io.v3_reader import read_scene
    from dualstar.search.assignment import competition_assignment
    from dualstar.search.b1 import combined_cost_lower
    from dualstar.search.joint_b1 import joint_b1_cost_lower
    from dualstar.search.pose_charts import PoseCell

    registration, cases = _registered()
    results = []
    for case in cases:
        path = RUN / case['input']
        batch, cell = read_scene(path), PoseCell(**case['cell'])
        start = perf_counter()
        baseline = combined_cost_lower(batch, cell, v_floor=case['v_floor'])
        baseline_wall = perf_counter() - start
        start = perf_counter()
        numerical = joint_b1_cost_lower(batch, cell, v_floor=case['v_floor'])
        numeric_wall = perf_counter() - start
        _assert(np.array_equal(numerical.baseline_edge_lower, baseline.edge_lower),
                f'Float baseline arithmetic changed at {case["name"]}')
        start = perf_counter()
        exact = _exact_record(case, _sha(path))
        exact_wall = perf_counter() - start
        start = perf_counter()
        old = replay_cell_lower_bound(path, case['cell'], incumbent=case['incumbent'],
                                     v_floor=case['v_floor'], scale_bits=SCALE_BITS, sqrt_bits=SQRT_BITS)
        old_wall = perf_counter() - start
        _assert(old['edge_costs_integer'] == exact['baseline']['edge_costs_integer'],
                f'Existing independent baseline differs at {case["name"]}')
        for arm in ('baseline', 'joint'):
            values = exact[arm]
            hungarian = competition_assignment(values['edge_costs_integer'], case['incumbent'])
            for label, answer in (('ordinary', hungarian.ordinary), ('competition', hungarian.competing)):
                dp = values[label]
                _assert(answer.feasible == dp['feasible'] and answer.integer_cost == dp['integer_cost']
                        and answer.mapping == tuple(dp['mapping']), f'Assignment mismatch at {case["name"]}')
        _check_expectation(case, exact)
        exact_float = np.array([[float(Fraction(v)) for v in row]
                                for row in exact['joint']['edge_lower_rational']])
        rng = np.random.default_rng(registration['sample_seed'])
        largest_excess = -float('inf')
        for index in range(registration['samples_per_cell']):
            x = cell.lower if index == 0 else cell.upper if index == 1 else rng.uniform(cell.lower, cell.upper)
            costs = _sample_costs(batch, cell, x, case['v_floor'])
            excess = np.maximum(numerical.edge_lower-costs, exact_float-costs)
            largest_excess = max(largest_excess, float(excess.max()))
            _assert(np.all(excess <= 1e-9*np.maximum(1., costs)), f'Sampled counterexample at {case["name"]}')
        result = {'name': case['name'], 'exact': exact,
                  'numeric': {'precision_mode': numerical.precision_mode,
                              'interval_certified': numerical.interval_certified,
                              'baseline_edge_lower': numerical.baseline_edge_lower.tolist(),
                              'joint_edge_lower': numerical.edge_lower.tolist()},
                  'diagnostic_samples': registration['samples_per_cell'],
                  'diagnostic_largest_excess': largest_excess,
                  'timing_s': {'baseline_float64': baseline_wall, 'joint_float64': numeric_wall,
                               'joint_exact_replay': exact_wall, 'old_exact_replay': old_wall}}
        results.append(result)
        print(f'{case["name"]} baseline_positive={exact["baseline"]["positive_edges"]} '
              f'joint_positive={exact["joint"]["positive_edges"]} '
              f'competition={exact["joint"]["competition"]["integer_cost"]/(1 << SCALE_BITS):.10g} '
              f'exact_s={exact_wall:.3f}', flush=True)
    summary = {'run_id': RUN_ID, 'completed_at': _now(), 'registration_sha256': _sha(REG),
               'local_artificial_checks': 'PASS', 'scale_bits': SCALE_BITS, 'cases': results,
               'global_competition_gap': None, 'coverage_closed': False,
               'interval_certified': False, 'confirmed_match': False,
               'gate': 'STOP_BEFORE_PILOT32'}
    _write(RUN / 'audit.json', summary)


def verify():
    """Fresh process, rational-only replay of every stored local exact result."""
    registration, cases = _registered()
    audit = _load(RUN / 'audit.json')
    _assert(audit['registration_sha256'] == _sha(REG), 'Registration changed')
    _assert(len(audit['cases']) == len(cases), 'Incomplete audit')
    started = perf_counter()
    for case, saved in zip(cases, audit['cases'], strict=True):
        _assert(saved['name'] == case['name'], 'Case order changed')
        exact = _exact_record(case, _sha(RUN / case['input']))
        # JSON turns tuples into lists. Compare their canonical serialized forms.
        _assert(json.dumps(exact, sort_keys=True) == json.dumps(saved['exact'], sort_keys=True),
                f'Fresh exact replay differs at {case["name"]}')
        _check_expectation(case, exact)
        print(f'Fresh exact replay matched {case["name"]}', flush=True)
    _write(RUN / 'verification.json', {'run_id': RUN_ID, 'verified_at': _now(),
           'audit_sha256': _sha(RUN / 'audit.json'), 'registration_sha256': _sha(REG),
           'cases_matched': len(cases), 'wall_s': perf_counter()-started,
           'cell_local_only': True, 'interval_certified': False, 'status': 'PASS'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'audit', 'verify'))
    args = parser.parse_args()
    {'prepare': prepare, 'audit': audit, 'verify': verify}[args.step]()
