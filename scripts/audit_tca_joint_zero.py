"""Freeze and audit exact joint zero signs against previously replayed artificial cells."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_tca_joint_bound import ROOT, _assert, _load, _now, _sha, _write

RUN_ID = '20261121_tca_joint_zero_v1'
RUN = ROOT / 'runs' / RUN_ID
REG = ROOT / 'reports' / f'{RUN_ID}_registration.json'
PARENT = ROOT / 'runs/20261121_tca_joint_artificial_v2'
PARENT_REG = ROOT / 'reports/20261121_tca_joint_artificial_v2_registration.json'
NEW_SOURCES = (
    'dualstar_assoc/dualstar/evaluation/joint_zero_witness.py',
    'dualstar_assoc/tests/test_tca_joint_zero.py',
    'dualstar_assoc/dualstar/evaluation/exact_coverage_replay.py',
    'scripts/audit_tca_joint_zero.py', 'scripts/run_tca_joint_zero_screen.sh',
)


def prepare():
    _assert(not RUN.exists() and not REG.exists(), 'Existing frozen zero audit')
    parent = _load(PARENT_REG)
    hashes = {**parent['source_sha256'], **{p: _sha(ROOT/p) for p in NEW_SOURCES}}
    for path, expected in hashes.items():
        _assert(_sha(ROOT/path) == expected, f'Frozen parent code changed: {path}')
    source = ROOT / 'reports/reproducibility/20261121_tca_joint_artificial_v2'
    source.mkdir()
    for path in parent['source_sha256']:
        dest = source/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT/path).read_bytes())
    old_plan = 'docs/archive/技术实施方案_从零实现_完整版_20261117_v1.29.md'
    _assert(_sha(ROOT/old_plan) == parent['plan_snapshot']['sha256'], 'Archived parent plan changed')
    (source/parent['plan_snapshot']['path']).write_bytes((ROOT/old_plan).read_bytes())
    RUN.mkdir()
    inputs = dict(parent['input_sha256'])
    for path in (PARENT_REG, PARENT/'audit.json', PARENT/'verification.json'):
        inputs[str(path.relative_to(ROOT))] = _sha(path)
    _write(REG, {'run_id': RUN_ID, 'registered_at': _now(),
                 'source_sha256': hashes, 'input_sha256': inputs,
                 'plan': {'version':'v1.30','path':'技术实施方案_从零实现_完整版_20261117.md',
                          'sha256':_sha(ROOT/'技术实施方案_从零实现_完整版_20261117.md')},
                 'cases':33,'generated_input_count':5,
                 'scope':'same artificial catalogue, exact sign verifier only',
                 'acceptance':['every returned zero edge is zero in the frozen independent rational envelope',
                               'zero competing mapping is excluded from the incumbent',
                               'positive local competing example produces no competing zero witness',
                               'all 24 artificial roots have complete zero witnesses',
                               'fresh-process sign results match; full regression passes'],
                 'scale_bits':32,'timing':'cache scene validation per input; every per-cell call rereads its input hash',
                 'gate':'STOP_BEFORE_PILOT32','coverage_closed':False,'interval_certified':False})
    print(f'Frozen exact joint zero-sign audit {RUN_ID}', flush=True)


def registered():
    reg = _load(REG)
    for path, expected in {**reg['source_sha256'], **reg['input_sha256']}.items():
        _assert(_sha(ROOT/path)==expected, f'Frozen source/input changed: {path}')
    return reg, _load(PARENT/'cases.json'), _load(PARENT/'audit.json')['cases']


def calculate(cases, parent):
    from dualstar.evaluation.joint_zero_witness import JointCornerScene

    scenes, setups, results = {}, {}, []
    for case, saved in zip(cases, parent, strict=True):
        _assert(case['name'] == saved['name'], 'Parent case order changed')
        public = PARENT / case['input']
        if case['input'] not in scenes:
            start = perf_counter()
            scenes[case['input']] = JointCornerScene(public, expected_input_sha256=_sha(public))
            setups[case['input']] = perf_counter()-start
        start = perf_counter()
        witness = scenes[case['input']].zero_witness(case['cell'], case['incumbent'], v_floor=case['v_floor'])
        elapsed = perf_counter()-start
        exact = saved['exact']['joint']
        for coordinate in witness['edge_witnesses']:
            i,j=map(int,coordinate.split(','))
            _assert(Fraction(exact['edge_lower_rational'][i][j])==0,
                    f'False zero edge at {case["name"]} {i},{j}')
        if witness['local_competition_exact_zero']:
            _assert(exact['competition']['integer_cost']==0, f'False zero competitor at {case["name"]}')
            _assert(tuple(witness['competition_zero_witness']['mapping']) != tuple(case['incumbent']),
                    'Zero competitor equals incumbent')
        if case['name'].startswith('root_') or case['expectation']=='all_zero':
            _assert(witness['local_competition_exact_zero'], f'Missing expected root/zero witness at {case["name"]}')
        if case['expectation']=='positive_competition_only':
            _assert(witness['ordinary_zero_witness']['feasible']
                    and not witness['local_competition_exact_zero'], 'Positive competitor got a false zero witness')
        results.append({'name':case['name'],'witness':witness,'wall_s':elapsed,
                        'parent_exact_wall_s':saved['timing_s']['joint_exact_replay']})
        print(f'{case["name"]} zero_edges={witness["zero_edge_count"]} '
              f'zero_comp={witness["local_competition_exact_zero"]} wall_s={elapsed:.6f}',flush=True)
    return results,setups


def audit():
    reg,cases,parent=registered()
    results,setups=calculate(cases,parent)
    _write(RUN/'audit.json',{'run_id':RUN_ID,'completed_at':_now(),'registration_sha256':_sha(REG),
                            'status':'PASS','results':results,'setup_wall_s':setups,
                            'zero_competition_count':sum(r['witness']['local_competition_exact_zero'] for r in results),
                            'median_cell_wall_s':median(r['wall_s'] for r in results),
                            'total_cell_wall_s':sum(r['wall_s'] for r in results),
                            'gate':'STOP_BEFORE_PILOT32','interval_certified':False,'coverage_closed':False})


def verify():
    reg,cases,parent=registered()
    saved=_load(RUN/'audit.json')
    _assert(saved['registration_sha256']==_sha(REG), 'Registration changed')
    results,_=calculate(cases,parent)
    for new,old in zip(results,saved['results'],strict=True):
        _assert(new['name']==old['name'] and json.dumps(new['witness'],sort_keys=True)==json.dumps(old['witness'],sort_keys=True),
                'Fresh-process exact corner replay changed')
    _write(RUN/'verification.json',{'status':'PASS','cases_matched':len(results),
                                    'audit_sha256':_sha(RUN/'audit.json'),'verified_at':_now()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('prepare','audit','verify'))
    args=parser.parse_args()
    {'prepare':prepare,'audit':audit,'verify':verify}[args.step]()
