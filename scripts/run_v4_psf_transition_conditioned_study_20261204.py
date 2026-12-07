"""New-cohort test of transition-conditioned two-mode covariance inflation."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
import v4_psf_transition_conditioned_fixtures_20261204 as fixtures
from v4_psf_transition_conditioned_disagreement_20261204 import augment, configuration
from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_synthetic_v1'
PRIOR = ROOT / 'runs/20261203_v4_psf_mode_disagreement_synthetic_v1'
REG = OUT / 'registration.json'
ARMS = ('baseline', 'refined', 'transition_augmented')
SOURCES = ('scripts/v4_psf_transition_conditioned_disagreement_20261204.py',
           'scripts/v4_psf_transition_conditioned_fixtures_20261204.py',
           'scripts/run_v4_psf_transition_conditioned_study_20261204.py',
           'scripts/v4_psf_temporal_fixtures_20261203.py',
           'scripts/v4_psf_temporal_metrics_20261203.py',
           'scripts/v4_psf_temporal_guard_20261203.py',
           'reports/verify_v4_psf_transition_conditioned_20261204.py',
           'reports/verify_v4_psf_temporal_guard_study_20261203.py',
           'dualstar_assoc/tests/test_psf_transition_conditioned_disagreement_20261204.py',
           'dualstar_assoc/tests/test_psf_transition_conditioned_study_20261204.py',
           'dualstar_assoc/tests/test_psf_temporal_metrics_20261203.py',
           'dualstar_assoc/tests/test_psf_temporal_guard_20261203.py')


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def source_pins():
    previous = load(PRIOR / 'registration.json')
    prior_review = load(PRIOR / 'independent_review.json')
    require(prior_review['all_checks_passed'] and not prior_review['numerical_gate_passed'],
            'Previous candidate must be independently confirmed as failed')
    pins = {str((PRIOR / 'registration.json').relative_to(ROOT)): digest(PRIOR / 'registration.json'),
            str((PRIOR / 'evaluation.json').relative_to(ROOT)): digest(PRIOR / 'evaluation.json'),
            str((PRIOR / 'independent_review.json').relative_to(ROOT)): digest(PRIOR / 'independent_review.json'),
            str((PRIOR / 'evaluation_lock.json').relative_to(ROOT)): digest(PRIOR / 'evaluation_lock.json'),
            str((PRIOR / 'prediction_lock.json').relative_to(ROOT)): digest(PRIOR / 'prediction_lock.json')}
    for relative, expected in previous['source_sha256'].items():
        pins[relative] = expected
    for relative in SOURCES:
        pins[relative] = digest(ROOT / relative)
    for relative, expected in pins.items():
        require(digest(ROOT / relative) == expected, f'Frozen input changed: {relative}')
    return dict(sorted(pins.items()))


def register():
    require(not OUT.exists(), 'Do not overwrite a registered study')
    plan = fixtures.plan()
    prior_seeds = {c['seed'] for c in __import__('v4_psf_temporal_fixtures_20261203').plan()}
    prior_seeds |= {c['seed'] for c in __import__('v4_psf_mode_disagreement_fixtures_20261203').plan()}
    require(len(plan) == len({c['seed'] for c in plan}) == 128
            and not prior_seeds & {c['seed'] for c in plan},
            'Incomplete or overlapping sample namespace')
    save(REG, {'kind': 'prospective_transition_conditioned_disagreement_covariance_study_v1',
        'scope': 'abstract_timestamped_2d_tracking_uncertainty; not project_accuracy',
        'source_sha256': source_pins(), 'fixture_configuration': fixtures.configuration(),
        'uncertainty_rule': configuration(), 'arms': list(ARMS), 'cases': 128,
        'plan_sha256': sha256(encode(plan)).hexdigest(),
        'prediction_boundary': 'public_two_stream_coordinates_and_covariances_only; labels_open_after_replay_lock',
        'metrics': {'point_match_radius_px': .35, 'point_metrics_all_untracked_points': True,
                    'identity_metrics_origins_from_actual_stream': True,
                    'association_pair_metrics_separate_from_point_geometry': True},
        'gate': {'point_tp_fp_fn_exactly_unchanged_vs_refined': True,
                 'strict_pure_complete_identity_gain_on_transition_groups': True,
                 'no_per_case_pure_complete_loss': True,
                 'no_per_case_association_fp_increase': True,
                 'no_per_case_association_fn_increase': True,
                 'no_per_case_impure_track_increase': True,
                 'exact_replay_and_independent_recount': True},
        'resource_limits': {'threads': 1, 'address_space_bytes': 2**31,
                            'worker_timeout_s': 120., 'case_budget_s': 10.},
        'limitations': ['Both measurement estimates are dependent; delta outer product is not calibrated coverage.',
                        'Only marginal 2x2 uncertainty is changed; full cross-target covariance is not modeled.',
                        'Abstract support status is imposed and does not estimate real-project acceptance frequency.'],
        'post_gate': 'if all gates pass, run separately registered public replay with transition-conditioned marginals; else keep diagnostic only',
        'stop': 'no post-score tuning or replacement sampling in this cohort',
        'project_truth_used': False, 'project_images_used': 0, 'association_solver_runs': 0})
    return {'registration_sha256': digest(REG), 'cases': len(plan)}


def verify_sources():
    reg = load(REG)
    for name, expected in reg['source_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen source/evidence changed: {name}')
    require(fixtures.configuration() == reg['fixture_configuration']
            and configuration() == reg['uncertainty_rule'], 'Frozen rule changed')
    return reg


def generate():
    reg = verify_sources()
    plan = fixtures.plan()
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256'], 'Sample plan changed')
    public, labels, hashes = [], {}, set()
    for case in plan:
        observation, truth = fixtures.render(case)
        fingerprint = sha256(encode({k:v for k,v in observation.items() if k not in ('id','group')})).hexdigest()
        require(fingerprint not in hashes, 'Duplicate sequence; no replacement')
        hashes.add(fingerprint)
        public.append(observation)
        labels[case['id']] = truth
    save(OUT / 'public/sequences.json', {'cases': public})
    save(OUT / 'labels/sequences.json', {'cases': labels})
    save(OUT / 'generation.json', {'registration_sha256': digest(REG), 'cases': len(public),
        'unique_public_sequences': len(hashes), 'groups': dict(Counter(c['group'] for c in public)),
        'public_sha256': digest(OUT/'public/sequences.json'), 'labels_sha256': digest(OUT/'labels/sequences.json')})
    return {'generated':len(public),'public_sha256':digest(OUT/'public/sequences.json')}


def prediction_read_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    require(not {'labels','scoring','private_truth','evaluation_only'} & set(path.parts),
            'Prediction worker cannot read labels or private geometry')
    require(not path.is_relative_to(ROOT/'data'), 'Prediction worker cannot read project images')


def worker(target):
    import signal
    import time
    from dualstar.f0_tracking import TrackingConfig
    sys.addaudithook(prediction_read_guard)
    resource.setrlimit(resource.RLIMIT_AS,(2**31,2**31))
    pools=threadpool_info()
    require(pools and all(p['num_threads']==1 for p in pools),'Unexpected numeric thread count')
    reg=verify_sources(); generation=load(OUT/'generation.json')
    public_path=OUT/'public/sequences.json'
    require(generation['registration_sha256']==digest(REG) and generation['public_sha256']==digest(public_path),'Generation lock differs')
    cases=load(public_path)['cases']
    tracker=private_tracker(TRACKER_ARMS[1]); cfg=tracker.TrackingConfig(**TrackingConfig().__dict__)
    camera=PublicCamera(fixtures.mechanism.K,128,128,.02); inverse=fixtures.mechanism.INVERSE
    results,case_times=[],[]; checked=0
    for case in cases:
        start=time.monotonic(); stop=start+reg['resource_limits']['case_budget_s']
        predictions={}
        for source in ('baseline','refined'):
            frames=case[f'{source}_frames']
            for frame in frames:
                for peak in frame['peaks']:
                    _measurement(peak,camera,inverse); checked+=1
            predictions[source]={'source':source,'tracking':tracker.track_camera(frames,5.,cfg)}
        augmented,receipts=augment(case['baseline_frames'],case['refined_frames'],
                                   case['measurement_sources'],inverse)
        for frame in augmented:
            for peak in frame['peaks']:
                _measurement(peak,camera,inverse); checked+=1
        if time.monotonic()>=stop: raise TimeoutError('Per-case budget exceeded')
        predictions['transition_augmented']={'source':'refined','tracking':tracker.track_camera(augmented,5.,cfg),
            'tracking_frames':augmented,'covariance_intervention':receipts}
        case_times.append(time.monotonic()-start)
        results.append((case['id'],predictions))
    prediction={'kind':'transition_conditioned_predictions_v1','registration_sha256':digest(REG),
        'public_sha256':digest(public_path),'cases':dict(results),'strict_measurements_checked':checked,
        'labels_opened':False,'project_images_used':False,'association_solver_runs':0}
    save(target,prediction)
    save(target.with_suffix('.resources.json'),{'max_case_s':max(case_times),'sum_case_s':sum(case_times),
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'threads':[p['num_threads'] for p in pools],'address_space_limits':list(resource.getrlimit(resource.RLIMIT_AS))})


def predict(replay=False):
    reg=verify_sources(); require(not (OUT/'evaluation.json').exists(),'Scoring already started')
    target=OUT/('predictions_replay.json' if replay else 'predictions.json')
    require(not target.exists(),'Never overwrite predictions')
    env=dict(os.environ,PYTHONPATH=f'{ROOT/"dualstar_assoc"}:{ROOT/"scripts"}',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--output',str(target)],
        cwd=ROOT,env=env,check=True,timeout=reg['resource_limits']['worker_timeout_s'])
    verify_sources(); pred=load(target); generation=load(OUT/'generation.json')
    resources=load(target.with_suffix('.resources.json'))
    require(resources['max_case_s']<=10. and resources['peak_rss_bytes']<2**31,'Resource gate failed')
    require(pred['registration_sha256']==digest(REG) and pred['public_sha256']==generation['public_sha256'],'Prediction binding differs')
    if replay:
        require(target.read_bytes()==(OUT/'predictions.json').read_bytes(),'Prediction replay differs')
        save(OUT/'prediction_replay.json',{'equal':True,'predictions_sha256':digest(target)})
    else:
        save(OUT/'prediction_lock.json',{'registration_sha256':digest(REG),'generation_sha256':digest(OUT/'generation.json'),
             'public_sha256':digest(OUT/'public/sequences.json'),'predictions_sha256':digest(target),
             'resources_sha256':digest(target.with_suffix('.resources.json')),'labels_opened':False})
    return {'replay':replay,'predictions_sha256':digest(target),**resources}


def locked_inputs():
    reg=verify_sources(); generation=load(OUT/'generation.json'); lock=load(OUT/'prediction_lock.json')
    require(lock['registration_sha256']==digest(REG)==generation['registration_sha256'],'Registration binding differs')
    require(lock['generation_sha256']==digest(OUT/'generation.json')
        and lock['public_sha256']==digest(OUT/'public/sequences.json')==generation['public_sha256']
        and lock['predictions_sha256']==digest(OUT/'predictions.json')
        and lock['resources_sha256']==digest(OUT/'predictions.resources.json'),'Prediction lock differs')
    require(load(OUT/'prediction_replay.json')['equal']
        and digest(OUT/'predictions_replay.json')==lock['predictions_sha256'],'Independent replay missing')
    require(digest(OUT/'labels/sequences.json')==generation['labels_sha256'],'Labels changed')
    return reg,load(OUT/'public/sequences.json')['cases'],load(OUT/'predictions.json')['cases'],load(OUT/'labels/sequences.json')['cases']


def totals(rows,arm):
    result={}
    for key in ('point_counts','association_counts'):
        counts={n:sum(r[arm][key][n] for r in rows) for n in ('TP','FP','FN')}
        counts['precision']=counts['TP']/(counts['TP']+counts['FP']) if counts['TP']+counts['FP'] else None
        counts['recall']=counts['TP']/(counts['TP']+counts['FN']) if counts['TP']+counts['FN'] else None
        result[key]=counts
    result.update(pure_complete_identities=sum(len(r[arm]['pure_complete_identity_ids']) for r in rows),
        eligible_tracks=sum(r[arm]['eligible_tracks'] for r in rows),
        impure_eligible_tracks=sum(r[arm]['impure_eligible_tracks'] for r in rows),
        identity_switches_eligible=sum(r[arm]['identity_switches_eligible'] for r in rows))
    return result


def score():
    from v4_psf_temporal_metrics_20261203 import score_case
    reg,public,predictions,labels=locked_inputs(); labels={x['id']:x for x in labels}
    rows=[]
    for case in public:
        sid=case['id']; row={'id':sid,'group':case['group']}
        row['baseline']=score_case(case,labels[sid],predictions[sid]['baseline'])
        row['refined']=score_case(case,labels[sid],predictions[sid]['refined'])
        row['transition_augmented']=score_case(case,labels[sid],predictions[sid]['transition_augmented'])
        rows.append(row)
    aggregate={arm:totals(rows,arm) for arm in ARMS}
    switch_groups={'supported_to_fallback','fallback_to_supported','supported_fallback_supported',
                   'alternating_support','irregular_timestamps'}
    switch_rows=[r for r in rows if r['group'] in switch_groups]
    switch_summary={arm:totals(switch_rows,arm) for arm in ARMS}
    pure_losses=[{'id':r['id'],'lost':sorted(set(r['refined']['pure_complete_identity_ids'])-
                  set(r['transition_augmented']['pure_complete_identity_ids']))} for r in rows
                  if set(r['refined']['pure_complete_identity_ids'])-set(r['transition_augmented']['pure_complete_identity_ids'])]
    fp_losses=[{'id':r['id'],'increase':r['transition_augmented']['association_counts']['FP']-
                r['refined']['association_counts']['FP']} for r in rows
                if r['transition_augmented']['association_counts']['FP']>r['refined']['association_counts']['FP']]
    fn_losses=[{'id':r['id'],'increase':r['transition_augmented']['association_counts']['FN']-
                r['refined']['association_counts']['FN']} for r in rows
                if r['transition_augmented']['association_counts']['FN']>r['refined']['association_counts']['FN']]
    impure_losses=[r['id'] for r in rows if r['transition_augmented']['impure_eligible_tracks']>
                   r['refined']['impure_eligible_tracks']]
    point_equal=aggregate['transition_augmented']['point_counts']==aggregate['refined']['point_counts']
    group_gain=(switch_summary['transition_augmented']['pure_complete_identities']>
                switch_summary['refined']['pure_complete_identities'])
    gates={'point_metrics_exactly_unchanged':point_equal,'strict_identity_gain_on_transition_groups':group_gain,
        'no_per_case_pure_complete_losses':not pure_losses,'no_per_case_association_fp_increase':not fp_losses,
        'no_per_case_association_fn_increase':not fn_losses,
        'no_per_case_impure_track_increase':not impure_losses,
        'byte_identical_prediction_replay':True}
    result={'kind':'transition_conditioned_temporal_uncertainty_evaluation_v1','registration_sha256':digest(REG),
        'prediction_lock_sha256':digest(OUT/'prediction_lock.json'),'cases':len(rows),'totals':aggregate,
        'transition_groups':sorted(switch_groups),'transition_group_totals':switch_summary,
        'per_case_correct_complete_losses':pure_losses,'per_case_association_fp_increases':fp_losses,
        'per_case_association_fn_increases':fn_losses,
        'per_case_impure_track_increases':impure_losses,'gates':gates,'numerical_gate_passed':all(gates.values()),
        'rows':rows,'project_metrics_updated':False,'association_solver_runs':0}
    save(OUT/'evaluation.json',result)
    save(OUT/'evaluation_lock.json',{'registration_sha256':digest(REG),'evaluation_sha256':digest(OUT/'evaluation.json'),
        'prediction_lock_sha256':digest(OUT/'prediction_lock.json'),'labels_sha256':digest(OUT/'labels/sequences.json')})
    return {k:v for k,v in result.items() if k not in ('rows','totals','transition_group_totals')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','generate','predict','replay','worker','score'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.mode=='worker': worker(args.output); return
    actions={'register':register,'generate':generate,'predict':predict,'replay':lambda:predict(True),'score':score}
    print(json.dumps(actions[args.mode](),ensure_ascii=False))


if __name__=='__main__': main()
