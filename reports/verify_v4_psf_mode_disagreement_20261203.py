"""Independent standard-library lock and score recount for the new cohort."""

from hashlib import sha256
import json
import math
from pathlib import Path
from collections import Counter
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/20261203_v4_psf_mode_disagreement_synthetic_v1'
sys.path.insert(0,str(ROOT/'reports'))
from verify_v4_psf_temporal_guard_study_20261203 import recount, summarize


def require(ok,message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_bytes())


def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def close(a,b,tol=3e-12):
    return abs(a-b)<=tol*max(1.,abs(a),abs(b))


def verify_augmented(baseline_frames,refined_frames,augmented_frames,receipts):
    require(len(baseline_frames)==len(refined_frames)==len(augmented_frames)==len(receipts),'Frame count changed')
    n=0; max_delta=0.
    for base,refined,augmented,receipt in zip(baseline_frames,refined_frames,augmented_frames,receipts,strict=True):
        require({k:v for k,v in base.items() if k!='peaks'}=={k:v for k,v in refined.items() if k!='peaks'}
                =={k:v for k,v in augmented.items() if k!='peaks'},'Frame metadata changed')
        require(len(base['peaks'])==len(refined['peaks'])==len(augmented['peaks'])==len(receipt['peaks']),'Peak count changed')
        for i,(a,r,b,row) in enumerate(zip(base['peaks'],refined['peaks'],augmented['peaks'],receipt['peaks'],strict=True)):
            require({k:v for k,v in a.items() if k!='location'}=={k:v for k,v in r.items() if k!='location'}
                    =={k:v for k,v in b.items() if k!='location'},'Peak metadata changed')
            require(row['peak']==i,'Receipt slot changed')
            if not isinstance(a.get('location'),dict):
                require(a==r==b and row['delta_xy_px'] is None,'Locationless peak changed'); continue
            x,y=float(r['location']['u']),float(r['location']['v'])
            dx,dy=x-float(a['location']['u']),y-float(a['location']['v'])
            require(close(row['delta_xy_px'][0],dx) and close(row['delta_xy_px'][1],dy),'Disagreement differs')
            max_delta=max(max_delta,math.hypot(dx,dy))
            old_cov=r['location']['covariance_px2']; cov=b['location']['covariance_px2']
            expected=((float(old_cov[0][0])+dx*dx,float(old_cov[0][1])+dx*dy),
                      (float(old_cov[1][0])+dy*dx,float(old_cov[1][1])+dy*dy))
            for irow in range(2):
                for jcol in range(2):
                    require(close(cov[irow][jcol],expected[irow][jcol]),'Independent covariance addition differs')
            add=row['added_covariance_px2']
            require(close(add[0][0],dx*dx) and close(add[0][1],dx*dy)
                    and close(add[1][0],dy*dx) and close(add[1][1],dy*dy),'Receipt outer product differs')
            require(b['location']['u']==r['location']['u'] and b['location']['v']==r['location']['v'],'Mean changed')
            for field in ('bearing','tangent_basis','covariance_tangent_rad2','residual_rms_adu'):
                if field=='residual_rms_adu':require(b['location'][field]==r['location'][field],'Residual changed')
                else:require(field in b['location'],'Derived field missing')
            n+=1
    return n,max_delta


def new_summary(rows):
    result={}
    for arm in ('baseline','refined','disagreement_augmented'):
        totals={}
        for metric in ('point_counts','association_counts'):
            values={k:sum(row[arm][metric][k] for row in rows) for k in ('TP','FP','FN')}
            values['precision']=values['TP']/(values['TP']+values['FP']) if values['TP']+values['FP'] else None
            values['recall']=values['TP']/(values['TP']+values['FN']) if values['TP']+values['FN'] else None
            totals[metric]=values
        totals.update(pure_complete_identities=sum(len(row[arm]['pure_complete_identity_ids']) for row in rows),
            eligible_tracks=sum(row[arm]['eligible_tracks'] for row in rows),
            impure_eligible_tracks=sum(row[arm]['impure_eligible_tracks'] for row in rows),
            identity_switches_eligible=sum(row[arm]['identity_switches_eligible'] for row in rows))
        result[arm]=totals
    return result


def main():
    reg,generation,lock=(read(OUT/p) for p in ('registration.json','generation.json','prediction_lock.json'))
    require(reg['cases']==128 and reg['kind']=='prospective_two_mode_disagreement_covariance_study_v1','Unexpected study')
    for name,expected in reg['source_sha256'].items():require(digest(ROOT/name)==expected,f'Frozen source changed: {name}')
    require(generation['registration_sha256']==lock['registration_sha256']==digest(OUT/'registration.json'),'Registration binding differs')
    require(lock['generation_sha256']==digest(OUT/'generation.json')
        and lock['public_sha256']==generation['public_sha256']==digest(OUT/'public/sequences.json')
        and lock['predictions_sha256']==digest(OUT/'predictions.json')
        and lock['resources_sha256']==digest(OUT/'predictions.resources.json'),'Prediction lock differs')
    require(generation['labels_sha256']==digest(OUT/'labels/sequences.json'),'Label artifact changed')
    require((OUT/'predictions.json').read_bytes()==(OUT/'predictions_replay.json').read_bytes(),'Prediction replay differs')
    evaluation_lock=read(OUT/'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256']==digest(OUT/'evaluation.json')
       and evaluation_lock['prediction_lock_sha256']==digest(OUT/'prediction_lock.json'),'Evaluation lock differs')
    public=read(OUT/'public/sequences.json')['cases'];labels=read(OUT/'labels/sequences.json')['cases']
    predictions_doc=read(OUT/'predictions.json');predictions=predictions_doc['cases'];evaluation=read(OUT/'evaluation.json')
    labels={r['id']:r for r in labels}; rows_by_id={r['id']:r for r in evaluation['rows']}
    require(len(public)==len(predictions)==len(labels)==128 and not predictions_doc['labels_opened'],'Denominator/input boundary differs')
    rows=[]; checked=maxdelta=0.; strict_count=0
    for case in public:
        sid=case['id'];pred=predictions[sid]
        added,delta=verify_augmented(case['baseline_frames'],case['refined_frames'],
                                     pred['disagreement_augmented']['tracking_frames'],
                                     pred['disagreement_augmented']['covariance_intervention'])
        checked+=added;maxdelta=max(maxdelta,delta)
        strict_count+=sum(len(frame['peaks']) for source in ('baseline','refined')
                          for frame in case[f'{source}_frames'])
        strict_count+=sum(len(frame['peaks']) for frame in pred['disagreement_augmented']['tracking_frames'])
        row={'id':sid,'group':case['group']}
        for arm in ('baseline','refined','disagreement_augmented'):
            row[arm]=recount(case,labels[sid],pred[arm])
            for key,value in row[arm].items():
                require(rows_by_id[sid][arm][key]==value,f'Independent metric differs: {sid}/{arm}/{key}')
        require(row['refined']['point_counts']==row['disagreement_augmented']['point_counts'],'Point coordinates changed')
        rows.append(row)
    require(strict_count==predictions_doc['strict_measurements_checked'],'Strict interface count differs')
    aggregate=new_summary(rows)
    require(aggregate==evaluation['totals'],'Aggregate metric differs')
    switch_groups=set(reg['gate'] and read(OUT/'registration.json')['fixture_configuration']['groups'])-{
        'unchanged_normal','all_supported','internal_missing','missing_first_endpoint','missing_last_endpoint',
        'single_unchanged','triple_unchanged','identity_replacement_control','transient_clutter','crossing'}
    switch_rows=[r for r in rows if r['group'] in switch_groups]
    switch=new_summary(switch_rows)
    require(switch==evaluation['source_switch_group_totals'],'Switch-group aggregate differs')
    pure_losses=[{'id':r['id'],'lost':sorted(set(r['refined']['pure_complete_identity_ids'])-
         set(r['disagreement_augmented']['pure_complete_identity_ids']))} for r in rows
         if set(r['refined']['pure_complete_identity_ids'])-set(r['disagreement_augmented']['pure_complete_identity_ids'])]
    fp_losses=[{'id':r['id'],'increase':r['disagreement_augmented']['association_counts']['FP']-
        r['refined']['association_counts']['FP']} for r in rows
        if r['disagreement_augmented']['association_counts']['FP']>r['refined']['association_counts']['FP']]
    fn_losses=[{'id':r['id'],'increase':r['disagreement_augmented']['association_counts']['FN']-
        r['refined']['association_counts']['FN']} for r in rows
        if r['disagreement_augmented']['association_counts']['FN']>r['refined']['association_counts']['FN']]
    impure=[r['id'] for r in rows if r['disagreement_augmented']['impure_eligible_tracks']>r['refined']['impure_eligible_tracks']]
    gates={'point_metrics_exactly_unchanged':aggregate['disagreement_augmented']['point_counts']==aggregate['refined']['point_counts'],
        'strict_identity_gain_on_switch_groups':switch['disagreement_augmented']['pure_complete_identities']>switch['refined']['pure_complete_identities'],
        'no_per_case_pure_complete_losses':not pure_losses,'no_per_case_association_fp_increase':not fp_losses,
        'no_per_case_association_fn_increase':not fn_losses,
        'no_per_case_impure_track_increase':not impure,'byte_identical_prediction_replay':True}
    require(gates==evaluation['gates'] and all(gates.values())==evaluation['numerical_gate_passed'],'Gate differs')
    require(pure_losses==evaluation['per_case_correct_complete_losses'] and fp_losses==evaluation['per_case_association_fp_increases']
            and fn_losses==evaluation['per_case_association_fn_increases']
            and impure==evaluation['per_case_impure_track_increases'],'Failure breakdown differs')
    resources=[read(OUT/p) for p in ('predictions.resources.json','predictions_replay.resources.json')]
    require(all(r['address_space_limits']==[2**31,2**31] and set(r['threads'])=={1}
                and r['max_case_s']<=10. and r['peak_rss_bytes']<2**31 for r in resources),'Resources differ')
    result={'kind':'independent_two_mode_covariance_and_metric_review_v1','all_checks_passed':True,
        'cases':len(rows),'changed_covariances_checked':checked,'max_mode_disagreement_px':maxdelta,
        'exact_prediction_replay':True,'point_metrics_exactly_equal_to_refined':gates['point_metrics_exactly_unchanged'],
        'all_rows_and_aggregates_recounted':True,'source_switch_groups':sorted(switch_groups),
        'totals':aggregate,'source_switch_group_totals':switch,'gates':gates,
        'numerical_gate_passed':all(gates.values()),'project_metrics_updated':False,
        'association_solver_runs':0,'registration_sha256':digest(OUT/'registration.json'),
        'evaluation_sha256':digest(OUT/'evaluation.json')}
    with (OUT/'independent_review.json').open('xb') as f:
        f.write((json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
