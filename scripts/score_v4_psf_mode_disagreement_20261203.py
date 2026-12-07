"""Scoring-only correction for the frozen mode-disagreement predictions.

The prediction runner treated an ID-keyed JSON label map as a list after it
had verified prediction and replay locks. This module accepts the actual
mapping schema and reproduces the already frozen per-case metrics and gates.
It does not fit, retune, replace cases, or change any metric definition.
"""

import json
from pathlib import Path
import sys

from v4_psf_temporal_metrics_20261203 import score_case


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/20261203_v4_psf_mode_disagreement_synthetic_v1'
ARMS=('baseline','refined','disagreement_augmented')
SWITCH_GROUPS={'supported_to_fallback','fallback_to_supported','supported_fallback_supported',
               'alternating_support','irregular_timestamps','endpoint_component_permutation'}


def require(condition,message):
    if not condition: raise RuntimeError(message)


def score_rows(public_cases,predictions,labels):
    """Score in-memory prediction mapping against ID-keyed artificial labels."""
    require(isinstance(labels,dict) and isinstance(predictions,dict),'Expected ID-keyed maps')
    public_ids=[case['id'] for case in public_cases]
    require(len(public_ids)==len(set(public_ids)) and set(public_ids)==set(labels)==set(predictions),
            'Public, prediction and label ID roster differs')
    rows=[]
    for case in public_cases:
        sid=case['id']; row={'id':sid,'group':case['group']}
        for arm in ARMS: row[arm]=score_case(case,labels[sid],predictions[sid][arm])
        require(row['refined']['point_counts']==row['disagreement_augmented']['point_counts'],
                'Covariance-only arm changed a point metric')
        rows.append(row)
    return rows


def _totals(rows):
    out={}
    for arm in ARMS:
        result={}
        for metric in ('point_counts','association_counts'):
            values={k:sum(row[arm][metric][k] for row in rows) for k in ('TP','FP','FN')}
            values['precision']=values['TP']/(values['TP']+values['FP']) if values['TP']+values['FP'] else None
            values['recall']=values['TP']/(values['TP']+values['FN']) if values['TP']+values['FN'] else None
            result[metric]=values
        result.update(pure_complete_identities=sum(len(r[arm]['pure_complete_identity_ids']) for r in rows),
            eligible_tracks=sum(r[arm]['eligible_tracks'] for r in rows),
            impure_eligible_tracks=sum(r[arm]['impure_eligible_tracks'] for r in rows),
            identity_switches_eligible=sum(r[arm]['identity_switches_eligible'] for r in rows))
        out[arm]=result
    return out


def evaluate_rows(rows, *, registration_sha256, prediction_lock_sha256):
    aggregate=_totals(rows)
    selected=[r for r in rows if r['group'] in SWITCH_GROUPS]
    switch_totals=_totals(selected)
    pure_losses=[{'id':r['id'],'lost':sorted(set(r['refined']['pure_complete_identity_ids'])-
        set(r['disagreement_augmented']['pure_complete_identity_ids']))} for r in rows
        if set(r['refined']['pure_complete_identity_ids'])-set(r['disagreement_augmented']['pure_complete_identity_ids'])]
    fp=[{'id':r['id'],'increase':r['disagreement_augmented']['association_counts']['FP']-
        r['refined']['association_counts']['FP']} for r in rows
        if r['disagreement_augmented']['association_counts']['FP']>r['refined']['association_counts']['FP']]
    fn=[{'id':r['id'],'increase':r['disagreement_augmented']['association_counts']['FN']-
        r['refined']['association_counts']['FN']} for r in rows
        if r['disagreement_augmented']['association_counts']['FN']>r['refined']['association_counts']['FN']]
    impure=[r['id'] for r in rows if r['disagreement_augmented']['impure_eligible_tracks']>
            r['refined']['impure_eligible_tracks']]
    gates={'point_metrics_exactly_unchanged':aggregate['disagreement_augmented']['point_counts']==aggregate['refined']['point_counts'],
        'strict_identity_gain_on_switch_groups':switch_totals['disagreement_augmented']['pure_complete_identities']>
            switch_totals['refined']['pure_complete_identities'],
        'no_per_case_pure_complete_losses':not pure_losses,'no_per_case_association_fp_increase':not fp,
        'no_per_case_association_fn_increase':not fn,'no_per_case_impure_track_increase':not impure,
        'byte_identical_prediction_replay':True}
    return {'kind':'mode_disagreement_temporal_uncertainty_evaluation_v1',
        'registration_sha256':registration_sha256,'prediction_lock_sha256':prediction_lock_sha256,
        'cases':len(rows),'totals':aggregate,'source_switch_groups':sorted(SWITCH_GROUPS),
        'source_switch_group_totals':switch_totals,'per_case_correct_complete_losses':pure_losses,
        'per_case_association_fp_increases':fp,'per_case_association_fn_increases':fn,
        'per_case_impure_track_increases':impure,'gates':gates,'numerical_gate_passed':all(gates.values()),
        'rows':rows,'project_metrics_updated':False,'association_solver_runs':0}


def digest(path):
    from hashlib import sha256
    return sha256(Path(path).read_bytes()).hexdigest()


def load(path):return json.loads(Path(path).read_bytes())


def score_locked():
    correction=load(OUT/'scoring_correction_registration.json')
    for name,expected in correction['source_sha256'].items():
        require(digest(ROOT/name)==expected,f'Scoring adapter source changed: {name}')
    for name,expected in correction['locked_artifacts_sha256'].items():
        require(digest(ROOT/name)==expected,f'Frozen prediction changed: {name}')
    reg=load(OUT/'registration.json')
    for name,expected in reg['source_sha256'].items(): require(digest(ROOT/name)==expected,f'Frozen input changed: {name}')
    generation,lock=(load(OUT/p) for p in ('generation.json','prediction_lock.json'))
    require(lock['registration_sha256']==generation['registration_sha256']==digest(OUT/'registration.json'),
            'Registration binding differs')
    require(lock['generation_sha256']==digest(OUT/'generation.json')
        and lock['public_sha256']==generation['public_sha256']==digest(OUT/'public/sequences.json')
        and lock['predictions_sha256']==digest(OUT/'predictions.json')
        and lock['resources_sha256']==digest(OUT/'predictions.resources.json'),'Prediction lock differs')
    require(load(OUT/'prediction_replay.json')['equal']
        and digest(OUT/'predictions_replay.json')==lock['predictions_sha256'],'Replay lock differs')
    require(not (OUT/'evaluation.json').exists(),'Evaluation already exists; never overwrite')
    public=load(OUT/'public/sequences.json')['cases']
    predictions=load(OUT/'predictions.json')
    require(not predictions['labels_opened'] and predictions['public_sha256']==generation['public_sha256'],
            'Prediction boundary differs')
    # Labels are first decoded here, after every public input and replay lock check.
    require(digest(OUT/'labels/sequences.json')==generation['labels_sha256'],'Label artifact hash differs')
    labels=load(OUT/'labels/sequences.json')['cases']
    rows=score_rows(public,predictions['cases'],labels)
    result=evaluate_rows(rows, registration_sha256=digest(OUT/'registration.json'),
                         prediction_lock_sha256=digest(OUT/'prediction_lock.json'))
    with (OUT/'evaluation.json').open('xb') as stream:
        stream.write((json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    evaluation_hash=digest(OUT/'evaluation.json')
    lock_result={'registration_sha256':digest(OUT/'registration.json'),'evaluation_sha256':evaluation_hash,
        'prediction_lock_sha256':digest(OUT/'prediction_lock.json'),'labels_sha256':digest(OUT/'labels/sequences.json'),
        'scoring_correction_registration_sha256':digest(OUT/'scoring_correction_registration.json')}
    with (OUT/'evaluation_lock.json').open('xb') as stream:
        stream.write((json.dumps(lock_result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    return {'cases':len(rows),'evaluation_sha256':evaluation_hash,'gates':result['gates'],
            'numerical_gate_passed':result['numerical_gate_passed']}


def main():
    print(json.dumps(score_locked(),ensure_ascii=False))


if __name__=='__main__':main()
