"""Intentionally simple, pose-free baselines, with separate evaluation access.

extract() reads ONLY algorithm_input. Truth is opened in evaluate_extraction().
No algorithm uses family labels, orbit states, attitudes or global identity IDs.
"""
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta
import design as d


def detect(image):
    x=image.astype(float);bg=float(np.median(x))
    sigma=max(float(np.median(np.abs(x-bg))/.67448975),.8)
    smooth=gaussian_filter(x-bg,.9)
    # 2D Gaussian noise gain approx 1/(2 sqrt(pi) sigma_filter).
    threshold=max(5.*sigma/(2*np.sqrt(np.pi)*.9),2.)
    peaks=(smooth==maximum_filter(smooth,size=5))&(smooth>threshold)
    yy,xx=np.nonzero(peaks)
    order=np.argsort(smooth[yy,xx])[::-1][:80]
    detections=[]
    for i in order:
        y,x0=int(yy[i]),int(xx[i]);y1=max(0,y-3);y2=min(image.shape[0],y+4)
        x1=max(0,x0-3);x2=min(image.shape[1],x0+4)
        stamp=np.maximum(image[y1:y2,x1:x2].astype(float)-bg,0)
        flux=stamp.sum()
        if flux<=0:continue
        gy,gx=np.mgrid[y1:y2,x1:x2]
        detections.append([float((gx*stamp).sum()/flux),float((gy*stamp).sum()/flux),float(flux),float(smooth[y,x0])])
    return detections


def track(detections,times):
    tracks=[];active=[]
    typical=float(np.median(np.diff(times))) if len(times)>1 else 1.
    for frame,(dd,t) in enumerate(zip(detections,times)):
        pts=np.array(dd).reshape(-1,4)
        active=[i for i in active if frame-tracks[i][-1][0]<=3]
        pairs=[]
        if active and len(pts):
            predicted=[];gates=[]
            for i in active:
                hist=tracks[i];last=hist[-1];pos=np.array(last[2:4])
                if len(hist)>1:
                    prev=hist[-2];vel=(pos-np.array(prev[2:4]))/(last[1]-prev[1])
                    pos+=vel*(t-last[1])
                predicted.append(pos)
                gates.append(min(35.,8.+8.*max(0.,(t-last[1])/typical-1)))
            cost=np.linalg.norm(np.array(predicted)[:,None,:]-pts[None,:,:2],axis=2)
            padded=np.column_stack([np.where(cost<np.array(gates)[:,None],cost,1e6),np.diag(gates)+1e6*(1-np.eye(len(active)))])
            rr,cc=linear_sum_assignment(padded)
            pairs=[(active[r],col) for r,col in zip(rr,cc) if col<len(pts) and cost[r,col]<gates[r]]
        used=set()
        for i,j in pairs:
            tracks[i].append([frame,float(t),*pts[j,:3].tolist()]);used.add(j)
        for j in range(len(pts)):
            if j not in used:
                tracks.append([[frame,float(t),*pts[j,:3].tolist()]]);active.append(len(tracks)-1)
    return [{'track_id':i+1,'samples':hist} for i,hist in enumerate(tracks) if len(hist)>=4]


def descriptors(tracks,focal,times):
    total=max(float(times[-1]-times[0]),1.)
    byframe={}
    for tr in tracks:
        for row in tr['samples']:byframe.setdefault(int(row[0]),[]).append((tr['track_id'],np.array(row[2:4])/focal))
    for tr in tracks:
        rows=np.array(tr['samples']);xy=rows[:,2:4]/focal
        vel=np.diff(xy,axis=0)/np.diff(rows[:,1])[:,None];speed=np.linalg.norm(vel,axis=1)
        path=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum();net=np.linalg.norm(xy[-1]-xy[0])
        neighbors=[]
        for row,pos in zip(rows,xy):
            dist=sorted(np.linalg.norm(p-pos) for tid,p in byframe[int(row[0])] if tid!=tr['track_id'])
            neighbors.append((dist+[.4]*3)[:3])
        logflux=np.log1p(rows[:,4])
        tr['feature']=[float(np.median(logflux)),float(np.std(logflux)),
            float(np.log10(np.median(speed)+1e-8)),float(np.log10(net+1e-6)),
            float(net/(path+1e-12)),float((rows[-1,1]-rows[0,1])/total),
            *np.median(neighbors,axis=0).tolist()]
    return tracks


def extract(input_folder):
    """Strict input boundary: caller supplies algorithm_input, no truth paths."""
    camera=json.loads((input_folder/'camera.json').read_text(encoding='utf-8'))
    out={}
    for cam in ['A','B']:
        with np.load(input_folder/(cam+'.npz'),allow_pickle=False) as bundle:
            times=bundle['timestamps_s'];raw=bundle['images']
        detections=[detect(im) for im in raw]
        tracks=descriptors(track(detections,times),camera['K'][0][0],times)
        out[cam]=dict(timestamps_s=times.tolist(),detections=detections,tracks=tracks)
    return out


def pair_points(det,uv):
    if not len(det) or not len(uv):return []
    dist=np.linalg.norm(np.array(det)[:,:2,None]-np.array(uv).T[None,:,:],axis=1)
    # One-to-one gating; dummy columns avoid forcing invalid matches.
    cost=np.column_stack([np.where(dist<=3,dist,1e6),np.diag(np.full(len(det),3.001))+1e6*(1-np.eye(len(det)))])
    rr,cc=linear_sum_assignment(cost)
    return [(int(i),int(j)) for i,j in zip(rr,cc) if j<len(uv) and dist[i,j]<=3]


def evaluate_extraction(pred,truth_folder):
    scores={};maps={};oracle={}
    for cam in ['A','B']:
        with np.load(truth_folder/(cam+'_truth.npz'),allow_pickle=False) as z:t={k:z[k] for k in z.files}
        # Fixed evaluation subset. Geometry-only truth is retained separately.
        eligible=t['visible_geometry']&(t['expected_e_on_sensor']>=20)&(t['nearest_visible_px']>=4.)
        allgeo=t['visible_geometry'];n_gt=tp=fp=ignored=0;frame_assign={}
        localization=[]
        for frame,dd in enumerate(pred[cam]['detections']):
            ids=np.flatnonzero(eligible[frame]);gt=t['uv_px'][frame,ids]
            pairs=pair_points(dd,gt);used={i for i,j in pairs}
            n_gt+=len(ids);tp+=len(pairs)
            for i,j in pairs:
                localization.append(float(np.linalg.norm(np.array(dd[i][:2])-gt[j])))
                frame_assign[frame,i]=int(ids[j]+1)
            # Detections close to excluded physical targets are ignored, not false alarms.
            excluded=t['uv_px'][frame,allgeo[frame]&~eligible[frame]]
            for i,point in enumerate(dd):
                if i in used:continue
                if len(excluded) and np.min(np.linalg.norm(excluded-np.array(point[:2]),axis=1))<=3: ignored+=1
                else:fp+=1
        mapping={};switches=0
        for tr in pred[cam]['tracks']:
            assignments=[]
            for row in tr['samples']:
                fr=int(row[0]);arr=np.array(pred[cam]['detections'][fr])
                i=int(np.argmin(np.linalg.norm(arr[:,:2]-np.array(row[2:4]),axis=1)))
                tid=frame_assign.get((fr,i))
                if tid is not None:assignments.append(tid)
            if assignments:
                ident,count=Counter(assignments).most_common(1)[0]
                purity=count/len(assignments)
                # Coverage threshold prevents one correct point legitimizing a false track.
                valid=purity>=.8 and count>=4 and count/len(tr['samples'])>=.5
                mapping[str(tr['track_id'])]=dict(target_id=int(ident) if valid else None,
                    purity=purity,assigned_observations=len(assignments),total_observations=len(tr['samples']))
                switches+=sum(a!=b for a,b in zip(assignments[:-1],assignments[1:]))
            else:mapping[str(tr['track_id'])]=dict(target_id=None,purity=0,assigned_observations=0,total_observations=len(tr['samples']))
        scores[cam]=dict(eligible_truth_detections=n_gt,true_positives=tp,false_positives=fp,
                        excluded_near_truth_detections=ignored,tracklets=len(pred[cam]['tracks']),
                        mapped_tracklets=sum(x['target_id'] is not None for x in mapping.values()),
                        observed_identity_switches=switches,localization_error_sum_px=sum(localization))
        maps[cam]=mapping
        otr=[]
        for j in range(t['uv_px'].shape[1]):
            ix=np.flatnonzero(eligible[:,j])
            if len(ix)<4:continue
            # Privileged oracle-track diagnostic uses perfect detections and grouping.
            # It still never exposes observer pose to the association method.
            samples=[[int(i),float(t['time_s'][i]),*t['uv_px'][i,j].tolist(),float(t['expected_e_on_sensor'][i,j])] for i in ix]
            otr.append(dict(track_id=j+1,samples=samples))
        # K is public but here recovered from public input in caller, passed separately.
        oracle[cam]=otr
    return scores,maps,oracle


def process(entry):
    sid=entry['sequence_id'];output=d.ROOT/'baselines/extractions'/f'{sid}.json'
    if output.exists():return sid
    folder=d.ROOT/'data'/sid
    pred=extract(folder/'algorithm_input')
    scores,maps,oracle=evaluate_extraction(pred,folder/'evaluation_only')
    public=json.loads((folder/'algorithm_input/camera.json').read_text(encoding='utf-8'))
    for cam in ['A','B']:
        oracle[cam]=descriptors(oracle[cam],public['K'][0][0],pred[cam]['timestamps_s'])
    d.c.save_json(output,dict(sequence_id=sid,prediction=pred,evaluation=scores,truth_mapping=maps,oracle_tracks=oracle))
    return sid


def load_experiments(manifest,oracle=False):
    experiments=[]
    for e in manifest:
        data=json.loads((d.ROOT/'baselines/extractions'/f'{e["sequence_id"]}.json').read_text(encoding='utf-8'))
        a=data['oracle_tracks']['A'] if oracle else data['prediction']['A']['tracks']
        b=data['oracle_tracks']['B'] if oracle else data['prediction']['B']['tracks']
        ga=[tr['track_id'] if oracle else data['truth_mapping']['A'][str(tr['track_id'])]['target_id'] for tr in a]
        gb=[tr['track_id'] if oracle else data['truth_mapping']['B'][str(tr['track_id'])]['target_id'] for tr in b]
        experiments.append(dict(entry=e,a=a,b=b,ga=ga,gb=gb))
    return experiments


def costs(experiments,indices):
    feats=[t['feature'] for ex in experiments if ex['entry']['split']=='train' for key in ['a','b'] for t in ex[key]]
    arr=np.array(feats)[:,indices]
    scales=np.maximum(np.quantile(arr,.75,axis=0)-np.quantile(arr,.25,axis=0),[.1]*len(indices))
    for ex in experiments:
        a=np.array([x['feature'] for x in ex['a']]).reshape(-1,9)[:,indices]
        b=np.array([x['feature'] for x in ex['b']]).reshape(-1,9)[:,indices]
        ex['cost']=np.sqrt(np.mean(((a[:,None,:]-b[None,:,:])/scales)**2,axis=2))
    return scales.tolist()


def proposals(ex):
    cost=ex['cost'];out=[]
    for i in range(len(ex['a'])):
        if not cost.shape[1]:out.append(dict(i=i,j=None,distance=None,margin=None,mutual=False));continue
        order=np.argsort(cost[i]);j=int(order[0]);best=float(cost[i,j])
        margin=float((cost[i,order[1]]-best)/(cost[i,order[1]]+1e-12)) if len(order)>1 else 0.
        out.append(dict(i=i,j=j,distance=best,margin=margin,mutual=int(np.argmin(cost[:,j]))==i))
    return out


def correct(ex,i,j):return j is not None and ex['ga'][i] is not None and ex['ga'][i]==ex['gb'][j]


def calibrate(experiments):
    val=[x for x in experiments if x['entry']['split']=='validation']
    positives=[float(ex['cost'][i,j]) for ex in val for i,a in enumerate(ex['ga']) for j,b in enumerate(ex['gb']) if a is not None and a==b]
    cand=float(np.quantile(positives,.95)) if positives else 0.
    best=None;grid=[]
    for threshold in (np.quantile(positives,[.05,.1,.2,.35,.5,.65,.8,.95]) if positives else [0.]):
        for margin in [.1,.25,.5,.75]:
            accepted=[]
            for ex in val:
                for p in proposals(ex):
                    if p['j'] is not None and p['mutual'] and p['distance']<=threshold and p['margin']>=margin:
                        accepted.append((correct(ex,p['i'],p['j']),ex['entry']['family_id']))
            n=len(accepted);errors=sum(not a for a,_ in accepted);families=len({b for _,b in accepted})
            row=dict(cost=float(threshold),margin=margin,accepted=n,errors=errors,families=families)
            grid.append(row)
            if n>=20 and errors==0 and families>=3 and (best is None or n>best['accepted']):best=row
    return dict(candidate_cutoff=cand,candidate_top_k=3,confirmed_rule=best,
                confirmation_selection='maximum coverage among grid rules with >=20 val accepted, >=3 families and zero observed errors',
                grid=grid,positive_validation_pairs=len(positives),
                limitation='Validation selection and correlated tracklets invalidate a population-risk guarantee; no posterior probability claimed.')


def decide(ex,config):
    result=[];rule=config['confirmed_rule']
    for p in proposals(ex):
        i=p['i'];j=p['j'];state='cannot_determine';candidates=[]
        if j is not None:
            candidates=[int(k) for k in np.argsort(ex['cost'][i])[:3] if ex['cost'][i,k]<=config['candidate_cutoff']]
            if candidates:state='candidate_match'
            if rule and p['mutual'] and p['distance']<=rule['cost'] and p['margin']>=rule['margin']:
                state='match';candidates=[j]
        result.append(dict(A_track_id=ex['a'][i]['track_id'],state=state,
            B_track_ids=[ex['b'][k]['track_id'] for k in candidates],
            distance=p['distance'],relative_margin=p['margin']))
    return result


def aggregate(experiments,config,split):
    metrics=Counter();outputs=[]
    for ex in experiments:
        if ex['entry']['split']!=split:continue
        metrics['sequences']+=1
        metrics['sequences_without_A_tracks']+=int(not ex['a'])
        metrics['sequences_without_B_tracks']+=int(not ex['b'])
        predictions=decide(ex,config);bmap={x['track_id']:j for j,x in enumerate(ex['b'])}
        for i,p in enumerate(predictions):
            metrics['queries']+=1;metrics[p['state']]+=1
            has=ex['ga'][i] is not None and ex['ga'][i] in ex['gb']
            metrics['queries_with_eligible_counterpart']+=int(has)
            hits=[correct(ex,i,bmap[t]) for t in p['B_track_ids']]
            metrics['returned_pairs']+=len(hits);metrics['correct_returned_pairs']+=sum(hits)
            metrics['counterpart_in_returned_set']+=int(has and any(hits))
            if p['state']=='match':metrics['wrong_confirmed']+=int(not any(hits))
            if ex['entry']['profile']=='identity_negative':
                metrics['negative_queries']+=1;metrics['negative_false_confirmed']+=int(p['state']=='match')
            if not has:metrics['no_counterpart_queries']+=1;metrics['no_counterpart_false_confirmed']+=int(p['state']=='match')
        outputs.append(dict(sequence_id=ex['entry']['sequence_id'],predictions=predictions,
            sequence_status='cannot_determine' if not ex['a'] or not ex['b'] else 'track_decisions_available',
            empty_input_reason='no_A_tracks' if not ex['a'] else 'no_B_tracks' if not ex['b'] else None))
    m=dict(metrics)
    for key in ['queries','match','candidate_match','cannot_determine','wrong_confirmed','negative_queries','negative_false_confirmed','queries_with_eligible_counterpart','counterpart_in_returned_set','returned_pairs','correct_returned_pairs']:
        m.setdefault(key,0)
    m['confirmed_precision']=1-m['wrong_confirmed']/m['match'] if m['match'] else None
    m['confirmed_coverage']=m['match']/m['queries'] if m['queries'] else None
    m['returned_set_recall']=m['counterpart_in_returned_set']/m['queries_with_eligible_counterpart'] if m['queries_with_eligible_counterpart'] else None
    m['mean_returned_set_size']=m['returned_pairs']/m['queries'] if m['queries'] else None
    return m,outputs


def summarize(manifest):
    report={};out=d.ROOT/'baselines'
    for oracle in [False,True]:
        for name,indices in [('flux_motion',[0,1,2,3,4,5]),('neighborhood_motion',[2,3,4,5,6,7,8])]:
            tag=('oracle_' if oracle else 'end_to_end_')+name
            exp=load_experiments(manifest,oracle);scales=costs(exp,indices);cfg=calibrate(exp)
            report[tag]=dict(config=cfg,feature_indices=indices,training_IQR_scales=scales,results={})
            for split in ['train','validation','test']:
                scores,pred=aggregate(exp,cfg,split)
                report[tag]['results'][split]=scores
                d.c.save_json(out/'predictions'/f'{tag}_{split}.json',pred)
            # Per-profile test results from the same frozen validation thresholds.
            report[tag]['test_by_profile']={p:aggregate([x for x in exp if x['entry']['profile']==p],cfg,'test')[0] for p in d.PROFILES}
    detection={}
    for split in ['train','validation','test']:
        totals=Counter()
        for entry in manifest:
            if entry['split']!=split:continue
            data=json.loads((out/'extractions'/f'{entry["sequence_id"]}.json').read_text(encoding='utf-8'))
            for cam in ['A','B']:totals.update(data['evaluation'][cam])
        r=dict(totals)
        r['recall_on_eligible_isolated_truth']=r['true_positives']/max(1,r['eligible_truth_detections'])
        r['precision_excluding_difficult_truth_neighborhoods']=r['true_positives']/max(1,r['true_positives']+r['false_positives'])
        detection[split]=r
    d.c.save_json(out/'results.json',dict(association=report,detection_tracking=detection,
        baseline_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        caution='Exploratory baselines only; no HOTA computed. Perfect oracle tracks are privileged diagnostics. Thresholds chosen on validation only.'))
    print(json.dumps({k:v['results']['test'] for k,v in report.items()},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--summarize-only',action='store_true');p.add_argument('--limit',type=int);args=p.parse_args()
    manifest=json.loads((d.ROOT/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    if args.limit:manifest=manifest[:args.limit]
    if not args.summarize_only:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(process,e) for e in manifest]
            for i,f in enumerate(concurrent.futures.as_completed(futures),1):print('baseline',i,f.result(),flush=True)
    if not args.limit:summarize(manifest)


if __name__=='__main__':main()
