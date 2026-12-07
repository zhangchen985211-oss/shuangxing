"""Lossless image generation, checkpointed per paired sequence.

Each algorithm_input camera cube is uint16 [frame,v,u], NPZ/DEFLATE.
Only image data, intrinsics, actual mid-exposure timestamps go to algorithms.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
from PIL import Image
import design as d
c=d.c


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def savez_fast(path,**arrays):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for key,a in arrays.items():
            with z.open(key+'.npy','w',force_zip64=True) as f:
                np.lib.format.write_array(f,np.asanyarray(a),allow_pickle=False)


def simulate_camera(s,cfg,camera,cam,times,rng):
    center=d.observe(s,cfg,camera,cam,times)
    nodes,weights=c.gaussian_nodes(camera,5)
    node_obs=d.observe(s,cfg,camera,cam,(times[:,None]+nodes[None,:]).ravel())
    nf=len(times);nt=len(s['targets']);shape=(nf,len(nodes),nt)
    uv=node_obs['uv_px'].reshape(*shape,2)
    flux=node_obs['expected_e_pre_crop'].reshape(shape)
    pixels=np.empty((nf,camera['height'],camera['width']),np.uint16)
    sensor_flux=np.zeros((nf,nt));pre_crop=np.einsum('fkj,k->fj',flux,weights)
    saturation=[];artifact_rows=[];frame_hash=[];max_balance=0.
    artifacts=np.random.default_rng(cfg.get('artifact_seed',0)+(0 if cam=='A' else 1))
    hot=artifacts.integers(12,camera['width']-12,size=(5,2))
    background=(s['background_rate']+camera['dark_current_e_per_pixel_s'])*camera['exposure_s']
    for frame,t in enumerate(times):
        expected=np.full(pixels.shape[1:],background)
        for k,w in enumerate(weights):
            for j in range(nt):
                sensor_flux[frame,j]+=c.add_psf(expected,*uv[frame,k,j],flux[frame,k,j]*w,camera['psf_sigma_px'])
        error=abs(expected.sum()-background*expected.size-sensor_flux[frame].sum())
        max_balance=max(max_balance,error)
        assert error<max(1e-5,1e-12*expected.sum()),error
        if cfg['sensor_stress']=='sensor_artifacts':
            for y,x in hot:
                expected[y,x]+=1000
                artifact_rows.append([frame,int(y),int(x),1000.,0])
            if frame%10==0:
                for y,x in artifacts.integers(12,camera['width']-12,size=(3,2)):
                    expected[y,x]+=3000
                    artifact_rows.append([frame,int(y),int(x),3000.,1])
        charge=rng.poisson(expected)
        actual_full=int(np.count_nonzero(charge>=camera['full_well_e']))
        charge=np.minimum(charge,camera['full_well_e'])
        noisy=charge+rng.normal(0,camera['read_noise_e_rms'],expected.shape)
        dn=np.rint(noisy/camera['gain_e_per_dn']+camera['bias_dn'])
        saturation.append([int(np.count_nonzero(expected>camera['full_well_e'])),actual_full,
                           int(np.count_nonzero(dn<0)),int(np.count_nonzero(dn>2**camera['adc_bits']-1))])
        pixels[frame]=np.clip(dn,0,2**camera['adc_bits']-1).astype(np.uint16)
        frame_hash.append(hashlib.sha256(pixels[frame].astype('<u2').tobytes()).hexdigest())
    center['expected_e_pre_crop_exposure']=pre_crop
    center['expected_e_on_sensor']=sensor_flux
    center['exposure_node_uv_px']=uv
    center['exposure_node_flux_e']=flux
    center['exposure_node_time_s']=times[:,None]+nodes
    center['exposure_weights']=weights
    center['sensor_saturation_counts']=np.array(saturation,np.int64)
    center['sensor_artifacts']=np.array(artifact_rows,dtype=float).reshape(-1,5)
    center['target_id']=np.arange(1,nt+1,dtype=np.int32)
    # Randomized truth-local IDs are evaluator information, never tracker output.
    local_rng=np.random.default_rng(d.seed(s['family_id'],PROFILES_INDEX(cfg),21 if cam=='A' else 22))
    center['local_truth_track_id']=local_rng.permutation(nt)+(101 if cam=='A' else 201)
    return pixels,center,dict(max_electron_balance_error=max_balance,frame_sha256_le_uint16=frame_hash,
                             saturation_counts_sum=np.sum(saturation,axis=0).tolist())


def PROFILES_INDEX(cfg): return d.PROFILES.index(cfg['profile'])


def run(entry):
    start=time.monotonic();sid=entry['sequence_id']
    final=d.ROOT/'data'/sid;stage=d.ROOT/'data'/(sid+'.partial')
    fingerprint=d.fingerprint()
    if (final/'complete.json').exists():
        record=json.loads((final/'complete.json').read_text(encoding='utf-8'))
        if record['generator_sha256']!=fingerprint:raise RuntimeError('Source changed since generation: '+sid)
        return dict(sequence_id=sid,status='already_complete')
    if final.exists():raise RuntimeError('Incomplete final directory: '+sid)
    if shutil.disk_usage(d.ROOT).free<5*2**30:raise RuntimeError('Less than 5 GiB free; generation safely stopped')
    stage.mkdir(parents=True,exist_ok=True)
    inp=stage/'algorithm_input';truth=stage/'evaluation_only'
    inp.mkdir(exist_ok=True);truth.mkdir(exist_ok=True)
    s,cfg,camera,times=d.make(entry['family_id'],entry['profile_index'])
    c.save_json(truth/'configuration.json',dict(version=d.VERSION,entry=entry,scene=d.serial_scene(s),
                  observation=cfg,camera=camera,parameter_class='hypothetical_parameters',generator_sha256=fingerprint))
    c.save_json(inp/'camera.json',dict(K=c.intrinsic(camera).tolist(),width=camera['width'],height=camera['height'],
                distortion_coefficients=[0.,0.,0.,0.,0.],exposure_s=camera['exposure_s'],
                time_convention='known actual exposure midpoint; seconds since synthetic epoch; no clock error',
                pixel_convention='zero-based centers; array [frame,v,u]; u right, v down; optical +z'))
    stats={};truth_sets={}
    for cam in ['A','B']:
        raw,t,st=simulate_camera(s,cfg,camera,cam,times[cam],np.random.default_rng(entry['noise_seed_'+cam]))
        savez_fast(inp/(cam+'.npz'),images=raw,timestamps_s=times[cam])
        np.savez_compressed(truth/(cam+'_truth.npz'),**t)
        stats[cam]=st;truth_sets[cam]=t['expected_e_on_sensor'].sum(axis=0)>1e-9
        if entry['family_id'] in [0,1]:
            (stage/'preview').mkdir(exist_ok=True)
            for index in [0,len(raw)//2,len(raw)-1]:
                view=np.clip((raw[index].astype(float)-100)*.5,0,255).astype(np.uint8)
                Image.fromarray(view).save(stage/'preview'/f'{cam}_{index:03d}_fixed_stretch.png')
    stats['shared_ids_with_deposited_signal']=(np.flatnonzero(truth_sets['A']&truth_sets['B'])+1).tolist()
    if entry['profile']=='identity_negative':
        assert not stats['shared_ids_with_deposited_signal'],(sid,stats)
        assert min(truth_sets['A'].sum(),truth_sets['B'].sum())>=2
    c.save_json(truth/'render_statistics.json',stats)
    files={p.relative_to(stage).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(stage.rglob('*')) if p.is_file()}
    record=dict(sequence_id=sid,generator_sha256=fingerprint,elapsed_s=time.monotonic()-start,
                raw_frame_count=entry['frames_A']+entry['frames_B'],files=files)
    c.save_json(stage/'complete.json',record)
    stage.rename(final)
    return dict(sequence_id=sid,status='complete',elapsed_s=round(record['elapsed_s'],2),
                bytes=sum(x['bytes'] for x in files.values()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int);parser.add_argument('--sequence');args=parser.parse_args()
    manifest=json.loads((d.ROOT/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    preflight=json.loads((d.ROOT/'reports/preflight.json').read_text(encoding='utf-8'))
    if preflight['failed_acceptance']:raise RuntimeError('Resolve preflight failures before rendering')
    if args.sequence:manifest=[e for e in manifest if e['sequence_id']==args.sequence]
    if args.limit:manifest=manifest[:args.limit]
    (d.ROOT/'data').mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run,e) for e in manifest]
        for n,f in enumerate(concurrent.futures.as_completed(jobs),1):
            result=f.result();print(n,'/',len(jobs),json.dumps(result),flush=True)
            with (d.ROOT/'reports/generation_log.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(result)+'\n')


if __name__=='__main__': main()
