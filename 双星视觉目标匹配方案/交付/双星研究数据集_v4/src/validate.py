"""Independent implementation checks and full byte/array audits.

Numerical agreement is within the ideal model, not a real-world error bound.
"""
import argparse
import concurrent.futures
import hashlib
import json
import numpy as np
from scipy.integrate import solve_ivp
import design as d
from generate import sha,simulate_camera


def check_one(entry):
    folder=d.ROOT/'data'/entry['sequence_id']
    record=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
    assert record['generator_sha256']==d.fingerprint()
    for rel,meta in record['files'].items():
        p=folder/rel
        assert p.stat().st_size==meta['bytes'] and sha(p)==meta['sha256'],str(p)
    cfg=json.loads((folder/'evaluation_only/configuration.json').read_text(encoding='utf-8'))
    public=json.loads((folder/'algorithm_input/camera.json').read_text(encoding='utf-8'))
    assert set(p.name for p in (folder/'algorithm_input').iterdir())=={'A.npz','B.npz','camera.json'}
    assert not {'scene','targets','attitude','position','family_id','profile'}&set(public)
    k=np.array(public['K']);maxerr=maxorth=maxenergy=0.;mingap=np.inf;minheight=np.inf
    counts={};truth={};near_counts=0
    stats=json.loads((folder/'evaluation_only/render_statistics.json').read_text(encoding='utf-8'))
    for cam in ['A','B']:
        with np.load(folder/'algorithm_input'/f'{cam}.npz',allow_pickle=False) as z:
            assert set(z.files)=={'images','timestamps_s'}
            im=z['images'];times=z['timestamps_s']
        assert im.dtype==np.uint16 and im.shape==(entry['frames_'+cam],512,512)
        assert np.all(np.diff(times)>0)
        for i,raw in enumerate(im):
            assert hashlib.sha256(raw.astype('<u2').tobytes()).hexdigest()==stats[cam]['frame_sha256_le_uint16'][i]
        with np.load(folder/'evaluation_only'/f'{cam}_truth.npz',allow_pickle=False) as z:t={n:z[n] for n in z.files}
        truth[cam]=t
        assert np.array_equal(t['time_s'],times)
        assert t['uv_px'].shape==(len(im),entry['metrics']['target_count'],2)
        r=t['observer_position_m'];v=t['observer_velocity_m_s'];xyz=t['target_position_m']
        for fr in range(len(times)):
            rot=t['R_eci_to_camera'][fr]
            maxorth=max(maxorth,float(np.max(np.abs(rot@rot.T-np.eye(3)))))
            assert abs(np.linalg.det(rot)-1)<1e-12
            pm=k@np.column_stack([rot,-rot@r[fr]])
            hp=np.column_stack([xyz[fr],np.ones(len(xyz[fr]))])@pm.T
            px=hp[:,:2]/hp[:,2:]
            # Absolute errors can grow arbitrarily near the focal plane; normalize there.
            err=np.max(np.abs(px-t['uv_px'][fr])/(1+np.abs(t['uv_px'][fr])))
            maxerr=max(maxerr,float(err))
            p=xyz[fr];dd=np.linalg.norm(p[:,None]-p[None,:],axis=2)
            dd[np.diag_indices(len(p))]=np.inf;mingap=min(mingap,float(dd.min()))
        h=np.sum(v*v,axis=1)/2-d.c.MU/np.linalg.norm(r,axis=1)
        maxenergy=max(maxenergy,float(np.max(np.abs(h/h[0]-1))))
        minheight=min(minheight,float(np.min(np.linalg.norm(r,axis=1))-d.c.RE),float(np.min(np.linalg.norm(xyz,axis=2))-d.c.RE))
        assert np.all(t['expected_e_on_sensor']>=0)
        assert np.max(t['expected_e_on_sensor']-t['expected_e_pre_crop_exposure'])<1e-5
        counts[cam]=dict(frames=len(im),actual_fullwell_pixels=int(t['sensor_saturation_counts'][:,1].sum()),
            geometric_observations=int(t['visible_geometry'].sum()),
            signal_below_20e=int(np.sum(t['visible_geometry']&(t['expected_e_on_sensor']<20))),
            artifact_pixel_events=len(t['sensor_artifacts']))
    shared=np.intersect1d(truth['A']['time_s'],truth['B']['time_s']);epipolar=0.
    for time in shared:
        ia=int(np.searchsorted(truth['A']['time_s'],time));ib=int(np.searchsorted(truth['B']['time_s'],time))
        a=truth['A'];b=truth['B'];ra=a['R_eci_to_camera'][ia];rb=b['R_eci_to_camera'][ib]
        tr=d.c.unit(rb@(a['observer_position_m'][ia]-b['observer_position_m'][ib]))
        x,y,z=tr;essential=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])@rb@ra.T
        rays=[]
        for o,i in [(a,ia),(b,ib)]:
            uv=o['uv_px'][i];ray=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k).T
            rays.append(d.c.unit(ray))
        epipolar=max(epipolar,float(np.max(np.abs(np.sum(rays[1]*(rays[0]@essential.T),axis=1)))))
    assert maxorth<1e-12 and maxerr<1e-7 and maxenergy<1e-12 and epipolar<1e-9
    assert minheight>200e3 and mingap>1.,(entry['sequence_id'],minheight,mingap)
    if entry['profile']=='identity_negative':assert not stats['shared_ids_with_deposited_signal']
    return dict(sequence_id=entry['sequence_id'],max_relative_homogeneous_reprojection_error=maxerr,
        max_rotation_error=maxorth,max_relative_observer_energy_error=maxenergy,max_unit_ray_epipolar_residual=epipolar,
        minimum_sampled_altitude_m=minheight,minimum_sampled_target_separation_m=mingap,cameras=counts,
        bytes=sum(x['bytes'] for x in record['files'].values()),file_count=len(record['files']))


def independent_orbit_check():
    errors=[];velocity=[];checked=0
    def rhs(t,x):return np.r_[x[3:],-d.c.MU*x[:3]/np.linalg.norm(x[:3])**3]
    for fid in range(50):
        for pi in [1,5,6]:
            s,cfg,camera,times=d.make(fid,pi)
            duration=float(max(times['A'][-1],times['B'][-1]))
            for el in [s['cameras']['A'],s['cameras']['B'],s['targets'][0],s['targets'][1]]:
                r,v=d.c.kepler(el,0)
                sol=solve_ivp(rhs,[0,duration],np.r_[r,v],method='DOP853',rtol=2e-12,atol=1e-7)
                assert sol.success
                rr,vv=d.c.kepler(el,duration)
                errors.append(float(np.linalg.norm(rr-sol.y[:3,-1])));velocity.append(float(np.linalg.norm(vv-sol.y[3:,-1])))
                checked+=1
    assert max(errors)<.05 and max(velocity)<1e-4
    return dict(state_propagations=checked,method='independent Cartesian DOP853',max_position_difference_m=max(errors),
                max_velocity_difference_m_s=max(velocity),rtol=2e-12,atol=1e-7)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--limit',type=int);args=parser.parse_args()
    manifest=json.loads((d.ROOT/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    if args.limit:manifest=manifest[:args.limit]
    groups={s:{e['family_id'] for e in manifest if e['split']==s} for s in ['train','validation','test']}
    assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['test']&groups['validation'])
    reports=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(check_one,e) for e in manifest]
        for i,f in enumerate(concurrent.futures.as_completed(jobs),1):
            reports.append(f.result())
            if i%20==0:print('validated',i,flush=True)
    independent=independent_orbit_check() if not args.limit else None
    output=dict(sequences=len(reports),raw_frames=sum(e['frames_A']+e['frames_B'] for e in manifest),
        split_families={k:len(v) for k,v in groups.items()},all_file_and_frame_hashes_passed=True,
        independent_orbits=independent,per_sequence=sorted(reports,key=lambda x:x['sequence_id']),
        scope='sampled ideal-model and data-integrity validation, not real mission fidelity or continuous collision certification')
    d.c.save_json(d.ROOT/'reports'/('pilot_validation.json' if args.limit else 'validation.json'),output)
    print('PASS',len(reports),'sequences',flush=True)


if __name__=='__main__':main()
