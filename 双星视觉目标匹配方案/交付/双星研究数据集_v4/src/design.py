"""Frozen, seed-reproducible research design. SI, ideal two-body ECI.

Event truth is measured after propagation, never inferred from profile names.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import orbit_core as c
from legacy_geometry import elements_from_state

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261101
VERSION = '4.0.0-research'
PROFILES = ['control', 'wide_baseline', 'pointing_partial', 'identity_negative',
            'asynchronous', 'projected_crossing', 'physical_interruption', 'sensor_stress']


def seed(fid, profile=0, stream=0):
    return int(np.random.SeedSequence([MASTER_SEED, fid, profile, stream]).generate_state(1)[0])


def family(fid):
    rng = np.random.default_rng(seed(fid))
    ref = np.array([c.RE+rng.uniform(500e3,900e3), rng.uniform(.0005,.003),
                    np.deg2rad(rng.uniform(25,80)), rng.uniform(-np.pi,np.pi),
                    rng.uniform(-np.pi,np.pi), rng.uniform(-np.pi,np.pi)])
    n = [6,8,10,12,16][fid%5]
    lead = rng.uniform(55e3,110e3)
    targets = []
    for j in range(n):
        el=ref.copy()
        el[0]+=rng.uniform(-2000,2000)
        el[1]+=rng.uniform(-1e-4,1e-4)
        el[2]+=rng.uniform(-5e-4,5e-4)
        el[5]+=rng.uniform(.72,1.28)*lead/ref[0]
        targets.append(el)
    return dict(family_id=fid, reference=ref, targets=np.array(targets),
                sun=c.AU*c.unit(c.rtn(ref,0)@np.array([.5,-1.,.2])),
                radius_m=np.full(n,.5), geometric_albedo=np.full(n,.2),
                irradiance=400., background_rate=20.)


def set_observers(s, baseline_km, direction):
    r,v=c.kepler(s['reference'],0)
    center=np.mean([c.kepler(el,0)[0] for el in s['targets']],axis=0)
    los=c.unit(center-r); normal=c.rtn(s['reference'],0)[:,2]
    transverse=c.unit(normal-los*np.dot(normal,los))
    axis={'transverse':transverse,'along_los':los,'oblique_45':c.unit(transverse+los)}[direction]
    omega=np.cross(r,v)/np.dot(r,r)
    s['cameras']={};s['boresight']={}
    for cam,sign in [('A',-1),('B',1)]:
        dr=sign*baseline_km*1000*axis/2
        s['cameras'][cam]=elements_from_state(r+dr,v+np.cross(omega,dr))
        s['boresight'][cam]=c.unit(c.rtn(s['reference'],0).T@(center-r-dr))
    s['baseline_km']=baseline_km;s['direction']=direction


def rotation(s,cfg,cam,t):
    mode=cfg['mode']
    basis=c.rtn(s['reference'],0 if mode=='inertial' or (mode=='mixed' and cam=='B') else t)
    if mode=='centroid':
        pos=c.kepler(s['cameras'][cam],t)[0]
        center=np.mean([c.kepler(el,t)[0] for el in s['targets']],axis=0)
        z=c.unit(center-pos)
    else:
        z=c.unit(basis@s['boresight'][cam])
    up=basis[:,0]
    if abs(np.dot(z,up))>.98: up=basis[:,2]
    x=c.unit(np.cross(z,up));y=np.cross(z,x)
    yaw=cfg.get('yaw_'+cam,0.)
    if cfg.get('sweep') and cam=='B': yaw+=13*np.sin(np.pi*t/120)**2
    jitter=cfg.get('jitter_rad',0.)
    phase=.3 if cam=='A' else 1.7
    return (c.rz(np.deg2rad(cfg['roll_'+cam])) @ c.ry(np.deg2rad(yaw)) @
            c.rx(jitter*np.sin(.31*t+phase)) @ c.ry(jitter*np.sin(.47*t+phase)) @ np.vstack([x,y,z]))


def observe(s,cfg,camera,cam,times):
    n=len(s['targets']);tt=np.asarray(times)
    states=[[c.kepler(el,t) for el in s['targets']] for t in tt]
    p=np.array([[rv[0] for rv in row] for row in states])
    v=np.array([[rv[1] for rv in row] for row in states])
    observer=[c.kepler(s['cameras'][cam],t) for t in tt]
    r=np.array([rv[0] for rv in observer]);vel=np.array([rv[1] for rv in observer])
    rot=np.array([rotation(s,cfg,cam,t) for t in tt])
    rel=p-r[:,None,:];q=np.einsum('tij,tnj->tni',rot,rel)
    hp=np.einsum('ij,tnj->tni',c.intrinsic(camera),q)
    uv=hp[...,:2]/hp[...,2:];distance=np.linalg.norm(rel,axis=2)
    sunlit=np.array([[not c.earth_blocks(x,s['sun']) for x in row] for row in p])
    clear=np.array([[not c.earth_blocks(r[i],x) for x in row] for i,row in enumerate(p)])
    tosun=s['sun']-p
    phase=np.arccos(np.clip(np.sum(c.unit(tosun)*c.unit(-rel),axis=2),-1,1))
    flux=c.photoelectrons(distance,phase,s['radius_m'],s['geometric_albedo'],
                         s['irradiance']*(c.AU/np.linalg.norm(tosun,axis=2))**2,camera)
    flux*=sunlit*clear*(q[...,2]>0)
    fov=(q[...,2]>0)&(uv[...,0]>=-.5)&(uv[...,0]<camera['width']-.5)&(uv[...,1]>=-.5)&(uv[...,1]<camera['height']-.5)
    vis=fov&clear&sunlit
    sep=np.linalg.norm(uv[:,:,None,:]-uv[:,None,:,:],axis=3)
    eligible=vis[:,:,None]&vis[:,None,:]&(~np.eye(n,dtype=bool))[None]
    near=np.where(eligible,sep,np.inf).min(axis=2)
    return dict(time_s=tt,target_position_m=p,target_velocity_m_s=v,
                observer_position_m=r,observer_velocity_m_s=vel,R_eci_to_camera=rot,
                uv_px=uv,depth_m=q[...,2],range_m=distance,phase_rad=phase,sunlit=sunlit,
                earth_clear=clear,center_in_fov=fov,visible_geometry=vis,
                expected_e_pre_crop=flux,nearest_visible_px=near)


def backward_elements(r,v,t):
    el=elements_from_state(r,v)
    el[5]-=np.sqrt(c.MU/el[0]**3)*t
    return el


def make(fid,pi):
    s=family(fid);camera=c.default_camera()
    cfg=dict(profile=PROFILES[pi],mode='rtn',roll_A=0.,roll_B=0.,yaw_A=0.,yaw_B=0.,
             sensor_stress='none',assumption_class='hypothetical_parameters')
    times={cam:np.linspace(0,120,61) for cam in ['A','B']}
    baseline=[.3,3.][fid%2];direction='transverse'
    if pi==1:
        baseline=[30.,100.,200.][fid%3];direction=['transverse','along_los','oblique_45'][fid//3%3]
        cfg['roll_B']=[0.,60.,150.][fid//9%3]
    if pi==2:
        baseline=30.;cfg.update(mode=['rtn','mixed','inertial'][fid%3],roll_B=[30.,90.,150.][fid%3],sweep=True)
    if pi==3:
        baseline=.3
        # Two physical target subgroups, separated in orbital-normal direction.
        # This guarantees room for disjoint FOVs even near an orbital node.
        normal=c.rtn(s['reference'],0)[:,2]
        for j,el in enumerate(s['targets'].copy()):
            r,v=c.kepler(el,0);omega=np.cross(r,v)/np.dot(r,r)
            dr=normal*(-6000 if j<len(s['targets'])//2 else 6000)
            s['targets'][j]=elements_from_state(r+dr,v+np.cross(omega,dr))
        cfg['construction']='two physical orbital-normal subgroups displaced -6km/+6km at epoch'
    if pi==4:
        times['B']=np.linspace(180,300,61);cfg['roll_B']=60.
    if pi==5: baseline=[.3,3.,30.][fid%3];cfg['roll_B']=60.
    if pi==6:
        cfg['mode']='centroid'
        period=2*np.pi*np.sqrt(s['reference'][0]**3/c.MU)
        times={cam:np.linspace(0,period,61) for cam in ['A','B']}
        if fid%2==0:
            # A large orbital-plane separation creates genuine Earth occultation.
            s['targets'][:,2]=s['reference'][2]+np.deg2rad(65.)
            s['targets'][:,3]=s['reference'][3]
            cfg['interruption_type']='earth_line_of_sight'
        else: cfg['interruption_type']='earth_shadow'
    if pi==7:
        stress=['low_photon','saturation','jitter','missing_frames','sensor_artifacts'][fid//10]
        cfg['sensor_stress']=stress
        if stress=='low_photon': camera['exposure_s']=.00005
        if stress=='saturation': camera['exposure_s']=1.
        if stress=='jitter': cfg['jitter_rad']=.0015
        if stress=='missing_frames':
            times['A']=np.delete(times['A'],np.arange(24,32))
            times['B']=np.delete(times['B'],np.arange(29,39))
        if stress=='sensor_artifacts': cfg['artifact_seed']=seed(fid,pi,7)
    set_observers(s,baseline,direction)
    if pi==5:
        t=60.;r,v=c.kepler(s['cameras']['A'],t)
        center=np.mean([c.kepler(el,t)[0] for el in s['targets']],axis=0)
        los=c.unit(center-r);normal=c.rtn(s['reference'],t)[:,2]
        lateral=c.unit(normal-los*np.dot(normal,los));distance=np.linalg.norm(center-r)
        omega=np.cross(r,v)/np.dot(r,r)
        for j,sign in [(0,1),(1,-1)]:
            dr=distance*(1+.18*j)*los
            vv=v+np.cross(omega,dr)+sign*18*lateral
            s['targets'][j]=backward_elements(r+dr,vv,t)
        cfg['construction']='two different ranges share A ray at t=60s; physical separation remains nonzero'
    if pi==3:
        # Place opposite sensor edges in a common angular gap; no target-ID paint.
        obs={cam:observe(s,cfg,camera,cam,times[cam]) for cam in ['A','B']}
        angles={cam:np.rad2deg(np.arctan2((obs[cam]['uv_px'][...,0]-255.5),c.intrinsic(camera)[0,0])) for cam in ['A','B']}
        candidates=[]
        for split in np.linspace(.2,.8,13):
            a=float(np.quantile(angles['A'][0],split));b=float(np.quantile(angles['B'][0],split))
            # yaw shifts projected angular coordinate positively.
            ya=10-a+.3;yb=-10-b-.3
            aa=(angles['A']+ya<10)&(angles['A']+ya>-10)&obs['A']['visible_geometry']
            bb=(angles['B']+yb<10)&(angles['B']+yb>-10)&obs['B']['visible_geometry']
            # Expanded angular boundary conservatively includes the truncated 6-sigma PSF.
            tail_a=(angles['A']+ya<10.3)&(angles['A']+ya>-10.3)&obs['A']['visible_geometry']
            tail_b=(angles['B']+yb<10.3)&(angles['B']+yb>-10.3)&obs['B']['visible_geometry']
            shared=np.sum(tail_a.any(axis=0)&tail_b.any(axis=0));na=aa.any(axis=0).sum();nb=bb.any(axis=0).sum()
            candidates.append(((shared,-min(na,nb),abs(na-nb)),ya,yb))
        _,cfg['yaw_A'],cfg['yaw_B']=min(candidates)
    return s,cfg,camera,times


def recovered(mask):
    """Per-target sample triple true ... false ... true (not a detected track)."""
    result=[]
    for j in range(mask.shape[1]):
        ix=np.flatnonzero(mask[:,j])
        if len(ix)>1 and np.any(~mask[ix[0]:ix[-1]+1,j]): result.append(j+1)
    return result


def measure(s,cfg,camera,times):
    o={cam:observe(s,cfg,camera,cam,times[cam]) for cam in ['A','B']}
    a=o['A'];b=o['B'];va=a['visible_geometry'];vb=b['visible_geometry']
    ia=va.any(axis=0);ib=vb.any(axis=0)
    shared=list(np.flatnonzero(ia&ib)+1)
    both_times=np.intersect1d(times['A'],times['B'])
    simultaneous=0
    if len(both_times):
        ax=np.searchsorted(times['A'],both_times);bx=np.searchsorted(times['B'],both_times)
        simultaneous=int(np.sum(va[ax]&vb[bx]))
    crossings=[];merges=[];motion=[];ranges=[];baseline_ratio=[]
    for cam in ['A','B']:
        d=o[cam];v=d['visible_geometry'];uv=d['uv_px']
        motion.extend(np.linalg.norm(np.diff(uv,axis=0),axis=2)[v[1:]&v[:-1]].tolist())
        ranges.extend(d['range_m'][v].tolist())
        for j in range(v.shape[1]):
            for k in range(j+1,v.shape[1]):
                dist=np.linalg.norm(uv[:,j]-uv[:,k],axis=1)
                close=(dist<2.355*camera['psf_sigma_px'])&v[:,j]&v[:,k]
                if close.any():
                    merges.append([cam,j+1,k+1,int(close.sum())])
                    ix=np.flatnonzero(close);sep=(dist>4*camera['psf_sigma_px'])&v[:,j]&v[:,k]
                    if sep[:ix[0]].any() and sep[ix[-1]+1:].any():crossings.append([cam,j+1,k+1])
    for t in np.linspace(0,120,13):
        ar=c.kepler(s['cameras']['A'],t)[0];br=c.kepler(s['cameras']['B'],t)[0]
        center=np.mean([c.kepler(el,t)[0] for el in s['targets']],axis=0)
        mid=(ar+br)/2;los=c.unit(center-mid);delta=br-ar
        baseline_ratio.append(np.linalg.norm(delta-los*np.dot(delta,los))/np.linalg.norm(center-mid))
    return dict(target_count=len(ia),visible_ids_A=int(ia.sum()),visible_ids_B=int(ib.sum()),
                shared_ids_anytime=[int(x) for x in shared],simultaneous_common_observations=simultaneous,
                common_timestamp_count=len(both_times),geometric_observations_A=int(va.sum()),geometric_observations_B=int(vb.sum()),
                crossing_separate_merge_separate=crossings,close_projected_pairs=merges,
                fov_recovery={cam:recovered(o[cam]['center_in_fov']) for cam in o},
                earth_clear_recovery={cam:recovered(o[cam]['earth_clear']) for cam in o},
                sunlit_recovery={cam:recovered(o[cam]['sunlit']) for cam in o},
                geometric_recovery={cam:recovered(o[cam]['visible_geometry']) for cam in o},
                median_step_px=float(np.median(motion)) if motion else None,
                visible_range_min_m=float(min(ranges)) if ranges else None,
                visible_range_max_m=float(max(ranges)) if ranges else None,
                transverse_baseline_range_ratio_median=float(np.median(baseline_ratio))),o


def serial_scene(s):
    return {k:({kk:vv.tolist() for kk,vv in v.items()} if isinstance(v,dict) else
               v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items()}


def fingerprint():
    h=hashlib.sha256()
    for name in ['design.py','orbit_core.py','legacy_geometry.py','generate.py']:
        path=ROOT/'src'/name
        h.update(name.encode());h.update(path.read_bytes() if path.exists() else b'not-yet-created')
    return h.hexdigest()


def preflight():
    (ROOT/'configs').mkdir(exist_ok=True);(ROOT/'reports').mkdir(exist_ok=True)
    order=np.random.default_rng(seed(999,0,1)).permutation(50)
    splits={int(f):('train' if i<35 else 'validation' if i<40 else 'test') for i,f in enumerate(order)}
    ids=np.random.default_rng(seed(999,0,2)).permutation(400)+1
    manifest=[];failures=[]
    for fid in range(50):
        for pi in range(8):
            s,cfg,camera,times=make(fid,pi);m,_=measure(s,cfg,camera,times)
            sid=f'S{ids[fid*8+pi]:04d}'
            checks={
                'negative_disjoint_both_nonempty': pi!=3 or (not m['shared_ids_anytime'] and min(m['visible_ids_A'],m['visible_ids_B'])>=2),
                'asynchronous_identity_overlap':pi!=4 or (m['common_timestamp_count']==0 and len(m['shared_ids_anytime'])>=2),
                'constructed_crossing_observed':pi!=5 or any(x[0]=='A' and x[1:]==[1,2] for x in m['crossing_separate_merge_separate']),
                'interruption_recovery':pi!=6 or bool(m['earth_clear_recovery']['A'] if fid%2==0 else m['sunlit_recovery']['A']),
                'partial_or_fov_event':pi!=2 or bool(m['fov_recovery']['B']) or len(m['shared_ids_anytime'])<m['target_count']}
            if not all(checks.values()): failures.append(dict(sid=sid,family_id=fid,profile=pi,checks=checks))
            entry=dict(sequence_id=sid,family_id=fid,profile_index=pi,profile=PROFILES[pi],split=splits[fid],
                       noise_seed_A=seed(fid,pi,11),noise_seed_B=seed(fid,pi,12),
                       frames_A=len(times['A']),frames_B=len(times['B']),metrics=m,acceptance=checks)
            manifest.append(entry)
        print('preflight family',fid,'failures',len(failures),flush=True)
    c.save_json(ROOT/'configs/manifest.json',dict(version=VERSION,master_seed=MASTER_SEED,sequences=manifest))
    c.save_json(ROOT/'configs/splits.json',{split:[x['sequence_id'] for x in manifest if x['split']==split] for split in ['train','validation','test']})
    c.save_json(ROOT/'reports/preflight.json',dict(sequences=len(manifest),families=50,failed_acceptance=failures))
    return failures


if __name__=='__main__':
    raise SystemExit(bool(preflight()))
