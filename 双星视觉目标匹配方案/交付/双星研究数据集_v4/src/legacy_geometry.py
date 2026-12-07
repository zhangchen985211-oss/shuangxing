"""Controlled orbital observation configurations for dataset coverage research.
Core model is copied from v2; the original v2 dataset is never modified.
"""
from pathlib import Path
import numpy as np
import orbit_core as core

ROOT = Path(__file__).resolve().parent
TIMES = np.arange(0., 121., 2.)
SEED = 20261101
BASELINES_KM = [0.3, 3., 30., 100.]
DIRECTIONS = ['transverse', 'along_los', 'oblique_45']
MODES = ['rtn_lock', 'inertial_lock', 'mixed']
ROLLS_DEG = [0., 60., 150.]
FIELDS = ['centered', 'edge_B', 'split_fields']


def elements_from_state(r, v):
    rn = np.linalg.norm(r)
    h = np.cross(r, v); hn = core.unit(h)
    n = np.cross([0.,0.,1.], h); nn = core.unit(n)
    evec = ((np.dot(v,v)-core.MU/rn)*r-np.dot(r,v)*v)/core.MU
    e = np.linalg.norm(evec)
    if not (1e-9 < e < 0.95) or np.linalg.norm(n) < 1e-8:
        raise ValueError('This study requires noncircular, nonequatorial elliptic states')
    en = evec/e
    a = 1/(2/rn-np.dot(v,v)/core.MU)
    inc = np.arccos(np.clip(hn[2],-1,1))
    node = np.arctan2(n[1],n[0])
    peri = np.arctan2(np.dot(np.cross(nn,en),hn),np.dot(nn,en))
    nu = np.arctan2(np.dot(np.cross(en,core.unit(r)),hn),np.dot(en,core.unit(r)))
    eccentric = np.arctan2(np.sqrt(1-e*e)*np.sin(nu),e+np.cos(nu))
    mean = eccentric-e*np.sin(eccentric)
    el=np.array([a,e,inc,node,peri,mean])
    rr,vv=core.kepler(el,0.)
    assert np.linalg.norm(rr-r) < 1e-5
    assert np.linalg.norm(vv-v) < 1e-8
    if a*(1-e) <= core.RE+200000:
        raise ValueError('Perigee is outside this study altitude envelope')
    return el


def family(family_id):
    rng = np.random.default_rng(SEED+1000*family_id)
    alt = [500000.,600000.,800000.][family_id]
    inc = [35.,51.6,70.][family_id]
    ref=np.array([core.RE+alt,.001,np.deg2rad(inc),.35+.2*family_id,.52,.2+.3*family_id])
    targets=[]
    for j in range(8):
        el=ref.copy()
        el[0]+=rng.uniform(-1300.,1300.)
        el[1]+=rng.uniform(-7e-5,7e-5)
        el[2]+=rng.uniform(-3e-4,3e-4)
        el[5]+=rng.uniform(48000.,82000.)/ref[0]
        targets.append(el)
    return dict(family_id=family_id,reference=ref,targets=np.array(targets),
        sun=core.AU*core.unit(core.rtn(ref,0)@np.array([.5,-1.,.2])),
        radius_m=np.full(8,.5),geometric_albedo=np.full(8,.2),irradiance=400.,background_rate=20.)


def geometry(family_id, baseline_km, direction):
    scene=family(family_id)
    ref=scene['reference']
    r0,v0=core.kepler(ref,0.)
    target0=np.array([core.kepler(el,0.)[0] for el in scene['targets']])
    center=target0.mean(axis=0)
    los=core.unit(center-r0)
    normal=core.rtn(ref,0.)[:,2]
    transverse=core.unit(normal-los*np.dot(normal,los))
    axis={'transverse':transverse,'along_los':los,'oblique_45':core.unit(transverse+los)}[direction]
    omega=np.cross(r0,v0)/np.dot(r0,r0)
    scene['cameras']={};scene['boresight']={}
    for cam,sign in [('A',-1.),('B',1.)]:
        dr=sign*baseline_km*1000*axis/2
        scene['cameras'][cam]=elements_from_state(r0+dr,v0+np.cross(omega,dr))
        scene['boresight'][cam]=core.unit(core.rtn(ref,0.).T@(center-r0-dr))
    scene['baseline_km']=baseline_km;scene['direction']=direction
    scene['axis_eci_at_t0']=axis
    return scene


def config(scene,mode,roll_deg,field):
    identifier=f'f{scene["family_id"]}_b{scene["baseline_km"]:g}_{scene["direction"]}_{mode}_r{roll_deg:g}_{field}'
    return dict(case_id=identifier,family_id=scene['family_id'],baseline_km=scene['baseline_km'],
        direction=scene['direction'],mode=mode,roll_deg=roll_deg,field=field)


def camera_rotation(scene,cam,t,cfg):
    inertial=cfg['mode']=='inertial_lock' or (cfg['mode']=='mixed' and cam=='B')
    basis=core.rtn(scene['reference'],0. if inertial else t)
    z=core.unit(basis@scene['boresight'][cam])
    up=basis[:,0]
    x=core.unit(np.cross(z,up));y=np.cross(z,x)
    rotation=np.vstack([x,y,z])
    yaw=0.
    if cfg['field']=='edge_B' and cam=='B': yaw=9.8
    if cfg['field']=='split_fields': yaw=10.5 if cam=='A' else -10.5
    roll=cfg['roll_deg'] if cam=='B' else 0.
    # Pointing policies are specified kinematically; no torque/actuator dynamics claimed.
    return core.rz(np.deg2rad(roll))@core.ry(np.deg2rad(yaw))@rotation


def cached_states(scene,times=TIMES):
    out=dict(time_s=times,reference_rtn=np.array([core.rtn(scene['reference'],t) for t in times]))
    target_states=[[core.kepler(el,t) for el in scene['targets']] for t in times]
    out['target_position']=np.array([[p[0] for p in row] for row in target_states])
    out['target_velocity']=np.array([[p[1] for p in row] for row in target_states])
    for cam in ['A','B']:
        states=[core.kepler(scene['cameras'][cam],t) for t in times]
        out[cam+'_position']=np.array([x[0] for x in states])
        out[cam+'_velocity']=np.array([x[1] for x in states])
    return out


def observe(scene,cfg,camera,times=TIMES,states=None):
    if states is None: states=cached_states(scene,times)
    k=core.intrinsic(camera);p=states['target_position'];observations={}
    sunlit=np.array([[not core.earth_blocks(pos,scene['sun']) for pos in row] for row in p])
    for cam in ['A','B']:
        center=states[cam+'_position']
        rotations=np.array([camera_rotation(scene,cam,t,cfg) for t in times])
        relative=p-center[:,None,:]
        q=np.einsum('tij,tnj->tni',rotations,relative)
        hp=np.einsum('ij,tnj->tni',k,q)
        uv=hp[:,:,:2]/hp[:,:,2:]
        distance=np.linalg.norm(relative,axis=2)
        tosun=scene['sun']-p
        alpha=np.arccos(np.clip(np.sum(core.unit(tosun)*core.unit(-relative),axis=2),-1,1))
        clear=np.array([[not core.earth_blocks(center[t],pos) for pos in row] for t,row in enumerate(p)])
        illuminated=scene['irradiance']*(core.AU/np.linalg.norm(tosun,axis=2))**2
        signal=core.photoelectrons(distance,alpha,scene['radius_m'],scene['geometric_albedo'],illuminated,camera)
        signal*=sunlit*clear*(q[:,:,2]>0)
        fov=(q[:,:,2]>0)&(uv[:,:,0]>=-.5)&(uv[:,:,0]<camera['width']-.5)&(uv[:,:,1]>=-.5)&(uv[:,:,1]<camera['height']-.5)
        visible=fov&sunlit&clear
        sep=np.linalg.norm(uv[:,:,None,:]-uv[:,None,:,:],axis=3)
        offdiag=~np.eye(len(scene['targets']),dtype=bool)[None,:,:]
        eligible=offdiag&visible[:,:,None]&visible[:,None,:]
        nearest=np.where(eligible,sep,np.inf).min(axis=2)
        observations[cam]=dict(uv=uv,range=distance,phase=alpha,sunlit=sunlit,clear=clear,fov=fov,
            visible=visible,signal=signal,nearest_px=nearest,rotation=rotations,depth=q[:,:,2])
    return observations,states


def longest_run(mask):
    count=best=0
    for value in mask:
        count=count+1 if value else 0
        best=max(best,count)
    return best


def metrics(scene,cfg,c,obs,states):
    a,b=obs['A'],obs['B']
    common=a['visible']&b['visible'];union=a['visible']|b['visible']
    na=a['visible'].sum(axis=1);nb=b['visible'].sum(axis=1);nc=common.sum(axis=1)
    spacing=2.355*c['psf_sigma_px']
    isolated=common&(a['nearest_px']>spacing)&(b['nearest_px']>spacing)
    frame_motion=[]
    endpoint=[]
    saturated=[]
    for o in [a,b]:
        v=o['visible']
        d=np.linalg.norm(np.diff(o['uv'],axis=0),axis=2)
        frame_motion.extend(d[(v[1:]&v[:-1])].tolist())
        d=np.linalg.norm(o['uv'][-1]-o['uv'][0],axis=1)
        endpoint.extend(d[v[0]&v[-1]].tolist())
        # Analytic center-peak proxy; rendering evaluates actual pixel integration.
        peak=o['signal']/(2*np.pi*c['psf_sigma_px']**2)
        saturated.extend((peak[v]>c['full_well_e']).tolist())
    bv=states['B_position']-states['A_position']
    target_center=states['target_position'].mean(axis=1)
    middle=(states['A_position']+states['B_position'])/2
    u=core.unit(target_center-middle)
    bp=np.linalg.norm(bv-u*np.sum(bv*u,axis=1)[:,None],axis=1)
    rr=(np.median(a['range'],axis=1)+np.median(b['range'],axis=1))/2
    shared_targets=int(np.sum([longest_run(common[:,j])>=5 for j in range(common.shape[1])]))
    ids_a=a['visible'].any(axis=0);ids_b=b['visible'].any(axis=0)
    shared_anytime=int(np.sum(ids_a&ids_b))
    rawj=float(common.sum()/union.sum()) if union.sum() else None
    m={**cfg,'mean_visible_A':float(na.mean()),'mean_visible_B':float(nb.mean()),
        'mean_common_targets':float(nc.mean()),'min_common_targets':int(nc.min()),'max_common_targets':int(nc.max()),
        'common_over_union':rawj,'shared_tracks_5_consecutive_samples':shared_targets,
        'shared_ids_anytime':shared_anytime,'visible_ids_A':int(ids_a.sum()),'visible_ids_B':int(ids_b.sum()),
        'shared_track_ids_5_samples_each':int(np.sum((a['visible'].sum(axis=0)>=5)&(b['visible'].sum(axis=0)>=5))),
        'isolated_common_observation_fraction':float(isolated.sum()/common.sum()) if common.sum() else None,
        'median_adjacent_displacement_px':float(np.median(frame_motion)) if frame_motion else None,
        'median_endpoint_displacement_px':float(np.median(endpoint)) if endpoint else None,
        'perpendicular_baseline_over_range_median':float(np.median(bp/rr)),
        'baseline_start_km':float(np.linalg.norm(bv[0])/1000),
        'range_min_km':float(min(a['range'].min(),b['range'].min())/1000),
        'saturation_peak_proxy_fraction':float(np.mean(saturated)) if saturated else None,
        'both_cameras_nonempty_frame_fraction':float(np.mean((na>0)&(nb>0))),
        'zero_common_frame_fraction':float(np.mean(nc==0)),
        'visibility_A_changes':int(np.sum(np.diff(a['visible'].astype(int),axis=0)!=0)),
        'visibility_B_changes':int(np.sum(np.diff(b['visible'].astype(int),axis=0)!=0))}
    if union.sum()==0: bucket='both_empty'
    elif common.sum()==0: bucket='no_simultaneous_common'
    elif rawj<.75: bucket='partial_common'
    else: bucket='high_common'
    m['visibility_bucket']=bucket
    return m


def state_parameters(scene):
    return dict(family_id=scene['family_id'],reference=scene['reference'].tolist(),
        target_elements=scene['targets'].tolist(), camera_elements={k:v.tolist() for k,v in scene['cameras'].items()},
        boresight_reference_RTN={k:v.tolist() for k,v in scene['boresight'].items()},
        sun_eci_m=scene['sun'].tolist(),radius_m=scene['radius_m'].tolist(),geometric_albedo=scene['geometric_albedo'].tolist(),
        baseline_km=scene['baseline_km'],direction=scene['direction'])
