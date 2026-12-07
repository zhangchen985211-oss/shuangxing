"""Selected repeatability, quadrature and noise checks beyond schema checks."""
import json
import numpy as np
import design as d
from generate import simulate_camera


def expected(s,cfg,camera,cam,time,nodes):
    dt,w=d.c.gaussian_nodes(camera,nodes)
    obs=d.observe(s,cfg,camera,cam,time+dt)
    image=np.zeros((camera['height'],camera['width']))
    for k,weight in enumerate(w):
        for uv,e in zip(obs['uv_px'][k],obs['expected_e_pre_crop'][k]):
            d.c.add_psf(image,*uv,e*weight,camera['psf_sigma_px'])
    return image


def main():
    rows=[]
    for fid,pi in [(0,5),(10,7),(2,2),(0,6),(1,6)]:
        s,cfg,camera,times=d.make(fid,pi)
        for cam in ['A','B']:
            for t in times[cam][[0,15,30,45,60]]:
                a=expected(s,cfg,camera,cam,t,5);b=expected(s,cfg,camera,cam,t,21)
                rows.append(dict(family=fid,profile=pi,camera=cam,time_s=float(t),
                    relative_L1=float(np.abs(a-b).sum()/max(b.sum(),1e-12)),expected_e=float(b.sum())))
    # Exact deterministic regeneration of a completed camera stream.
    manifest=json.loads((d.ROOT/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    entry=manifest[0];s,cfg,camera,times=d.make(entry['family_id'],entry['profile_index'])
    raw,_,_=simulate_camera(s,cfg,camera,'A',times['A'],np.random.default_rng(entry['noise_seed_A']))
    original=np.load(d.ROOT/'data'/entry['sequence_id']/'algorithm_input/A.npz')['images']
    assert np.array_equal(raw,original)
    # Constant dark/background synthetic frames: test mean and variance against model.
    rng=np.random.default_rng(d.seed(999,0,99));background=1.025
    draws=np.concatenate([d.c.sample_sensor(np.full((256,256),background),camera,rng).ravel() for _ in range(16)]).astype(float)
    mean=float(draws.mean());variance=float(draws.var());expected_var=background+camera['read_noise_e_rms']**2+1/12
    assert abs(mean-101.025)<.03 and abs(variance-expected_var)<.1
    maximum=max(r['relative_L1'] for r in rows)
    assert maximum<.01,maximum
    d.c.save_json(d.ROOT/'reports/physics_diagnostics.json',dict(exact_regeneration_sequence=entry['sequence_id'],
        exact_regeneration_passed=True,quadrature_5_vs_21_max_relative_L1=maximum,quadrature_samples=rows,
        background_sample_pixels=len(draws),background_mean_dn=mean,background_variance_dn2=variance,
        expected_mean_dn=101.025,expected_variance_dn2=expected_var,
        limitations='Quadrature tested on 50 selected exposures, not every event boundary. Noise test covers unsaturated background.'))
    print('Physics diagnostics PASS; quadrature max relative L1',maximum)


if __name__=='__main__':main()
