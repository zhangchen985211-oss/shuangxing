"""Separate sourced-device experiment; never relabel assumed v4 as device data."""
import argparse
import json
from pathlib import Path
import numpy as np
import design as d
from generate import simulate_camera,savez_fast,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--sequence',required=True)
    p.add_argument('--device-json',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    camera,source=d.c.load_device(args.device_json)
    if args.output.exists():raise FileExistsError('Device experiment requires a fresh output directory')
    manifest=json.loads((d.ROOT/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    entry=next(x for x in manifest if x['sequence_id']==args.sequence)
    s,cfg,_,times=d.make(entry['family_id'],entry['profile_index'])
    if cfg['sensor_stress']=='sensor_artifacts':raise ValueError('Use a non-artifact profile for device experiments')
    args.output.mkdir(parents=True)
    inp=args.output/'algorithm_input';truth=args.output/'evaluation_only';inp.mkdir();truth.mkdir()
    d.c.save_json(inp/'camera.json',dict(K=d.c.intrinsic(camera).tolist(),width=camera['width'],height=camera['height'],
                                      exposure_s=camera['exposure_s'],distortion_coefficients=[0.]*5,
                                      pixel_convention='zero-based centers [frame,v,u]',time_convention='synthetic epoch midpoint seconds'))
    for cam in ['A','B']:
        raw,t,stats=simulate_camera(s,cfg,camera,cam,times[cam],np.random.default_rng(entry['noise_seed_'+cam]))
        savez_fast(inp/f'{cam}.npz',images=raw,timestamps_s=times[cam])
        np.savez_compressed(truth/f'{cam}_truth.npz',**t)
        d.c.save_json(truth/f'{cam}_statistics.json',stats)
    d.c.save_json(truth/'configuration.json',dict(base_sequence=entry,scene=d.serial_scene(s),observation=cfg,
        camera=camera,device_sources=source,parameter_class='sourced_device_parameters_with_assumed_target_and_light_model',
        notice='Not real captured imagery. Target shape/reflectance/Sun and ideal Gaussian PSF assumptions remain. Source strings require human audit.'))
    d.c.save_json(args.output/'checksums.json',{p.relative_to(args.output).as_posix():sha(p) for p in args.output.rglob('*') if p.is_file()})
    print('Separate device-parameterized simulation written:',args.output)


if __name__=='__main__':main()
