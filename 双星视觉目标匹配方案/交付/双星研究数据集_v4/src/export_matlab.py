"""Optional interoperability export; original arrays are left unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import savemat
import design as d


def main():
    p=argparse.ArgumentParser();p.add_argument('--sequence',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh MAT export directory')
    args.output.mkdir(parents=True)
    source=d.ROOT/'data'/args.sequence
    for kind in ['algorithm_input','evaluation_only']:(args.output/kind).mkdir()
    camera=json.loads((source/'algorithm_input/camera.json').read_text(encoding='utf-8'))
    for cam in ['A','B']:
        z=np.load(source/'algorithm_input'/f'{cam}.npz',allow_pickle=False)
        savemat(args.output/'algorithm_input'/f'{cam}.mat',dict(images=z['images'],timestamps_s=z['timestamps_s'],K=np.array(camera['K'])),do_compression=True)
        z=np.load(source/'evaluation_only'/f'{cam}_truth.npz',allow_pickle=False)
        savemat(args.output/'evaluation_only'/f'{cam}_truth.mat',{k:z[k] for k in z.files},do_compression=True,long_field_names=True)
    (args.output/'README.txt').write_text('MAT arrays retain [frame,v,u] order. MATLAB example:\nA=load("algorithm_input/A.mat");\nim=squeeze(A.images(1,:,:));\nimagesc(im,[100 610]); axis image; colormap gray;\nCoordinates in truth remain ZERO-based pixel centers; MATLAB array indices are ONE-based.\n',encoding='utf-8')
    print('MAT files exported:',args.output)


if __name__=='__main__':main()
