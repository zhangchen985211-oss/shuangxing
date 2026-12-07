"""Interoperability smoke test: MAT and PNG preserve the raw research input."""
import numpy as np
from PIL import Image
from scipy.io import loadmat
import design as d


def main():
    source=d.ROOT/'data/S0274/algorithm_input'
    for cam in ['A','B']:
        original=np.load(source/f'{cam}.npz')
        exported=loadmat(d.ROOT/'examples/control_mat/algorithm_input'/f'{cam}.mat')
        assert np.array_equal(original['images'],exported['images'])
        assert np.array_equal(original['timestamps_s'],exported['timestamps_s'].ravel())
        for i,im in enumerate(original['images']):
            path=d.ROOT/'examples/control_png/raw_16bit'/cam/f'{i:04d}.png'
            assert path.read_bytes()[24]==16
            with Image.open(path) as p:assert np.array_equal(np.array(p),im)
        truth=loadmat(d.ROOT/'examples/control_mat/evaluation_only'/f'{cam}_truth.mat')
        orig=np.load(d.ROOT/'data/S0274/evaluation_only'/f'{cam}_truth.npz')
        assert np.array_equal(truth['uv_px'],orig['uv_px'])
    with Image.open(d.ROOT/'examples/control_png/preview.gif') as gif:assert gif.n_frames==61
    d.c.save_json(d.ROOT/'reports/export_validation.json',dict(sequence='S0274',png_frames_checked=122,
        PNG_IHDR_16bit=True,MAT_images_and_timestamps_equal=True,MAT_uv_truth_equal=True,GIF_frames=61))
    print('PNG / MAT / GIF export checks PASS')


if __name__=='__main__':main()
