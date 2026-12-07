from hashlib import sha256
import os

import pytest

from audit_v4_1_g2_preflight import anonymous_roster, scene_view


FILES = ('A.npz', 'B.npz', 'camera.json')
SID = 'S0300'


def _view(tmp_path):
    data = tmp_path / SID / 'algorithm_input'
    data.mkdir(parents=True)
    pins = {}
    for name in FILES:
        (data / name).write_bytes(name.encode())
        pins[f'{SID}/algorithm_input/{name}'] = sha256(name.encode()).hexdigest()
    return tmp_path / SID, data, pins


def test_private_or_unexpected_leaf_cannot_be_mounted(tmp_path):
    scene, data, pins = _view(tmp_path)
    assert scene_view(tmp_path, SID, pins) == scene
    leaked = scene / 'evaluation_only'
    leaked.mkdir()
    with pytest.raises(ValueError, match='scene view tree'):
        scene_view(tmp_path, SID, pins)
    leaked.rmdir()
    (data / 'notes.json').touch()
    with pytest.raises(ValueError, match='leaf set'):
        scene_view(tmp_path, SID, pins)


@pytest.mark.parametrize('mutation', ('symlink', 'hardlink', 'changed'))
def test_aliases_and_modified_inputs_fail_before_launch(tmp_path, mutation):
    _scene, data, pins = _view(tmp_path)
    path = data / 'A.npz'
    if mutation == 'changed':
        path.write_bytes(b'changed')
        err = 'digest mismatch'
    else:
        another = tmp_path / 'external'
        another.write_bytes(path.read_bytes())
        path.unlink()
        (path.symlink_to(another) if mutation == 'symlink' else os.link(another, path))
        err = 'Linked or non-regular'
    with pytest.raises(ValueError, match=err):
        scene_view(tmp_path, SID, pins)


def test_anonymous_manifest_must_be_exact_three_leaf_set_per_scene():
    m = {f'anonymous_stage/S{i:04d}/algorithm_input/{name}': 'a' * 64 for i in range(60) for name in FILES}
    assert anonymous_roster(m) == 60
    del m['anonymous_stage/S0000/algorithm_input/A.npz']
    with pytest.raises(ValueError, match='Incomplete'):
        anonymous_roster(m)
    m['private_truth/S0000/algorithm_input/A.npz'] = 'b' * 64
    with pytest.raises(ValueError, match='Malformed'):
        anonymous_roster(m)
