"""Select fixtures use no data outside temporary directories."""

from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_1_select as run
import v4_1_select_chain as chain
from v4_1_select_inputs import Inputs, TRUTH_NAMES, select_rows
import v4_1_select_score as score
from dualstar.evaluation.v4_candidate_metrics import TruthCamera
from dualstar.io.v4_reader import PIXEL_CONVENTION, PUBLIC_FILES, TIME_CONVENTION
from v4_candidate_artifacts import ROOT, digest, load, write
from v4_f0_worker import namespace_ids

SID = 'S1901'


def metadata():
    spec = run.sealed.batch
    rows = [{'n': n, 'index': i, 'role': spec.ROLES[i // 10], 'baseline_km': 3., 'opaque_id': f'S{j:04d}',
             'seeds': {'not_to_be_forwarded': j}} for j, (n, i) in enumerate(spec.SLOTS)]
    split = [{k: r[k] for k in ('n', 'index', 'role')} for r in rows]
    anon = {f'anonymous_stage/{r["opaque_id"]}/algorithm_input/{p}': 'a' * 64 for r in rows for p in PUBLIC_FILES}
    truth = {f'private_truth/{r["opaque_id"]}/{p}': 'b' * 64 for r in rows for p in TRUTH_NAMES}
    return {'rows': rows}, split, anon, {**anon, **truth}


def test_select_manifest_filters_by_locked_role_and_carries_no_seeds():
    rows = select_rows(*metadata())
    assert list(rows) == [f'S{i:04d}' for i in (*range(10), *range(30, 40))]
    assert [r['n'] for r in rows.values()] == [6] * 10 + [8] * 10
    assert all(set(r) == {'n', 'baseline_km', 'public_sha256', 'truth_sha256'} for r in rows.values())


@pytest.mark.parametrize('tamper', ('slot', 'role', 'duplicate', 'missing-truth', 'anonymous-hash'))
def test_select_metadata_must_match_all_locked_roles_without_reading_payloads(tamper):
    lineage, split, anon, files = metadata()
    if tamper == 'slot':
        split[0]['index'] = 42
    elif tamper == 'role':
        lineage['rows'][0]['role'] = split[0]['role'] = 'check'
    elif tamper == 'duplicate':
        lineage['rows'][0]['opaque_id'] = lineage['rows'][1]['opaque_id']
    elif tamper == 'missing-truth':
        del files['private_truth/S0059/B_truth.npz']
    else:
        paths = sorted(anon)
        files[paths[-1]] = 'c' * 64
    with pytest.raises(ValueError):
        select_rows(lineage, split, anon, files)


@pytest.mark.parametrize('role', ['check', 'test', 'train'])
def test_no_grant_for_another_role(role):
    with pytest.raises(ValueError, match='not authorized'):
        run.role_grant(role)


def fixture(root, sids=(SID,)):
    r = root / 'run'
    r.mkdir()
    (r / 'cold').mkdir()
    public = root / 'public'
    rows = {}
    for sid in sids:
        folder = public / sid / 'algorithm_input'
        folder.mkdir(parents=True)
        for p in PUBLIC_FILES:
            (folder / p).write_bytes(p.encode())
        rows[sid] = {'n': 6, 'public_sha256': {f'{sid}/algorithm_input/{p}': digest(folder / p) for p in PUBLIC_FILES},
                     'truth_sha256': dict.fromkeys(TRUTH_NAMES, 'a' * 64)}
    inputs = Inputs('dev_only', public, root / 'private-not-readable', rows)
    for fname, payload in [('inputs.json', inputs.document()), ('registration.json', {}), ('grant.json', {}),
                           ('job.json', chain.frozen_job()), ('launch.json', {'host_namespaces': namespace_ids()})]:
        write(r / fname, payload)
    return r, inputs


def test_worker_arguments_contain_one_read_only_scene_and_neutral_config(tmp_path):
    r, inputs = fixture(tmp_path)
    argv = chain.command(r, inputs.public / SID, r / 'output')
    assert argv.count('/input/' + SID) == 1
    assert all(p not in argv for p in (str(inputs.private), str(inputs.public), 'select', 'dev_only', 'check', 'test'))
    assert 'role' not in load(r / 'job.json') and 'release_authorized' not in load(r / 'job.json')
    assert '--unshare-all' in argv and '--clearenv' in argv
    assert argv[argv.index('/input/' + SID)-2] == '--ro-bind'
    assert f'--as={2**31}:{2**31}' in argv
    assert next(argv[i+1] for i, p in enumerate(argv) if p == '--ro-bind' and argv[i+2] == '/app/' + chain.WORKER) == str(r / 'app' / chain.WORKER)


def simulated_child(monkeypatch, r, *, late=False, malformed=False):
    ticks = iter((0., .01, 61. if not late and not malformed else .5, 60.))
    monkeypatch.setattr(chain, 'monotonic', lambda: next(ticks))

    def spawn(*_, **__):
        payload = r / 'cold' / SID / 'payload'
        if malformed:
            (payload / 'extra.json').write_text('{}')
        elif late:
            write(payload / 'result.json', {'prediction': 'not to be scored'})
        else:
            (payload / 'result.pending').write_text('partial, not json')
            raise subprocess.TimeoutExpired('fixture-timeout', 60)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(chain.subprocess, 'run', spawn)
    if late:
        monkeypatch.setattr(chain, 'public_sequence', lambda *_: None)
        monkeypatch.setattr(chain, 'validate_result', lambda *_: 'candidate')


@pytest.mark.parametrize('late', (False, True))
def test_killed_or_late_post_validation_candidate_never_supplies_scoring_edges(tmp_path, monkeypatch, late):
    r, inputs = fixture(tmp_path)
    simulated_child(monkeypatch, r, late=late)
    term = chain.run_scene(r, inputs, SID, digest(r / 'grant.json'))
    assert term['status'] == 'wall_timeout'
    assert term['start_to_verified_commit_s'] == (60. if late else None)
    lock = chain.seal_predictions(r, inputs)
    sha, rows = chain.verify_predictions(r, inputs)
    assert lock == sha and rows == {SID: (term, None)}
    labels = TruthCamera(np.asarray(chain.TIMESTAMPS), frozenset({1}), ({1: (0., 0.)},) * 61, (frozenset({1}),) * 61)
    result = score.score_terminal(term, None, {'A': labels, 'B': labels})
    assert not result['scene_exact'] and not result['prediction_present'] and result['edges']['FN'] == 1
    assert result['edges']['FP'] == 0 and result['detections'] is None and result['losses'] is None
    assert score.summarize([{'score': result, 'reason_codes': ['WORKER_TIMEOUT'], 'time_s': None,
                             'terminal': term['status'], 'n': 6}])['families'] == 1


def test_bad_worker_artifact_stops_role_instead_of_becoming_a_timeout(tmp_path, monkeypatch):
    r, inputs = fixture(tmp_path)
    simulated_child(monkeypatch, r, malformed=True)
    with pytest.raises(ValueError, match='Unexpected worker artifact'):
        chain.run_scene(r, inputs, SID, digest(r / 'grant.json'))
    assert load(r / 'cold' / SID / 'terminal.json')['status'] == 'integrity_stop'
    with pytest.raises(ValueError, match='Invalid role terminal'):
        chain.seal_predictions(r, inputs)


@pytest.mark.parametrize('defect', ('unlocked', 'missing-scene', 'tampered-terminal', 'changed-public'))
def test_evaluator_never_opens_any_truth_with_bad_lock(tmp_path, monkeypatch, defect):
    r, inputs = fixture(tmp_path)
    simulated_child(monkeypatch, r)
    chain.run_scene(r, inputs, SID, digest(r / 'grant.json'))
    if defect != 'unlocked':
        chain.seal_predictions(r, inputs)
    folder = r / 'cold' / SID
    if defect == 'missing-scene':
        shutil.rmtree(folder)
    elif defect == 'tampered-terminal':
        with (folder / 'terminal.json').open('a') as f:
            f.write('\n')
    elif defect == 'changed-public':
        (inputs.public / SID / 'algorithm_input/A.npz').write_text('changed')
    monkeypatch.setattr(score, 'read_role_truth', lambda *_: pytest.fail('Attempted to open labels with invalid role predictions'))
    with pytest.raises((ValueError, FileNotFoundError)):
        score.evaluate_locked(r, inputs, 'score')
    assert not (r / 'score').exists()


def test_formal_label_adapter_uses_pinned_g1_fields_with_no_render_metadata(tmp_path):
    private = tmp_path / 'truth'
    folder = private / SID
    folder.mkdir(parents=True)
    times = np.asarray(chain.TIMESTAMPS)
    f, n = len(times), 6
    K = np.array([[50., 0., 256.], [0., 50., 256.], [0., 0., 1.]])
    observer = np.tile([7e6, 0., 0.], (f, 1))
    targets = np.tile(np.c_[7e6 + 40 * np.arange(n), np.zeros(n), np.full(n, 300.)], (f, 1, 1))
    q = targets - observer[:, None, :]
    h = q @ K.T
    fields = {'time_s': times, 'target_id': np.arange(1, n + 1), 'visible_geometry': np.ones((f, n), dtype=bool),
              'uv_px': h[..., :2] / h[..., 2:], 'expected_e_on_sensor': np.full((f, n), 30.), 'nearest_visible_px': np.full((f, n), 20/3.),
              'observer_position_m': observer, 'observer_velocity_m_s': np.ones((f, 3)), 'target_position_m': targets,
              'target_velocity_m_s': np.ones((f, n, 3)), 'R_eci_to_camera': np.tile(np.eye(3), (f, 1, 1)), 'depth_m': q[..., 2],
              'exposure_node_time_s': times[:, None] + np.arange(-2, 3)*.02, 'exposure_weights': np.full(5, .2)}
    pins = {}
    for p, lo in zip(TRUTH_NAMES, (101, 201), strict=True):
        np.savez(folder / p, **fields, local_truth_track_id=lo + np.arange(n)[::-1])
        pins[p] = digest(folder / p)
    data = SimpleNamespace(timestamps_s=times)
    seq = SimpleNamespace(a=data, b=data, camera=SimpleNamespace(exposure_s=.1, width=512, height=512, intrinsics=K))
    inputs = Inputs('select', tmp_path / 'unused', private, {SID: {'n': n, 'truth_sha256': pins}})
    assert not (folder / 'render.json').exists()
    assert set(score.read_role_truth(inputs, SID, seq)['A'].geometry[22]) == set(range(1, n+1))
    pins['B_truth.npz'] = 'f' * 64
    with pytest.raises(ValueError, match='label changed'):
        score.read_role_truth(inputs, SID, seq)


@pytest.mark.skipif(sys.executable != run.sealed.PYTHON or not Path('/usr/bin/bwrap').exists(), reason='real worker on the project runtime')
def test_actual_isolated_cold_worker_refuses_blank_synthetic_scene(tmp_path):
    r, inputs = fixture(tmp_path)
    data = inputs.public / SID / 'algorithm_input'
    time = np.array(chain.TIMESTAMPS)
    image = np.zeros((61, 512, 512), dtype=np.uint16)
    for side in ('A', 'B'):
        np.savez_compressed(data / (side + '.npz'), images=image, timestamps_s=time)
    cfg = data / 'camera.json'
    cfg.unlink()
    write(cfg, {'K': [[500., 0., 255.5], [0., 500., 255.5], [0., 0., 1.]], 'width': 512, 'height': 512, 'exposure_s': .25,
                'distortion_coefficients': [0.]*5, 'time_convention': TIME_CONVENTION, 'pixel_convention': PIXEL_CONVENTION})
    inputs.rows[SID]['public_sha256'] = {f'{SID}/algorithm_input/{p}': digest(data / p) for p in PUBLIC_FILES}
    inputs_file = r / 'inputs.json'
    inputs_file.unlink()
    write(inputs_file, inputs.document())
    chain.snapshot(r, {p: digest(ROOT / p) for p in chain.APP})
    term = chain.run_scene(r, inputs, SID, digest(r / 'grant.json'))
    assert term['status'] == 'refused' and 0 < term['start_to_verified_commit_s'] < 60
    payload = load(r / 'cold' / SID / 'payload/result.json')
    assert not payload['admission']['admitted'] and payload['prediction'] is None and payload['failure'] is None
    with pytest.raises(ValueError, match='without admission'):
        chain.validate_result(r, SID, {**payload, 'prediction': {'state': 'candidate_only'}}, chain.public_sequence(inputs, SID))
    chain.seal_predictions(r, inputs)
    assert chain.verify_predictions(r, inputs)[1][SID][0] == term


def test_solver_timeout_keeps_validated_frontend_but_suppresses_candidate_edges():
    labels = TruthCamera(np.asarray(chain.TIMESTAMPS), frozenset({1}), ({1: (0., 0.)},) * 61, (frozenset({1}),) * 61)
    frames = [{'camera': side, 'frame': i, 'timestamp_s': float(2*i), 'peaks': []} for side in ('A', 'B') for i in (22, 38)]
    data = {'tracking': {'frames': frames, 'variants': [{'tracking': {s: {'tracks': []} for s in ('A', 'B')}}]},
            'admission': {'admitted': True}, 'prediction': {'state': 'candidate_only', 'predicted_mapping': [[1, 1]]}}
    result = score.score_terminal({'status': 'solver_timeout'}, data, {'A': labels, 'B': labels})
    assert not result['scene_exact'] and not result['prediction_present'] and result['declared_edges'] == 0
    assert result['losses']['front_end'] == 1 and result['edges']['FN'] == 1
