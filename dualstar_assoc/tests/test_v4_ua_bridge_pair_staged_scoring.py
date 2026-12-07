"""Exercise the post-lock scoring adapter with fake truth, never live labels."""

from types import SimpleNamespace

import pytest

import run_v4_ua_bridge_pair_staged_scoring as adapter


@pytest.fixture
def bench(tmp_path, monkeypatch):
    pair = adapter.pair
    data = tmp_path / 'data'
    pred = tmp_path / 'predictions'
    score = tmp_path / 'scoring'
    for key, value in {'DATA': data, 'PRED': pred, 'SCORE': score}.items():
        monkeypatch.setattr(pair, key, value)
    pred.mkdir()
    lock_path = pred / pair.LOCK
    lock_path.write_bytes(b'test prediction lock')
    lock_sha = adapter.digest(lock_path)
    scenes = [{'opaque_id': 'S9001', 'n': 6, 'index': 0, 'baseline_km': .3},
              {'opaque_id': 'S9002', 'n': 6, 'index': 1, 'baseline_km': .3}]
    roster = [scene['opaque_id'] for scene in scenes]
    files = {}
    for sid in roster:
        for side in ('A', 'B'):
            relative = f'private_truth/{sid}/{side}_truth.npz'
            path = data / 'payload' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode())
            files[relative] = adapter.digest(path)
    qa = data / 'private/generation_qa.json'
    qa.parent.mkdir()
    qa.write_bytes(pair._bytes({'registration_sha256': 'generation-pin', 'payload_files': files}))
    configs = {arm: {'arm': arm} for arm in pair.ARMS}
    reg = {'scenes': scenes, 'roster': roster, 'jobs': configs, 'scoring': {},
           'generation_qa_sha256': adapter.digest(qa), 'generation_registration_sha256': 'generation-pin',
           'experiment_contract_sha256': 'contract-pin', 'public_manifest_sha256': 'public-pin'}
    verification = {'prediction_lock_sha256': lock_sha}
    receipts = {arm: {sid: ({'status': 'candidate'}, {'arm': arm}, object()) for sid in roster}
                for arm in pair.ARMS}
    monkeypatch.setattr(adapter, '_locked', lambda exp: (reg, {'shared_tracking_sha256': {}}, receipts, verification))
    monkeypatch.setattr(pair.affine, 'formal_unchanged', lambda: None)
    monkeypatch.setattr(adapter, 'read_public_sequence', lambda root, sid: sid)

    reads, state = [], {'decision': 'test'}

    def fake_truth(sid, n, sequence, pins):
        assert adapter.metrics.runner.DATA == data
        assert (score / adapter.AUTH).is_file()
        assert sequence == sid and n == 6
        phase = 'replay' if (score / 'label_access_replay').exists() else 'initial'
        i = roster.index(sid) + 1
        assert (score / f'label_access_{phase}' / f'{i:03}.json').is_file()
        for path, pin in pins.items():
            adapter.require(adapter.digest(data / 'payload' / path) == pin, 'Truth SHA-256 changed')
        reads.append((phase, sid))
        return sid

    def fake_scored(scene, terminal, result, sequence, config, truth):
        assert scene['opaque_id'] == sequence == truth
        assert terminal == {'status': 'candidate'} and result == config
        return {'opaque_id': truth, 'arm': config['arm']}

    def fake_reduce(rows, shared, gate, *, expected_roster):
        assert shared == gate == {} and expected_roster == scenes
        assert all([r['opaque_id'] for r in rows[a]] == roster for a in pair.ARMS)
        return {}, state.copy()

    monkeypatch.setattr(adapter.metrics, '_read_truth', fake_truth)
    monkeypatch.setattr(adapter.scoring, 'scored_row', fake_scored)
    monkeypatch.setattr(adapter.scoring, 'reduce_scores', fake_reduce)
    return SimpleNamespace(score=score, data=data, qa=qa, verification=verification,
                           reg=reg, reads=reads, state=state)


def _register(bench):
    adapter._register({}, adapter.pair._bytes(bench.verification))


def test_register_demands_independent_lock_verification_before_truth_metadata(bench, monkeypatch):
    def forbidden(*args):
        pytest.fail('Truth metadata accessed before verification')

    monkeypatch.setattr(adapter, '_truth_manifest', forbidden)
    with pytest.raises(ValueError, match='Independent read-only prediction verification differs'):
        adapter._register({}, b'wrong')
    assert not bench.score.exists()


def test_changed_qa_stops_before_score_registration(bench):
    bench.qa.write_bytes(b'{}')
    with pytest.raises(ValueError, match='Generation QA pin changed'):
        _register(bench)
    assert not bench.score.exists() and bench.reads == []


def test_independent_replay_reopens_all_archives_and_publishes_only_when_equal(bench):
    _register(bench)
    assert bench.reads == []
    adapter._score({}, 'initial')
    assert not (bench.score / adapter.SUMMARY).exists()
    adapter._score({}, 'replay')
    assert bench.reads == [(phase, sid) for phase in ('initial', 'replay') for sid in bench.reg['roster']]
    summary = adapter.pair._read(bench.score / adapter.SUMMARY)
    assert summary['paired']['decision'] == 'test'
    assert summary['evaluation_sha256'] == adapter.digest(bench.score / adapter.EVALUATION)
    assert summary['evaluation_replay_sha256'] == adapter.digest(bench.score / adapter.REPLAY)


def test_changed_truth_is_logged_but_not_scored(bench):
    _register(bench)
    path = bench.data / 'payload/private_truth/S9001/A_truth.npz'
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Truth SHA-256 changed'):
        adapter._score({}, 'initial')
    assert (bench.score / 'label_access_initial/001.json').is_file()
    assert not (bench.score / adapter.EVALUATION).exists()


def test_different_replay_never_publishes_summary(bench):
    _register(bench)
    adapter._score({}, 'initial')
    bench.state['decision'] = 'different'
    with pytest.raises(ValueError, match='exact locked evaluation bytes'):
        adapter._score({}, 'replay')
    assert len(bench.reads) == 4
    assert not (bench.score / adapter.SUMMARY).exists()
