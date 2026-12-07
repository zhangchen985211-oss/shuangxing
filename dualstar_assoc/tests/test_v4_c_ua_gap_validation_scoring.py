from copy import deepcopy

import pytest

import run_v4_c_ua_gap_validation_scoring_20261130 as scorer


trial = scorer.trial


@pytest.fixture
def score_inputs():
    primary = trial.load(trial.RUN / 'registration.json')['primary_contrast']
    criterion = {'primary': primary, 'commit_wall_limit_s': 60.0, 'affine_wall_limit_s': 2.0}
    scenes = [{'opaque_id': f'S{i:04}', 'n': n, 'index': j, 'baseline_km': b}
              for i, (n, j, b) in enumerate(trial.SLOTS)]
    rows = {arm: [] for arm in trial.ARMS}
    decisions = []
    for i, scene in enumerate(scenes):
        sid, n = scene['opaque_id'], scene['n']
        for arm in trial.ARMS:
            refused = (arm == 'C' and i in (0, 1)) or i == 4
            exact = i == 2 or (arm == 'UA' and i in (0, 1))
            tp = 0 if refused else n if exact else n - 2
            fp = int(arm == 'UA' and i == 3)
            status = 'refused' if refused else 'candidate'
            rows[arm].append({**scene, 'terminal': status, 'refinement_errors': 0,
                              'score': {'scene_exact': exact, 'edges': {'TP': tp, 'FP': fp, 'FN': n - tp},
                                        'losses': {'front_end': 0, 'admission': 0, 'association_misses': n - tp,
                                                   'extra_edges': fp}},
                              'public_prefit_sha256': sid, 'commit_wall_s': 1., 'affine_wall_s': None})
            if arm == 'UA':
                pred = None if refused else {'state': 'candidate_only', 'top2_gap': 27.99 if i == 3 else 28.0}
                decisions.append(trial.policy.decision(status, pred, sid))
    return dict(scenes=scenes, rows=rows, decisions=decisions,
                anchors={scene['opaque_id']: scene['opaque_id'] for scene in scenes}, criterion=criterion)


def test_shadow_refusal_preserves_reference_edges_and_full_denominator(score_inputs):
    tables, paired, rows = scorer.reduce_scores(**score_inputs)
    assert paired['passes_registered_metrics']
    assert paired['comparisons']['C_vs_UA_G28']['net_exact_scene_gain'] == 2
    assert paired['comparisons']['C_vs_UA_G28']['total_fp_increase'] == 0
    assert paired['comparisons']['C_vs_UA_raw']['total_fp_increase'] == 1
    assert len(tables) == 3 and all(table['families'] == 32 for table in tables.values())
    assert all(cell['families'] == 8 for table in tables.values() for cell in table['cells'].values())
    assert all(set(table['edges']) == {'TP', 'FP', 'FN', 'precision', 'recall', 'f1'} for table in tables.values())
    assert tables[scorer.VIEW]['refused'] == 2 and tables[scorer.VIEW]['shadow_refused'] == 1
    raw, shadow = rows['UA'][3], rows[scorer.VIEW][3]
    assert shadow['score']['edges'] == {'TP': 0, 'FP': 0, 'FN': shadow['n']}
    assert shadow['score']['losses']['association_misses'] == shadow['n']
    assert raw['score']['edges']['TP'] > 0 and raw['score']['edges']['FP'] == 1
    assert rows[scorer.VIEW][0]['score'] == rows['UA'][0]['score']  # Equality retains the original candidate.


def test_local_fp_gate_is_not_cancelled_by_reduction_elsewhere(score_inputs):
    score_inputs['rows']['C'][3]['score']['edges']['FP'] = 1
    score_inputs['rows']['UA'][5]['score']['edges']['FP'] = 1
    _, paired, _ = scorer.reduce_scores(**score_inputs)
    assert paired['comparisons']['C_vs_UA_G28']['total_fp_increase'] == 0
    assert paired['stop_reasons'] == ['per_scene_false_positive_increase']


def test_shadow_refusal_does_not_hide_numeric_failures_or_scene_losses(score_inputs):
    sid = score_inputs['scenes'][2]['opaque_id']
    score_inputs['rows']['UA'][2]['refinement_errors'] = 1
    score_inputs['decisions'][2] = trial.policy.decision('candidate', {'state': 'candidate_only', 'top2_gap': 27}, sid)
    _, paired, _ = scorer.reduce_scores(**score_inputs)
    assert {'previously_exact_scene_lost', 'new_runtime_or_numeric_failure'} <= set(paired['stop_reasons'])


def test_denominator_and_budget_changes_are_not_silently_ignored(score_inputs):
    score_inputs['rows']['UA'][1]['commit_wall_s'] = 60.0
    _, paired, _ = scorer.reduce_scores(**score_inputs)
    assert paired['stop_reasons'] == ['resource_gate_failed']
    score_inputs['rows']['UA'][1]['score']['edges']['FN'] += 1
    with pytest.raises(ValueError, match='Reference-edge denominator differs'):
        scorer.reduce_scores(**score_inputs)


def test_policy_lock_is_required_before_label_metadata(monkeypatch, tmp_path):
    def rejected(_):
        raise ValueError('Missing independently verified policy lock')

    monkeypatch.setattr(trial, 'SCORE', tmp_path / 'scoring')
    monkeypatch.setattr(trial, 'locked', rejected)
    monkeypatch.setattr(scorer, 'truth_manifest', lambda _: pytest.fail('touched label metadata too early'))
    with pytest.raises(ValueError, match='Missing independently verified policy lock'):
        scorer._authorize({}, b'')
    with pytest.raises(ValueError, match='Missing independently verified policy lock'):
        scorer._score({}, 'initial')
    assert not trial.SCORE.exists()


def test_fixed_fixture_label_contact_and_byte_exact_replay(score_inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(trial, 'ROOT', tmp_path)
    monkeypatch.setattr(trial, 'RUN', tmp_path)
    for attr in ('PRED', 'POLICY_LOCK', 'REG', 'PRESAMPLING', 'RAW_VERIFY', 'SCORE', 'DATA', 'PUBLIC'):
        monkeypatch.setattr(trial, attr, tmp_path / getattr(trial, attr).name)
    trial.PRED.mkdir()
    source = trial.ROOT / trial.POLICY_SOURCE
    source.parent.mkdir()
    source.write_bytes(b'fixture only\n')
    registered = {**score_inputs, 'roster': list(score_inputs['anchors']), 'scoring': score_inputs['criterion'],
                  'jobs': {arm: {'arm': arm} for arm in trial.ARMS}, 'experiment_contract_sha256': 'e' * 64}
    raw = {trial.SHARED: score_inputs['anchors']}
    policy = {'rows': score_inputs['decisions']}
    for p, value in ((trial.PRED / trial.LOCK, raw), (trial.POLICY_LOCK, policy), (trial.REG, {}),
                     (trial.PRESAMPLING, {}), (trial.RAW_VERIFY, {})):
        trial.publish(p, value)
    verification = {'tasks': 64, 'prediction_lock_sha256': trial.digest(trial.PRED / trial.LOCK),
                    'policy_lock_sha256': trial.digest(trial.POLICY_LOCK), 'prediction_registration_sha256': trial.digest(trial.REG),
                    'presampling_sha256': trial.digest(trial.PRESAMPLING), 'raw_verification_sha256': trial.digest(trial.RAW_VERIFY),
                    'policy_source_sha256': trial.digest(source)}
    receipts = {arm: {row['opaque_id']: (None, row) for row in score_inputs['rows'][arm]} for arm in trial.ARMS}
    monkeypatch.setattr(trial, 'locked', lambda _: (registered, raw, policy, receipts, verification))
    monkeypatch.setattr(scorer, 'truth_manifest', lambda _: {
        f'private_truth/{sid}/{side}_truth.npz': 'a' * 64 for sid in registered['roster'] for side in ('A', 'B')})
    monkeypatch.setattr(scorer, 'read_public_sequence', lambda _, sid: sid)
    monkeypatch.setattr(scorer.original, 'scored_row', lambda scene, terminal, row, *args: deepcopy(row))

    def fixture_labels(sid, n, sequence, pins):
        ordinal = registered['roster'].index(sid) + 1
        phase = 'replay' if (trial.SCORE / 'label_access_replay').exists() else 'initial'
        contact = trial.load(trial.SCORE / f'label_access_{phase}' / f'{ordinal:03}.json')
        assert contact['policy_lock_sha256'] == verification['policy_lock_sha256']
        assert contact['opaque_id'] == sequence == sid
        assert contact['truth_files_sha256'] == pins
        return None  # There are no label archives in this fixture.

    monkeypatch.setattr(scorer.staged.metrics, '_read_truth', fixture_labels)
    with pytest.raises(ValueError, match='Independent raw and policy lock replay differs'):
        scorer._authorize({}, b'not the replay')
    assert not trial.SCORE.exists()
    scorer._authorize({}, trial.artifacts._bytes(verification))
    scorer._score({}, 'initial')
    assert not (trial.SCORE / scorer.staged.SUMMARY).exists()
    initial = trial.digest(trial.SCORE / scorer.staged.EVALUATION)
    replayed = scorer._score({}, 'replay')
    assert replayed['decision'] == registered['scoring']['primary']['pass']['decision']
    assert trial.digest(trial.SCORE / scorer.staged.EVALUATION) == initial
    assert trial.load(trial.SCORE / scorer.staged.REPLAY)['replayed_equal'] is True
    with pytest.raises(ValueError, match='already attempted'):
        scorer._score({}, 'initial')
    with pytest.raises(ValueError, match='already attempted'):
        scorer._score({}, 'replay')
