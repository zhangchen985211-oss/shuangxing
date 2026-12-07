"""Replay the fixed C/S pilot methods on a separate 32-parent synthetic development roster."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

import v4_static_pose_dev_generation_20261126 as gen
from v4_candidate_artifacts import digest, load, require


ROOT, PY, cu = gen.ROOT, gen.PY, gen.cu
PILOT_ID, PILOT_RUN, PILOT_DATA = gen.ID, gen.RUN, gen.DATA
PILOT_CONTRACT = gen.contract()
PILOT_KNOWN = gen._known
PILOT_COMMAND = gen._command
PILOT_IDENTITY = {key: getattr(gen, key) for key in ('ID', 'NAMESPACE', 'SLOTS', 'APP')}
PILOT_PINS = {
    'generation_registration.json': '9551365c1d1dbf42785cee1d7591050edce56e028bb9ab65d126fe01723651c7',
    'generation_receipt.json': '8e13a62433c88ca90ae40097f6f8ae8c77532ff1cf1ff5f83f0b7ffdec44a0d6',
    'summary.json': '3698dfa3917581ac2ea71b9cc8e9de2e6e0ac2d499759aaa43ead517711845bf',
    'evaluation_replay.json': '7e78ab6a60e07a82bd171fbae0821ae41bd86bdec9b08e9c810df2568913b1fd',
}
PILOT_META = Path('/cs_pilot_provenance')
PILOT_RECEIPT = 'cs_pilot_generation_receipt.json'
ID = '20261126_v4_static_pose_expand_v1'
SCREEN = 'shuangxing_v4_static_pose_expand_20261126'
RUN = ROOT / 'runs' / ID
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PUBLIC = DATA / 'payload/anonymous_stage'
PROTOCOL = 'docs/审查附件/v4固定姿态候选扩展32族独立开发预登记_v1.0.md'
APP = 'scripts/run_v4_static_pose_expand_20261126.py'
LAUNCHER = 'scripts/run_v4_static_pose_expand_screen_20261126.sh'
NAMESPACE = 'shuangxing/v4/fresh-dev/static-pose-expand/v1'
SLOTS = tuple((n, i, .3 if i < 8 else 3.) for n in (6, 8) for i in range(16))
KNOWN = 204


def contract():
    return {**PILOT_CONTRACT, 'batch_id': ID, 'namespace': NAMESPACE,
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS],
            'first_arms_in_slot_order': ['C' if i % 2 == 0 else 'S' for _, i, _ in SLOTS]}


def _known(design):
    from v4_1_batch import Catalog, COORDINATES

    parent = PILOT_KNOWN(design)
    receipt = json.loads(cu.catalog_audit.pinned(cu.FROZEN / PILOT_RECEIPT, PILOT_PINS['generation_receipt.json']))
    cu._require_private_mount(PILOT_META, gen.CU_META_FILES, 'Pilot provenance mount differs')
    lineage = cu.cu_catalog._read_lineage(PILOT_META, receipt)
    require(lineage['batch_id'] == receipt['batch_id'] == PILOT_ID and lineage['coordinates'] == COORDINATES
            and lineage['namespace'] == PILOT_IDENTITY['NAMESPACE']
            and receipt['registration_sha256'] == PILOT_PINS['generation_registration.json'], 'Pilot lineage mismatch')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    with gen._bind(cu, BATCH=PILOT_ID, SLOTS=PILOT_IDENTITY['SLOTS'], NAMESPACE=PILOT_IDENTITY['NAMESPACE']):
        checks = cu._check_plan(parent, rows, id_seed)
    require(len(parent.rows) == 188 and len(rows) == 16 and checks == lineage['checks'] == receipt['dedup'],
            'Pilot exclusion replay differed')
    return Catalog(parent.rows + rows, parent.reserved_ids | {row['opaque_id'] for row in rows},
                   (*parent.seeds, id_seed, *(row['seeds'][domain] for row in rows for domain in cu.DOMAINS)),
                   parent.forbidden_root_values, {})


def _pilot_inputs():
    blobs = {name: cu.catalog_audit.pinned(PILOT_RUN / name, expected) for name, expected in PILOT_PINS.items()}
    registration, receipt, summary, replay = (json.loads(blobs[name]) for name in PILOT_PINS)
    require(registration['contract'] == PILOT_CONTRACT and receipt['families'] == 16
            and receipt['dedup']['known_families'] == 188 and receipt['status'] == cu.STATUS
            and receipt['registration_sha256'] == PILOT_PINS['generation_registration.json']
            and summary['paired']['decision'] == 'PASS_FOR_LARGER_INDEPENDENT_DEVELOPMENT_ONLY'
            and summary['evaluation_replay_sha256'] == PILOT_PINS['evaluation_replay.json']
            and replay['replayed_equal'] is True, 'Missing verified pilot eligibility')
    return blobs, registration


def _inputs(screen, *, experiment, preflight):
    from importlib.metadata import version

    blobs, prior = _pilot_inputs()
    sources = {name: cu.catalog_audit.pinned(PILOT_RUN / 'generation_snapshot' / name, expected)
               for name, expected in prior['frozen_sha256'].items()}
    sources.update({PILOT_RECEIPT: blobs['generation_receipt.json'], APP: (ROOT / APP).read_bytes(),
                    'cs_expand_protocol_snapshot.md': (ROOT / PROTOCOL).read_bytes()})
    registration = {'contract': contract(), 'screen': screen, 'python': sys.version, 'numpy': version('numpy'),
                    'frozen_sha256': {name: sha256(content).hexdigest() for name, content in sources.items()},
                    'previous_pilot_sha256': PILOT_PINS, 'known_exclusion_families': KNOWN,
                    'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
                    'worker_timeouts_s': prior['worker_timeouts_s']}
    if experiment is not None:
        registration.update(experiment_contract=experiment, engineering_preflight_sha256=preflight)
    return sources, registration


def _command(snapshot, mode, stage=None):
    args = PILOT_COMMAND(snapshot, mode, stage)
    if mode != 'smoke':
        mounts = ['--dir', str(PILOT_META)]
        for name in gen.CU_META_FILES:
            path = PILOT_DATA / 'private' / name
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                    'Invalid pilot provenance source')
            mounts.extend(('--ro-bind', str(path), str(PILOT_META / name)))
        index = args.index('--remount-ro')
        args[index:index] = mounts
    return args


def _generation_scope():
    return gen._bind(gen, ID=ID, SCREEN=SCREEN, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC, PROTOCOL=PROTOCOL,
                     APP=APP, SLOTS=SLOTS, NAMESPACE=NAMESPACE, KNOWN_N=KNOWN, contract=contract, _known=_known,
                     _bound_inputs=_inputs, _command=_command)


def _evaluate(phase, score, pred):
    reg, lock, receipts = pred.verify()
    lock_path = pred.RUN / pred.LOCK
    signature = {'registration_sha256': digest(pred.REG), 'prediction_lock_sha256': digest(lock_path),
                 'generation_receipt_sha256': reg['generation_receipt_sha256'], 'roster': reg['roster'],
                 'allowed_scope': 'verified_new_synthetic_expansion_batch_only', 'truth_files': 2 * pred.N,
                 'formal_truth_permitted': False, 'confirmation_authorized': False}
    if phase == 'initial':
        pred.save(score.AUTH, signature)
    require(load(score.AUTH) == signature, 'Expansion scoring authorization differs')
    qa_path, truth_root = DATA / 'private/generation_qa.json', DATA / 'payload/private_truth'
    require(digest(qa_path) == reg['generation_qa_sha256'], 'Expansion generation QA differs')
    qa = load(qa_path)
    files = qa['payload_files']
    expected_truth = {f'private_truth/{sid}/{side}_truth.npz' for sid in reg['roster'] for side in ('A', 'B')}
    require(qa['registration_sha256'] == reg['generation_registration_sha256'] and truth_root.resolve() == truth_root
            and {p.name for p in truth_root.iterdir()} == set(reg['roster'])
            and {p for p in files if p.startswith('private_truth/')} == expected_truth, 'Expansion truth roster differs')
    contact = RUN / 'label_access' / phase
    contact.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = {arm: [] for arm in pred.ARMS}
    with gen._bind(score.metrics.runner, DATA=DATA):
        for i, scene in enumerate(reg['scenes'], 1):
            sid = scene['opaque_id']
            folder = truth_root / sid
            require(digest(lock_path) == signature['prediction_lock_sha256'] and folder.resolve() == folder
                    and {p.name for p in folder.iterdir()} == {'A_truth.npz', 'B_truth.npz'}, 'Changed scoring inputs')
            pred.save(contact / f'{i:03}.json', {'opaque_id': sid, 'ordinal': i, 'phase': phase,
                                                'authorization_sha256': digest(score.AUTH),
                                                'truth_sha256': {side: files[f'private_truth/{sid}/{side}_truth.npz']
                                                                 for side in ('A', 'B')}})
            sequence = score.read_public_sequence(PUBLIC, sid)
            truth = score.metrics._read_truth(sid, scene['n'], sequence, files)
            for arm in pred.ARMS:
                rows[arm].append(score._row(scene, *receipts[arm][sid], sequence, reg['jobs'][arm], truth))
    require(digest(lock_path) == signature['prediction_lock_sha256'], 'Prediction lock changed during scoring')
    contacts = {p.name: digest(p) for p in contact.iterdir()}
    require(set(contacts) == {f'{i:03}.json' for i in range(1, pred.N + 1)}, 'Wrong label-contact roster')
    table = {arm: score._table(rows[arm]) for arm in pred.ARMS}
    pair = score.compare(rows, lock['shared_tracking_sha256'], gate=reg['scoring'])
    require(pair['net_exact_gain'] == table['S']['scene_exact'] - table['C']['scene_exact']
            and pair['fp_difference'] == table['S']['edges']['FP'] - table['C']['edges']['FP']
            and all(t['families'] == pred.N and all(cell['families'] == 8 for cell in t['design_cells'].values())
                    for t in table.values()), 'Expansion paired counts differ from the arm totals')
    pair['decision'] = ('PASS_INDEPENDENT_DEVELOPMENT_FIXED_S' if not pair['stop_reasons'] else 'STOP_STATIC_POSE_VARIANT')
    return {**signature, 'authorization_sha256': digest(score.AUTH), 'paired': pair, 'arms': table, 'rows': rows,
            'output_policy': 'candidate_only', 'confirmation_risk': None, 'formal_results_modified': False}, contacts


def _execute(step):
    import run_v4_static_pose_dev_20261126 as pred
    import score_v4_static_pose_dev_20261126 as score

    require(sys.executable == PY and (step in ('contract', 'verify-predictions')
            or os.environ.get('STY', '').partition('.')[2] == SCREEN), 'Use the registered screen and shuangxing environment')
    original_contract = pred.execution_contract

    def expanded_contract():
        result = original_contract()
        _, pilot = _pilot_inputs()
        frozen = pilot['experiment_contract']
        require(all(result['source_sha256'][name] == expected for name, expected in frozen['source_sha256'].items())
                and all(result[key] == frozen[key] for key in ('jobs', 'arms', 'runtime', 'resources')),
                'Pilot solver, source, front end, scoring, or budget changed')
        return {**result, 'pilot_commitments': PILOT_PINS, 'design_cell_size': 8,
                'scoring': {**frozen['scoring'], 'denominator': 'all_32_registered_families'}}

    paths = {'AUTH': 'score_authorization.json', 'EVAL': 'evaluation.json', 'EVAL_LOCK': 'evaluation_lock.json',
             'REPLAY': 'evaluation_replay.json', 'SUMMARY': 'summary.json'}
    with ExitStack() as stack:
        stack.enter_context(_generation_scope())
        stack.enter_context(gen._bind(pred, ID=ID, SCREEN=SCREEN, DATA=DATA, PUBLIC=PUBLIC, N=len(SLOTS),
                                      RUN=RUN / 'predictions', SMOKE=RUN / 'engineering_smoke',
                                      REG=RUN / 'prediction_registration.json', PRECHECK=RUN / 'engineering_preflight.json',
                                      SOURCES=(*pred.SOURCES, PROTOCOL, APP, LAUNCHER), execution_contract=expanded_contract))
        stack.enter_context(gen._bind(score, RUN=RUN, DATA=DATA, PUBLIC=PUBLIC, **{key: RUN / name for key, name in paths.items()},
                                      _evaluate=lambda phase: _evaluate(phase, score, pred)))
        if step == 'contract':
            print('STATIC_POSE_EXPANSION_CONTRACT', pred.reusable.pilot.digest_value(expanded_contract()), flush=True)
        else:
            handlers = {'predict': pred.run, 'verify-predictions': pred.verify, 'score': score.score, 'verify': score.verify}
            handlers[step]()


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'predict', 'verify-predictions', 'score', 'verify', '--worker'))
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in ('catalog', 'smoke', 'generate', 'verify'):
        mode = sys.argv[2]
        with _generation_scope():
            if mode == 'smoke':
                require(not PILOT_META.exists(), 'Smoke received pilot provenance')
            gen._worker(mode)
    else:
        _execute(parser.parse_args().step)
