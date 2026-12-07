"""Build the middle-exposure sidecar from authenticated, already-used F0 receipts."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

import run_v4_k3_fixed_pose_dev as fixed
import run_v4_rank_fate_dev as fate
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS, MIDDLE, VERSION, attach_middle
from dualstar.io.v4_candidate import THRESHOLD, canonical_json
from dualstar.io.v4_reader import _camera
from dualstar.io.v4_tracklets import _measurement, _reference
from run_v4_tracklets_train import source_paths
from v4_1_select_inputs import checked_file, pinned_document
from v4_candidate_artifacts import ADAPTER_REG, ROOT, check_hashes, digest, load, require


def middle_document(batch, tracking, camera):
    require(batch.exposures == ENDPOINTS and tracking['opaque_id'] == batch.scene_id, 'Scene or K=2 exposure changed')
    flags = json.loads(batch.raw_receipt_json)['quality_flags']
    [variant] = [v for v in tracking['variants'] if v['threshold'] == THRESHOLD]
    inverse = np.linalg.inv(camera.intrinsics)
    sides, missing = {}, {}
    for side, ids in (('A', batch.ids_a), ('B', batch.ids_b)):
        frames = [x for x in tracking['frames'] if x['camera'] == side and x['frame'] in (22, 30, 38)]
        by_frame = {x['frame']: x for x in frames}
        require(len(by_frame) == len(frames) and all(x['timestamp_s'] == 2*x['frame'] for x in frames),
                'Duplicated or off-grid original exposure')
        tracks = variant['tracking'][side]['tracks']
        by_id = {x['track_id']: x for x in tracks}
        require(len(by_id) == len(tracks), 'Duplicated original track')
        rows, absent, seen = [], [], set()
        originals = flags[f'original_observations_{side.lower()}']
        for col, tid in enumerate(ids):
            track = by_id[tid]
            require(track['stable'] is True, 'Original admitted track no longer stable')
            refs = track['observations']
            ref_by_frame = {x[0]: x for x in refs}
            require(len(refs) == len(ref_by_frame), 'Multiple original references in one exposure')
            for epoch, f in enumerate((22, 38)):
                i, j, frame, peak = _reference(by_frame, ref_by_frame[f], THRESHOLD)
                _, _, _, _, prov = _measurement(peak, camera, inverse)
                require(originals[epoch][col] == {'frame': i, 'peak': j, 'timestamp_s': frame['timestamp_s'], **prov},
                        'Endpoint provenance differs from the admitted K=2 observations')
            if MIDDLE.frame_a not in by_frame or MIDDLE.frame_a not in ref_by_frame:
                absent.append(tid)
                continue
            _, j, _, peak = _reference(by_frame, ref_by_frame[MIDDLE.frame_a], THRESHOLD)
            require(j not in seen, 'One middle detection is assigned to multiple tracks')
            seen.add(j)
            b, cov, _, _, prov = _measurement(peak, camera, inverse)
            rows.append({'track_id': tid, 'peak': j, 'source_measurement_sha256': sha256(canonical_json(prov)).hexdigest(),
                         'bearing': b.tolist(), 'covariance': cov.tolist()})
        sides[side], missing[side] = rows, absent
    if any(missing.values()):
        return None, missing
    doc = {'version': VERSION, 'scene_id': batch.scene_id, 'k2_input_sha256': batch.input_hash,
           'exposure': asdict(MIDDLE), 'sides': sides}
    attach_middle(batch, doc)
    return doc, missing


def sources_for(cases):
    base_reg = pinned_document(fate.prior.BASE_REG, fate.prior.BASE_REG_SHA)
    adapter = pinned_document(ADAPTER_REG, base_reg['artifact_sha256'][fate.rel(ADAPTER_REG)])
    rank = pinned_document(fate.prior.REG, fate.PUBLIC_PINS[fate.prior.REG])
    dev = {x.sid: x for x in fixed.read_cases()}
    result = {}
    for c in cases:
        if c.batch is None:
            result[c.key] = (None, None, {})
            continue
        if c.cohort == 'v4_train_control':
            pins = adapter['input_sha256'][c.sid]
            paths = source_paths(c.sid)
            require(pins['tracking_sha256'] == rank['inputs'][c.sid]['tracking_sha256'], 'Unbound train tracking receipt')
            track_file = checked_file(paths['tracking'], 8 << 20)
            require(digest(track_file) == pins['tracking_sha256'], 'Unbound train tracking payload')
            tracking = load(track_file)
            cam = checked_file(paths['camera'], 1 << 16)
            require(digest(cam) == pins['camera_sha256'], 'Unbound train camera')
            camera = _camera(cam)
            pin = {fate.rel(p): pins[f'{k}_sha256'] for k, p in paths.items()}
        else:
            require(c.cohort == 'v4_1_dev_only', 'Formal role is not a development source')
            row = dev[c.sid]
            require(row.batch.input_hash == c.batch.input_hash and row.design_n == c.design_n, 'Different dev observations')
            tracking, camera, pin = row.tracking, row.camera, row.source_sha256
        doc, missing = middle_document(c.batch, tracking, camera)
        check_hashes(ROOT, pin)
        result[c.key] = (doc, missing, pin)
    return result
