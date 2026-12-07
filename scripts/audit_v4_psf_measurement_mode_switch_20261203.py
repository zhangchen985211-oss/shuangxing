"""Summarize an observed public mode transition from immutable smoke receipts.

Descriptive follow-up to the counterfactual audit; no fitted parameters, image
reads, labels, new tracking, association or score. Does not prove which saved
track corresponds to a real object.
"""

import json
from pathlib import Path
import sys

import numpy as np

from run_v4_psf_multitarget_public_smoke_20261203 import (
    ROOT, OUT, BASE, digest, load, public_only, require, save_new,
)


def summarize():
    audit_path = OUT / 'handoff_audit.json'
    audit = load(audit_path)
    require(audit_path.read_bytes() == (OUT / 'handoff_audit_replay.json').read_bytes(), 'Audit replay differs')
    pins = {str(audit_path.relative_to(ROOT)): digest(audit_path),
            str(Path(__file__).resolve().relative_to(ROOT)): digest(Path(__file__))}
    cases = []
    for negative in audit['summaries']['joint']['reduced_complete_public_tracks']:
        sid, side = negative['opaque_id'], negative['camera']
        old_path = BASE / f'predictions/WA/{sid}/payload/result.json'
        new_path = OUT / 'initial' / sid / 'result.json'
        for path in (old_path, new_path):
            pins[str(path.relative_to(ROOT))] = digest(path)
        old, new = load(old_path)['tracking'], load(new_path)
        row = next(r for r in audit['rows'] if r['opaque_id'] == sid)
        lost = row['arms']['joint']['cameras'][side]['lost_baseline_endpoint_paths']
        old_frames = {(f['camera'], f['frame']): f for f in old['frames']}
        new_frames = {(f['camera'], f['frame']): f for f in new['tracking']['frames']}
        receipts = {(f['camera'], f['frame']): f for f in new['frames']}
        for endpoint in lost:
            tracks = old['variants'][0]['tracking'][side]['tracks']
            [track] = [t for t in tracks if all(ref in t['observations'] for ref in endpoint)]
            observations = []
            for frame, peak in track['observations']:
                a = old_frames[side, frame]['peaks'][peak]['location']
                b = new_frames[side, frame]['peaks'][peak]['location']
                attempts = [r for r in receipts[side, frame]['attempts'] if peak in r['peak_indices']]
                [attempt] = attempts
                observations.append({'frame': frame, 'peak': peak,
                    'fit_supported': attempt['accepted'], 'refusal_reason': attempt['reason'],
                    'old_position_px': [a['u'], a['v']], 'published_position_px': [b['u'], b['v']],
                    'correction_length_px': float(np.linalg.norm([b['u']-a['u'], b['v']-a['v']])),
                    'old_principal_sigma_px': float(np.sqrt(np.linalg.eigvalsh(a['covariance_px2'])[-1])),
                    'published_principal_sigma_px': float(np.sqrt(np.linalg.eigvalsh(b['covariance_px2'])[-1]))})
            transitions = [{'previous_frame': a['frame'], 'current_frame': b['frame'],
                            'previous_supported': a['fit_supported'], 'current_supported': b['fit_supported']}
                           for a, b in zip(observations, observations[1:]) if a['fit_supported'] != b['fit_supported']]
            events = {mode: [e for e in audit['details'][sid][mode]['variants'][0]['tracking'][side]['events']
                             if e['frame'] > observations[0]['frame']]
                      for mode in ('baseline', 'positions_only', 'covariance_only', 'joint')}
            cases.append({'opaque_id': sid, 'camera': side, 'baseline_track_id': track['track_id'],
                          'lost_public_endpoint_path': endpoint, 'mode_transitions': transitions,
                          'observations': observations, 'events_after_initial_births': events})
    result = {'kind': 'descriptive_public_measurement_mode_switch_evidence_v1', 'input_sha256': pins,
              'cases': cases, 'new_fits': 0, 'image_reads': 0, 'new_tracking_runs': 0, 'solver_runs': 0,
              'formal_scores': 0, 'private_truth_access': False,
              'finding': 'supported_component_positions_switch_to_preserved_old_centroids; '
                         'joint_update_then_has_misses_and_near_tied_assignment_break',
              'limit': 'This establishes a public pipeline failure chain, not true identity or error reduction.',
              'next_target': 'temporal_consistency_when_supported_PSF_measurements_and_unsupported_fallback_measurements_switch',
              'mixed_covariances': 'counterfactual_diagnostics_only; no_production_or_coverage_claim'}
    save_new(OUT / 'measurement_mode_switch_audit.json', result)
    return {'cases': len(cases), 'evidence_sha256': digest(OUT / 'measurement_mode_switch_audit.json')}


if __name__ == '__main__':
    sys.addaudithook(public_only)
    print(json.dumps(summarize(), ensure_ascii=False))
