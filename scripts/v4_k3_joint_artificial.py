"""Synthetic acceptance for fixed-candidate and fixed-start K=3 joint fitting."""

from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.geometry.essential import tangent_basis
from dualstar.geometry.objective_v2 import CovariantRays
from dualstar.io.v4_candidate import CandidateBatch


def make_fixture(*, reversed_middle=False):
    rng = np.random.default_rng(386)
    n = 6
    a = rng.uniform([-.47, -.31, 1.54], [.47, .31, 2.93], (n, 3))
    mid = a + rng.uniform([-.17, -.15, -.45], [.17, .15, .45], (n, 3))
    end = a + rng.uniform([-.22, -.21, -.53], [.22, .21, .53], (n, 3))
    r = np.eye(3) if reversed_middle else Rotation.from_rotvec([.018, -.047, .014]).as_matrix()
    t = np.array([.28, 0., 0.] if reversed_middle else [.28, -.033, .02])
    unit_t = t / np.linalg.norm(t)
    perm = np.array([4, 1, 5, 0, 2, 3])
    truth = tuple(map(int, perm.argsort()))
    a2, b2 = np.concatenate([a, end]), np.concatenate([(p @ r.T + t)[perm] for p in (a, end)])
    a_mid = mid
    b_mid = (mid @ r.T - t if reversed_middle else mid @ r.T + t)[perm]
    if not reversed_middle:
        b_mid[:, :2] += rng.normal(0., .0018, (n, 2))

    def direction(points):
        return points / np.linalg.norm(points, axis=1, keepdims=True)

    def covariances(m):
        return np.broadcast_to(1e-7 * np.array([[1., .2], [.2, 1.8]]), (m, 2, 2))

    def rays(points):
        b = direction(points)
        return CovariantRays(b, tangent_basis(b), covariances(len(b)))

    batch = CandidateBatch('S1002', 'f'*64, joint.ENDPOINTS, tuple(range(n)), tuple(range(n, 2*n)),
                           rays(a2), rays(b2), b'{}')
    sides = {}
    for side, ids, pts in (('A', batch.ids_a, a_mid), ('B', batch.ids_b, b_mid)):
        sides[side] = [{'track_id': tid, 'peak': col, 'source_measurement_sha256': sha256(f'{side}:{tid}:60'.encode()).hexdigest(),
                        'bearing': b.tolist(), 'covariance': c.tolist()}
                       for col, (tid, b, c) in enumerate(zip(ids, direction(pts), covariances(n), strict=True))]
    doc = {'version': joint.VERSION, 'scene_id': batch.scene_id, 'k2_input_sha256': batch.input_hash,
           'exposure': asdict(joint.MIDDLE), 'sides': sides}
    return batch, doc, truth, r, unit_t


def shared_pose_witness(batch, document, mapping, r, t):
    all_obs = joint.attach_middle(batch, document).observations(mapping)
    end_obs = batch.observations(mapping)
    fixed, positive, _ = joint.v1._evaluate(r, t, all_obs)
    original, positive2, _ = joint.v1._evaluate(r, t, end_obs)
    assert positive and positive2 and original.J < 1e-20 and fixed.J > 0.5
    attempt = {'residual_calls': 0}
    fitted = joint.control._refine(r, t, all_obs, 'synthetic', monotonic() + 5., attempt)
    assert fitted is not None and fitted['J'] < fixed.J - .05 and fitted['nfev'] > 1
    assert not np.allclose(fitted['pose']['R'], r, rtol=0, atol=1e-8)
    return {'J2_at_initial': original.J, 'J3_at_initial': fixed.J, 'J3_after_joint_fit': fitted['J'],
            'residual_calls': attempt['residual_calls']}


def main(output):
    from run_v4_k3_joint_dev import ART_SOURCES, _same_control, stage_a
    from v4_candidate_artifacts import ROOT, digest, write
    from v4_candidate_worker import runtime_versions
    from v4_k3_joint_audit import audit_trace

    batch, doc, mapping, r, t = make_fixture()
    witness = shared_pose_witness(batch, doc, mapping, r, t)
    b, d, p, R, T = make_fixture(reversed_middle=True)
    assert joint.v1._evaluate(R, T, b.observations(p))[1]
    assert not joint.v1._evaluate(R, T, joint.attach_middle(b, d).observations(p))[1]
    control, costs, trace2 = joint.control.solve(batch)
    assert _same_control(control, joint.control.base.solve(batch, joint.control.ARM))
    variant, new_costs, trace3 = joint.solve(joint.attach_middle(batch, doc))
    assert costs == new_costs and len(costs) == 720
    assert not any(pred['diagnostics']['timed_out'] or pred['diagnostics']['refinement_errors'] for pred in (control, variant))
    ref = {'prediction': control, 'mapping_traces': trace2}
    totals = {'norm_r2': stage_a.validate_trace(control, trace2), 'k3_joint': audit_trace(joint.attach_middle(batch, doc), variant, trace3, ref)}
    assert totals['norm_r2']['attempts'] == totals['k3_joint']['attempts'] == len(trace2) * 4
    write(Path(output), {'status': 'ARTIFICIAL_JOINT_REFIT_ACCEPTANCE_PASSED', 'formal_or_development_inputs_read': False,
                         'shared_pose_witness': witness, 'middle_only_negative_depth_rejected': True,
                         'beam_count': len(trace2), 'full_k2_ranking_count': len(costs), 'solver_counts': totals,
                         'screen': os.environ['STY'], 'runtime': runtime_versions(),
                         'source_sha256': {p: digest(ROOT / p) for p in ART_SOURCES}})
    print(f'Artificial acceptance: {len(trace2)} unchanged candidates; one pose for all 18 observations; '
          f"synthetic J3 {witness['J3_at_initial']:.6g} -> {witness['J3_after_joint_fit']:.6g}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
