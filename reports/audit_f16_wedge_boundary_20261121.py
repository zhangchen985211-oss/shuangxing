"""Read-only F16 wedge comparison on six constructed one-edge cells, no pose search."""

from fractions import Fraction as F
from hashlib import sha256
import json
from math import factorial, sin, sqrt
from pathlib import Path

import numpy as np

from dualstar.baselines.f16_local import triangle_upper_bound
from dualstar.evaluation.f16_local_replay import verify_exclusion, verify_witness
from dualstar.schema import TrackletBatch


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("reports/audit_f16_wedge_boundary_20261121.py",
           "dualstar_assoc/dualstar/baselines/f16_local.py",
           "dualstar_assoc/dualstar/evaluation/f16_local_replay.py",
           "docs/f16_spec.md", "技术实施方案_从零实现_完整版_20261117.md",
           "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf")
Q = (1, 0, 0, 0)
U, V = (0, 0, 1), (-3, 0, 4)
EPS_A = .01


def sine_bounds(angle):
    x = F(angle)
    if not 0 < x < 1:
        raise ValueError("This small-angle diagnostic requires 0 < eps < 1")
    terms = [(-1)**i * x**(2*i+1)/factorial(2*i+1) for i in range(10)]
    return sum(terms), sum(terms[:-1])


def negative_face_certificate(eps_b, vertices):
    """Exact sign checks at u=e_z, unit(v)=(-3/5,0,4/5), x_g=-1.

    For sA=sin(epsA), sB=sin(epsB), the two tangent support planes have
    normals (-k, ±h, -sA), k=(5*sB+4*sA)/3, h=sqrt(1-k*k-sA*sA).
    Check -h*y+k-sA*z<0 by squaring only after checking host signs.
    This is a certificate for these fixtures, not a general intersection test.
    """
    al, ah = sine_bounds(EPS_A)
    bl, bh = sine_bounds(eps_b)
    kl, kh = (5*bl+4*al)/3, (5*bh+4*ah)/3
    h2_lo = 1-kh**2-ah**2
    if h2_lo <= 0:
        return None
    margins = []
    for x, y, z in vertices:
        if x != -1 or y <= 0:
            return None
        low, high = sorted((-al*z, -ah*z))
        if kl+low <= 0:
            return None
        margin = h2_lo*y*y-(kh+high)**2
        if margin <= 0:
            return None
        margins.append(margin)
    return min(margins)


def narrow_cell(y):
    d = F(1, 1 << 35)
    return ((-1, y, -d), (-1, y+d, d), (-1, y+2*d, -d))


def check_case(kind, eps_b, vertices, batch):
    margin = negative_face_certificate(eps_b, vertices)
    bound = triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS_A, epsilon_b_rad=eps_b)
    proof = bound.evidence[0, 0, 0].exclusion
    if proof is not None and not verify_exclusion(U, V, Q, vertices, EPS_A, proof.normal_a, epsilon_b_rad=eps_b):
        raise ArithmeticError("Current local exclusion did not replay")
    candidate = None
    if kind == "thin_outside":
        # Numerical proposal only; pass through the unchanged rational verifier.
        a, b = sin(EPS_A)+2**-42, sin(eps_b)+2**-42
        k = (5*b+4*a)/3
        candidate = tuple(map(F, (-k, -sqrt(1-k*k-a*a), -a)))
        if not verify_exclusion(U, V, Q, vertices, EPS_A, candidate, epsilon_b_rad=eps_b):
            raise ArithmeticError("Proposed narrower support did not replay")
    witness = None
    if kind == "interior_feasible":
        baseline = tuple(sum(c)/3 for c in zip(*vertices, strict=True))
        witness = (0, 0, F(4, 3))
        if not verify_witness(U, V, Q, baseline, EPS_A, witness):
            raise ArithmeticError("Interior witness did not replay at the original angles")
    expected = {"thin_outside": (True, 1), "far_outside": (True, 0), "interior_feasible": (False, 1)}
    if (margin is not None, bound.upper_cardinality) != expected[kind]:
        raise ArithmeticError(f"Unexpected fixed fixture result: {kind}")
    return {"case": kind, "epsilon_b_rad": eps_b, "vertices": [[str(x) for x in g] for g in vertices],
            "strict_original_wedge_exclusion": margin is not None,
            "squared_margin_lower_numeric_display": float(margin) if margin is not None else None,
            "current_upper_cardinality": bound.upper_cardinality,
            "current_separator_replayed": proof is not None,
            "additional_rational_separator_replayed": candidate is not None,
            "additional_separator": [str(c) for c in candidate] if candidate is not None else None,
            "finite_point_witness_replayed": witness is not None}


def main():
    batch = TrackletBatch(scene_id="f16_wedge_readonly", epochs=np.array([0]),
                          times_a_s=np.zeros((1, 1)), times_b_s=np.zeros((1, 1)),
                          tracklet_ids_a=np.array([10]), tracklet_ids_b=np.array([20]),
                          bearing_a=np.array([[U]], dtype=float), bearing_b=np.array([[V]], dtype=float),
                          valid_a=np.ones((1, 1), dtype=bool), valid_b=np.ones((1, 1), dtype=bool),
                          sigma_a_rad=np.full((1, 1), EPS_A), sigma_b_rad=np.full((1, 1), EPS_A),
                          input_hash="artificial-only")
    interior = ((F(-1), F(-1, 16), F(-1, 16)), (F(-1), F(1, 16), F(-1, 16)),
                (F(-1), F(0), F(1, 8)))
    cases = []
    for eps_b, y in ((.01, F(30014512, 10**9)), (.03, F(634561535, 10**10))):
        for kind, vertices in (("interior_feasible", interior), ("far_outside", narrow_cell(F(1, 4))),
                               ("thin_outside", narrow_cell(y))):
            cases.append(check_case(kind, eps_b, vertices, batch))
    print(json.dumps({"status": "PASS_READ_ONLY_CONSTRUCTED_FIXTURES", "cases": cases,
                      "scope": "Boundary examples constructed around the formula; not a registered performance batch.",
                      "epsilon_a_rad": EPS_A, "rays_a_frame": [U, V],
                      "production_changes": False, "formal_reference_admitted": False,
                      "source_sha256": {s: sha256((ROOT/s).read_bytes()).hexdigest() for s in SOURCES}},
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
