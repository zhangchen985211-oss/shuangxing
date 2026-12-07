"""Exact intersection of fixed rational halfspaces with a triangle simplex."""

from fractions import Fraction as F
from itertools import combinations


def wedge_triangle_intersects(normals, vertices):
    """Check closed halfspaces on positive combinations of three cell rays.

    In barycentric coordinates the intersection is compact, so if it is
    nonempty it has an extreme point among the pairwise boundary crossings.
    The caller supplies the normals; this does not certify their geometry.
    """
    generators = tuple(tuple(F(x) for x in g) for g in vertices)
    if len(generators) != 3 or any(len(g) != 3 for g in generators):
        raise ValueError("Expected three 3D generators")
    # A*x + B*y + C >= 0; weights of g0,g1,g2 are x,y,1-x-y.
    constraints = [(F(1), F(0), F(0)), (F(0), F(1), F(0)), (-F(1), -F(1), F(1))]
    for normal in normals:
        m = tuple(F(x) for x in normal)
        d0, d1, d2 = (sum(a*b for a, b in zip(m, g, strict=True)) for g in generators)
        constraints.append((d0-d2, d1-d2, d2))
    for (a, b, c), (d, e, f) in combinations(constraints, 2):
        det = a*e-b*d
        if det:
            x, y = (b*f-c*e)/det, (c*d-a*f)/det
            if all(p*x+q*y+r >= 0 for p, q, r in constraints):
                return True
    return False
