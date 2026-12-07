"""Finite, abstract 2D point fixtures for an endpoint evidence check.

No project data, orbit model, candidate solver or project thresholds are used.
The check merely counts compatible *supplied* fragments under an idealized
linear toy model. Even a unique compatible fragment need not be the true one.
"""

from fractions import Fraction
import json


def inspect(prefix, fragments, endpoint):
    """Each point is (time, x, y); each supplied fragment has an ambiguity flag."""
    t0, x0, y0 = prefix[0]
    t1, x1, y1 = prefix[-1]
    vx, vy = Fraction(x1 - x0, t1 - t0), Fraction(y1 - y0, t1 - t0)

    def compatible(p):
        t, x, y = p
        return (x - x0 - vx * (t - t0))**2 + (y - y0 - vy * (t - t0))**2 <= 1

    first, full = [], []
    for i, (points, ambiguous) in enumerate(fragments):
        if (ambiguous or not points or points[0][0] <= t1 or points[-1][0] != endpoint
                or any(a[0] >= b[0] for a, b in zip(points, points[1:]))):
            continue
        if compatible(points[0]):
            first.append(i)
            if len(points) >= 2 and all(map(compatible, points)):
                full.append(i)
    return {'single_observation_compatible': first, 'multiple_observations_compatible': full}


def run():
    early = ((0, 0, 0), (1, 2, 0), (2, 4, 0))
    clean = (((4, 8, 0), (5, 10, 0), (6, 12, 0)), False)
    crossing_then_diverging = (((4, 8, 1), (5, 10, 2), (6, 12, 3)), False)
    close_positive = (((4, 8, 1), (5, 10, 1), (6, 12, 1)), False)
    close_negative = (((4, 8, -1), (5, 10, -1), (6, 12, -1)), False)
    late = tuple((t, 2*t, 0) for t in range(6))
    one = (((6, 12, 0),), False)
    # Hidden identity marks the genuine continuation for scoring the fixture only.
    fixtures = (
        ('one_transient_competitor', early, (clean, crossing_then_diverging), 0, ([0, 1], [0])),
        ('two_persistent_competitors', early, (close_positive, close_negative), 0, ([0, 1], [0, 1])),
        ('missing_endpoint', early, ((clean[0][:-1], False),), None, ([], [])),
        ('marked_merged_fragment', early, ((clean[0], True),), None, ([], [])),
        ('terminal_singleton_genuine', late, (one,), 0, ([0], [])),
        ('terminal_singleton_clutter', late, (one,), None, ([0], [])),
        ('coherent_genuine', early, (clean,), 0, ([0], [0])),
        ('coherent_clutter', early, (clean,), None, ([0], [0])),
    )
    rows = {}
    for name, prefix, fragments, genuine, (expect_first, expect_full) in fixtures:
        row = inspect(prefix, fragments, endpoint=6)
        if row != {'single_observation_compatible': expect_first, 'multiple_observations_compatible': expect_full}:
            raise ValueError(f'Unexpected compatibility set for {name}')
        chosen = row['multiple_observations_compatible']
        rows[name] = {**row, 'genuine_fragment_in_fixture': genuine,
                      'forced_unique_is_false': len(chosen) == 1 and chosen[0] != genuine}
    fields = ('single_observation_compatible', 'multiple_observations_compatible')
    pairs = [('terminal_singleton_genuine', 'terminal_singleton_clutter'),
             ('coherent_genuine', 'coherent_clutter')]
    for a, b in pairs:
        if any(rows[a][f] != rows[b][f] for f in fields):
            raise ValueError('Identical public point data yielded different compatible sets')
    return {'kind': 'abstract_2d_observation_compatibility_only', 'fixtures': rows,
            'indistinguishable_public_input_pairs': [list(p) for p in pairs],
            'verdict': 'compatibility_is_not_sufficient_for_safe_linking'}


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
