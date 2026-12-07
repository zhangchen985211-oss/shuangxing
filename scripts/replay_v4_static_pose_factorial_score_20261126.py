"""Resume the registered four-arm score with the paired reducer scoped to C/S."""

import argparse

import run_v4_static_pose_factorial_20261126 as trial
import score_v4_static_pose_dev_20261126 as score

_original_compare = score.compare


def _compare_pair(rows, shared, *, gate):
    """Call the frozen C/S reducer with its expected arm binding."""
    original_arms = score.ARMS
    score.ARMS = ('C', 'S')
    try:
        return _original_compare(rows, shared, gate=gate)
    finally:
        score.ARMS = original_arms


def _run_with_pairwise_reducer(phase):
    """Scope the adapter to the run so imports and unrelated callers stay untouched."""
    original_compare = score.compare
    score.compare = _compare_pair
    try:
        trial._run(phase)
    finally:
        score.compare = original_compare


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('score', 'verify'))
    _run_with_pairwise_reducer(parser.parse_args().phase)
