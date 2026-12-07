"""N<=5 artificial nested bound-search contract and recovery regressions."""

from copy import deepcopy
from fractions import Fraction
from itertools import combinations, permutations, product
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic_ns

import pytest

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import sha256_file
from f16_bound_matching_n5_20261122 import maximum_matching
from f16_bound_search_n5_contract_20261122 import load_n5_trials
from f16_bound_search_n5_replay_20261122 import replay_n5, replay_n5_evidence
from f16_bound_search_n5_producer_20261122 import run_n5_search


@pytest.fixture(scope="module")
def trials():
    return load_n5_trials()


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, trials):
    root = tmp_path_factory.mktemp("nested_n5")
    values = {}
    for name, trial in trials.items():
        start = monotonic_ns()
        run_n5_search(root / name, trial, deadline_ns=start + 60 * 10**9,
                      work_until_ns=start + 50 * 10**9)
        value = read_record(root / name / "search.json")
        replay_n5(trial, value)
        values[name] = value
    return values


def brute_matching(shape, graph):
    n_a, n_b = shape
    best = ()
    for size in range(1, min(n_a, n_b) + 1):
        for rows in combinations(range(n_a), size):
            for cols in permutations(range(n_b), size):
                candidate = tuple(zip(rows, cols, strict=True))
                if all(edge in graph for edge in candidate):
                    if len(candidate) > len(best) or (len(candidate) == len(best) and candidate < best):
                        best = candidate
    return best


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (3, 3), (4, 5), (5, 5)])
def test_integer_matching_matches_independent_enumeration(shape):
    n_a, n_b = shape
    rng = Random(20261122)
    cap = 1 << (n_a * n_b)
    masks = range(cap) if cap <= 4096 else [0, cap - 1, *(rng.randrange(cap) for _ in range(128))]
    for mask in masks:
        graph = frozenset((i, j) for i in range(n_a) for j in range(n_b)
                          if mask & (1 << (i * n_b + j)))
        assert maximum_matching(shape, graph) == brute_matching(shape, graph)
        for edge in maximum_matching(shape, graph):
            assert maximum_matching(shape, graph - {edge}) == brute_matching(shape, graph - {edge})


def test_n5_single_queue_uses_full_integer_matching_and_keeps_frontier(artifacts):
    artifact = artifacts["n5_first_epoch_queue"]
    summary = artifact["summary"]
    assert artifact["evidence"]["events"][0]["selection"]["selected_upper"] == 5
    assert summary["interval"] == [5, 5]
    assert summary["identity"] == "unresolved"
    assert summary["counts"] == {"probe": 65, "rotate": 10, "sphere": 2}
    assert summary["rotation_frontier_count"] == 11
    assert summary["product_frontier_count"] == sum(len(r["sphere_frontier"]) for r in summary["frontier"].values())
    assert summary["unprobed_product_leaves"] > 0
    assert summary["competition"]["forbidden_edge_upper"] == [5] * 5
    assert not summary["confirmed_match"]
    covered = Fraction(0)
    checked_graphs = set()
    complete = frozenset(product(range(5), repeat=2))
    for r in summary["frontier"].values():
        volume = Fraction(1)
        for lo, hi in zip(r["rotation_lower"], r["rotation_upper"], strict=True):
            volume *= Fraction(*hi) - Fraction(*lo)
        covered += volume
        cells = r["sphere_frontier"]
        for i in range(8):
            names = [name for name in cells if name.split("/")[0] == f"T{i}"]
            assert sum(Fraction(1, 4**name.count("/")) for name in names) == 1
            assert all(not any(m != n and m.startswith(n + "/") for m in names) for n in names)
        for cell in cells.values():
            graph = complete - {tuple(edge) for edge in cell["deleted_edges"]}
            if graph not in checked_graphs:
                checked_graphs.add(graph)
                assert cell["upper"] == len(brute_matching((5, 5), graph))
                assert cell["forbidden_upper"] == [len(brute_matching((5, 5), graph - {tuple(edge)}))
                                                    for edge in summary["mapping"]]
    assert covered == 8


def test_n5_full_matching_can_remain_ambiguous(artifacts):
    summary = artifacts["n5_all_epoch_ambiguous"]["summary"]
    assert summary["interval"] == [5, 5]
    assert summary["identity"] == "ambiguous"
    assert summary["competition"]["upper"] == 5
    assert summary["competition"]["alternative"]["mapping"] != summary["mapping"]


def test_n5_cutoff_and_rectangular_partial_matching(artifacts):
    cutoff = artifacts["n5_all_epoch_cutoff"]["summary"]
    partial = artifacts["n3_by_n5_partial"]["summary"]
    assert cutoff["interval"] == [5, 5] and cutoff["identity"] == "unresolved"
    assert cutoff["unprobed_product_leaves"] == 1
    assert cutoff["logical_stop"] == "probe_budget"
    assert partial["interval"] == [3, 3] and partial["identity"] == "not_applicable"
    assert len(partial["mapping"]) == 3 and partial["competition"] is None


@pytest.mark.parametrize("tamper", ["selection", "proof", "summary"])
def test_n5_replay_rejects_tampering(artifacts, trials, tamper):
    value = deepcopy(artifacts["n5_all_epoch_ambiguous"])
    if tamper == "selection":
        value["evidence"]["events"][0]["selection"]["selected_upper"] = 4
    elif tamper == "proof":
        value["evidence"]["events"][0]["bound"]["exclusions"] = [{
            "key": [0, 0, 0], "normal_a": [[-1, 1], [0, 1], [0, 1]],
        }]
    else:
        value["summary"]["interval"][1] = 4
    with pytest.raises(ValueError):
        replay_n5(trials["n5_all_epoch_ambiguous"], value)


def test_n5_resume_commits_only_complete_events(tmp_path, artifacts, trials):
    trial = trials["n5_all_epoch_ambiguous"]
    start = monotonic_ns()
    deadline = start + 60 * 10**9
    work_until = start + 50 * 10**9
    output = tmp_path / "resume"
    first = run_n5_search(output, trial, deadline_ns=deadline, work_until_ns=work_until, slice_events=7)
    assert first["events"] == 7 and not (output / "search.json").exists()
    checkpoint = output / "checkpoint.json"
    evidence = read_record(checkpoint)["evidence"]
    assert len(evidence["events"]) == 7
    head = sha256_file(checkpoint)
    with pytest.raises(ValueError, match="rolled back"):
        run_n5_search(output, trial, deadline_ns=deadline, work_until_ns=work_until, head="0" * 64)
    resumed = run_n5_search(output, trial, deadline_ns=deadline, work_until_ns=work_until, head=head)
    assert resumed["resumed_from"] == 7 and resumed["events"] == 8
    assert read_record(output / "search.json") == artifacts["n5_all_epoch_ambiguous"]
    replay_n5_evidence(trial, read_record(output / "search.json")["evidence"])


def test_n5_replay_has_no_numerical_proposer_imports():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    import_paths = [str(root / "dualstar_assoc"), str(root / "reports")]
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(import_paths + ([inherited] if inherited else []))
    subprocess.run([sys.executable, "-c", "import f16_bound_search_n5_replay_20261122, sys\n"
                    "assert not {'numpy','scipy','f16_bound_search_n5_producer_20261122'} & sys.modules.keys()\n"
                    "assert not any(k.startswith('dualstar.baselines') for k in sys.modules)"],
                   check=True, env=env)
