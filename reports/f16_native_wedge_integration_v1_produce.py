"""Generate proposal-only evidence for the artificial F16 integration gate."""

from pathlib import Path
from types import SimpleNamespace

from dualstar.baselines.f16_native_v2 import _propose_anchor
from dualstar.baselines.f16_search import batch_from_case, propose_cell, propose_pose
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.utils import sha256_file
from f16_native_wedge_integration_v1_replay import (
    ARMS, METHOD, NativeWedgeReplayV1, fixture_seed_pose, load_cases, wedge_brackets,
)
from f16_native_wedge_n5_comparison_20261122 import _negative_mix


def _wedge_rows(case, state, node, bound):
    brackets, _ = wedge_brackets(case, node, state.midpoints, bound)
    rows = []
    for edge, bracket in sorted(brackets.items()):
        if bracket["status"] != "disjoint":
            continue
        weight = _negative_mix(bracket["dot_grid_intervals"])
        if weight is None:
            raise ValueError(f"Strict wedge separation has no rational certificate for {edge}")
        rows.append({"edge": list(edge), "weight": [weight.numerator, weight.denominator]})
    return rows


def _produce_arm(case, batch, arm):
    state = NativeWedgeReplayV1(case, arm)
    events = []
    while (action := state.next_action()[0]) is not None:
        op, rid, tid = action
        event = {"action": action}
        if op == "seed":
            event["pose"] = (fixture_seed_pose(case) if rid == "fixture-seed"
                             else _propose_anchor(case, batch, int(rid[-1])))
        elif op == "probe":
            key, node = f"{rid}:{tid}", state.node(rid, tid)
            pose = propose_pose(case, batch, key, node, state.midpoints)
            bound = propose_cell(case, batch, key, node, state.midpoints)
            bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound,
                                                       reject_unproved=False)
            wedge = _wedge_rows(case, state, node, bound) if arm == ARMS[1] else []
            event.update(pose=pose, bound=bound, wedge=wedge)
        state.step(event)
        events.append(event)
    return {"contract": state.contract, "events": events, "summary": state.summary()}


def produce(path: Path):
    records = {}
    for name, case in load_cases(path).items():
        batch = batch_from_case(SimpleNamespace(name=name, bearing_a=case.bearing_a,
                                                bearing_b=case.bearing_b, epsilon_rad=case.epsilon_rad))
        records[name] = {arm: _produce_arm(case, batch, arm) for arm in ARMS}
    return {"method": METHOD, "fixture_sha256": sha256_file(path), "cases": records}
