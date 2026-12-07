"""Generate proposal-only events for the registered artificial product-cell route."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

from dualstar.baselines.f16_search import batch_from_case, propose_cell, propose_pose
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.utils import sha256_file
from f16_native_wedge_n5_comparison_20261122 import _negative_mix
from f16_wedge_product_boundary_replay_20261122 import (
    FixedBoundaryReplay, METHOD, SCHEDULE, load_cases, wedge_brackets,
)


def produce(path):
    result = {}
    for name, case in load_cases(path).items():
        batch = batch_from_case(SimpleNamespace(name=name, bearing_a=case.bearing_a,
                                                bearing_b=case.bearing_b,
                                                epsilon_rad=case.epsilon_rad))
        events, state = [], FixedBoundaryReplay(case)
        for action in SCHEDULE:
            op, rid, tid = action
            event = {"action": action}
            if op == "probe":
                key, node = f"{rid}:{tid}", state.node(rid, tid)
                pose = propose_pose(case, batch, key, node, state.midpoints)
                bound = propose_cell(case, batch, key, node, state.midpoints)
                bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound,
                                                          reject_unproved=False)
                event.update(pose=pose, bound=bound)
            state.step(event)
            if op == "probe":
                brackets, _ = wedge_brackets(case, node, state.midpoints, event["bound"])
                event["wedge"] = []
                for edge, bracket in sorted(brackets.items()):
                    if bracket["status"] == "disjoint":
                        weight = _negative_mix(bracket["dot_grid_intervals"])
                        if weight is None:
                            raise ValueError("Strict disjointness requires a rational mixture")
                        event["wedge"].append({"edge": list(edge),
                                               "weight": [weight.numerator, weight.denominator]})
            events.append(event)
        result[name] = events
    return {"method": METHOD, "fixture_sha256": sha256_file(path), "events": result}


if __name__ == "__main__":
    print(json.dumps(produce(Path(sys.argv[1])), sort_keys=True, indent=2, allow_nan=False))
