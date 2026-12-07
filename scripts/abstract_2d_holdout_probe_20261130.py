"""Standalone finite lattice experiment; no project data or project imports."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


FIT = (0, 1, 2)
DISCOVERY = 4
HOLDOUT = (5, 6, 7)
STEP_DELTAS = ((0, 0), (-1, 0), (0, -1), (0, 1), (1, 0))
MIN_HITS = 2
ARMS = ("fit_only", "held_out_support", "held_out_keep_no_link")
OUTCOMES = ("correct_link", "wrong_identity", "false_link", "abstain_positive", "abstain_negative")


def protocol():
    return {"fit_epochs": list(FIT), "discovery_epoch": DISCOVERY, "holdout_epochs": list(HOLDOUT),
            "step_deltas": [list(d) for d in STEP_DELTAS], "required_exact_hits": MIN_HITS}


def points(rows, epochs):
    if any(len(row) != 3 or any(type(value) is not int for value in row) or row[0] not in epochs
           for row in rows):
        raise ValueError("Expected (t, x, y) integer points on the registered epochs")
    keys = sorted(tuple(row) for row in rows)
    if len(set(keys)) != len(keys):
        raise ValueError("Expected sets of anonymous points, not duplicate positions")
    return tuple(keys)


def candidate_models(fit, discovery):
    """Form and freeze candidates from fit and discovery only."""
    fit = points(fit, FIT)
    if tuple(p[0] for p in fit) != FIT:
        raise ValueError("Expected one anchor point on each fit epoch")
    _, x0, y0 = fit[0]
    _, x1, y1 = fit[1]
    t2, x2, y2 = fit[2]
    v = x2 - x1, y2 - y1
    if v != (x1 - x0, y1 - y0):
        raise ValueError("Fit anchor does not follow the registered exact toy model")
    d = DISCOVERY - t2
    proposed = {}
    for dx, dy in STEP_DELTAS:
        u = v[0] + dx, v[1] + dy
        proposed[(DISCOVERY, x2 + d * u[0], y2 + d * u[1])] = u
    return (t2, x2, y2), tuple((p, proposed[p]) for p in points(discovery, (DISCOVERY,)) if p in proposed)


def unique_link(candidates):
    return candidates[0] if len(candidates) == 1 else None


def predict_case(fit, discovery, holdout):
    (t2, x2, y2), candidates = candidate_models(fit, discovery)
    observed = set(points(holdout, HOLDOUT))
    supported, evidence = [], []
    for candidate, (dx, dy) in candidates:
        hit = [t for t in HOLDOUT if (t, x2 + (t - t2) * dx, y2 + (t - t2) * dy) in observed]
        evidence.append({"candidate": candidate, "step": (dx, dy), "hit_epochs": hit})
        if len(hit) >= MIN_HITS:
            supported.append(candidate)
    return {
        "candidates": evidence,
        "held_out_supported": supported,
        "decisions": {
            "fit_only": unique_link([c for c, _ in candidates]),
            "held_out_support": unique_link(supported),
            # With arbitrary unrelated points, ending the anchor at t2 is consistent
            # with every future point set. This is a control, not a tracker.
            "held_out_keep_no_link": unique_link([None, *supported]),
        },
    }


def index(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate fixture id")
    return indexed


def predict(public):
    return {i: predict_case(case["fit"], case["discovery"], case["holdout"])
            for i, case in index(public["cases"]).items()}


def outcome(decision, truth):
    if decision is None:
        return "abstain_negative" if truth is None else "abstain_positive"
    if truth is None:
        return "false_link"
    return "correct_link" if tuple(decision) == tuple(truth) else "wrong_identity"


def public_key(case):
    return (points(case["fit"], FIT), points(case["discovery"], (DISCOVERY,)),
            points(case["holdout"], HOLDOUT))


def score(public, private, predictions, gate):
    cases, truth = index(public["cases"]), index(private["cases"])
    if set(cases) != set(truth) or set(cases) != set(predictions):
        raise ValueError("Mismatched fixture roster")
    groups, rows = defaultdict(list), {}
    for i, case in cases.items():
        key = public_key(case)
        groups[key].append(i)
        genuine = truth[i]["continuation"]
        if genuine is not None and tuple(genuine) not in key[1]:
            raise ValueError("A scored true continuation must be a discovery point")
        decisions = predictions[i]["decisions"]
        if set(decisions) != set(ARMS) or any(p is not None and tuple(p) not in key[1] for p in decisions.values()):
            raise ValueError("Unexpected decision or proposal outside discovery")
        rows[i] = {**truth[i], "decisions": decisions,
                   "outcomes": {arm: outcome(p, genuine) for arm, p in decisions.items()}}

    conflicts = []
    for ids in groups.values():
        if len({json.dumps(truth[i]["continuation"]) for i in ids}) > 1:
            if any(predictions[i] != predictions[ids[0]] for i in ids[1:]):
                raise ValueError("Identical public points yielded different predictions")
            conflicts.append(ids)

    def false_link(row, arm):
        return row["outcomes"][arm] in ("wrong_identity", "false_link")

    def correct(row, arm):
        return row["outcomes"][arm] == "correct_link"

    totals, review = {}, {}
    for arm in ARMS:
        tally = Counter(row["outcomes"][arm] for row in rows.values())
        totals[arm] = {key: tally[key] for key in OUTCOMES}
        if arm == "fit_only":
            continue
        gains = {f: sum(correct(r, arm) - correct(r, "fit_only") for r in rows.values() if r["family"] == f)
                 for f in gate["conditional_gain_families"]}
        lost = [i for i, r in rows.items() if correct(r, "fit_only") and not correct(r, arm)]
        lost_controls = [i for i in lost if rows[i]["family"] in gate["preserve_families"]]
        added_false = [i for i, r in rows.items() if false_link(r, arm) and not false_link(r, "fit_only")]
        conflicts_linked = [g for g in conflicts if rows[g[0]]["decisions"][arm] is not None]
        passes = (all(n >= gate["min_gain_in_each_family"] for n in gains.values()) and not lost_controls
                  and not (tally["wrong_identity"] or tally["false_link"]) and not conflicts_linked)
        review[arm] = {"conditional_gain_by_family": gains, "lost_correct_links": lost,
                       "lost_controls": lost_controls, "new_false_links": added_false,
                       "conflicting_public_groups_linked": conflicts_linked, "passes": passes}
    return {"n_cases": len(cases), "n_public_inputs": len(groups),
            "n_positive_cases": sum(row["continuation"] is not None for row in rows.values()),
            "totals": totals, "conflicting_public_groups": conflicts, "gate_review": review,
            "verdict": ("REVIEW_ABSTRACT_NEXT_CHECK" if any(r["passes"] for r in review.values())
                        else "STOP_2D_HOLDOUT_LINK_GATE"), "cases": rows}


def read_json(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("predict", "lock", "score"):
        p = sub.add_parser(stage)
        p.add_argument("registration", type=Path)
        p.add_argument("public", type=Path)
        if stage != "predict":
            p.add_argument("predictions", type=Path)
        if stage == "score":
            p.add_argument("lock", type=Path)
            p.add_argument("truth", type=Path)
    args = parser.parse_args()
    registered, reg_sha = read_json(args.registration)
    public, public_sha = read_json(args.public)
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    inputs = {"registration_sha256": reg_sha, "public_sha256": public_sha, "source_sha256": source_sha}
    if (registered["protocol"] != protocol() or registered["sha256"]["public"] != public_sha
            or registered["sha256"]["source"] != source_sha):
        raise ValueError("Public inputs, protocol or source differ from registration")

    if args.stage == "predict":
        result = {"input_hashes": inputs, "cases": predict(public)}
    else:
        predictions, pred_sha = read_json(args.predictions)
        if predictions["input_hashes"] != inputs:
            raise ValueError("Prediction provenance does not match this experiment")
        expected_lock = {**inputs, "predictions_sha256": pred_sha}
        if args.stage == "lock":
            result = expected_lock
        else:
            lock, lock_sha = read_json(args.lock)
            if lock != expected_lock:
                raise ValueError("Predictions differ from the lock")
            truth, truth_sha = read_json(args.truth)
            if registered["sha256"]["truth"] != truth_sha:
                raise ValueError("Toy labels differ from registration")
            result = {**score(public, truth, predictions["cases"], registered["gate"]),
                      "input_hashes": {**expected_lock, "lock_sha256": lock_sha, "truth_sha256": truth_sha}}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
