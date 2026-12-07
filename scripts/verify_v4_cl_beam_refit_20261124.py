"""Independently verify baseline replay fields in the frozen beam refit."""

import math
from heapq import nsmallest

import explore_v4_cl_beam_uniform_refit_20261124 as refit
from v4_candidate_artifacts import digest, load, require


def _same_cost(saved, expected, *, rel_tol=1e-9):
    if saved is None or expected is None:
        return saved is expected
    return math.isclose(saved, expected, rel_tol=rel_tol, abs_tol=1e-7)


def verify_saved_replay(registration, result, predictions):
    """Check the saved summaries against frozen public prediction dicts."""
    cases = registration["cases"]
    scenes = result["scenes"]
    require(set(scenes) == set(cases) == set(predictions), "Case sets differ")
    baseline_exact = posthoc_exact = mapping_count = 0
    gaps = []

    for sid, case in cases.items():
        prediction = predictions[sid]
        ranked_beam = prediction["diagnostics"]["ranked_beam"]
        candidates = prediction["diagnostics"]["candidates"]
        row = scenes[sid]
        require(prediction["input_hash"] == case["input_hash"], f"Frozen input hash differs: {sid}")
        rank_costs = {tuple(item["mapping_columns"]): item["rank_J"] for item in ranked_beam}
        baseline_costs = {tuple(item["mapping_columns"]): item["J"] for item in candidates}
        require(candidates and len(rank_costs) == len(ranked_beam)
                and len(baseline_costs) == len(candidates) and baseline_costs.keys() <= rank_costs.keys(),
                f"Frozen beam or baseline candidates differ: {sid}")

        baseline_mapping = candidates[0]["mapping_columns"]
        baseline_is_exact = baseline_mapping == case["correct_mapping_columns"]
        require(row["baseline_mapping_columns"] == baseline_mapping
                and row["baseline_scene_exact"] is baseline_is_exact,
                f"Saved baseline mapping assessment differs: {sid}")
        baseline_exact += baseline_is_exact

        mappings = row["mappings"]
        require(row["state"] == "complete" and row["mapping_count"] == len(rank_costs)
                and [tuple(item["mapping_columns"]) for item in mappings] == list(rank_costs),
                f"Saved mapping beam differs: {sid}")
        mapping_count += len(mappings)

        fitted = {}
        for saved in mappings:
            mapping = tuple(saved["mapping_columns"])
            require(saved["rank_J"] == rank_costs[mapping], f"Saved rank_J differs: {sid}/{mapping}")
            # The original baseline replay allows a slightly wider tolerance.
            require(_same_cost(saved["baseline_J"], baseline_costs.get(mapping), rel_tol=1e-8),
                    f"Saved baseline_J differs: {sid}/{mapping}")
            best = saved["best_feasible"]
            if best is not None:
                require(math.isfinite(best["J"]), f"Non-finite saved J: {sid}/{mapping}")
                fitted[mapping] = best["J"]

        # _verify already replays the poses. Use only saved costs here, without
        # imposing an additional strict ordering on numerically tied mappings.
        require(fitted, f"No saved feasible mapping: {sid}")
        top = nsmallest(2, fitted.values())
        winner_mapping = tuple(row["winner_mapping_columns"])
        winner_j = fitted.get(winner_mapping)
        require(_same_cost(winner_j, top[0]) and _same_cost(row["winner_J"], winner_j)
                and row["maps_to_rank_J"] == rank_costs[winner_mapping], f"Saved winner differs: {sid}")
        gap = top[1] - top[0] if len(top) == 2 else None
        require(_same_cost(row["top2_gap"], gap), f"Saved top2_gap differs: {sid}")
        if gap is not None:
            gaps.append(gap)

        posthoc_is_exact = row["winner_mapping_columns"] == case["correct_mapping_columns"]
        require(row["posthoc_scene_exact"] is posthoc_is_exact,
                f"Saved post-hoc mapping assessment differs: {sid}")
        posthoc_exact += posthoc_is_exact

    require(result["total_cases"] == result["complete_cases"] == len(cases)
            and result["baseline_exact_among_complete_cases"] == baseline_exact
            and result["posthoc_exact_among_complete_cases"] == posthoc_exact,
            "Saved summary differs from independently replayed mapping counts")
    return {"cases": len(cases), "mappings": mapping_count,
            "baseline_exact": baseline_exact, "posthoc_exact": posthoc_exact,
            "minimum_top2_gap": min(gaps, default=None)}


def main():
    # This rebinds the frozen evaluation, prediction lock, inputs and solver
    # sources, including this run's original refit script, to the registration.
    registration = refit._specification()
    registration_path = refit.OUT / "registration.json"
    analysis_path = refit.OUT / "analysis.json"
    require(load(registration_path) == registration,
            "Beam-refit configuration differs from its registration")
    result = load(analysis_path)
    refit._verify(registration, result)

    predictions = {}
    for sid, case in registration["cases"].items():
        result_path = refit.fixed.PARENT / "C" / sid / "payload/result.json"
        require(digest(result_path) == case["public_result_sha256"],
                f"Frozen public result hash differs: {sid}")
        predictions[sid] = load(result_path)["prediction"]

    summary = verify_saved_replay(registration, result, predictions)
    cases = summary["cases"]
    require((cases, summary["baseline_exact"], summary["posthoc_exact"]) == (10, 4, 10),
            "Frozen v3 exact-scene counts differ")
    print("V4_CL_BEAM_REFIT_VERIFIED: "
          f"cases={cases} mappings={summary['mappings']} "
          f"baseline_exact={summary['baseline_exact']}/{cases} posthoc_exact={summary['posthoc_exact']}/{cases} "
          f"min_top2_gap={summary['minimum_top2_gap']:.12g} "
          f"analysis_sha256={digest(analysis_path)}")


if __name__ == "__main__":
    main()
