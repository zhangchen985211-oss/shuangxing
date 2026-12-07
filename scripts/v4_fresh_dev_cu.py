"""Frozen contract and paired analysis for the new C/U development batch."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from math import comb

from dualstar.evaluation.v4_candidate_metrics import evaluation_configuration
from dualstar.io.v4_candidate import canonical_json
import run_v4_cl_uniform_refit_20261124 as pilot
from v4_candidate_artifacts import ROOT, digest, load, require
import v4_fresh_dev_arm_scoring as scoring

BATCH = "20261124_v4_fresh_dev_cu_v1"
PREDICTION_ID = "20261124_v4_fresh_dev_cu_arms_v1"
SCREEN = "shuangxing_v4_fresh_dev_cu_20261124"
PREFLIGHT_SCREEN = "shuangxing_v4_fresh_dev_cu_preflight_retry2_20261124"
PREFLIGHT_LOG = ROOT / "runs/logs/20261124_v4_fresh_dev_cu_preflight_retry2_screen.log"
SMOKE_SUMMARY = ROOT / "runs/20261124_v4_fresh_dev_cu_smoke_v1/summary.json"
CATALOG_RECEIPT = ROOT / "runs/20261124_v4_cu_catalog_v1/catalog_preflight.json"
CATALOG_SHA256 = "f5922be54119c644b1329788b7dda06e75a3fde278d4b7fc94b54585ed29c9be"
PILOT_REGISTRATION_SHA256 = "c8d291d09879a79613972f09ad92285bd93cd31e9d901d173aaa2d6542c1da57"
PREFLIGHT_MARKER = "V4_CU_FRESH_DEV_ENGINEERING_PREFLIGHT_VERIFIED"
SMOKE_EXPECTED = {"S3163": "candidate", "S1219": "refused"}
ARMS = ("C", "U")
STRATA = ((6, 0.3), (6, 3.0), (8, 0.3), (8, 3.0))
STRATUM_SIZE = 8
VALID_TERMINAL_STATES = ("candidate", "refused", "undetermined", "solver_timeout", "worker_error")
LOCK_TERMINAL_STATES = VALID_TERMINAL_STATES + ("wall_timeout",)

FRESH_SOURCE_PATHS = (
    "scripts/v4_fresh_dev_cu.py",
    "scripts/run_v4_fresh_dev_batch_cu_20261124.py",
    "scripts/run_v4_fresh_dev_cu_20261124.py",
    "scripts/run_v4_fresh_dev_cu_scoring_20261124.py",
    "scripts/run_v4_fresh_dev_cu_screen_20261124.sh",
    "dualstar_assoc/tests/test_v4_fresh_dev_cu_contract.py",
    "dualstar_assoc/tests/test_v4_fresh_dev_batch_cu.py",
    "dualstar_assoc/tests/test_v4_fresh_dev_cu.py",
    "dualstar_assoc/tests/test_v4_fresh_dev_cu_scoring.py",
    "scripts/audit_v4_cu_fresh_dev_catalog_20261124.py",
    "scripts/audit_v4_fresh_dev_catalog_20261123.py",
    "scripts/run_v4_fresh_dev_batch_cl_20261124.py",
    "scripts/v4_fresh_dev_arm_scoring.py",
    "scripts/v4_fresh_dev_arms.py",
    "scripts/v4_fresh_dev_arm_worker.py",
    "scripts/run_v4_fresh_dev_arms_20261123.py",
    "scripts/run_v4_1_dev_preflight.py",
    "scripts/run_v4_1_full_dev.py",
    "scripts/v4_1_dev_evaluate.py",
    "scripts/v4_1_g1_entry_qa.py",
    "scripts/v4_1_g1_rendering.py",
    "scripts/audit_v4_fresh_dev_arms_20261123.py",
    "scripts/run_v4_fresh_dev_arms_scoring_v2_20261123.py",
    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
    "dualstar_assoc/dualstar/search/assignment.py",
    "docs/审查附件/v4统一局部重拟合独立开发验证规格_v0.1.md",
)


def configuration():
    """Return the fixed C/U treatment, primary gate, and descriptive-only K3 scope."""
    return {
        "protocol": deepcopy(evaluation_configuration()),
        "version": "v4-fresh-development-cu-v1",
        "truth_access": "after_complete_prediction_and_public_eligibility_locks",
        "primary_k2": {
            "arms": list(ARMS),
            "selected_exposures": [dict(row) for row in scoring.PRIMARY_EXPOSURES],
            "expected_exposure_count": 2,
            "scene_denominator": "all_32_registered_families",
            "candidate_contributes_edges_only_when_terminal_is_candidate": True,
            "noncandidate_predictions": "no_edges",
            "screening_comparison": "U_vs_C",
        },
        "conditional_k3": {
            "arms": list(ARMS),
            "selected_exposures": [dict(row) for row in scoring.THREE_EPOCH_EXPOSURES],
            "expected_exposure_count": 3,
            "scene_denominator": "shared_public_frontend_complete_three_epoch_roster",
            "eligibility_is_prediction_and_truth_independent": True,
            "screening_gate_participation": False,
            "empty_conditional_roster_is_allowed": True,
            "report_exclusion_counts": True,
        },
        "screening_gate": {
            "minimum_exact_scene_gain": 1,
            "maximum_scene_losses": 0,
            "maximum_fp_difference": 0,
            "maximum_new_timeout_numeric_or_process_failures": 0,
            "same_locked_32_scene_roster": True,
            "same_tracking_and_admission_inputs": True,
        },
        "uncertainty": {
            "unit": "family",
            "method": "stratified_paired_empirical_bootstrap_percentile_exact_convolution",
            "replicates": "all_empirical_resamples_within_each_registered_stratum",
            "interval": "two_sided_95_percent_discrete_percentile",
            "sign_test": "exact_two_sided_conditional_on_discordant_families_descriptive_only",
            "population_claim": False,
        },
        "inference_scope": "descriptive_screening_only_no_population_accuracy_or_release_claim",
    }


def _source_hashes():
    parent = pilot._source_hashes()
    require(load(pilot.REG)["source_sha256"] == parent, "Frozen C/U pilot sources changed")
    missing = [path for path in FRESH_SOURCE_PATHS if not (ROOT / path).is_file()]
    require(not missing, f"Incomplete C/U fresh-validation source set: {missing}")
    return {**parent, **{path: digest(ROOT / path) for path in FRESH_SOURCE_PATHS}}


def execution_contract():
    """Return the source-, resource-, catalog-, and treatment-bound run contract."""
    catalog = load(CATALOG_RECEIPT)
    require(digest(CATALOG_RECEIPT) == CATALOG_SHA256
            and catalog["known_exclusion_families"] == 156
            and catalog["new_samples_generated"] is False,
            "Frozen 156-family catalog preflight changed")
    require(digest(pilot.REG) == PILOT_REGISTRATION_SHA256, "Frozen C/U pilot registration changed")
    parent = load(pilot.REG)
    jobs = pilot._pilot_jobs()
    arms = {"C": pilot.source_runner.cl.arm_configurations()["C"], "U": pilot.uniform.configuration()}
    runtime = pilot.source_runner._runtime()
    resources = {"wall_s": pilot.executor.WALL, "outer_s": pilot.executor.OUTER,
                 "memory_bytes": pilot.executor.MEMORY, "file_bytes": pilot.executor.FILE_BYTES}
    frozen_gate = parent["scoring"]["gate"]
    gate = configuration()["screening_gate"]
    require(parent["jobs"] == jobs and parent["arms"] == arms and parent["runtime"] == runtime
            and all(parent[key] == value for key, value in resources.items())
            and gate["minimum_exact_scene_gain"] == frozen_gate["minimum_net_scene_exact_gain"]
            and gate["maximum_scene_losses"] == frozen_gate["maximum_scene_losses"]
            and gate["maximum_fp_difference"] == frozen_gate["maximum_fp_increase"]
            and gate["maximum_new_timeout_numeric_or_process_failures"]
            == frozen_gate["maximum_new_timeout_numeric_or_process_failures"],
            "C/U jobs, limits, runtime, or screening thresholds differ from the locked pilot")
    return {
        "batch_id": BATCH,
        "prediction_id": PREDICTION_ID,
        "experiment": configuration(),
        "arms": arms,
        "jobs": jobs,
        "roster": {"families": 32, "strata": [
            {"n": n, "baseline_km": baseline, "families": STRATUM_SIZE}
            for n, baseline in STRATA]},
        "catalog_preflight_sha256": CATALOG_SHA256,
        "pilot_registration_sha256": PILOT_REGISTRATION_SHA256,
        "runtime": runtime,
        "resources": {**resources, "threads": 1},
        "source_sha256": _source_hashes(),
    }


def execution_contract_sha256(contract=None):
    contract = execution_contract() if contract is None else contract
    return sha256(canonical_json(contract)).hexdigest()


def preflight_evidence(contract=None):
    """Validate exact-source engineering smoke before a new generation is allowed."""
    contract = execution_contract() if contract is None else contract
    expected = execution_contract_sha256(contract)
    exit_file = PREFLIGHT_LOG.with_suffix(PREFLIGHT_LOG.suffix + ".exit")
    require(PREFLIGHT_LOG.is_file() and exit_file.is_file() and SMOKE_SUMMARY.is_file(),
            "C/U engineering preflight artifacts are incomplete")
    log = PREFLIGHT_LOG.read_text(encoding="utf-8")
    smoke = load(SMOKE_SUMMARY)
    terminals = smoke.get("terminals")
    require(exit_file.read_text(encoding="utf-8").strip() == "0"
            and PREFLIGHT_MARKER in log.splitlines()
            and smoke.get("passed") is True and smoke.get("truth_opened") is False
            and smoke.get("experiment_contract_sha256") == expected
            and isinstance(terminals, dict),
            "C/U engineering smoke did not pass against the frozen contract")
    require(set(terminals) == {f"{arm}/{sid}" for arm in ARMS for sid in SMOKE_EXPECTED}
            and all(isinstance(terminals[f"{arm}/{sid}"], dict)
                    and terminals[f"{arm}/{sid}"].get("status") == status
                    for arm in ARMS for sid, status in SMOKE_EXPECTED.items()),
            "C/U engineering smoke terminal roster differs")
    return {
        "summary_sha256": digest(SMOKE_SUMMARY),
        "screen_log_sha256": digest(PREFLIGHT_LOG),
        "screen_exit_sha256": digest(exit_file),
        "experiment_contract_sha256": expected,
    }


def three_epoch_eligibility(results, camera, config, *, admitted, middle_document, terminals=None):
    """Return public, label-free eligibility for the descriptive three-epoch table."""
    if terminals is not None:
        if set(terminals) != set(ARMS) or any(
                not isinstance(terminals[arm], dict)
                or terminals[arm].get("arm") != arm
                or terminals[arm].get("status") not in LOCK_TERMINAL_STATES
                or terminals[arm].get("status") == "wall_timeout"
                for arm in ARMS):
            return False, "missing_validated_tracking"
    if set(results) != set(ARMS) or any(not isinstance(results[arm], dict)
                                         or not isinstance(results[arm].get("tracking"), dict)
                                         for arm in ARMS):
        return False, "missing_validated_tracking"
    tracking = results["C"]["tracking"]
    if results["U"]["tracking"] != tracking:
        return False, "tracking_differs_between_arms"
    batch, decision = admitted(tracking, camera, config)
    if batch is None:
        return False, "two_epoch_admission_failed"
    document, missing = middle_document(batch, tracking, camera)
    if document is None:
        return False, "missing_middle_observations"
    require(decision.get("admitted") is True and not any(missing.values()),
            "Inconsistent C/U three-epoch public eligibility")
    return True, "complete"


def _stratum(row):
    return row["n"], row["baseline_km"]


def _quantile(distribution, denominator, numerator, divisor):
    threshold = (numerator * denominator + divisor - 1) // divisor
    cumulative = 0
    for value in sorted(distribution):
        cumulative += distribution[value]
        if cumulative >= threshold:
            return value
    raise ValueError("Bootstrap percentile could not be resolved")


def paired_uncertainty(rows):
    """Exact stratified paired bootstrap and discordant-pair sign test for 32 families."""
    require(set(rows) == set(ARMS), "Paired rows must contain exactly C and U")
    by_arm = {}
    for arm in ARMS:
        items = rows[arm]
        require(len(items) == 32, f"Expected 32 {arm} primary rows")
        mapping = {row["opaque_id"]: row for row in items}
        require(len(mapping) == len(items), f"Duplicate {arm} family rows")
        by_arm[arm] = mapping
    require(set(by_arm["C"]) == set(by_arm["U"]), "C/U primary rosters differ")

    differences_by_stratum = {stratum: [] for stratum in STRATA}
    gains = losses = both_exact = neither_exact = 0
    for sid, control in by_arm["C"].items():
        candidate = by_arm["U"][sid]
        stratum = _stratum(control)
        require(stratum in differences_by_stratum and _stratum(candidate) == stratum,
                f"C/U stratum differs for {sid}")
        c_exact = control["score"]["scene_exact"]
        u_exact = candidate["score"]["scene_exact"]
        require(type(c_exact) is bool and type(u_exact) is bool, "Invalid exact-scene value")
        difference = int(u_exact) - int(c_exact)
        differences_by_stratum[stratum].append(difference)
        gains += difference == 1
        losses += difference == -1
        both_exact += c_exact and u_exact
        neither_exact += not c_exact and not u_exact
    require(all(len(values) == STRATUM_SIZE for values in differences_by_stratum.values()),
            "Primary roster does not contain eight families in each registered stratum")

    distribution = Counter({0: 1})
    for differences in differences_by_stratum.values():
        block = Counter({0: 1})
        for _ in range(STRATUM_SIZE):
            next_block = Counter()
            for subtotal, count in block.items():
                for difference in differences:
                    next_block[subtotal + difference] += count
            block = next_block
        combined = Counter()
        for left, left_count in distribution.items():
            for right, right_count in block.items():
                combined[left + right] += left_count * right_count
        distribution = combined
    denominator = STRATUM_SIZE ** (STRATUM_SIZE * len(STRATA))
    lower = _quantile(distribution, denominator, 25, 1000)
    upper = _quantile(distribution, denominator, 975, 1000)
    discordant = gains + losses
    p_value = (1.0 if discordant == 0 else
               min(1.0, 2 * sum(comb(discordant, k) for k in range(min(gains, losses) + 1))
                   / (2 ** discordant)))
    return {
        "families": 32,
        "gained": gains,
        "lost": losses,
        "unchanged": both_exact + neither_exact,
        "both_exact": both_exact,
        "neither_exact": neither_exact,
        "net_scene_exact_difference": gains - losses,
        "point_difference": (gains - losses) / 32,
        "stratified_paired_bootstrap_95_percentile_difference": [lower / 32, upper / 32],
        "bootstrap_resamples_per_stratum": STRATUM_SIZE ** STRATUM_SIZE,
        "exact_two_sided_sign_test_p_descriptive": p_value,
        "sign_test_discordant_families": discordant,
        "by_stratum": {f"n{n}_b{baseline:g}": {
            "families": len(differences_by_stratum[(n, baseline)]),
            "gained": sum(value == 1 for value in differences_by_stratum[(n, baseline)]),
            "lost": sum(value == -1 for value in differences_by_stratum[(n, baseline)]),
        } for n, baseline in STRATA},
        "scope": "descriptive_screening_only_no_population_claim",
    }
