"""No data files, legacy modules, or renderer are needed for these tests."""

from copy import deepcopy

import pytest

import audit_v4_1_g1_exclusion as audit
import v4_1_g1_exclusion as gate


def _check(policy, sources, batch, *, policy_sha=audit.REQUIREMENTS_SHA256, batch_sha=audit.PROPOSALS_SHA256):
    return gate.check_before_render(policy, sources, batch, expected_requirements_sha256=policy_sha, expected_proposals_sha256=batch_sha)


def _relock_source(policy, source):
    # Used for schema tests: inconsistent inputs must fail even if the
    # controller locked their bytes before checking the record contents.
    next(p for p in policy["required_sources"] if p["source_id"] == source["source_id"])["catalog_sha256"] = gate.canonical_sha256(source)
    return gate.canonical_sha256(policy)


def _stopped(result, stage, reason):
    assert result == {"status": "STOP_BEFORE_RENDER", "stage": stage, "reason": reason, "invoke_fixture_stub": False,
                      **dict.fromkeys(("generation_authorized", "release_authorized", "scoring_authorized"), False)}


def test_fixed_isolated_audit_contract_and_stub_calls():
    result = audit.run_cases()
    assert len(result["results"]) == 20
    assert result["stopped_cases"] == 17
    assert result["fixture_stub_calls"] == 3


def test_inventory_checks_exact_sources_and_keys_and_does_not_mutate_inputs():
    inputs = audit.fixture()
    snapshot = deepcopy(inputs)
    policy, sources, batch = inputs
    result = _check(*inputs)
    assert result == {"status": "FIXTURE_EXCLUSION_CHECK_PASSED", "invoke_fixture_stub": True, **audit.EXPECTED_POSITIVE,
                      **gate.AUTHORIZATION_FLAGS}
    assert inputs == snapshot
    assert _check(policy, sources[::-1], batch) == result
    serialized = str(result)
    for key in ("fixture-row-", "fixture-root-", "S9401", "reference", "review_sha256", "streams"):
        assert key not in serialized


def test_policy_and_catalog_cannot_drop_entire_source_class_even_with_new_hash():
    policy, sources, batch = audit.fixture()
    policy["required_sources"] = policy["required_sources"][:1]
    result = _check(policy, sources[:1], batch, policy_sha=gate.canonical_sha256(policy))
    _stopped(result, "requirements", "REQUIRED_SOURCE_CLASSES_INCOMPLETE")


@pytest.mark.parametrize("change,reason", [
    ("duplicate_source", "DUPLICATE_SOURCE"), ("undeclared_source", "UNDECLARED_SOURCE"),
    ("bad_epoch", "COORDINATES_UNVERIFIED"), ("different_bit_generator", "BIT_GENERATOR_UNVERIFIED"),
    ("changed_origin", "SOURCE_PROVENANCE_MISMATCH"),
    ("nonfinite_state", "CATALOG_PAYLOAD_INVALID"),
])
def test_catalog_stops_before_proposal_evaluation(change, reason, monkeypatch):
    p, sources, b = audit.fixture()
    if change == "duplicate_source":
        sources.append(deepcopy(sources[0]))
    elif change == "undeclared_source":
        sources.append({**sources[0], "source_id": "fixture-new-source"})
    elif change == "bad_epoch":
        sources[1]["coordinates"]["epoch_id"] = "fixture-other-epoch"
    elif change == "different_bit_generator":
        sources[1]["bit_generator"] = "MT19937"
    elif change == "changed_origin":
        sources[2]["origin_sha256"] = "a" * 64
    else:
        sources[1]["families"][0]["targets"][0][0] = float("inf")

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid catalog reached proposal evaluation")

    monkeypatch.setattr(gate, "_proposals", forbidden)
    _stopped(_check(p, sources, b), "catalog", reason)


@pytest.mark.parametrize("change,reason", [
    ("missing_observer", "TRACK_SET_INCOMPLETE"), ("missing_target", "TRACK_SET_INCOMPLETE"),
    ("missing_stream", "STREAM_DOMAINS_INCOMPLETE"), ("boolean_seed", "INVALID_SEED"),
    ("malformed_state", "STATE_INVALID"), ("unrecognized_n", "TARGET_COUNT_INVALID"),
])
def test_catalog_digests_do_not_replace_schema_checks(change, reason):
    policy, sources, batch = audit.fixture()
    source, row = sources[0], sources[0]["families"][0]
    if change == "missing_observer":
        del row["observers"]["B"]
    elif change == "missing_target":
        row["targets"].pop()
    elif change == "missing_stream":
        del row["streams"]["local_id_b"]
    elif change == "boolean_seed":
        row["streams"]["base"] = False
    elif change == "malformed_state":
        row["reference"][3] = "7600"
    else:
        row["n"] = 17
    _stopped(_check(policy, sources, batch, policy_sha=_relock_source(policy, source)), "catalog", reason)


def test_wrong_planned_role_or_missing_mechanism_stream_fails_even_with_matching_digest():
    p, sources, b = audit.fixture()
    row = b["families"][0]
    row["role"] = "training"
    _stopped(_check(p, sources, b, batch_sha=gate.canonical_sha256(b)), "proposals", "ROLE_INVALID")
    row["role"] = "select"
    del row["streams"]["shot_a"]
    _stopped(_check(p, sources, b, batch_sha=gate.canonical_sha256(b)), "proposals", "STREAM_DOMAINS_INCOMPLETE")


def test_equal_effective_stream_with_unequal_numeric_seed_fails_before_orbits(monkeypatch):
    p, sources, b = audit.fixture()
    old = sources[0]["families"][0]["streams"]["base"]
    new = b["families"][1]["streams"]["shot_b"]
    increment = gate.sampling._stream_increment
    assert old != new and increment(old) != increment(new)
    monkeypatch.setattr(gate.sampling, "_stream_increment", lambda seed: increment(old if seed == new else seed))

    def forbidden(*args, **kwargs):
        pytest.fail("Stream conflict reached orbit comparisons")

    monkeypatch.setattr(gate, "_check_orbits", forbidden)
    _stopped(_check(p, sources, b), "streams", "EFFECTIVE_STREAM_CONFLICT")


def test_reversed_targets_with_new_name_new_parent_and_new_seeds_still_conflict():
    p, sources, b = audit.fixture()
    old = sources[0]["families"][0]
    new = b["families"][0]
    assert new["n"] == old["n"]
    new.update(reference=old["reference"][:], observers=deepcopy(old["observers"]), targets=deepcopy(old["targets"][::-1]))
    _stopped(_check(p, sources, b, batch_sha=gate.canonical_sha256(b)), "orbits", "ARCHIVE_ORBIT_CONFLICT")


def test_using_a_batch_stream_twice_is_rejected():
    p, sources, b = audit.fixture()
    b["families"][0]["streams"]["baseline"] = b["batch_streams"]["split_n8"]
    _stopped(_check(p, sources, b, batch_sha=gate.canonical_sha256(b)), "streams", "EFFECTIVE_STREAM_CONFLICT")


def test_historical_repetitions_reserve_their_values_rather_than_force_new_sampling():
    p, sources, b = audit.fixture()
    dev0, dev1 = sources[1:]
    # A known existing derivative may intentionally carry the same base lineage.
    r = dev1["families"][0]
    o = dev0["families"][0]
    r.update(base_ancestor=o["base_ancestor"], reference=deepcopy(o["reference"]), opaque_id=o["opaque_id"])
    r["streams"]["base"] = o["streams"]["base"]
    digest = _relock_source(p, dev1)
    assert _check(p, sources, b, policy_sha=digest)["status"] == "FIXTURE_EXCLUSION_CHECK_PASSED"
    b["families"][0]["streams"]["base"] = o["streams"]["base"]
    _stopped(_check(p, sources, b, policy_sha=digest, batch_sha=gate.canonical_sha256(b)), "streams", "EFFECTIVE_STREAM_CONFLICT")
