"""Local G1 metadata checks tested without the delivery or any real payload."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import pytest

import audit_v4_1_g1_readiness as audit
from v4_candidate_artifacts import load


def _catalogue():
    rows, splits, table = [], {s: [] for s in audit.SPLIT_COUNTS}, []
    # Put exactly six N=6 and six N=8 families in train for this fixture.
    for fid in range(50):
        split = "train" if fid < 35 else "validation" if fid < 40 else "test"
        n = 6 if fid < 6 else 8 if fid < 12 else 10
        for i, profile in enumerate(audit.PROFILES):
            sid = f"S{fid * 8 + i:04d}"
            row = {"sequence_id": sid, "family_id": fid, "split": split, "profile": profile}
            rows.append({**row, "profile_index": i, "metrics": {"target_count": n}})
            splits[split].append(sid)
            table.append({**row, "family_id": str(fid), "target_count": str(n)})
    return rows, splits, table


def test_exact_common_catalogue_and_training_cohort():
    index = audit._coverage(*_catalogue())
    assert len(index) == 400
    assert sum(row[1] == "control" for row in index.values()) == 50
    roster = [f"S{8 * i:04d}" for i in range(12)]
    regs = [{"roster": roster, "role": "train_only_development"},
            {"roster": roster[::-1], "role": "train_control_development_only"}]
    assert audit._training(regs, index) == 12


@pytest.mark.parametrize("mutation, message", [
    ("family_count_unchanged", "family/profile"), ("profile_name", "metadata"),
    ("split_same_count", "Split metadata"), ("csv_identifier", "CSV catalog"),
    ("family_spans_roles", "family/profile"),
])
def test_coverage_rejects_inconsistent_metadata(mutation, message):
    rows, splits, table = _catalogue()
    if mutation == "family_count_unchanged":
        rows[-1]["family_id"] = 48
    elif mutation == "profile_name":
        rows[-1]["profile"] = "control"
    elif mutation == "split_same_count":
        splits["train"][-1], splits["test"][0] = splits["test"][0], splits["train"][-1]
    elif mutation == "csv_identifier":
        table[-1]["sequence_id"] = table[-2]["sequence_id"]
    else:
        rows[1]["split"] = "test"
    with pytest.raises(ValueError, match=message):
        audit._coverage(rows, splits, table)


@pytest.mark.parametrize("replacement", ("S0001", "S0280", "S0080"))
def test_training_rejects_a_profile_holdout_or_duplicate_even_at_equal_size(replacement):
    index = audit._coverage(*_catalogue())
    roster = [f"S{8 * i:04d}" for i in range(12)]
    roster[-1] = replacement
    with pytest.raises(ValueError, match="same frozen cohort"):
        audit._training([{"roster": roster, "role": "train_only_development"}], index)


def _dev():
    ds = {"role": "dev_only", "release_authorized": False, "master_seed": 5678, "seed_namespace": "fixture-readiness-v1",
          "original_exposure_times_s": [44., 60., 76.], "scenes": [
              {"family_id": 51, "opaque_id": "S6000", "target_count": 6, "profile_index": 0},
              {"family_id": 52, "opaque_id": "S6001", "target_count": 8, "profile_index": 0}]}
    pre = {"development": ds, "legacy": {"master_seed": 23}}
    full = {"development": deepcopy(ds), "role": "dev_only", "generation_of_formal_batch": False, "release_authorized": False,
            "source_sha256": {k: audit.PINS[k] for k in (audit.PRE, audit.PRE_RECEIPT)}}
    full["development"]["original_exposure_times_s"] = list(range(0, 121, 2))
    pre_qa = {"status": "DEV_PREFLIGHT_PASSED_NO_RELEASE", "release_authorized": False, "registration_sha256": audit.PINS[audit.PRE]}
    full_qa = {"status": "FULL_FRAME_DEV_EXPORT_VALIDATED", "release_authorized": False, "total_frames": 244,
               "comparison": {"legacy_families": 50, "development_families": 2, "family_pairs": 101, "track_pairs": 13499, "conflicts": []}}
    return pre, full, pre_qa, full_qa


def test_development_full_frames_do_not_add_a_family():
    assert audit._dev_count(*_dev(), audit._coverage(*_catalogue())) == 2


@pytest.mark.parametrize("field, value", [("seed_namespace", "renamed-fixture"), ("master_seed", 124),
                                         ("original_exposure_times_s", list(range(0, 120, 2)))])
def test_development_rejects_an_unbound_parent_or_missing_exposure(field, value):
    data = _dev()
    data[1]["development"][field] = value
    with pytest.raises(ValueError, match="lineage or full-frame extension"):
        audit._dev_count(*data, {})


def test_not_a_payload_reader_and_no_symlink_following(tmp_path):
    with pytest.raises(ValueError, match="allowlist"):
        audit._read(tmp_path, "data/arbitrary/A.npz")
    source = tmp_path / audit.DESIGN
    source.parent.mkdir(parents=True)
    linked = tmp_path / "unlisted.txt"
    linked.write_bytes(b"fixture")
    source.symlink_to(linked)
    with pytest.raises(ValueError, match="location"):
        audit._read(tmp_path, audit.DESIGN)
    source.unlink()
    source.write_bytes(b"fixed metadata bytes")
    assert audit._read(tmp_path, audit.DESIGN) == b"fixed metadata bytes"


def test_digest_changes_and_duplicate_json_fail_closed():
    digest = sha256(b"fixture").hexdigest()
    audit._matches(b"fixture", digest)
    with pytest.raises(ValueError, match="digest"):
        audit._matches(b"fixture!", digest)
    with pytest.raises(ValueError, match="Duplicate"):
        audit._json(b'{"same":1,"same":2}')


def test_output_is_append_only_and_not_authorization(tmp_path, monkeypatch):
    result = tmp_path / "readiness.json"
    monkeypatch.setattr(audit, "metadata", lambda root: {"metadata_and_receipt_sha256": {}, "legacy_control_base_families": 50,
                                                        "known_distinct_v41_dev_families": 2})
    monkeypatch.setattr(audit, "host_snapshot", lambda root: {"approved_run_root": "pending"})
    monkeypatch.setattr(sys, "argv", ["audit", "--output", str(result)])
    audit.main()
    doc = load(result)
    assert doc["status"] == audit.STATUS
    assert all(doc[key] is False for key in audit.FLAGS)
    assert doc["approved_gates"] == doc["formal_families"] == 0
    assert doc["planned_raw_pixels_only"] == {"frames": 7320, "bytes": 3837788160}
    with pytest.raises(FileExistsError):
        audit.main()
    assert load(result) == doc
