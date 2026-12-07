import pytest

import audit_f16_wedge_proposal_20261121_v2 as audit


def test_prepare_in_clean_root_binds_registration_to_identical_v1_input(tmp_path):
    manifest = {**audit.PARENTS, **{name: audit.base.digest(audit.ROOT / name) for name in audit.SOURCES}}
    audit.base._copy_files(audit.ROOT, tmp_path, manifest)
    audit.prepare(tmp_path)
    registered = audit.registered(tmp_path)
    assert audit.registered(tmp_path / audit.SNAPSHOT) == registered
    assert registered[str(audit.REG)] == audit.base.digest(tmp_path / audit.SNAPSHOT / audit.REG)
    assert (tmp_path / audit.INPUT).read_bytes() == (tmp_path / audit.OLD_INPUT).read_bytes()
    with pytest.raises(FileExistsError):
        audit.prepare(tmp_path)


def test_replay_sample_records_both_a_finite_witness_and_an_exact_certificate():
    selected = {row["cell_kind"]: audit.compare_case(row) for row in
                audit.base._read_cases(audit.ROOT / audit.OLD_INPUT)[:3]}
    assert selected["interior_feasible"]["point_witness"] is not None
    assert selected["thin_outside"]["proposal"]["30"]["exclusion"] is None
    cert = selected["thin_outside"]["proposal"]["42"]["exclusion"]
    assert len(cert["normal_a"]) == 3
    assert all(audit.F(value) < 0 for value in cert["generator_dots"])
