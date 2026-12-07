from __future__ import annotations

from pathlib import Path

import pytest

from dualstar.config import load_config


def test_project_config_loads_and_resolves_paths(tmp_path):
    import yaml

    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "configs/v3_dev.yaml", project_root=root)
    assert cfg.config_hash
    assert cfg.method == "g0-exhaustive"
    assert cfg.objective.version == "objective_v1"
    assert cfg.search.initial_mapping_limit == 8
    raw = yaml.safe_load((root / "configs/v3_dev.yaml").read_text())
    configured_path = Path(raw["input"]["public_root"])
    expected_path = configured_path if configured_path.is_absolute() else root / configured_path
    assert cfg.input.public_root == expected_path.resolve()
    # A copied checkout must resolve relative inputs against its declared root.
    raw["input"]["public_root"] = "data/v3_public"
    raw["input"]["tasks_csv"] = "tasks/dev_opaque.csv"
    path = tmp_path / "relative.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    relocated = load_config(path, project_root=tmp_path)
    assert relocated.input.public_root == (tmp_path / "data/v3_public").resolve()
    assert relocated.input.tasks_csv == (tmp_path / "tasks/dev_opaque.csv").resolve()


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("unknown: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(path)


def test_nested_unknown_and_confirmation_are_rejected(tmp_path):
    import yaml
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "configs/v3_dev.yaml").read_text())
    raw["geometry"]["secret_truth"] = "/forbidden"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="geometry keys differ"):
        load_config(path, project_root=root)
    del raw["geometry"]["secret_truth"]
    raw["confirmation"]["policy"] = "interval_certified"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="not calibrated"):
        load_config(path, project_root=root)


def test_method_id_and_beam_width_are_versioned_together(tmp_path):
    import yaml
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "configs/v3_g0_dev_diag_n7_1subset.yaml").read_text())
    raw["method"] = "g0-beam512-dev-v1"
    raw["baseline"]["beam_width"] = 512
    path = tmp_path / "wide.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_config(path, project_root=root).method == "g0-beam512-dev-v1"
    raw["baseline"]["beam_width"] = 128
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="requires baseline.beam_width=512"):
        load_config(path, project_root=root)


def test_epoch_vote_configuration_explicitly_allows_single_epoch(tmp_path):
    import yaml
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "configs/epoch_vote_artificial.yaml").read_text())
    raw["geometry"]["k_supported"] = [1, 2, 3]
    path = tmp_path / "epoch.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert 1 in load_config(path, project_root=root).geometry.k_supported
    raw["geometry"]["k_supported"] = [2, 3]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="explicitly allow K=1"):
        load_config(path, project_root=root)
