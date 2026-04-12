import pytest
from src.config import parse_config


def test_parse_config(tmp_path):
    config_content = """
    pipeline:
      input_dir: "/data/in"
      output_dir: "/data/out"
      num_workers: 4
      steps:
        - name: "load"
        - name: "normalize"
          lufs: -23
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content)

    cfg = parse_config(str(config_path))
    assert cfg["input_dir"] == "/data/in"
    assert cfg["num_workers"] == 4
    assert len(cfg["steps"]) == 2
    assert cfg["steps"][1]["lufs"] == -23


def test_parse_config_file_not_found():
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        parse_config("nonexistent.yaml")


def test_parse_config_invalid_yaml(tmp_path):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(":")  # Invalid YAML

    with pytest.raises(ValueError, match="Invalid YAML format"):
        parse_config(str(config_path))


def test_parse_config_empty_file(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("")

    with pytest.raises(
        ValueError, match="Config must specify input_dir and output_dir"
    ):
        parse_config(str(config_path))


def test_parse_config_non_dict_root(tmp_path):
    config_path = tmp_path / "list.yaml"
    config_path.write_text("- item1\n- item2")

    with pytest.raises(
        ValueError, match="Config must specify input_dir and output_dir"
    ):
        parse_config(str(config_path))
