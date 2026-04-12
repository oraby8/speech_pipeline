import yaml


def parse_config(config_path: str) -> dict:
    try:
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        # Let open() fail naturally to avoid TOCTOU race conditions
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML format in config: {e}")

    # Defend against empty files (None) or non-dictionary roots
    if not isinstance(data, dict):
        data = {}

    pipeline_cfg = data.get("pipeline", {})
    if "input_dir" not in pipeline_cfg or "output_dir" not in pipeline_cfg:
        raise ValueError("Config must specify input_dir and output_dir")

    return pipeline_cfg
