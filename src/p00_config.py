from __future__ import annotations

"""Cấu hình dùng chung cho toàn bộ pipeline."""

import math
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/planning.yaml")


def _set_coverage_threshold(config: dict[str, Any]) -> None:
    response = float(config["study"]["service_time_limit_minutes"])
    delay = float(config["study"]["preparation_minutes"])
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("study.preparation_minutes phải là số hữu hạn không âm")
    if not math.isfinite(response) or response <= delay:
        raise ValueError("study.service_time_limit_minutes phải hữu hạn và lớn hơn preparation_minutes")
    config["network"]["coverage_minutes"] = response - delay


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    project_root = config_path.parent.parent
    config["project_root"] = project_root
    for key, value in config["paths"].items():
        candidate = Path(value)
        config["paths"][key] = candidate if candidate.is_absolute() else project_root / candidate

    _set_coverage_threshold(config)

    for key in ("cache_dir", "output_dir", "log_dir"):
        config["paths"][key].mkdir(parents=True, exist_ok=True)
    return config
