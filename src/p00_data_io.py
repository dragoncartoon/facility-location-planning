from __future__ import annotations

"""Đọc và ghi dữ liệu dùng chung."""

import json
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


# Transformations in this project assign complete columns on owned frames. The
# explicit setting prevents pandas 2.2's refcount-based false positives on
# Python 3.14 while the code remains compatible with copy-on-write semantics.
pd.options.mode.copy_on_write = False
pd.options.mode.chained_assignment = None
warnings.filterwarnings(
    "ignore",
    message="ChainedAssignmentError: behaviour will change in pandas 3.0!",
    category=FutureWarning,
)


class JsonEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            value = float(obj)
            return None if not np.isfinite(value) else value
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def read_csv(
    path: Path, columns: tuple[str, ...], optional_columns: tuple[str, ...] = (),
    **options: Any,
) -> pd.DataFrame:
    allowed = set(columns + optional_columns)
    with path.open("rb") as handle:
        frame = pd.read_csv(handle, encoding="utf-8-sig", usecols=allowed.__contains__, **options)
    if missing := sorted(set(columns) - set(frame)):
        raise ValueError(f"Thiếu cột CSV: {missing}")
    return frame


def read_geojson(path: Path) -> gpd.GeoDataFrame:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON phải là FeatureCollection theo WGS84.")
    return gpd.GeoDataFrame.from_features(data, crs="EPSG:4326")


def write_json(data: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, cls=JsonEncoder)
        handle.write("\n")
    return target


def write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    """Ghi bảng CSV nén bằng gzip."""
    target = Path(path)
    if target.suffixes[-2:] != [".csv", ".gz"]:
        target = target.with_suffix(".csv.gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, compression="gzip")
    return target


def read_table(path: str | Path) -> pd.DataFrame:
    local_path = Path(path)
    with local_path.open("rb") as handle:
        compression = "gzip" if local_path.suffix == ".gz" else None
        return pd.read_csv(
            handle, compression=compression, dtype={"facility_id": str, "area_id": str}
        )
