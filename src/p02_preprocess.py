"""Kiểm tra dữ liệu nhu cầu tổng hợp và cơ sở."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


def clean_demand_points(
    raw: pd.DataFrame, study_boundary: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = ["latitude", "longitude", "demand"]
    points = raw[columns].apply(pd.to_numeric, errors="coerce")
    valid = (
        points["latitude"].between(-90, 90)
        & points["longitude"].between(-180, 180)
        & np.isfinite(points["demand"])
        & points["demand"].gt(0)
    )
    points = points.loc[valid].copy()
    geometry = gpd.GeoSeries(
        gpd.points_from_xy(points["longitude"], points["latitude"]),
        index=points.index,
        crs="EPSG:4326",
    )
    boundary = study_boundary.geometry.union_all()
    inside = geometry.intersects(boundary)
    retained = points.loc[inside]
    report = {
        "input_rows": len(raw),
        "valid_rows": len(retained),
        "invalid_rows": int((~valid).sum()),
        "outside_boundary_rows": int((~inside).sum()),
        "total_demand": float(retained["demand"].sum()),
    }
    return retained.reset_index(drop=True), report


FACILITY_COLUMNS = (
    "facility_id", "name", "latitude", "longitude",
    "current_vehicles", "is_existing", "is_candidate",
)


def normalize_facilities(
    raw: pd.DataFrame, default_max_vehicles: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    missing = sorted(set(FACILITY_COLUMNS) - set(raw))
    if missing:
        raise ValueError(f"Thiếu cột cơ sở: {missing}")

    frame = raw[list(FACILITY_COLUMNS)].copy()
    for column in ("latitude", "longitude"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("is_existing", "is_candidate"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int).clip(0, 1)
    frame.loc[frame["is_existing"].eq(1), "is_candidate"] = 0
    current = pd.to_numeric(frame["current_vehicles"], errors="coerce").fillna(0).clip(lower=0)
    frame["current_vehicles"] = current.where(frame["is_existing"].eq(1), 0).astype(int)

    explicit_max = "max_vehicles" in raw
    maximum = pd.to_numeric(raw["max_vehicles"], errors="coerce") if explicit_max else pd.Series(
        default_max_vehicles, index=raw.index
    )
    frame["max_vehicles"] = np.maximum(maximum.fillna(default_max_vehicles), frame["current_vehicles"]).astype(int)

    coordinate_valid = frame["latitude"].between(-90, 90) & frame["longitude"].between(-180, 180)
    if not coordinate_valid.all():
        raise ValueError(f"Có {int((~coordinate_valid).sum())} facility thiếu hoặc sai tọa độ")
    if frame["facility_id"].isna().any() or frame["facility_id"].duplicated().any():
        raise ValueError("facility_id phải có giá trị và duy nhất.")

    report = {
        "facility_rows": int(len(frame)),
        "existing_facilities": int(frame["is_existing"].sum()),
        "candidate_facilities": int(frame["is_candidate"].sum()),
        "current_vehicles": int(frame["current_vehicles"].sum()),
        "max_vehicles_source": "input_column" if explicit_max else "configured_default",
        "default_max_vehicles": int(default_max_vehicles),
    }
    return frame, report
