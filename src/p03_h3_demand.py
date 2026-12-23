from __future__ import annotations

"""P03 — Tổng hợp demand node H3."""

from typing import Any

import geopandas as gpd
import h3
import numpy as np
import pandas as pd


def _assign_areas(
    demand: pd.DataFrame,
    areas: gpd.GeoDataFrame,
    area_id_column: str,
    area_name_column: str,
) -> pd.DataFrame:
    required = [area_id_column, area_name_column]
    missing = [column for column in required if column not in areas.columns]
    if missing:
        raise ValueError(f"Thiếu cột vùng: {missing}")
    points = gpd.GeoDataFrame(
        demand[["demand_id"]].copy(),
        geometry=gpd.points_from_xy(demand["longitude"], demand["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        points,
        areas[[area_id_column, area_name_column, "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]
    demand["area_id"] = joined[area_id_column].reindex(demand.index).astype("string")
    demand["area_name"] = joined[area_name_column].reindex(demand.index).astype("string")
    return demand


def build_h3_demand(
    demand_points: pd.DataFrame,
    resolution: int,
    areas: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = demand_points.copy()
    coordinates = list(work[["latitude", "longitude"]].itertuples(index=False, name=None))
    work["h3_cell"] = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in coordinates]

    demand = work.groupby("h3_cell", as_index=False)["demand"].sum()
    centers = {cell: h3.cell_to_latlng(cell) for cell in demand["h3_cell"]}
    demand["latitude"] = demand["h3_cell"].map(lambda cell: centers[cell][0])
    demand["longitude"] = demand["h3_cell"].map(lambda cell: centers[cell][1])
    demand["demand_id"] = demand["h3_cell"]
    demand["h3_resolution"] = resolution
    demand = _assign_areas(demand, areas, "area_id", "area_name")

    errors = np.array([
        h3.great_circle_distance(point, centers[cell], unit="m")
        for point, cell in zip(coordinates, work["h3_cell"], strict=True)
    ])
    weights = work["demand"].to_numpy(dtype=float)
    order = np.argsort(errors)
    cumulative = np.cumsum(weights[order])
    quantile_indices = np.searchsorted(cumulative, cumulative[-1] * np.array([0.5, 0.9, 0.95]))
    quantiles = errors[order[quantile_indices]]
    metrics = {
        "h3_resolution": resolution,
        "demand_nodes": len(demand),
        "total_demand": float(demand["demand"].sum()),
        "representative_error_median_m": float(quantiles[0]),
        "representative_error_p90_m": float(quantiles[1]),
        "representative_error_p95_m": float(quantiles[2]),
        "representative_error_max_m": float(errors.max()),
        "demand_nodes_without_area": int(demand["area_id"].isna().sum()),
    }
    return demand, metrics
