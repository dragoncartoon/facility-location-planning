from __future__ import annotations

"""P06 — Gán điểm nhu cầu và cơ sở vào vùng định tuyến."""

from typing import Any

import pandas as pd


DEFAULT_ROUTING_ZONE = "default"


def _inside_bbox(frame: pd.DataFrame, bbox: list[float]) -> pd.Series:
    min_lon, min_lat, max_lon, max_lat = (float(value) for value in bbox)
    return frame["longitude"].between(min_lon, max_lon) & frame["latitude"].between(
        min_lat, max_lat
    )


def apply_study_zones(
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict travel to configured zones and optionally fix their allocations."""
    demand = demand.copy()
    facilities = facilities.copy()
    demand["routing_zone"] = DEFAULT_ROUTING_ZONE
    facilities["routing_zone"] = DEFAULT_ROUTING_ZONE
    facilities["optimization_locked"] = False

    for zone in config.get("special_zones", {}).values():
        zone_id = str(zone["routing_zone"])
        demand.loc[_inside_bbox(demand, zone["bbox"]), "routing_zone"] = zone_id
        facility_mask = _inside_bbox(facilities, zone["bbox"])
        facilities.loc[facility_mask, "routing_zone"] = zone_id
        if bool(zone.get("fixed_existing_plan", False)):
            facilities.loc[facility_mask, "optimization_locked"] = True
            facilities.loc[facility_mask, "max_vehicles"] = facilities.loc[
                facility_mask, "current_vehicles"
            ]

    facilities["optimization_locked"] = facilities["optimization_locked"].astype(bool)
    return demand, facilities


def keep_same_zone_od(
    matrix: pd.DataFrame,
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only OD pairs whose endpoints share a routing zone."""
    if matrix.empty or "routing_zone" not in demand or "routing_zone" not in facilities:
        return matrix.copy()
    demand_zone = demand.set_index(demand["demand_id"].astype(str))["routing_zone"].to_dict()
    facility_zone = facilities.set_index(facilities["facility_id"].astype(str))[
        "routing_zone"
    ].to_dict()
    result = matrix.copy()
    result["demand_id"] = result["demand_id"].astype(str)
    result["facility_id"] = result["facility_id"].astype(str)
    same_zone = result["demand_id"].map(demand_zone).eq(result["facility_id"].map(facility_zone))
    return result.loc[same_zone].reset_index(drop=True)
