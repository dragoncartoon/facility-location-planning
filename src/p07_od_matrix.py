from __future__ import annotations

"""P07 — Tạo và rút gọn ma trận OD."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .p00_data_io import read_table, write_table
from .p04_routing import (
    EDGE_TIME_ENGINE,
    ROUTING_SCHEMA_VERSION,
    SHORTEST_PATH_ENGINE,
    networkx_travel_times_from_source,
)
from .p06_study_zones import keep_same_zone_od


def od_cache_key(
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    graph_path: Path,
    cutoff_seconds: float,
    graph_report: dict[str, Any],
) -> str:
    digest = hashlib.sha256()
    demand_columns = ["demand_id", "network_node", "network_eligible"]
    facility_columns = ["facility_id", "network_node", "network_eligible"]
    if "routing_zone" in demand:
        demand_columns.append("routing_zone")
    if "routing_zone" in facilities:
        facility_columns.append("routing_zone")
    demand_signature = demand[demand_columns].astype(str).agg(":".join, axis=1)
    facility_signature = facilities[facility_columns].astype(str).agg(":".join, axis=1)
    digest.update("|".join(sorted(demand_signature)).encode())
    digest.update("|".join(sorted(facility_signature)).encode())
    source = graph_path.stat()
    digest.update(f"{source.st_dev}:{source.st_ino}:{source.st_size}:{source.st_mtime_ns}".encode())
    digest.update(json.dumps(graph_report, sort_keys=True).encode())
    digest.update(str(cutoff_seconds).encode())
    digest.update(ROUTING_SCHEMA_VERSION.encode())
    return digest.hexdigest()[:16]


def build_od_matrix(
    graph: nx.MultiDiGraph,
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    weight: str,
    cutoff_minutes: float,
    coverage_minutes: float,
    cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_path = cache_dir / f"od_{cache_key}.csv.gz" if cache_dir is not None and cache_key else None
    if cache_path is not None and cache_path.exists():
        matrix = read_table(cache_path)
        # The cache key intentionally represents geometry/network reachability.
        # Coverage is an analysis parameter and must be refreshed when the
        # internal-delay assumption changes.
        matrix = keep_same_zone_od(matrix, demand, facilities)
        matrix["covered"] = matrix["travel_time_minutes"].le(float(coverage_minutes)).astype(int)
        return matrix, _od_report(matrix, demand, facilities, cutoff_minutes, coverage_minutes, True)

    targets: dict[Any, list[str]] = defaultdict(list)
    eligible_demand = demand.loc[demand.get("network_eligible", True).astype(bool)]
    eligible_facilities = facilities.loc[facilities.get("network_eligible", True).astype(bool)]
    for row in eligible_demand[["demand_id", "network_node"]].itertuples(index=False):
        targets[row.network_node].append(str(row.demand_id))

    sources: dict[Any, list[str]] = defaultdict(list)
    for row in eligible_facilities[["facility_id", "network_node"]].itertuples(index=False):
        sources[row.network_node].append(str(row.facility_id))

    cutoff_seconds = float(cutoff_minutes) * 60.0
    rows: list[tuple[str, str, float]] = []
    for source_node, facility_ids in sources.items():
        distances = networkx_travel_times_from_source(
            graph,
            source_node,
            cutoff_seconds=cutoff_seconds,
            weight=weight,
        )
        for target_node, demand_ids in targets.items():
            seconds = distances.get(target_node)
            if seconds is None:
                continue
            for facility_id in facility_ids:
                for demand_id in demand_ids:
                    rows.append((demand_id, facility_id, float(seconds)))

    matrix = pd.DataFrame(rows, columns=["demand_id", "facility_id", "travel_time_seconds"])
    matrix = keep_same_zone_od(matrix, demand, facilities)
    matrix["travel_time_minutes"] = matrix["travel_time_seconds"] / 60.0
    matrix["covered"] = matrix["travel_time_minutes"].le(float(coverage_minutes)).astype(int)
    if cache_path is not None:
        write_table(matrix, cache_path)
    return matrix, _od_report(matrix, demand, facilities, cutoff_minutes, coverage_minutes, False)


def prune_od_matrix(matrix: pd.DataFrame, nearest_outside_per_demand: int) -> pd.DataFrame:
    """Keep covered arcs and nearest outside arcs, including ties at the cutoff."""
    if matrix.empty:
        return matrix.copy()
    covered = matrix.loc[matrix["covered"].eq(1)]
    outside = matrix.loc[matrix["covered"].eq(0)].sort_values(
        ["demand_id", "travel_time_minutes", "facility_id"]
    )
    keep_count = max(0, int(nearest_outside_per_demand))
    if keep_count == 0:
        outside = outside.iloc[0:0]
    else:
        cutoff = outside.groupby("demand_id", sort=False)["travel_time_minutes"].transform(
            lambda values: values.nsmallest(keep_count).max()
        )
        outside = outside.loc[outside["travel_time_minutes"].le(cutoff)]
    return pd.concat([covered, outside], ignore_index=True).sort_values(
        ["demand_id", "travel_time_minutes", "facility_id"]
    ).reset_index(drop=True)


def _od_report(
    matrix: pd.DataFrame,
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    cutoff_minutes: float,
    coverage_minutes: float,
    used_cache: bool,
) -> dict[str, Any]:
    nodes_with_arcs = matrix["demand_id"].nunique() if not matrix.empty else 0
    return {
        "demand_nodes": int(len(demand)),
        "facilities": int(len(facilities)),
        "od_pairs": int(len(matrix)),
        "covered_pairs": int(matrix["covered"].sum()) if not matrix.empty else 0,
        "demand_nodes_without_od_arc": int(len(demand) - nodes_with_arcs),
        "cutoff_minutes": float(cutoff_minutes),
        "coverage_minutes": float(coverage_minutes),
        "used_cache": bool(used_cache),
        "storage_format": "gzip_csv",
        "routing_schema_version": ROUTING_SCHEMA_VERSION,
        "edge_time_engine": EDGE_TIME_ENGINE,
        "shortest_path_engine": SHORTEST_PATH_ENGINE,
    }
