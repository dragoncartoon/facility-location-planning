from __future__ import annotations

"""P05 — Lọc graph drive và snapping."""

from typing import Any

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from .p04_routing import prepare_osmnx_travel_times


DEFAULT_VALID_DRIVE_HIGHWAYS = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "service",
        "road",
    }
)
DRIVE_GRAPH_VALIDATION_SCHEMA = "drive-highway-component-filter-v1"


def _edge_highways(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return {str(item).strip().lower() for item in value if str(item).strip()}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {str(value).strip().lower()}


def _edge_is_drivable(data: dict[str, Any], allowed: set[str]) -> bool:
    if not (_edge_highways(data.get("highway")) & allowed):
        return False
    for key in ("motor_vehicle", "vehicle"):
        value = str(data.get(key, "")).strip().lower()
        if value in {"no", "private"}:
            return False
    return str(data.get("access", "")).strip().lower() != "no"


def sanitize_drive_graph(
    graph: nx.MultiDiGraph,
    allowed_highways: set[str] | frozenset[str] = DEFAULT_VALID_DRIVE_HIGHWAYS,
    minimum_component_nodes: int = 20,
) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    """Remove non-drivable edges and tiny components before any nearest-node snap."""
    allowed = {str(value).strip().lower() for value in allowed_highways}
    minimum = max(2, int(minimum_component_nodes))
    before_nodes = int(graph.number_of_nodes())
    before_edges = int(graph.number_of_edges())
    invalid_edges = [
        (u, v, key)
        for u, v, key, data in graph.edges(keys=True, data=True)
        if not _edge_is_drivable(data, allowed)
    ]
    graph.remove_edges_from(invalid_edges)
    isolated_nodes = list(nx.isolates(graph))
    graph.remove_nodes_from(isolated_nodes)

    small_component_nodes: list[Any] = []
    component_sizes_before_pruning: list[int] = []
    for component in nx.weakly_connected_components(graph):
        size = len(component)
        component_sizes_before_pruning.append(size)
        if size < minimum:
            small_component_nodes.extend(component)
    graph.remove_nodes_from(small_component_nodes)

    # Speeds previously inferred on an unfiltered multimodal graph are not
    # reusable. Preserve OSM maxspeed/highway and let OSMnx infer the clean set.
    for _, _, _, data in graph.edges(keys=True, data=True):
        data.pop("speed_kph", None)
        data.pop("travel_time", None)

    component_sizes = sorted(
        (len(component) for component in nx.weakly_connected_components(graph)), reverse=True
    )
    report = {
        "drive_graph_validation_schema": DRIVE_GRAPH_VALIDATION_SCHEMA,
        "allowed_drive_highways": sorted(allowed),
        "minimum_component_nodes": minimum,
        "source_nodes": before_nodes,
        "source_edges": before_edges,
        "non_drivable_edges_removed": int(len(invalid_edges)),
        "isolated_nodes_removed": int(len(isolated_nodes)),
        "small_component_nodes_removed": int(len(small_component_nodes)),
        "small_components_removed": int(
            sum(size < minimum for size in component_sizes_before_pruning)
        ),
        "validated_nodes": int(graph.number_of_nodes()),
        "validated_edges": int(graph.number_of_edges()),
        "validated_weak_components": int(len(component_sizes)),
        "largest_component_nodes": int(component_sizes[0]) if component_sizes else 0,
        "smallest_retained_component_nodes": int(component_sizes[-1]) if component_sizes else 0,
    }
    if not graph.number_of_edges() or not component_sizes:
        raise ValueError("Graph không còn component drive hợp lệ sau bước lọc")
    return graph, report


def validate_road_graph(
    graph: nx.MultiDiGraph,
    edge_weight: str = "travel_time",
    fallback_speed_kph: float = 30.0,
    allowed_highways: set[str] | frozenset[str] = DEFAULT_VALID_DRIVE_HIGHWAYS,
    minimum_component_nodes: int = 20,
) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    if not graph.is_directed():
        raise ValueError("Graph phải có hướng để bảo toàn đường một chiều")

    graph, drive_report = sanitize_drive_graph(
        graph,
        allowed_highways=allowed_highways,
        minimum_component_nodes=minimum_component_nodes,
    )

    graph, routing_report = prepare_osmnx_travel_times(
        graph,
        edge_weight=edge_weight,
        fallback_speed_kph=fallback_speed_kph,
    )

    missing = 0
    repaired = 0
    invalid = 0
    speed_values: list[float] = []
    for _, _, _, data in graph.edges(keys=True, data=True):
        try:
            speed_value = float(data.get("speed_kph", np.nan))
        except (TypeError, ValueError):
            speed_value = np.nan
        if np.isfinite(speed_value) and speed_value > 0:
            speed_values.append(speed_value)
        raw = data.get(edge_weight)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = np.nan
        if not np.isfinite(value) or value <= 0:
            missing += int(raw is None)
            length = float(data.get("length", 0) or 0)
            speed = float(data.get("speed_kph", 0) or 0)
            if length > 0 and speed > 0:
                value = length / (speed * 1000 / 3600)
                repaired += 1
            else:
                invalid += 1
                value = 1e9
        data[edge_weight] = float(value)

    weak_components = nx.number_weakly_connected_components(graph)
    speeds = np.asarray(speed_values, dtype=float)
    report = {
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "directed": bool(graph.is_directed()),
        "weakly_connected_components": int(weak_components),
        "missing_weight_edges": int(missing),
        "repaired_weight_edges": int(repaired),
        "invalid_weight_edges_penalized": int(invalid),
        "edge_weight": edge_weight,
        "edge_speed_kph_min": float(speeds.min()) if speeds.size else None,
        "edge_speed_kph_median": float(np.median(speeds)) if speeds.size else None,
        "edge_speed_kph_p95": float(np.quantile(speeds, 0.95)) if speeds.size else None,
        "edge_speed_kph_max": float(speeds.max()) if speeds.size else None,
        **drive_report,
        **routing_report,
    }
    return graph, report


def snap_points(
    graph: nx.MultiDiGraph,
    frame: pd.DataFrame,
    id_column: str,
    max_snap_distance_m: float | None = None,
) -> pd.DataFrame:
    snapped = frame.copy()
    nodes = ox.distance.nearest_nodes(
        graph,
        X=snapped["longitude"].to_numpy(dtype=float),
        Y=snapped["latitude"].to_numpy(dtype=float),
    )
    snapped["network_node"] = np.asarray(nodes)
    node_x = np.array([float(graph.nodes[node]["x"]) for node in nodes])
    node_y = np.array([float(graph.nodes[node]["y"]) for node in nodes])
    snapped["snap_distance_m"] = ox.distance.great_circle(
        snapped["latitude"].to_numpy(dtype=float),
        snapped["longitude"].to_numpy(dtype=float),
        node_y,
        node_x,
    )
    snapped["network_eligible"] = True
    if max_snap_distance_m is not None:
        snapped["network_eligible"] = snapped["snap_distance_m"].le(float(max_snap_distance_m))
    degree = np.asarray([int(graph.degree(node)) for node in nodes], dtype=int)
    snapped["snap_node_degree"] = degree
    snapped["snap_status"] = np.where(
        snapped["network_eligible"], "ok", "distance_exceeded"
    )
    if (degree <= 0).any():
        raise AssertionError(f"{id_column} bị snap vào node cô lập sau bước lọc component")
    if snapped["network_node"].isna().any():
        raise AssertionError(f"Không snap được toàn bộ {id_column}")
    return snapped
