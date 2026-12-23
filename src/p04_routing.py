from __future__ import annotations

"""P04 — Trọng số OSMnx và Dijkstra NetworkX."""

from importlib.metadata import version
from typing import Any
import warnings

import networkx as nx
import numpy as np
import osmnx as ox


warnings.filterwarnings(
    "ignore",
    message="ChainedAssignmentError: behaviour will change in pandas 3.0!",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="Downcasting object dtype arrays on .fillna",
    category=FutureWarning,
)


ROUTING_SCHEMA_VERSION = "osmnx-drive-filter__component-safe-snap__networkx-dijkstra__v2"
EDGE_TIME_ENGINE = "osmnx.routing.add_edge_speeds + add_edge_travel_times"
SHORTEST_PATH_ENGINE = "networkx.single_source_dijkstra_path_length"


def prepare_osmnx_travel_times(
    graph: nx.MultiDiGraph,
    edge_weight: str = "travel_time",
    fallback_speed_kph: float = 30.0,
) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    """Build edge travel-time weights with OSMnx for every routing run.

    OSMnx derives/fills ``speed_kph`` and calculates ``travel_time`` in seconds
    from edge length and speed. NetworkX then consumes these weights; the two
    responsibilities remain explicit and independently testable.
    """
    if edge_weight != "travel_time":
        raise ValueError("Pipeline bắt buộc định tuyến bằng trọng số 'travel_time'")
    if not isinstance(graph, nx.MultiDiGraph):
        graph = nx.MultiDiGraph(graph)
    if not graph.is_directed():
        raise ValueError("Graph phải có hướng để bảo toàn đường một chiều")

    def valid_length(data: dict[str, Any]) -> bool:
        try:
            value = float(data.get("length", np.nan))
        except (TypeError, ValueError):
            return False
        return bool(np.isfinite(value) and value > 0)

    missing_length = sum(
        1 for _, _, _, data in graph.edges(keys=True, data=True) if not valid_length(data)
    )
    if missing_length:
        raise ValueError(f"Có {missing_length} cạnh thiếu length hợp lệ; không thể tính travel_time bằng OSMnx")

    valid_speeds: dict[tuple[Any, Any, Any], float] = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        try:
            speed = float(data.get("speed_kph", np.nan))
        except (TypeError, ValueError):
            speed = np.nan
        if np.isfinite(speed) and speed > 0:
            valid_speeds[(u, v, key)] = speed
    missing_speeds = graph.number_of_edges() - len(valid_speeds)
    if missing_speeds:
        graph = ox.routing.add_edge_speeds(graph, fallback=float(fallback_speed_kph))
        # OSMnx estimates every row as a batch. Restore already validated
        # speeds so only genuinely missing values are imputed.
        for (u, v, key), speed in valid_speeds.items():
            graph.edges[u, v, key]["speed_kph"] = speed
    graph = ox.routing.add_edge_travel_times(graph)
    invalid = 0
    for _, _, _, data in graph.edges(keys=True, data=True):
        value = float(data.get(edge_weight, np.nan))
        if not np.isfinite(value) or value <= 0:
            invalid += 1
    if invalid:
        raise ValueError(f"OSMnx tạo {invalid} cạnh có travel_time không hợp lệ")

    graph.graph["routing_schema_version"] = ROUTING_SCHEMA_VERSION
    graph.graph["edge_time_engine"] = EDGE_TIME_ENGINE
    graph.graph["shortest_path_engine"] = SHORTEST_PATH_ENGINE
    return graph, {
        "routing_schema_version": ROUTING_SCHEMA_VERSION,
        "edge_time_engine": EDGE_TIME_ENGINE,
        "shortest_path_engine": SHORTEST_PATH_ENGINE,
        "osmnx_version": version("osmnx"),
        "networkx_version": version("networkx"),
        "fallback_speed_kph": float(fallback_speed_kph),
        "missing_speeds_imputed_by_osmnx": int(missing_speeds),
        "edges_with_osmnx_travel_time": int(graph.number_of_edges()),
        "invalid_travel_time_edges": int(invalid),
    }


def networkx_travel_times_from_source(
    graph: nx.MultiDiGraph,
    source_node: Any,
    cutoff_seconds: float,
    weight: str = "travel_time",
) -> dict[Any, float]:
    """Return shortest directed travel times using NetworkX Dijkstra."""
    if weight != "travel_time":
        raise ValueError("Pipeline bắt buộc định tuyến bằng trọng số 'travel_time'")
    return {
        node: float(seconds)
        for node, seconds in nx.single_source_dijkstra_path_length(
            graph,
            source_node,
            cutoff=float(cutoff_seconds),
            weight=weight,
        ).items()
    }
