from __future__ import annotations

"""P09 — Chuẩn bị dữ liệu và giải S0–S3."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .p00_data_io import read_csv, read_geojson, read_table, write_json, write_table
from .p01_road_graph import read_road_graph
from .p02_preprocess import FACILITY_COLUMNS, clean_demand_points, normalize_facilities
from .p03_h3_demand import build_h3_demand
from .p05_network import snap_points, validate_road_graph
from .p06_study_zones import apply_study_zones
from .p07_od_matrix import build_od_matrix, od_cache_key, prune_od_matrix
from .p08_cmclp_model import ScenarioResult, result_from_feasible_hint, solve_scenario


LOGGER = logging.getLogger(__name__)
SOLVER_CACHE_SCHEMA = "facility-planning-v1"


def _configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    handlers.append(logging.FileHandler(log_dir / "planning.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def _choose_resolution(metrics: pd.DataFrame, config: dict[str, Any]) -> int:
    study = config["study"]
    if not study.get("auto_select_h3_resolution", False):
        return int(study["selected_h3_resolution"])
    threshold = float(study["max_p95_representative_error_m"])
    eligible = metrics.loc[metrics["representative_error_p95_m"].le(threshold)]
    if eligible.empty:
        return int(metrics.sort_values("representative_error_p95_m").iloc[0]["h3_resolution"])
    return int(eligible.sort_values(["h3_resolution", "demand_nodes"]).iloc[0]["h3_resolution"])


def prepare_h3(config: dict[str, Any]) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    _configure_logging(config["paths"]["log_dir"])
    paths = config["paths"]
    output_dir = paths["output_dir"]
    LOGGER.info("Đọc nhu cầu tổng hợp và ranh giới khu vực")
    points, demand_report = clean_demand_points(
        read_csv(paths["demand_points"], ("latitude", "longitude", "demand")),
        read_geojson(paths["study_boundary"]),
    )
    if points.empty:
        raise ValueError("Không có điểm nhu cầu hợp lệ trong ranh giới nghiên cứu")
    areas = read_geojson(paths["areas"])
    LOGGER.info("Số điểm nhu cầu hợp lệ: %s", len(points))

    demands: dict[int, pd.DataFrame] = {}
    metric_rows: list[dict[str, Any]] = []
    for resolution in config["study"]["h3_resolutions"]:
        LOGGER.info("Tạo demand node H3 resolution %s", resolution)
        demand, metrics = build_h3_demand(
            points,
            int(resolution),
            areas,
        )
        demands[int(resolution)] = demand
        metric_rows.append(metrics)
        write_table(demand, output_dir / f"h3_demand_r{resolution}.csv.gz")

    resolution_metrics = pd.DataFrame(metric_rows)
    selected_resolution = _choose_resolution(resolution_metrics, config)
    write_table(resolution_metrics, output_dir / "h3_resolution_metrics.csv.gz")
    write_json(
        {
            "selected_resolution": selected_resolution,
            "selection_rule": "Độ phân giải thô nhất có p95 sai số đại diện không vượt ngưỡng cấu hình.",
            "max_p95_representative_error_m": config["study"]["max_p95_representative_error_m"],
        },
        output_dir / "h3_resolution_selection.json",
    )
    LOGGER.info("Độ phân giải H3 được chọn: %s", selected_resolution)
    return demands[selected_resolution], selected_resolution, demand_report


def prepare_od(config: dict[str, Any]) -> None:
    paths = config["paths"]
    output_dir = paths["output_dir"]
    cache_dir = paths["cache_dir"]
    demand, selected_resolution, demand_report = prepare_h3(config)
    facilities, facility_report = normalize_facilities(
        read_csv(paths["facilities"], FACILITY_COLUMNS, ("max_vehicles",), dtype={"facility_id": str}),
        int(config["facilities"]["default_max_vehicles"]),
    )
    write_json({"demand": demand_report, "facilities": facility_report}, output_dir / "data_quality.json")
    network = config["network"]
    graph, graph_report = validate_road_graph(
        read_road_graph(paths["graph"]),
        edge_weight=network["edge_weight"],
        fallback_speed_kph=float(network["travel_time_fallback_kph"]),
        allowed_highways=set(network["valid_drive_highways"]),
        minimum_component_nodes=int(network["minimum_component_nodes"]),
    )
    maximum_snap = float(config["network"]["max_snap_distance_m"])
    demand = snap_points(graph, demand, "demand_id", maximum_snap)
    facilities = snap_points(graph, facilities, "facility_id", maximum_snap)
    demand, facilities = apply_study_zones(demand, facilities, config)
    graph_report.update(
        {
            "selected_h3_resolution": selected_resolution,
            "demand_snap_distance_median": float(demand["snap_distance_m"].median()),
            "demand_snap_distance_p95": float(demand["snap_distance_m"].quantile(0.95)),
            "demand_snap_distance_max": float(demand["snap_distance_m"].max()),
            "demand_nodes_over_max_snap_distance": int((~demand["network_eligible"]).sum()),
            "demand_over_max_snap_distance": int(demand.loc[~demand["network_eligible"], "demand"].sum()),
            "facility_snap_distance_median": float(facilities["snap_distance_m"].median()),
            "facility_snap_distance_p95": float(facilities["snap_distance_m"].quantile(0.95)),
            "facility_snap_distance_max": float(facilities["snap_distance_m"].max()),
            "facilities_over_max_snap_distance": int((~facilities["network_eligible"]).sum()),
            "max_snap_distance_m": maximum_snap,
            "routing_zone_demand_nodes": demand["routing_zone"].value_counts().to_dict(),
            "routing_zone_demand": demand.groupby("routing_zone")["demand"].sum().astype(int).to_dict(),
            "routing_zone_facilities": facilities["routing_zone"].value_counts().to_dict(),
            "optimization_locked_facilities": int(facilities["optimization_locked"].sum()),
        }
    )
    write_json(graph_report, output_dir / "network_quality.json")

    demand_path = write_table(demand, cache_dir / f"h3_demand_r{selected_resolution}_snapped.csv.gz")
    facility_path = write_table(facilities, cache_dir / "facilities_snapped.csv.gz")
    key = od_cache_key(
        demand,
        facilities,
        Path(paths["graph"]),
        float(config["network"]["od_cutoff_minutes"]) * 60.0,
        graph_report,
    )
    LOGGER.info("Tính ma trận OD (cache key %s)", key)
    od_raw, od_report = build_od_matrix(
        graph,
        demand,
        facilities,
        config["network"]["edge_weight"],
        float(config["network"]["od_cutoff_minutes"]),
        float(config["network"]["coverage_minutes"]),
        cache_dir if config["network"]["cache_od"] else None,
        key,
    )
    od = prune_od_matrix(od_raw, int(config["network"]["nearest_outside_facilities_per_demand"]))
    od_report["od_pairs_before_pruning"] = int(len(od_raw))
    od_report["od_pairs"] = int(len(od))
    od_report["covered_pairs"] = int(od["covered"].sum())
    od_report["nearest_outside_facilities_per_demand"] = int(
        config["network"]["nearest_outside_facilities_per_demand"]
    )
    od_report["routing_zone_rule"] = "same_zone_only"
    od_path = write_table(od, cache_dir / "od_selected.csv.gz")
    write_json(od_report, output_dir / "od_quality.json")
    manifest = {
        "selected_h3_resolution": selected_resolution,
        "demand": demand_path.name,
        "facilities": facility_path.name,
        "od": od_path.name,
    }
    write_json(manifest, cache_dir / "prepared_manifest.json")
    LOGGER.info("Đã chuẩn bị %s cặp OD", len(od))


def load_prepared(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_path = config["paths"]["cache_dir"] / "prepared_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Chưa có prepared_manifest.json. Hãy chạy `python main.py od` trước.")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    tables = []
    for key in ("demand", "facilities", "od"):
        filename = manifest[key]
        path = (manifest_path.parent / filename).resolve()
        if path.parent != manifest_path.parent.resolve() or not filename.endswith(".csv.gz"):
            raise ValueError("Danh mục OD chỉ được tham chiếu bảng CSV trong thư mục cache.")
        tables.append(read_table(path))
    demand, facilities, od = tables
    demand_required = {"routing_zone"}
    facility_required = {"routing_zone", "optimization_locked"}
    missing = sorted(
        (demand_required - set(demand.columns))
        | (facility_required - set(facilities.columns))
    )
    if missing:
        raise ValueError(
            f"Cache OD thiếu cột {missing}. Hãy chạy lại `python main.py od`."
        )
    return demand, facilities, od


def _frame_digest(frame: pd.DataFrame, sort_by: list[str]) -> bytes:
    ordered = frame.sort_values(sort_by).reset_index(drop=True)
    digest = hashlib.sha256()
    digest.update("|".join(ordered.columns.astype(str)).encode("utf-8"))
    digest.update("|".join(ordered.dtypes.astype(str)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.digest()


def solver_input_fingerprint(
    config: dict[str, Any], demand: pd.DataFrame, facilities: pd.DataFrame, od: pd.DataFrame
) -> str:
    """Fingerprint nội dung toán học, độc lập với mtime và vị trí thư mục."""
    digest = hashlib.sha256()
    digest.update(SOLVER_CACHE_SCHEMA.encode("ascii"))
    digest.update(_frame_digest(demand, ["demand_id"]))
    digest.update(_frame_digest(facilities, ["facility_id"]))
    # Outside-threshold arcs are retained only for map diagnosis and do not
    # create model variables, so they must not invalidate a solver result.
    model_od = od.loc[od["covered"].eq(1)]
    digest.update(_frame_digest(model_od, ["demand_id", "facility_id"]))
    settings = {
        "vehicle_capacity": config["study"]["vehicle_capacity"],
        "coverage_minutes": config["network"]["coverage_minutes"],
        "solver": config["optimization"]["solver"],
        "time_limit_seconds": config["optimization"]["time_limit_seconds"],
        "s3_time_limit_seconds": config["optimization"]["s3_time_limit_seconds"],
        "relative_mip_gap": config["optimization"]["relative_mip_gap"],
        "fairness_enabled": config["optimization"]["fairness_enabled"],
        "fairness_epsilon": config["optimization"]["fairness_epsilon"],
        "require_existing_station_vehicle": config["facilities"]["require_existing_station_vehicle"],
    }
    digest.update(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def _scenario_fingerprint(base: str, scenario: str, addition: int, dependencies: list[str]) -> str:
    payload = json.dumps(
        {"base": base, "scenario": scenario, "addition": addition, "dependencies": dependencies},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _result_fingerprint(result: ScenarioResult) -> str:
    """Ràng buộc cache downstream với chính nghiệm upstream, không chỉ input ban đầu."""
    digest = hashlib.sha256()
    for frame, sort_by in (
        (result.vehicles, ["facility_id"]),
        (result.assignments, ["demand_id", "facility_id"]),
    ):
        ordered = frame.sort_values(sort_by).reset_index(drop=True)
        digest.update("|".join(ordered.columns.astype(str)).encode("utf-8"))
        digest.update(
            ordered.to_csv(
                index=False,
                lineterminator="\n",
                float_format="%.12g",
                na_rep="<NA>",
            ).encode("utf-8")
        )
    digest.update(
        json.dumps(
            {
                "covered_demand": result.metrics["covered_demand"],
                "coverage_rate": result.metrics["coverage_rate"],
                "solver_status": result.metrics["solver_status"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _load_cached_result(output_dir: Path, label: str, fingerprint: str) -> ScenarioResult | None:
    scenario_dir = output_dir / "scenarios" / label
    metadata_path = scenario_dir / "solver_cache.json"
    required = [
        scenario_dir / "metrics.json",
        scenario_dir / "vehicles.csv.gz",
        scenario_dir / "assignments.csv.gz",
        scenario_dir / "area_metrics.csv.gz",
        scenario_dir / "facility_metrics.csv.gz",
    ]
    if not metadata_path.exists() or not all(path.exists() for path in required):
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != SOLVER_CACHE_SCHEMA or metadata.get("fingerprint") != fingerprint:
        return None
    metrics = json.loads(required[0].read_text(encoding="utf-8"))
    LOGGER.info("Dùng cache solver cho %s (%s)", label, fingerprint[:12])
    return ScenarioResult(
        metrics=metrics,
        vehicles=read_table(required[1]),
        assignments=read_table(required[2]),
        area_metrics=read_table(required[3]),
        facility_metrics=read_table(required[4]),
    )


def _write_result(
    result: ScenarioResult, output_dir: Path, label: str, fingerprint: str | None = None
) -> None:
    scenario_dir = output_dir / "scenarios" / label
    write_json(result.metrics, scenario_dir / "metrics.json")
    write_table(result.vehicles, scenario_dir / "vehicles.csv.gz")
    write_table(result.assignments, scenario_dir / "assignments.csv.gz")
    write_table(result.area_metrics, scenario_dir / "area_metrics.csv.gz")
    write_table(result.facility_metrics, scenario_dir / "facility_metrics.csv.gz")
    if fingerprint is not None:
        write_json(
            {"schema": SOLVER_CACHE_SCHEMA, "fingerprint": fingerprint},
            scenario_dir / "solver_cache.json",
        )


def rebuild_scenario_summary(config: dict[str, Any], results: list[ScenarioResult]) -> pd.DataFrame:
    summary = pd.DataFrame([result.metrics for result in results])
    summary = summary.sort_values(["scenario", "addition"]).reset_index(drop=True)
    s0 = summary.loc[summary["scenario"].eq("S0")].iloc[0]
    summary["coverage_gain_vs_s0"] = summary["coverage_rate"] - float(s0["coverage_rate"])
    summary["covered_gain_vs_s0"] = summary["covered_demand"] - float(s0["covered_demand"])
    summary["marginal_coverage_gain"] = np.nan
    for scenario, base_rate in (("S1", float(s0["coverage_rate"])), ("S2", float(s0["coverage_rate"])), ("S3", float(s0["coverage_rate"]))):
        previous = base_rate
        indices = summary.index[summary["scenario"].eq(scenario)]
        for index in indices:
            current = float(summary.at[index, "coverage_rate"])
            summary.at[index, "marginal_coverage_gain"] = current - previous
            previous = current
    summary.loc[summary["marginal_coverage_gain"].abs().lt(1e-9), "marginal_coverage_gain"] = 0.0
    write_table(summary, config["paths"]["output_dir"] / "scenario_summary.csv.gz")
    return summary


def _greedy_add_vehicle_hint(
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    od: pd.DataFrame,
    vehicles: dict[str, int],
    assignments: pd.DataFrame,
    vehicle_capacity: float,
) -> tuple[dict[str, int], pd.DataFrame, float] | None:
    """Construct a feasible, monotonic warm start by adding one vehicle."""
    demand_amount = demand.set_index(demand["demand_id"].astype(str))["demand"].astype(float).to_dict()
    work = assignments.copy()
    work["demand_id"] = work["demand_id"].astype(str)
    work["facility_id"] = work["facility_id"].astype(str)
    covered_by_demand = work.loc[work["covered"].eq(1)].groupby("demand_id")["assigned_demand"].sum()
    residual = {
        demand_id: max(0.0, amount - float(covered_by_demand.get(demand_id, 0.0)))
        for demand_id, amount in demand_amount.items()
    }
    facility_info = facilities.copy()
    facility_info["facility_id"] = facility_info["facility_id"].astype(str)
    maximum = facility_info.set_index("facility_id")["max_vehicles"].astype(int).to_dict()
    eligible = facility_info["is_existing"].eq(1) | facility_info["is_candidate"].eq(1)
    eligible &= ~facility_info["optimization_locked"].fillna(False).astype(bool)
    eligible_ids = set(facility_info.loc[eligible, "facility_id"])
    covered_arcs = od.loc[od["covered"].eq(1)].copy()
    covered_arcs["demand_id"] = covered_arcs["demand_id"].astype(str)
    covered_arcs["facility_id"] = covered_arcs["facility_id"].astype(str)
    covered_arcs["residual"] = covered_arcs["demand_id"].map(residual).fillna(0.0)

    candidates = []
    for facility_id, group in covered_arcs.groupby("facility_id"):
        if facility_id not in eligible_ids:
            continue
        if int(vehicles.get(facility_id, 0)) >= int(maximum.get(facility_id, 0)):
            continue
        potential = min(float(vehicle_capacity), float(group["residual"].sum()))
        if potential <= 1e-7:
            continue
        weighted_time = float((group["travel_time_minutes"] * group["residual"]).sum()) / max(
            float(group["residual"].sum()), 1e-9
        )
        candidates.append((potential, -weighted_time, facility_id))
    if not candidates:
        return None
    _, _, chosen = max(candidates)
    hint_vehicles = dict(vehicles)
    hint_vehicles[chosen] = int(hint_vehicles.get(chosen, 0)) + 1

    chosen_arcs = covered_arcs.loc[covered_arcs["facility_id"].eq(chosen)].sort_values(
        ["travel_time_minutes", "residual"], ascending=[True, False]
    )
    remaining_capacity = float(vehicle_capacity)
    additions: list[dict[str, Any]] = []
    for arc in chosen_arcs.itertuples(index=False):
        if remaining_capacity <= 1e-7:
            break
        amount = min(float(residual.get(arc.demand_id, 0.0)), remaining_capacity)
        if amount <= 1e-7:
            continue
        outside_indices = work.index[(work["demand_id"].eq(arc.demand_id)) & (work["covered"].eq(0))].tolist()
        to_remove = amount
        for index in outside_indices:
            removable = min(to_remove, float(work.at[index, "assigned_demand"]))
            work.at[index, "assigned_demand"] -= removable
            to_remove -= removable
            if to_remove <= 1e-7:
                break
        existing_arc = work.index[
            work["demand_id"].eq(arc.demand_id) & work["facility_id"].eq(chosen)
        ].tolist()
        if existing_arc:
            work.at[existing_arc[0], "assigned_demand"] += amount
            work.at[existing_arc[0], "covered"] = 1
            work.at[existing_arc[0], "travel_time_minutes"] = float(arc.travel_time_minutes)
        else:
            additions.append(
                {
                    "demand_id": arc.demand_id,
                    "facility_id": chosen,
                    "travel_time_minutes": float(arc.travel_time_minutes),
                    "covered": 1,
                    "assigned_demand": amount,
                }
            )
        residual[arc.demand_id] -= amount
        remaining_capacity -= amount

    if additions:
        work = pd.concat([work, pd.DataFrame(additions)], ignore_index=True)
    work = work.loc[work["assigned_demand"].gt(1e-7)].reset_index(drop=True)
    covered = float(work.loc[work["covered"].eq(1), "assigned_demand"].sum())
    return hint_vehicles, work, covered


def run_baseline(config: dict[str, Any]) -> ScenarioResult:
    _configure_logging(config["paths"]["log_dir"])
    demand, facilities, od = load_prepared(config)
    optimization = config["optimization"]
    base_fingerprint = solver_input_fingerprint(config, demand, facilities, od)
    fingerprint = _scenario_fingerprint(base_fingerprint, "S0", 0, [])
    cached = _load_cached_result(config["paths"]["output_dir"], "S0", fingerprint)
    if cached is not None:
        return cached
    LOGGER.info("Giải kịch bản S0")
    result = solve_scenario(
        demand,
        facilities,
        od,
        float(config["study"]["vehicle_capacity"]),
        "S0",
        optimization["solver"],
        int(optimization["time_limit_seconds"]),
        float(optimization["relative_mip_gap"]),
    )
    _write_result(result, config["paths"]["output_dir"], "S0", fingerprint)
    return result


def run_optimization(
    config: dict[str, Any],
    baseline: ScenarioResult | None = None,
    scenarios: set[str] | None = None,
    max_addition: int | None = None,
    min_addition: int = 1,
) -> list[ScenarioResult]:
    _configure_logging(config["paths"]["log_dir"])
    demand, facilities, od = load_prepared(config)
    optimization = config["optimization"]
    base_fingerprint = solver_input_fingerprint(config, demand, facilities, od)
    s0_fingerprint = _scenario_fingerprint(base_fingerprint, "S0", 0, [])
    if baseline is None:
        baseline = run_baseline(config)
    selected = scenarios or {"S1", "S2", "S3"}
    results: list[ScenarioResult] = []

    baseline_result_fingerprint = _result_fingerprint(baseline)
    if "S1" in selected:
        s1_fingerprint = _scenario_fingerprint(
            base_fingerprint, "S1", 0, [s0_fingerprint, baseline_result_fingerprint]
        )
        s1 = _load_cached_result(config["paths"]["output_dir"], "S1", s1_fingerprint)
        if s1 is None:
            LOGGER.info("Giải kịch bản S1")
            s1 = solve_scenario(
                demand,
                facilities,
                od,
                float(config["study"]["vehicle_capacity"]),
                "S1",
                optimization["solver"],
                int(optimization["time_limit_seconds"]),
                float(optimization["relative_mip_gap"]),
                require_existing_vehicle=bool(config["facilities"]["require_existing_station_vehicle"]),
                baseline_area_metrics=baseline.area_metrics if optimization["fairness_enabled"] else None,
                fairness_epsilon=float(optimization["fairness_epsilon"]),
            )
            _write_result(s1, config["paths"]["output_dir"], "S1", s1_fingerprint)
        results.append(s1)

    additions = [int(value) for value in optimization["additions"]]
    if max_addition is not None:
        additions = [value for value in additions if value <= max_addition]
    additions = [value for value in additions if value >= min_addition]

    def same_budget_s2(addition: int) -> ScenarioResult:
        # This reference is independently solved for the same budget. No
        # allocation or coverage from another budget is used by S2 or S3.
        label = f"S2_m{addition:02d}"
        fingerprint = _scenario_fingerprint(
            base_fingerprint, "S2", addition,
            ["independent-S0-v2", baseline_result_fingerprint],
        )
        result = _load_cached_result(config["paths"]["output_dir"], label, fingerprint)
        if result is None:
            LOGGER.info("Giải độc lập S2 với %s xe bổ sung", addition)
            result = solve_scenario(
                demand, facilities, od,
                float(config["study"]["vehicle_capacity"]),
                "S2", optimization["solver"],
                int(optimization["time_limit_seconds"]),
                float(optimization["relative_mip_gap"]), addition=addition,
                baseline_area_metrics=baseline.area_metrics if optimization["fairness_enabled"] else None,
                fairness_epsilon=float(optimization["fairness_epsilon"]),
            )
            _write_result(result, config["paths"]["output_dir"], label, fingerprint)
        return result

    if "S2" in selected:
        for addition in additions:
            results.append(same_budget_s2(addition))

    if "S3" in selected:
        s0_base = baseline.vehicles.set_index("facility_id")["optimized_vehicles"].astype(int).to_dict()
        for addition in additions:
            label = f"S3_m{addition:02d}"
            reference = same_budget_s2(addition)
            fingerprint = _scenario_fingerprint(
                base_fingerprint,
                "S3",
                addition,
                ["independent-S0-v2-exact", baseline_result_fingerprint, _result_fingerprint(reference)],
            )
            result = _load_cached_result(config["paths"]["output_dir"], label, fingerprint)
            if result is None:
                # Build each budget's hint afresh from S0. No prior budget's
                # locations, assignments, objective or cache enter this solve.
                hint_vehicles = dict(s0_base)
                hint_assignments = baseline.assignments.copy()
                heuristic_covered = float(baseline.metrics["covered_demand"])
                greedy = None
                for _ in range(addition):
                    greedy = _greedy_add_vehicle_hint(
                        demand, facilities, od, hint_vehicles, hint_assignments,
                        float(config["study"]["vehicle_capacity"]),
                    )
                    if greedy is None:
                        break
                    hint_vehicles, hint_assignments, heuristic_covered = greedy
                # S2 is a feasible member of S3's search space. Its same-budget
                # solution gives a valid incumbent/lower bound, never a location
                # constraint. S3 remains free to replace every added placement.
                if greedy is None or float(reference.metrics["covered_demand"]) > heuristic_covered:
                    hint_vehicles = reference.vehicles.set_index("facility_id")["optimized_vehicles"].astype(int).to_dict()
                    hint_assignments = reference.assignments.copy()
                    heuristic_covered = float(reference.metrics["covered_demand"])
                LOGGER.info("Giải kịch bản S3 với %s xe bổ sung", addition)
                try:
                    result = solve_scenario(
                        demand,
                        facilities,
                        od,
                        float(config["study"]["vehicle_capacity"]),
                        "S3",
                        optimization["solver"],
                        int(optimization["s3_time_limit_seconds"]),
                        float(optimization["relative_mip_gap"]),
                        addition=addition,
                        base_vehicles=s0_base,
                        baseline_area_metrics=baseline.area_metrics if optimization["fairness_enabled"] else None,
                        fairness_epsilon=float(optimization["fairness_epsilon"]),
                        minimum_covered_demand=heuristic_covered,
                        hint_vehicles=hint_vehicles,
                        hint_assignments=hint_assignments,
                    )
                except RuntimeError as error:
                    if "NOT_SOLVED" not in str(error):
                        raise
                    LOGGER.warning(
                        "S3 m=%s chưa vào được nhánh khả thi trong giới hạn thời gian; dùng warm start khả thi.",
                        addition,
                    )
                    result = result_from_feasible_hint(
                        demand,
                        facilities,
                        "S3",
                        addition,
                        hint_vehicles,
                        hint_assignments,
                        float(config["study"]["vehicle_capacity"]),
                        s0_base,
                    )
                result.metrics["same_budget_s2_covered_demand"] = float(reference.metrics["covered_demand"])
                if float(result.metrics["covered_demand"]) < float(reference.metrics["covered_demand"]) - 1e-5:
                    raise AssertionError(f"{label}: Coverage không được thấp hơn S2 cùng ngân sách")
                _write_result(result, config["paths"]["output_dir"], label, fingerprint)
            results.append(result)

    rebuild_scenario_summary(config, [baseline, *results])
    return results


