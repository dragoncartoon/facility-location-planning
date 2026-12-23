from __future__ import annotations

"""P08 — Mô hình CMCLP và kết quả kịch bản."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp


STATUS_NAMES = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
}


@dataclass
class ScenarioResult:
    metrics: dict[str, Any]
    vehicles: pd.DataFrame
    assignments: pd.DataFrame
    area_metrics: pd.DataFrame
    facility_metrics: pd.DataFrame


def _solver(name: str, time_limit_seconds: int, relative_gap: float) -> pywraplp.Solver:
    solver = pywraplp.Solver.CreateSolver(name)
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("Không tạo được solver SCIP hoặc CBC")
    solver.SetTimeLimit(int(time_limit_seconds * 1000))
    if solver.SolverVersion().lower().startswith("scip"):
        solver.SetSolverSpecificParametersAsString(f"limits/gap = {relative_gap}")
    return solver


def solve_scenario(
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    od: pd.DataFrame,
    vehicle_capacity: float,
    scenario: str,
    solver_name: str,
    time_limit_seconds: int,
    relative_gap: float,
    addition: int = 0,
    base_vehicles: dict[str, int] | None = None,
    require_existing_vehicle: bool = True,
    baseline_area_metrics: pd.DataFrame | None = None,
    fairness_epsilon: float = 0.01,
    minimum_covered_demand: float | None = None,
    hint_vehicles: dict[str, int] | None = None,
    hint_assignments: pd.DataFrame | None = None,
) -> ScenarioResult:
    demand = demand.copy()
    facilities = facilities.copy()
    od = od.reset_index(drop=True).copy()
    demand["demand_id"] = demand["demand_id"].astype(str)
    facilities["facility_id"] = facilities["facility_id"].astype(str)
    od["demand_id"] = od["demand_id"].astype(str)
    od["facility_id"] = od["facility_id"].astype(str)
    demand["area_id"] = demand["area_id"].astype("string").fillna("<unassigned>")

    demand_amount = demand.set_index("demand_id")["demand"].astype(float).to_dict()
    demand_area = demand.set_index("demand_id")["area_id"].astype(str).to_dict()
    facility_records = facilities.set_index("facility_id").to_dict(orient="index")
    current = {facility_id: int(record["current_vehicles"]) for facility_id, record in facility_records.items()}
    maximum = {facility_id: int(record["max_vehicles"]) for facility_id, record in facility_records.items()}
    existing = {facility_id for facility_id, record in facility_records.items() if int(record["is_existing"]) == 1}
    candidates = {facility_id for facility_id, record in facility_records.items() if int(record["is_candidate"]) == 1}

    solver = _solver(solver_name, time_limit_seconds, relative_gap)
    infinity = solver.infinity()
    covered_od = od.loc[od["covered"].eq(1)]
    flow = {
        index: solver.NumVar(0.0, float(demand_amount[row.demand_id]), f"g_{index}")
        for index, row in covered_od.iterrows()
    }
    unmet = {
        demand_id: solver.NumVar(0.0, float(amount), f"u_{position}")
        for position, (demand_id, amount) in enumerate(demand_amount.items())
    }

    arcs_by_demand: dict[str, list[int]] = {key: [] for key in demand_amount}
    arcs_by_facility: dict[str, list[int]] = {key: [] for key in facility_records}
    covered_indices: list[int] = []
    for index, row in covered_od.iterrows():
        if row.demand_id in arcs_by_demand and row.facility_id in arcs_by_facility:
            arcs_by_demand[row.demand_id].append(index)
            arcs_by_facility[row.facility_id].append(index)
            covered_indices.append(index)

    for demand_id, amount in demand_amount.items():
        constraint = solver.Constraint(float(amount), float(amount), f"balance_{len(arcs_by_demand[demand_id])}_{demand_id}")
        constraint.SetCoefficient(unmet[demand_id], 1.0)
        for index in arcs_by_demand[demand_id]:
            constraint.SetCoefficient(flow[index], 1.0)

    vehicles: dict[str, pywraplp.Variable] = {}
    open_station: dict[str, pywraplp.Variable] = {}
    # S3 always preserves the observed fleet, even if a caller supplies S1.
    base = current if scenario == "S3" else (base_vehicles or current)
    fleet_total: int | None = None

    for position, facility_id in enumerate(facility_records):
        raw_locked = facility_records[facility_id].get("optimization_locked", False)
        locked = False if pd.isna(raw_locked) else bool(raw_locked)
        if locked:
            lower = upper = current[facility_id]
        elif scenario == "S0":
            lower = upper = current[facility_id] if facility_id in existing else 0
        elif scenario == "S1":
            lower = 1 if require_existing_vehicle and facility_id in existing else 0
            upper = maximum[facility_id] if facility_id in existing else 0
        elif scenario == "S2":
            lower = current[facility_id] if facility_id in existing else 0
            upper = maximum[facility_id] if facility_id in existing else 0
        elif scenario == "S3":
            lower = current[facility_id] if facility_id in existing else 0
            upper = maximum[facility_id] if facility_id in existing | candidates else 0
        else:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}")
        vehicles[facility_id] = solver.IntVar(lower, upper, f"v_{position}")

        if scenario == "S3" and facility_id in candidates:
            open_station[facility_id] = solver.BoolVar(f"o_{position}")
            upper_link = solver.Constraint(-infinity, 0.0)
            upper_link.SetCoefficient(vehicles[facility_id], 1.0)
            upper_link.SetCoefficient(open_station[facility_id], -maximum[facility_id])
            lower_link = solver.Constraint(0.0, infinity)
            lower_link.SetCoefficient(vehicles[facility_id], 1.0)
            lower_link.SetCoefficient(open_station[facility_id], -1.0)

        capacity = solver.Constraint(-infinity, 0.0, f"capacity_{position}")
        for index in arcs_by_facility[facility_id]:
            capacity.SetCoefficient(flow[index], 1.0)
        capacity.SetCoefficient(vehicles[facility_id], -float(vehicle_capacity))

    if scenario == "S1":
        total = sum(current[facility_id] for facility_id in existing)
        fleet_total = total
        fleet = solver.Constraint(float(total), float(total), "fleet_size")
        for facility_id in existing:
            fleet.SetCoefficient(vehicles[facility_id], 1.0)
    elif scenario == "S2":
        total = sum(current[facility_id] for facility_id in existing) + int(addition)
        fleet_total = total
        fleet = solver.Constraint(float(total), float(total), "fleet_size")
        for facility_id in existing:
            fleet.SetCoefficient(vehicles[facility_id], 1.0)
    elif scenario == "S3":
        total = sum(int(base.get(facility_id, 0)) for facility_id in existing) + int(addition)
        fleet_total = total
        fleet = solver.Constraint(float(total), float(total), "fleet_size")
        for facility_id in facility_records:
            fleet.SetCoefficient(vehicles[facility_id], 1.0)

    if baseline_area_metrics is not None and scenario != "S0":
        baseline = baseline_area_metrics.set_index("area_id")
        demand_by_area = demand.groupby("area_id")["demand"].sum()
        covered_by_area: dict[str, list[int]] = {}
        for index in covered_indices:
            area = demand_area[od.at[index, "demand_id"]]
            covered_by_area.setdefault(area, []).append(index)
        for position, (area, amount) in enumerate(demand_by_area.items()):
            if area not in baseline.index or amount <= 0:
                continue
            minimum_rate = max(0.0, float(baseline.at[area, "coverage_rate"]) - fairness_epsilon)
            fair = solver.Constraint(minimum_rate * float(amount), infinity, f"fairness_{position}")
            for index in covered_by_area.get(str(area), []):
                fair.SetCoefficient(flow[index], 1.0)

    if minimum_covered_demand is not None:
        monotonic = solver.Constraint(float(minimum_covered_demand) - 1e-7, infinity, "monotonic_coverage")
        for index in covered_indices:
            monotonic.SetCoefficient(flow[index], 1.0)

    if hint_vehicles is not None:
        vehicle_hint = {facility_id: int(hint_vehicles.get(facility_id, 0)) for facility_id in facility_records}
        if fleet_total is not None:
            remaining = fleet_total - sum(vehicle_hint.values())
            for facility_id in facility_records:
                if remaining <= 0:
                    break
                room = maximum[facility_id] - vehicle_hint[facility_id]
                increment = min(room, remaining)
                vehicle_hint[facility_id] += increment
                remaining -= increment
        hint_variables: list[pywraplp.Variable] = []
        hint_values: list[float] = []
        for facility_id, variable in vehicles.items():
            hint_variables.append(variable)
            hint_values.append(float(vehicle_hint[facility_id]))
        for facility_id, variable in open_station.items():
            hint_variables.append(variable)
            hint_values.append(float(vehicle_hint[facility_id] > 0))

        if hint_assignments is not None:
            assignment_hint = hint_assignments.copy()
            assignment_hint["demand_id"] = assignment_hint["demand_id"].astype(str)
            assignment_hint["facility_id"] = assignment_hint["facility_id"].astype(str)
            flow_hint = assignment_hint.set_index(["demand_id", "facility_id"])["assigned_demand"].to_dict()
            served_hint = assignment_hint.groupby("demand_id")["assigned_demand"].sum().to_dict()
            for index, variable in flow.items():
                row = od.loc[index]
                hint_variables.append(variable)
                hint_values.append(float(flow_hint.get((row.demand_id, row.facility_id), 0.0)))
            for demand_id, variable in unmet.items():
                hint_variables.append(variable)
                hint_values.append(max(0.0, float(demand_amount[demand_id]) - float(served_hint.get(demand_id, 0.0))))
        solver.SetHint(hint_variables, hint_values)

    objective = solver.Objective()
    for index in covered_indices:
        objective.SetCoefficient(flow[index], 1.0)
    objective.SetMaximization()
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"{scenario}: solver dừng ở trạng thái {STATUS_NAMES.get(status, status)}")
    covered_optimum = sum(flow[index].solution_value() for index in covered_indices)

    vehicle_rows = []
    for facility_id, variable in vehicles.items():
        record = facility_records[facility_id]
        vehicle_rows.append(
            {
                "facility_id": facility_id,
                "name": record["name"],
                "is_existing": int(record["is_existing"]),
                "is_candidate": int(record["is_candidate"]),
                "current_vehicles": current[facility_id],
                "base_vehicles": int(base.get(facility_id, 0)),
                "optimized_vehicles": int(round(variable.solution_value())),
                "max_vehicles": maximum[facility_id],
                "routing_zone": record.get("routing_zone", "default"),
                "optimization_locked": bool(record.get("optimization_locked", False)),
            }
        )
    vehicle_frame = pd.DataFrame(vehicle_rows)

    assignment_rows = []
    for index, variable in flow.items():
        value = variable.solution_value()
        if value <= 1e-7:
            continue
        row = od.loc[index]
        assignment_rows.append(
            {
                "demand_id": row.demand_id,
                "facility_id": row.facility_id,
                "travel_time_minutes": float(row.travel_time_minutes),
                "covered": int(row.covered),
                "assigned_demand": float(value),
            }
        )
    assignments = pd.DataFrame(
        assignment_rows,
        columns=["demand_id", "facility_id", "travel_time_minutes", "covered", "assigned_demand"],
    )
    return _summarize(
        scenario,
        addition,
        status,
        solver,
        demand,
        facilities,
        vehicle_frame,
        assignments,
        current,
        base,
        vehicle_capacity,
        covered_optimum,
    )


def _summarize(
    scenario: str,
    addition: int,
    status: int | str,
    solver: pywraplp.Solver | None,
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    vehicles: pd.DataFrame,
    assignments: pd.DataFrame,
    current: dict[str, int],
    base: dict[str, int],
    vehicle_capacity: float,
    primary_covered_objective: float,
) -> ScenarioResult:
    total_demand = float(demand["demand"].sum())
    covered = float(assignments.loc[assignments["covered"].eq(1), "assigned_demand"].sum()) if not assignments.empty else 0.0
    if abs(covered - total_demand) < 1e-5:
        covered = total_demand
    demand_with_area = demand[["demand_id", "area_id", "area_name", "demand"]].copy()
    demand_with_area["area_id"] = demand_with_area["area_id"].astype("string").fillna("<unassigned>")
    covered_by_demand = (
        assignments.loc[assignments["covered"].eq(1)].groupby("demand_id")["assigned_demand"].sum()
        if not assignments.empty
        else pd.Series(dtype=float)
    )
    demand_with_area["covered_demand"] = demand_with_area["demand_id"].map(covered_by_demand).fillna(0.0)
    area_metrics = demand_with_area.groupby(["area_id", "area_name"], dropna=False).agg(
        demand=("demand", "sum"),
        covered_demand=("covered_demand", "sum"),
    ).reset_index()
    area_metrics["coverage_rate"] = area_metrics["covered_demand"] / area_metrics["demand"]

    assigned_by_facility = assignments.groupby("facility_id")["assigned_demand"].sum() if not assignments.empty else pd.Series(dtype=float)
    facility_metrics = vehicles.copy()
    facility_metrics["assigned_demand"] = facility_metrics["facility_id"].map(assigned_by_facility).fillna(0.0)
    capacity = facility_metrics["optimized_vehicles"] * float(vehicle_capacity)
    facility_metrics["utilization_per_vehicle_capacity_unit"] = np.where(
        capacity.gt(0), facility_metrics["assigned_demand"] / capacity, np.nan
    )
    facility_metrics = facility_metrics.rename(
        columns={"utilization_per_vehicle_capacity_unit": "utilization"}
    )

    optimized = vehicles.set_index("facility_id")["optimized_vehicles"].to_dict()
    relocation_count = sum(max(current.get(key, 0) - optimized.get(key, 0), 0) for key in current)
    metrics = {
        "scenario": scenario,
        "addition": int(addition),
        "solver_status": STATUS_NAMES.get(status, str(status)),
        "primary_covered_objective": float(primary_covered_objective),
        "objective": "maximize_capacity_constrained_coverage",
        "solver_version": solver.SolverVersion() if solver is not None else "greedy feasible warm start",
        "wall_time_ms": int(solver.wall_time()) if solver is not None else 0,
        "iterations": int(solver.iterations()) if solver is not None else 0,
        "nodes": int(solver.nodes()) if solver is not None else 0,
        "total_demand": total_demand,
        "covered_demand": covered,
        "coverage_rate": covered / total_demand if total_demand else None,
        "active_facilities": int(vehicles["optimized_vehicles"].gt(0).sum()),
        "new_stations": int(((vehicles["is_candidate"] == 1) & vehicles["optimized_vehicles"].gt(0)).sum()),
        "total_vehicles": int(vehicles["optimized_vehicles"].sum()),
        "relocated_vehicles_vs_current": float(relocation_count),
    }
    if solver is not None:
        bound = float(solver.Objective().BestBound())
        gap = max(0.0, bound - covered)
        metrics.update(
            best_bound=bound,
            absolute_optimality_gap=gap,
            relative_optimality_gap=gap / max(min(abs(bound), abs(covered)), 1e-9),
        )
        # OR-Tools can expose OPTIMAL after SCIP stops at its configured gap.
        # Publish OPTIMAL only when primal and dual bounds actually coincide.
        if status == pywraplp.Solver.OPTIMAL and gap > 1e-5:
            metrics["solver_status"] = "FEASIBLE"
    if scenario == "S3":
        metrics.update(base_scenario="S0", allocation_rule="independent_budget")
    return ScenarioResult(metrics, vehicles, assignments, area_metrics, facility_metrics)


def result_from_feasible_hint(
    demand: pd.DataFrame,
    facilities: pd.DataFrame,
    scenario: str,
    addition: int,
    vehicle_values: dict[str, int],
    assignments: pd.DataFrame,
    vehicle_capacity: float,
    base_vehicles: dict[str, int],
) -> ScenarioResult:
    facilities = facilities.copy()
    facilities["facility_id"] = facilities["facility_id"].astype(str)
    current = facilities.set_index("facility_id")["current_vehicles"].astype(int).to_dict()
    rows = []
    for record in facilities.to_dict(orient="records"):
        facility_id = record["facility_id"]
        rows.append(
            {
                "facility_id": facility_id,
                "name": record["name"],
                "is_existing": int(record["is_existing"]),
                "is_candidate": int(record["is_candidate"]),
                "current_vehicles": current[facility_id],
                "base_vehicles": int(base_vehicles.get(facility_id, 0)),
                "optimized_vehicles": int(vehicle_values.get(facility_id, 0)),
                "max_vehicles": int(record["max_vehicles"]),
                "routing_zone": record.get("routing_zone", "default"),
                "optimization_locked": bool(record.get("optimization_locked", False)),
            }
        )
    covered = float(assignments.loc[assignments["covered"].eq(1), "assigned_demand"].sum())
    return _summarize(
        scenario,
        addition,
        "HEURISTIC_FEASIBLE",
        None,
        demand,
        facilities,
        pd.DataFrame(rows),
        assignments,
        current,
        base_vehicles,
        vehicle_capacity,
        covered,
    )
