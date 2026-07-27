from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import combinations, pairwise
from typing import Any

import numpy as np

from .model import Bounds, Design, Placement
from .rpcg import RPCG, Relation


@dataclass(frozen=True)
class Cell:
    cell_id: str
    region_id: str
    bounds: Bounds

    @property
    def center(self) -> tuple[float, float]:
        return self.bounds.center


@dataclass(frozen=True)
class OccupancyCertificate:
    valid: bool
    assignments: dict[str, Cell]
    region_members: dict[str, tuple[str, ...]]
    cell_width: float
    cell_height: float
    margin: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "assignments": {
                macro: asdict(cell) for macro, cell in self.assignments.items()
            },
            "region_members": {
                region: list(members) for region, members in self.region_members.items()
            },
            "cell_width": self.cell_width,
            "cell_height": self.cell_height,
            "margin": self.margin,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CQAConfig:
    density_target: float
    local_iterations: int
    active_set_iterations: int
    proximal_weight: float
    numerical_tolerance: float

    def __post_init__(self) -> None:
        if not 0.0 < self.density_target <= 1.0:
            raise ValueError("invalid density target")
        if self.local_iterations < 1 or self.active_set_iterations < 1:
            raise ValueError("invalid iteration count")
        if self.proximal_weight <= 0.0:
            raise ValueError("invalid proximal weight")


def occupancy_certificate(
    graph: RPCG,
    design: Design,
    density_target: float,
) -> OccupancyCertificate:
    dimensions = {macro.macro_id: macro.dimensions for macro in design.macros}
    cell_width = _ceil_pitch(
        max(width for width, _ in dimensions.values()), design.row_pitch_x
    )
    cell_height = _ceil_pitch(
        max(height for _, height in dimensions.values()), design.row_pitch_y
    )
    anchored: dict[str, str] = {
        edge.source: edge.target
        for edge in graph.edges
        if edge.type == "anchor" and edge.target != "z0"
    }
    region_members: dict[str, list[str]] = {
        region_id: [] for region_id in design.region_map
    }
    for macro in sorted(design.macro_map):
        region_members[anchored.get(macro, "z0")].append(macro)
    cells = _global_cells(design, cell_width, cell_height)
    used: set[str] = set()
    assignments: dict[str, Cell] = {}
    margins: list[float] = []
    ordered_regions = sorted(
        region for region in design.region_map if region != "z0"
    ) + ["z0"]
    for region_id in ordered_regions:
        members = sorted(
            region_members[region_id],
            key=lambda macro: (-design.macro_map[macro].area, macro),
        )
        if not members:
            continue
        region_bounds = design.region_map[region_id]
        usable_area = _usable_area(region_bounds, design)
        macro_area = sum(design.macro_map[macro].area for macro in members)
        capacity = density_target * usable_area
        if macro_area > capacity + 1e-9:
            return _invalid_certificate(
                region_members,
                cell_width,
                cell_height,
                f"capacity:{region_id}",
            )
        available = [
            cell
            for cell in cells
            if cell.cell_id not in used
            and (region_id == "z0" or region_bounds.contains(cell.bounds))
        ]
        if len(available) < len(members):
            return _invalid_certificate(
                region_members,
                cell_width,
                cell_height,
                f"occupancy:{region_id}",
            )
        for macro, cell in zip(members, available):
            assignments[macro] = Cell(
                cell_id=cell.cell_id,
                region_id=region_id,
                bounds=cell.bounds,
            )
            used.add(cell.cell_id)
        area_margin = (capacity - macro_area) / max(capacity, 1e-12)
        count_margin = (len(available) - len(members)) / max(len(available), 1)
        margins.extend((area_margin, count_margin))
    if set(assignments) != set(design.macro_map):
        return _invalid_certificate(
            region_members,
            cell_width,
            cell_height,
            "coverage",
        )
    return OccupancyCertificate(
        valid=True,
        assignments=assignments,
        region_members={
            region: tuple(members) for region, members in region_members.items()
        },
        cell_width=cell_width,
        cell_height=cell_height,
        margin=max(0.0, min(margins, default=0.0)),
    )


def realize(
    graph: RPCG,
    design: Design,
    config: CQAConfig,
) -> Placement | None:
    certificate = occupancy_certificate(graph, design, config.density_target)
    if not certificate.valid:
        return None
    macro_ids = tuple(sorted(design.macro_map))
    initial = np.array(
        [
            coordinate
            for macro in macro_ids
            for coordinate in certificate.assignments[macro].center
        ],
        dtype=float,
    )
    soft = _soft_realization(graph, design, initial, config)
    projected = _project_to_certificate(
        soft if soft is not None else initial,
        macro_ids,
        certificate,
        design,
    )
    illegal_count = _verify(projected, design)
    if illegal_count:
        projected = _certificate_coordinates(certificate, design)
        illegal_count = _verify(projected, design)
    if illegal_count:
        return None
    hpwl = full_hpwl(design, projected)
    residuals = {
        edge.relation_id: relation_residual(edge, projected, design)
        for edge in graph.edges
    }
    densities = _region_densities(certificate, design)
    maximum_density = max(densities.values(), default=0.0)
    overflow = sum(
        max(0.0, value - config.density_target) for value in densities.values()
    )
    structural_loss = sum(
        edge.weight * residuals[edge.relation_id] ** 2 for edge in graph.edges
    )
    return Placement(
        coordinates=projected,
        orientations={macro.macro_id: macro.orientation for macro in design.macros},
        hpwl=hpwl,
        normalized_hpwl=hpwl / design.reference_hpwl,
        density_overflow=overflow,
        max_region_density=maximum_density,
        illegal_count=illegal_count,
        legal=illegal_count == 0,
        certificate_valid=certificate.valid,
        certificate_margin=certificate.margin,
        relation_residuals=residuals,
        terms={
            "full_netlist_hpwl": hpwl,
            "normalized_full_netlist_hpwl": hpwl / design.reference_hpwl,
            "relation_loss": structural_loss,
            "certificate_margin": certificate.margin,
        },
    )


def full_hpwl(
    design: Design,
    coordinates: dict[str, tuple[float, float]],
) -> float:
    terminal_map = design.terminal_map
    macro_map = design.macro_map
    total = 0.0
    for net in design.nets:
        points: list[tuple[float, float]] = []
        for pin in net.pins:
            if pin in coordinates:
                x, y = coordinates[pin]
                width, height = macro_map[pin].dimensions
                points.append((x + width * 0.5, y + height * 0.5))
            elif pin in terminal_map:
                terminal = terminal_map[pin]
                points.append((terminal.x, terminal.y))
        if len(points) >= 2:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            total += net.weight * (max(xs) - min(xs) + max(ys) - min(ys))
    return total


def relation_residual(
    edge: Relation,
    coordinates: dict[str, tuple[float, float]],
    design: Design,
) -> float:
    centers = {
        macro: _center(coordinates[macro], design.macro_map[macro].dimensions)
        for macro in coordinates
    }
    scale = max(_parameter(edge, "scale", 1.0), 1e-12)
    if edge.type == "anchor":
        x, y = centers[edge.source]
        region = design.region_map[edge.target]
        dx = max(region.lx - x, 0.0, x - region.ux)
        dy = max(region.ly - y, 0.0, y - region.uy)
        return math.hypot(dx, dy) / scale
    first = np.array(centers[edge.source], dtype=float)
    second = np.array(centers[edge.target], dtype=float)
    delta = first - second
    if edge.type == "cluster":
        distance = _parameter(edge, "distance", 0.0)
        return max(0.0, float(np.linalg.norm(delta)) - distance) / scale
    if edge.type == "align_x":
        tolerance = _parameter(edge, "tolerance", 0.0)
        return max(0.0, abs(float(delta[0])) - tolerance) / scale
    if edge.type == "align_y":
        tolerance = _parameter(edge, "tolerance", 0.0)
        return max(0.0, abs(float(delta[1])) - tolerance) / scale
    if edge.type == "avoid":
        distance = _parameter(edge, "distance", 0.0)
        return max(0.0, distance - float(np.linalg.norm(delta))) / scale
    if edge.type == "stack":
        axis = 0 if edge.parameters.get("axis", "y") == "x" else 1
        orthogonal = 1 - axis
        first_dims = design.macro_map[edge.source].dimensions
        second_dims = design.macro_map[edge.target].dimensions
        required = (
            _parameter(edge, "gap", 0.0)
            + first_dims[axis] * 0.5
            + second_dims[axis] * 0.5
        )
        order = max(0.0, required + first[axis] - second[axis])
        alignment = max(
            0.0,
            abs(float(first[orthogonal] - second[orthogonal]))
            - _parameter(edge, "tolerance", 0.0),
        )
        return math.hypot(order, alignment) / scale
    return math.inf


def _soft_realization(
    graph: RPCG,
    design: Design,
    initial: np.ndarray,
    config: CQAConfig,
) -> np.ndarray | None:
    macro_ids = tuple(sorted(design.macro_map))
    index = {macro: position for position, macro in enumerate(macro_ids)}
    q_wire, linear_wire = _wirelength_quadratic(design, macro_ids)
    x = initial.copy()
    for _ in range(config.local_iterations):
        quadratic = q_wire.copy()
        linear = linear_wire.copy()
        for edge in graph.edges:
            if edge.type == "avoid":
                continue
            for residual, jacobian in _local_rows(edge, x, index, design):
                constant = residual - float(jacobian @ x)
                quadratic += 2.0 * edge.weight * np.outer(jacobian, jacobian)
                linear += 2.0 * edge.weight * jacobian * constant
        quadratic += config.proximal_weight * np.eye(len(x))
        linear -= config.proximal_weight * x
        inequalities = _inequalities(graph, design, x, index)
        if inequalities is None:
            return None
        matrix, bound = inequalities
        updated = _active_set_qp(
            quadratic,
            linear,
            matrix,
            bound,
            x,
            config.active_set_iterations,
            config.numerical_tolerance,
        )
        if updated is None:
            return None
        if float(np.linalg.norm(updated - x)) <= config.numerical_tolerance:
            return updated
        x = updated
    return x


def _wirelength_quadratic(
    design: Design,
    macro_ids: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    index = {macro: position for position, macro in enumerate(macro_ids)}
    size = 2 * len(macro_ids)
    quadratic = np.zeros((size, size), dtype=float)
    linear = np.zeros(size, dtype=float)
    terminals = design.terminal_map
    for net in design.nets:
        pair_weight = 2.0 * net.weight / max(len(net.pins) - 1, 1)
        for first, second in combinations(net.pins, 2):
            first_macro = first in index
            second_macro = second in index
            if first_macro and second_macro:
                for axis in (0, 1):
                    first_coordinate = 2 * index[first] + axis
                    second_coordinate = 2 * index[second] + axis
                    quadratic[first_coordinate, first_coordinate] += pair_weight
                    quadratic[second_coordinate, second_coordinate] += pair_weight
                    quadratic[first_coordinate, second_coordinate] -= pair_weight
                    quadratic[second_coordinate, first_coordinate] -= pair_weight
            elif first_macro and second in terminals:
                point = (terminals[second].x, terminals[second].y)
                for axis in (0, 1):
                    coordinate = 2 * index[first] + axis
                    quadratic[coordinate, coordinate] += pair_weight
                    linear[coordinate] -= pair_weight * point[axis]
            elif second_macro and first in terminals:
                point = (terminals[first].x, terminals[first].y)
                for axis in (0, 1):
                    coordinate = 2 * index[second] + axis
                    quadratic[coordinate, coordinate] += pair_weight
                    linear[coordinate] -= pair_weight * point[axis]
    return quadratic, linear


def _local_rows(
    edge: Relation,
    x: np.ndarray,
    index: dict[str, int],
    design: Design,
) -> list[tuple[float, np.ndarray]]:
    size = len(x)
    scale = max(_parameter(edge, "scale", 1.0), 1e-12)
    rows: list[tuple[float, np.ndarray]] = []
    source_index = index[edge.source]
    source = x[2 * source_index : 2 * source_index + 2]
    if edge.type == "anchor":
        region = design.region_map[edge.target]
        projection = np.array(
            [
                min(max(source[0], region.lx), region.ux),
                min(max(source[1], region.ly), region.uy),
            ]
        )
        delta = source - projection
        distance = float(np.linalg.norm(delta))
        if distance > 1e-12:
            jacobian = np.zeros(size)
            jacobian[2 * source_index : 2 * source_index + 2] = delta / distance / scale
            rows.append((distance / scale, jacobian))
        return rows
    target_index = index[edge.target]
    target = x[2 * target_index : 2 * target_index + 2]
    delta = source - target
    if edge.type == "cluster":
        distance = float(np.linalg.norm(delta))
        threshold = _parameter(edge, "distance", 0.0)
        if distance > threshold and distance > 1e-12:
            jacobian = np.zeros(size)
            direction = delta / distance / scale
            jacobian[2 * source_index : 2 * source_index + 2] = direction
            jacobian[2 * target_index : 2 * target_index + 2] = -direction
            rows.append(((distance - threshold) / scale, jacobian))
    elif edge.type in ("align_x", "align_y"):
        axis = 0 if edge.type == "align_x" else 1
        difference = float(delta[axis])
        tolerance = _parameter(edge, "tolerance", 0.0)
        if abs(difference) > tolerance:
            sign = 1.0 if difference >= 0.0 else -1.0
            jacobian = np.zeros(size)
            jacobian[2 * source_index + axis] = sign / scale
            jacobian[2 * target_index + axis] = -sign / scale
            rows.append(((abs(difference) - tolerance) / scale, jacobian))
    elif edge.type == "stack":
        axis = 0 if edge.parameters.get("axis", "y") == "x" else 1
        orthogonal = 1 - axis
        first_dims = design.macro_map[edge.source].dimensions
        second_dims = design.macro_map[edge.target].dimensions
        required = (
            _parameter(edge, "gap", 0.0)
            + first_dims[axis] * 0.5
            + second_dims[axis] * 0.5
        )
        violation = required + source[axis] - target[axis]
        if violation > 0.0:
            jacobian = np.zeros(size)
            jacobian[2 * source_index + axis] = 1.0 / scale
            jacobian[2 * target_index + axis] = -1.0 / scale
            rows.append((violation / scale, jacobian))
        difference = float(source[orthogonal] - target[orthogonal])
        tolerance = _parameter(edge, "tolerance", 0.0)
        if abs(difference) > tolerance:
            sign = 1.0 if difference >= 0.0 else -1.0
            jacobian = np.zeros(size)
            jacobian[2 * source_index + orthogonal] = sign / scale
            jacobian[2 * target_index + orthogonal] = -sign / scale
            rows.append(((abs(difference) - tolerance) / scale, jacobian))
    return rows


def _inequalities(
    graph: RPCG,
    design: Design,
    x: np.ndarray,
    index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    rows: list[np.ndarray] = []
    bounds: list[float] = []
    size = len(x)
    for macro_id, macro_index in index.items():
        width, height = design.macro_map[macro_id].dimensions
        for coordinate, sign, limit in (
            (0, 1.0, design.bounds.ux - width * 0.5),
            (0, -1.0, -(design.bounds.lx + width * 0.5)),
            (1, 1.0, design.bounds.uy - height * 0.5),
            (1, -1.0, -(design.bounds.ly + height * 0.5)),
        ):
            row = np.zeros(size)
            row[2 * macro_index + coordinate] = sign
            rows.append(row)
            bounds.append(limit)
        center = x[2 * macro_index : 2 * macro_index + 2]
        for blockage in design.blockages:
            branch = _blockage_branch(
                center,
                width,
                height,
                blockage.bounds,
            )
            if branch is None:
                return None
            axis, sign, limit = branch
            row = np.zeros(size)
            row[2 * macro_index + axis] = sign
            rows.append(row)
            bounds.append(limit)
    for edge in graph.edges:
        if edge.type != "avoid":
            continue
        first_index = index[edge.source]
        second_index = index[edge.target]
        first = x[2 * first_index : 2 * first_index + 2]
        second = x[2 * second_index : 2 * second_index + 2]
        delta = first - second
        distance = float(np.linalg.norm(delta))
        minimum = _parameter(edge, "distance", 0.0)
        if distance + 1e-9 < minimum:
            return None
        if distance > 1e-12:
            direction = delta / distance
        else:
            direction = (
                np.array([1.0, 0.0])
                if edge.source < edge.target
                else np.array([-1.0, 0.0])
            )
        row = np.zeros(size)
        row[2 * first_index : 2 * first_index + 2] = -direction
        row[2 * second_index : 2 * second_index + 2] = direction
        rows.append(row)
        bounds.append(-minimum)
    return np.vstack(rows), np.array(bounds, dtype=float)


def _active_set_qp(
    quadratic: np.ndarray,
    linear: np.ndarray,
    inequalities: np.ndarray,
    bounds: np.ndarray,
    initial: np.ndarray,
    iterations: int,
    tolerance: float,
) -> np.ndarray | None:
    x = initial.copy()
    if np.any(inequalities @ x - bounds > tolerance * 10.0):
        return None
    active = {
        index
        for index, value in enumerate(inequalities @ x - bounds)
        if abs(float(value)) <= tolerance * 10.0
    }
    for _ in range(iterations):
        gradient = quadratic @ x + linear
        active_indices = sorted(active)
        active_matrix = (
            inequalities[active_indices] if active_indices else np.zeros((0, len(x)))
        )
        kkt = np.block(
            [
                [
                    quadratic,
                    active_matrix.T,
                ],
                [
                    active_matrix,
                    np.zeros((len(active_indices), len(active_indices))),
                ],
            ]
        )
        right = np.concatenate((-gradient, np.zeros(len(active_indices))))
        try:
            solution = np.linalg.solve(kkt, right)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(kkt, right, rcond=None)[0]
        direction = solution[: len(x)]
        multipliers = solution[len(x) :]
        if float(np.linalg.norm(direction)) <= tolerance:
            if not active_indices or np.all(multipliers >= -tolerance):
                return x
            remove_position = int(np.argmin(multipliers))
            active.remove(active_indices[remove_position])
            continue
        alpha = 1.0
        blocker: int | None = None
        products = inequalities @ direction
        slacks = bounds - inequalities @ x
        for constraint_index, product in enumerate(products):
            if constraint_index in active or product <= tolerance:
                continue
            candidate = float(slacks[constraint_index] / product)
            if candidate < alpha:
                alpha = max(0.0, candidate)
                blocker = constraint_index
        x = x + alpha * direction
        if blocker is not None and alpha < 1.0 - tolerance:
            active.add(blocker)
        if np.any(inequalities @ x - bounds > tolerance * 100.0):
            return None
    return x if np.all(inequalities @ x - bounds <= tolerance * 100.0) else None


def _project_to_certificate(
    soft: np.ndarray,
    macro_ids: tuple[str, ...],
    certificate: OccupancyCertificate,
    design: Design,
) -> dict[str, tuple[float, float]]:
    centers = {
        macro: tuple(soft[2 * index : 2 * index + 2])
        for index, macro in enumerate(macro_ids)
    }
    lower_left: dict[str, tuple[float, float]] = {}
    for members in certificate.region_members.values():
        if not members:
            continue
        cells = [certificate.assignments[macro] for macro in members]
        available_macros = set(members)
        available_cells = {cell.cell_id: cell for cell in cells}
        pairs = sorted(
            (
                _squared_distance(centers[macro], cell.center),
                macro,
                cell.cell_id,
            )
            for macro in members
            for cell in cells
        )
        for _, macro, cell_id in pairs:
            if macro not in available_macros or cell_id not in available_cells:
                continue
            cell = available_cells.pop(cell_id)
            available_macros.remove(macro)
            width, height = design.macro_map[macro].dimensions
            center_x, center_y = cell.center
            lower_left[macro] = (
                center_x - width * 0.5,
                center_y - height * 0.5,
            )
    return lower_left


def _certificate_coordinates(
    certificate: OccupancyCertificate,
    design: Design,
) -> dict[str, tuple[float, float]]:
    coordinates: dict[str, tuple[float, float]] = {}
    for macro, cell in certificate.assignments.items():
        width, height = design.macro_map[macro].dimensions
        center_x, center_y = cell.center
        coordinates[macro] = (
            center_x - width * 0.5,
            center_y - height * 0.5,
        )
    return coordinates


def _verify(
    coordinates: dict[str, tuple[float, float]],
    design: Design,
) -> int:
    if set(coordinates) != set(design.macro_map):
        return abs(len(design.macro_map) - len(coordinates)) + 1
    boxes: dict[str, Bounds] = {}
    illegal = 0
    for macro, (x, y) in coordinates.items():
        width, height = design.macro_map[macro].dimensions
        box = Bounds(x, y, x + width, y + height)
        boxes[macro] = box
        illegal += int(not design.bounds.contains(box))
        illegal += sum(box.intersects(blockage.bounds) for blockage in design.blockages)
    for first, second in combinations(sorted(boxes), 2):
        illegal += int(boxes[first].intersects(boxes[second]))
    return illegal


def _region_densities(
    certificate: OccupancyCertificate,
    design: Design,
) -> dict[str, float]:
    densities: dict[str, float] = {}
    for region_id, members in certificate.region_members.items():
        if not members:
            continue
        area = sum(design.macro_map[macro].area for macro in members)
        usable = _usable_area(design.region_map[region_id], design)
        densities[region_id] = area / max(usable, 1e-12)
    return densities


def _global_cells(
    design: Design,
    cell_width: float,
    cell_height: float,
) -> list[Cell]:
    columns = math.floor(design.bounds.width / cell_width + 1e-12)
    rows = math.floor(design.bounds.height / cell_height + 1e-12)
    cells: list[Cell] = []
    for row in range(rows):
        for column in range(columns):
            lx = design.bounds.lx + column * cell_width
            ly = design.bounds.ly + row * cell_height
            bounds = Bounds(lx, ly, lx + cell_width, ly + cell_height)
            if any(bounds.intersects(blockage.bounds) for blockage in design.blockages):
                continue
            cells.append(
                Cell(
                    cell_id=f"cell_{row}_{column}",
                    region_id="z0",
                    bounds=bounds,
                )
            )
    return cells


def _usable_area(bounds: Bounds, design: Design) -> float:
    clipped = [
        overlap
        for blockage in design.blockages
        if (overlap := bounds.intersection(blockage.bounds)) is not None
    ]
    return max(0.0, bounds.area - _union_area(clipped))


def _union_area(rectangles: list[Bounds]) -> float:
    if not rectangles:
        return 0.0
    xs = sorted(
        {value for rectangle in rectangles for value in (rectangle.lx, rectangle.ux)}
    )
    area = 0.0
    for left, right in pairwise(xs):
        if right <= left:
            continue
        intervals = sorted(
            (rectangle.ly, rectangle.uy)
            for rectangle in rectangles
            if rectangle.lx < right and rectangle.ux > left
        )
        covered = 0.0
        start: float | None = None
        end: float | None = None
        for lower, upper in intervals:
            if start is None:
                start, end = lower, upper
            elif lower > float(end):
                covered += float(end) - start
                start, end = lower, upper
            else:
                end = max(float(end), upper)
        if start is not None and end is not None:
            covered += end - start
        area += (right - left) * covered
    return area


def _blockage_branch(
    center: np.ndarray,
    width: float,
    height: float,
    blockage: Bounds,
) -> tuple[int, float, float] | None:
    candidates = (
        (0, 1.0, blockage.lx - width * 0.5),
        (0, -1.0, -(blockage.ux + width * 0.5)),
        (1, 1.0, blockage.ly - height * 0.5),
        (1, -1.0, -(blockage.uy + height * 0.5)),
    )
    feasible = [
        candidate
        for candidate in candidates
        if candidate[1] * center[candidate[0]] <= candidate[2] + 1e-9
    ]
    if not feasible:
        return None
    return max(
        feasible,
        key=lambda item: item[2] - item[1] * center[item[0]],
    )


def _invalid_certificate(
    region_members: dict[str, list[str]],
    cell_width: float,
    cell_height: float,
    reason: str,
) -> OccupancyCertificate:
    return OccupancyCertificate(
        valid=False,
        assignments={},
        region_members={
            region: tuple(members) for region, members in region_members.items()
        },
        cell_width=cell_width,
        cell_height=cell_height,
        margin=0.0,
        reason=reason,
    )


def _ceil_pitch(value: float, pitch: float) -> float:
    return math.ceil(value / pitch - 1e-12) * pitch


def _center(
    lower_left: tuple[float, float],
    dimensions: tuple[float, float],
) -> tuple[float, float]:
    return (
        lower_left[0] + dimensions[0] * 0.5,
        lower_left[1] + dimensions[1] * 0.5,
    )


def _parameter(edge: Relation, key: str, default: float) -> float:
    value = edge.parameters.get(key, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _squared_distance(
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2
