from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ORIENTATIONS = ("N", "FN", "S", "FS", "E", "FE", "W", "FW")


@dataclass(frozen=True)
class Bounds:
    lx: float
    ly: float
    ux: float
    uy: float

    def __post_init__(self) -> None:
        if self.ux <= self.lx or self.uy <= self.ly:
            raise ValueError("invalid bounds")

    @property
    def width(self) -> float:
        return self.ux - self.lx

    @property
    def height(self) -> float:
        return self.uy - self.ly

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.lx + self.ux) * 0.5, (self.ly + self.uy) * 0.5)

    def contains(self, other: Bounds, tolerance: float = 1e-9) -> bool:
        return (
            other.lx >= self.lx - tolerance
            and other.ly >= self.ly - tolerance
            and other.ux <= self.ux + tolerance
            and other.uy <= self.uy + tolerance
        )

    def intersects(self, other: Bounds, tolerance: float = 1e-9) -> bool:
        return (
            min(self.ux, other.ux) - max(self.lx, other.lx) > tolerance
            and min(self.uy, other.uy) - max(self.ly, other.ly) > tolerance
        )

    def intersection(self, other: Bounds) -> Bounds | None:
        lx = max(self.lx, other.lx)
        ly = max(self.ly, other.ly)
        ux = min(self.ux, other.ux)
        uy = min(self.uy, other.uy)
        return Bounds(lx, ly, ux, uy) if ux > lx and uy > ly else None

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.lx, self.ly, self.ux, self.uy)


@dataclass(frozen=True)
class Macro:
    macro_id: str
    width: float
    height: float
    degree: float
    criticality: float
    orientation: str

    def __post_init__(self) -> None:
        if not self.macro_id or self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("invalid macro")
        if self.degree < 0.0 or not 0.0 <= self.criticality <= 1.0:
            raise ValueError("invalid macro attributes")
        if self.orientation not in ORIENTATIONS:
            raise ValueError("invalid orientation")

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def dimensions(self) -> tuple[float, float]:
        if self.orientation in ("E", "FE", "W", "FW"):
            return (self.height, self.width)
        return (self.width, self.height)


@dataclass(frozen=True)
class Terminal:
    terminal_id: str
    x: float
    y: float

    def __post_init__(self) -> None:
        if not self.terminal_id:
            raise ValueError("invalid terminal")


@dataclass(frozen=True)
class Net:
    net_id: str
    pins: tuple[str, ...]
    weight: float
    criticality: float

    def __post_init__(self) -> None:
        if not self.net_id or len(self.pins) < 2 or self.weight < 0.0:
            raise ValueError("invalid net")
        if not 0.0 <= self.criticality <= 1.0:
            raise ValueError("invalid net criticality")


@dataclass(frozen=True)
class MacroAffinity:
    source: str
    target: str
    weight: float
    criticality: float

    def __post_init__(self) -> None:
        if self.source == self.target or self.weight < 0.0:
            raise ValueError("invalid macro affinity")
        if not 0.0 <= self.criticality <= 1.0:
            raise ValueError("invalid affinity criticality")


@dataclass(frozen=True)
class Blockage:
    blockage_id: str
    bounds: Bounds

    def __post_init__(self) -> None:
        if not self.blockage_id:
            raise ValueError("invalid blockage")


@dataclass(frozen=True)
class Region:
    region_id: str
    bounds: Bounds

    def __post_init__(self) -> None:
        if not self.region_id or self.region_id == "z0":
            raise ValueError("invalid explicit region")


@dataclass(frozen=True)
class Design:
    design_id: str
    bounds: Bounds
    macros: tuple[Macro, ...]
    nets: tuple[Net, ...]
    affinity: tuple[MacroAffinity, ...]
    terminals: tuple[Terminal, ...]
    blockages: tuple[Blockage, ...]
    regions: tuple[Region, ...]
    row_pitch_x: float
    row_pitch_y: float
    reference_hpwl: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.design_id or not self.macros:
            raise ValueError("invalid design")
        if self.row_pitch_x <= 0.0 or self.row_pitch_y <= 0.0:
            raise ValueError("invalid row pitch")
        if self.reference_hpwl <= 0.0:
            raise ValueError("invalid reference HPWL")
        macro_ids = [macro.macro_id for macro in self.macros]
        terminal_ids = [terminal.terminal_id for terminal in self.terminals]
        blockage_ids = [blockage.blockage_id for blockage in self.blockages]
        region_ids = [region.region_id for region in self.regions]
        for values, label in (
            (macro_ids, "macro"),
            (terminal_ids, "terminal"),
            (blockage_ids, "blockage"),
            (region_ids, "region"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate {label}")
        if set(macro_ids) & set(terminal_ids):
            raise ValueError("endpoint id collision")
        valid = set(macro_ids) | set(terminal_ids)
        for net in self.nets:
            if any(pin not in valid for pin in net.pins):
                raise ValueError(f"unknown pin in net {net.net_id}")
        for edge in self.affinity:
            if edge.source not in macro_ids or edge.target not in macro_ids:
                raise ValueError("unknown macro in affinity")
        for blockage in self.blockages:
            if not self.bounds.contains(blockage.bounds):
                raise ValueError(f"blockage outside canvas {blockage.blockage_id}")
        for region in self.regions:
            if not self.bounds.contains(region.bounds):
                raise ValueError(f"region outside canvas {region.region_id}")

    @property
    def macro_map(self) -> dict[str, Macro]:
        return {macro.macro_id: macro for macro in self.macros}

    @property
    def terminal_map(self) -> dict[str, Terminal]:
        return {terminal.terminal_id: terminal for terminal in self.terminals}

    @property
    def region_map(self) -> dict[str, Bounds]:
        explicit = {region.region_id: region.bounds for region in self.regions}
        return {"z0": self.bounds} | explicit


@dataclass(frozen=True)
class Cluster:
    cluster_id: str
    members: tuple[str, ...]
    topology: str
    region: str | None
    weight: float
    reason: str = ""


@dataclass(frozen=True)
class Placement:
    coordinates: dict[str, tuple[float, float]]
    orientations: dict[str, str]
    hpwl: float
    normalized_hpwl: float
    density_overflow: float
    max_region_density: float
    illegal_count: int
    legal: bool
    certificate_valid: bool
    certificate_margin: float
    relation_residuals: dict[str, float]
    terms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
