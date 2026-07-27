from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import Any

from .model import Cluster, Design

EDGE_TYPES = ("cluster", "align_x", "align_y", "avoid", "stack", "anchor")
MACRO_EDGE_TYPES = ("cluster", "align_x", "align_y", "avoid", "stack")
SYMMETRIC_EDGE_TYPES = ("cluster", "align_x", "align_y", "avoid")
TOPOLOGIES = ("row", "column", "grid", "ring", "stack", "free")


@dataclass(frozen=True)
class Relation:
    relation_id: str
    type: str
    source: str
    target: str
    parameters: dict[str, float | str] = field(default_factory=dict)
    support: tuple[str, ...] = ()
    compatibility: float = 1.0
    reason: str = ""

    def canonical_endpoints(self) -> tuple[str, str]:
        if self.type in SYMMETRIC_EDGE_TYPES:
            first, second = sorted((self.source, self.target))
            return (first, second)
        return (self.source, self.target)

    def canonical_key(self) -> tuple[str, str, str]:
        first, second = self.canonical_endpoints()
        return (self.type, first, second)

    @property
    def weight(self) -> float:
        return _number(self.parameters.get("weight"), 1.0, 0.0)


@dataclass(frozen=True)
class RPCG:
    design_id: str
    macro_ids: tuple[str, ...]
    region_ids: tuple[str, ...]
    edges: tuple[Relation, ...] = ()
    aliases: tuple[Cluster, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def relations(self) -> tuple[Relation, ...]:
        return self.edges

    def covered_macros(self) -> set[str]:
        return set(self.macro_ids)

    def macro_of_cluster(self) -> dict[str, str]:
        return {
            macro: alias.cluster_id for alias in self.aliases for macro in alias.members
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "nodes": {
                "macro": list(self.macro_ids),
                "region": list(self.region_ids),
            },
            "edges": [asdict(edge) for edge in self.edges],
            "cluster_aliases": [asdict(alias) for alias in self.aliases],
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class MergeResult:
    fragments: tuple[RPCG, ...]
    coassociation: dict[tuple[str, str], int]
    alias_metadata: tuple[dict[str, Any], ...]
    edge_union: tuple[Relation, ...]
    voter_count: int
    contested_relation_count: int


@dataclass(frozen=True)
class AggregationRule:
    rule_id: str
    support_fraction: float
    role_priority: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("empty aggregation rule")
        if not 0.0 < self.support_fraction <= 1.0:
            raise ValueError("invalid support fraction")
        if not self.role_priority:
            raise ValueError("empty role priority")


def initial_rpcg(design: Design) -> RPCG:
    return RPCG(
        design_id=design.design_id,
        macro_ids=tuple(sorted(design.macro_map)),
        region_ids=tuple(design.region_map),
    )


def make_relation(
    relation_id: str,
    relation_type: str,
    source: str,
    target: str,
    parameters: dict[str, Any],
    support: tuple[str, ...] = (),
    compatibility: float = 1.0,
    reason: str = "",
) -> Relation:
    active = parameters
    cleaned: dict[str, float | str] = {}
    for key in ("distance", "tolerance", "gap", "weight", "scale"):
        if key in active:
            cleaned[key] = _number(active[key], 0.0, 0.0)
    if active.get("axis") in ("x", "y"):
        cleaned["axis"] = str(active["axis"])
    if "weight" not in cleaned or "scale" not in cleaned:
        raise ValueError("relation weight and scale are required")
    if float(cleaned["scale"]) <= 0.0:
        raise ValueError("relation scale must be positive")
    return Relation(
        relation_id=relation_id,
        type=relation_type,
        source=source,
        target=target,
        parameters=cleaned,
        support=tuple(sorted(set(support))),
        compatibility=max(0.0, min(1.0, _number(compatibility, 1.0, 0.0))),
        reason=reason,
    )


def expand_aliases(
    aliases: tuple[Cluster, ...],
    design: Design,
    support: tuple[str, ...] = (),
    provenance: dict[str, Any] | None = None,
) -> RPCG:
    macro_ids = set(design.macro_map)
    seen: set[str] = set()
    cleaned_aliases: list[Cluster] = []
    edges: list[Relation] = []
    for alias_index, alias in enumerate(aliases):
        if not alias.cluster_id:
            raise ValueError("empty cluster alias")
        members = tuple(
            macro for macro in dict.fromkeys(alias.members) if macro in macro_ids
        )
        if not members:
            raise ValueError("empty cluster alias")
        if seen.intersection(members):
            raise ValueError("macro repeated across cluster aliases")
        seen.update(members)
        if alias.topology not in TOPOLOGIES:
            raise ValueError("invalid cluster topology")
        if alias.region is not None and alias.region not in design.region_map:
            raise ValueError("invalid cluster region")
        if not 0.0 <= alias.weight <= 1.0:
            raise ValueError("invalid cluster weight")
        topology = alias.topology
        region = alias.region
        weight = alias.weight
        cleaned = Cluster(
            cluster_id=alias.cluster_id,
            members=members,
            topology=topology,
            region=region,
            weight=weight,
            reason=alias.reason,
        )
        cleaned_aliases.append(cleaned)
        edges.extend(_alias_edges(cleaned, design, alias_index, support))
    return RPCG(
        design_id=design.design_id,
        macro_ids=tuple(sorted(macro_ids)),
        region_ids=tuple(design.region_map),
        edges=_tighten_relations(tuple(edges)),
        aliases=tuple(cleaned_aliases),
        provenance=dict(provenance or {}),
    )


def add_relations(graph: RPCG, relations: tuple[Relation, ...]) -> RPCG:
    return RPCG(
        design_id=graph.design_id,
        macro_ids=graph.macro_ids,
        region_ids=graph.region_ids,
        edges=_tighten_relations(graph.edges + relations),
        aliases=graph.aliases,
        provenance=dict(graph.provenance),
    )


def merge_graph(
    current: RPCG,
    increment: RPCG,
    design: Design,
    density_target: float,
) -> RPCG | None:
    if current.design_id != design.design_id or increment.design_id != design.design_id:
        return None
    candidate = add_relations(
        RPCG(
            design_id=design.design_id,
            macro_ids=tuple(sorted(design.macro_map)),
            region_ids=tuple(design.region_map),
            edges=current.edges,
            aliases=increment.aliases,
            provenance=dict(increment.provenance),
        ),
        increment.edges,
    )
    if not _valid_signatures(candidate, design):
        return None
    if not _compatible_labels(candidate.edges):
        return None
    from .cqa import occupancy_certificate

    certificate = occupancy_certificate(candidate, design, density_target)
    if not certificate.valid:
        return None
    provenance = dict(candidate.provenance)
    provenance["certificate_margin"] = certificate.margin
    provenance["graph_id"] = rpcg_graph_hash(candidate)
    return RPCG(
        design_id=candidate.design_id,
        macro_ids=candidate.macro_ids,
        region_ids=candidate.region_ids,
        edges=candidate.edges,
        aliases=candidate.aliases,
        provenance=provenance,
    )


def rpcg_graph_hash(graph: RPCG) -> str:
    payload = {
        "macros": graph.macro_ids,
        "regions": graph.region_ids,
        "edges": [
            (
                edge.canonical_key(),
                tuple(sorted(edge.parameters.items())),
            )
            for edge in sorted(graph.edges, key=lambda item: item.canonical_key())
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def rpcg_distance(left: RPCG, right: RPCG) -> float:
    left_edges = {edge.canonical_key() for edge in left.edges}
    right_edges = {edge.canonical_key() for edge in right.edges}
    edge_distance = len(left_edges ^ right_edges) / max(
        len(left_edges | right_edges), 1
    )
    macros = sorted(set(left.macro_ids) | set(right.macro_ids))
    left_clusters = left.macro_of_cluster()
    right_clusters = right.macro_of_cluster()
    disagreement = 0
    pairs = 0
    for index, first in enumerate(macros):
        for second in macros[index + 1 :]:
            pairs += 1
            left_same = left_clusters.get(first) == left_clusters.get(second)
            right_same = right_clusters.get(first) == right_clusters.get(second)
            disagreement += int(left_same != right_same)
    return edge_distance + disagreement / max(pairs, 1)


def structural_span_bucket(graph: RPCG) -> int:
    adjacency = {macro: set() for macro in graph.macro_ids}
    for edge in graph.edges:
        if edge.type in MACRO_EDGE_TYPES:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
    components: list[int] = []
    unseen = set(adjacency)
    while unseen:
        root = min(unseen)
        stack = [root]
        unseen.remove(root)
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in adjacency[node]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(size)
    total_pairs = len(graph.macro_ids) * max(0, len(graph.macro_ids) - 1) / 2
    connected_pairs = sum(size * (size - 1) / 2 for size in components)
    coverage = connected_pairs / total_pairs if total_pairs else 1.0
    return round(10.0 * (1.0 - coverage))


def structural_prior(graph: RPCG, role_count: int = 6) -> float:
    if not graph.edges:
        return 0.0
    values = [
        min(1.0, len(set(edge.support)) / max(role_count, 1)) * edge.compatibility
        for edge in graph.edges
    ]
    return sum(values) / len(values)


class ConsensusResolver:
    def merge(self, fragments: list[RPCG]) -> MergeResult:
        valid = [fragment for fragment in fragments if fragment.aliases]
        coassociation: dict[tuple[str, str], int] = {}
        metadata: list[dict[str, Any]] = []
        all_edges: list[Relation] = []
        for fragment in valid:
            role = str(fragment.provenance.get("role", ""))
            for alias in fragment.aliases:
                metadata.append(
                    {
                        "role": role,
                        "members": alias.members,
                        "topology": alias.topology,
                        "region": alias.region,
                        "weight": alias.weight,
                    }
                )
                for index, first in enumerate(sorted(alias.members)):
                    for second in sorted(alias.members)[index + 1 :]:
                        pair = (first, second)
                        coassociation[pair] = coassociation.get(pair, 0) + 1
            all_edges.extend(fragment.edges)
        edge_union = _tighten_relations(tuple(all_edges))
        labels: dict[tuple[str, str], set[str]] = {}
        anchors: dict[str, set[str]] = {}
        for edge in edge_union:
            if edge.type == "anchor":
                anchors.setdefault(edge.source, set()).add(edge.target)
            elif edge.type in ("cluster", "avoid"):
                labels.setdefault(edge.canonical_endpoints(), set()).add(edge.type)
        contested = sum(
            labels_set == {"cluster", "avoid"} for labels_set in labels.values()
        ) + sum(len(targets) > 1 for targets in anchors.values())
        return MergeResult(
            fragments=tuple(valid),
            coassociation=coassociation,
            alias_metadata=tuple(metadata),
            edge_union=edge_union,
            voter_count=len(valid),
            contested_relation_count=contested,
        )


class IntegratorAgent:
    def variants(
        self,
        merge: MergeResult,
        design: Design,
        rules: tuple[AggregationRule, ...],
    ) -> list[RPCG]:
        variants: list[RPCG] = []
        hashes: set[str] = set()
        for rule in rules:
            graph = self._build(merge, design, rule)
            graph_hash = rpcg_graph_hash(graph)
            if graph_hash not in hashes:
                hashes.add(graph_hash)
                variants.append(graph)
        return variants

    def _build(
        self,
        merge: MergeResult,
        design: Design,
        rule: AggregationRule,
    ) -> RPCG:
        macro_ids = tuple(sorted(design.macro_map))
        parent = {macro: macro for macro in macro_ids}

        def find(macro: str) -> str:
            while parent[macro] != macro:
                parent[macro] = parent[parent[macro]]
                macro = parent[macro]
            return macro

        def union(first: str, second: str) -> None:
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        threshold = max(
            1,
            math.ceil(rule.support_fraction * max(merge.voter_count, 1)),
        )
        for pair, count in merge.coassociation.items():
            if count >= threshold:
                union(*pair)
        components: dict[str, list[str]] = {}
        for macro in macro_ids:
            components.setdefault(find(macro), []).append(macro)
        return self._from_components(
            merge,
            design,
            list(components.values()),
            rule.rule_id,
            rule.role_priority,
        )

    def _from_components(
        self,
        merge: MergeResult,
        design: Design,
        components: list[list[str]],
        tag: str,
        priority_names: tuple[str, ...],
    ) -> RPCG:
        priority = {name: index for index, name in enumerate(priority_names)}
        aliases: list[Cluster] = []
        for index, members in enumerate(
            sorted(components, key=lambda item: (-len(item), min(item)))
        ):
            vote = self._vote(
                set(members), merge.alias_metadata, priority
            )
            if vote is None:
                continue
            region, topology, weight = vote
            aliases.append(
                Cluster(
                    cluster_id=f"cluster_{tag}_{index}",
                    members=tuple(sorted(members)),
                    topology=topology,
                    region=region,
                    weight=weight,
                )
            )
        graph = expand_aliases(
            tuple(aliases),
            design,
            provenance={"aggregation_rule": tag},
        )
        graph = self._attach_support(graph, merge.alias_metadata)
        accepted = self._resolve_relations(merge.edge_union, priority)
        graph = add_relations(graph, accepted)
        provenance = dict(graph.provenance)
        provenance["structural_prior"] = structural_prior(graph)
        provenance["structural_span_bucket"] = structural_span_bucket(graph)
        return RPCG(
            design_id=graph.design_id,
            macro_ids=graph.macro_ids,
            region_ids=graph.region_ids,
            edges=graph.edges,
            aliases=graph.aliases,
            provenance=provenance,
        )

    @staticmethod
    def _attach_support(
        graph: RPCG,
        metadata: tuple[dict[str, Any], ...],
    ) -> RPCG:
        edges: list[Relation] = []
        for edge in graph.edges:
            roles = set(edge.support)
            for item in metadata:
                members = set(item["members"])
                if edge.type == "anchor":
                    accepted = edge.source in members and item["region"] == edge.target
                else:
                    accepted = edge.source in members and edge.target in members
                if accepted:
                    roles.add(str(item["role"]))
            edges.append(
                Relation(
                    relation_id=edge.relation_id,
                    type=edge.type,
                    source=edge.source,
                    target=edge.target,
                    parameters=dict(edge.parameters),
                    support=tuple(sorted(roles)),
                    compatibility=edge.compatibility,
                    reason=edge.reason,
                )
            )
        return RPCG(
            design_id=graph.design_id,
            macro_ids=graph.macro_ids,
            region_ids=graph.region_ids,
            edges=tuple(edges),
            aliases=graph.aliases,
            provenance=dict(graph.provenance),
        )

    @staticmethod
    def _vote(
        members: set[str],
        metadata: tuple[dict[str, Any], ...],
        priority: dict[str, int],
    ) -> tuple[str | None, str, float] | None:
        region_votes: dict[str | None, float] = {}
        topology_votes: dict[str, float] = {}
        weights: list[float] = []
        for item in metadata:
            overlap = len(members.intersection(item["members"]))
            if overlap == 0:
                continue
            vote = overlap / (
                1.0 + priority.get(str(item["role"]), len(priority))
            )
            region = item["region"]
            topology = str(item["topology"])
            region_votes[region] = region_votes.get(region, 0.0) + vote
            topology_votes[topology] = topology_votes.get(topology, 0.0) + vote
            weights.extend([float(item["weight"])] * overlap)
        if not region_votes or not topology_votes or not weights:
            return None
        region = max(region_votes, key=region_votes.get)
        topology = max(topology_votes, key=topology_votes.get)
        weight = sum(weights) / len(weights)
        return region, topology, weight

    @staticmethod
    def _resolve_relations(
        edges: tuple[Relation, ...],
        priority: dict[str, int],
    ) -> tuple[Relation, ...]:
        ranked = sorted(
            edges,
            key=lambda edge: (
                min(
                    (
                        priority.get(role, len(priority))
                        for role in edge.support
                    ),
                    default=len(priority),
                ),
                -edge.compatibility,
                edge.canonical_key(),
            ),
        )
        accepted: list[Relation] = []
        anchor_source: set[str] = set()
        pair_labels: dict[tuple[str, str], set[str]] = {}
        for edge in ranked:
            if edge.type == "anchor":
                if edge.source in anchor_source:
                    continue
                anchor_source.add(edge.source)
            elif edge.type in ("cluster", "avoid"):
                pair = edge.canonical_endpoints()
                labels = pair_labels.setdefault(pair, set())
                if labels and (
                    (edge.type == "cluster" and "avoid" in labels)
                    or (edge.type == "avoid" and "cluster" in labels)
                ):
                    continue
                labels.add(edge.type)
            accepted.append(edge)
        return _tighten_relations(tuple(accepted))


def _alias_edges(
    alias: Cluster,
    design: Design,
    alias_index: int,
    support: tuple[str, ...],
) -> list[Relation]:
    members = list(alias.members)
    pairs = _sparse_pairs(members, design)
    edges: list[Relation] = []
    diagonal = max(math.hypot(*design.macro_map[macro].dimensions) for macro in members)
    cluster_distance = 2.0 * diagonal
    tolerance = max(design.row_pitch_x, design.row_pitch_y)
    for edge_index, (source, target) in enumerate(pairs):
        prefix = f"alias_{alias_index}_{edge_index}"
        edges.append(
            make_relation(
                f"{prefix}_cluster",
                "cluster",
                source,
                target,
                {
                    "distance": cluster_distance,
                    "weight": alias.weight,
                    "scale": max(cluster_distance, 1.0),
                },
                support,
                reason=alias.reason,
            )
        )
        if alias.topology == "row":
            edges.append(
                make_relation(
                    f"{prefix}_align_y",
                    "align_y",
                    source,
                    target,
                    {
                        "tolerance": tolerance,
                        "weight": alias.weight,
                        "scale": max(design.bounds.height, 1.0),
                    },
                    support,
                    reason=alias.reason,
                )
            )
        elif alias.topology == "column":
            edges.append(
                make_relation(
                    f"{prefix}_align_x",
                    "align_x",
                    source,
                    target,
                    {
                        "tolerance": tolerance,
                        "weight": alias.weight,
                        "scale": max(design.bounds.width, 1.0),
                    },
                    support,
                    reason=alias.reason,
                )
            )
    edges.extend(_topology_edges(alias, design, alias_index, support))
    if alias.region is not None and alias.region != "z0":
        for member_index, macro in enumerate(members):
            edges.append(
                make_relation(
                    f"alias_{alias_index}_anchor_{member_index}",
                    "anchor",
                    macro,
                    alias.region,
                    {
                        "weight": alias.weight,
                        "scale": max(design.bounds.width, design.bounds.height, 1.0),
                    },
                    support,
                    reason=alias.reason,
                )
            )
    return list(_tighten_relations(tuple(edges)))


def _topology_edges(
    alias: Cluster,
    design: Design,
    alias_index: int,
    support: tuple[str, ...],
) -> list[Relation]:
    members = list(alias.members)
    if len(members) < 2:
        return []
    tolerance = max(design.row_pitch_x, design.row_pitch_y)
    edges: list[Relation] = []
    if alias.topology == "grid":
        columns = max(1, math.ceil(math.sqrt(len(members))))
        for index, macro in enumerate(members):
            if index % columns:
                left = members[index - 1]
                edges.append(
                    make_relation(
                        f"alias_{alias_index}_grid_y_{index}",
                        "align_y",
                        left,
                        macro,
                        {
                            "tolerance": tolerance,
                            "weight": alias.weight,
                            "scale": max(design.bounds.height, 1.0),
                        },
                        support,
                        reason=alias.reason,
                    )
                )
            if index >= columns:
                below = members[index - columns]
                edges.append(
                    make_relation(
                        f"alias_{alias_index}_grid_x_{index}",
                        "align_x",
                        below,
                        macro,
                        {
                            "tolerance": tolerance,
                            "weight": alias.weight,
                            "scale": max(design.bounds.width, 1.0),
                        },
                        support,
                        reason=alias.reason,
                    )
                )
    elif alias.topology == "ring" and len(members) > 2:
        edges.append(
            make_relation(
                f"alias_{alias_index}_ring",
                "cluster",
                members[-1],
                members[0],
                {
                    "distance": _pair_distance(
                        members[-1],
                        members[0],
                        design,
                    ),
                    "scale": max(
                        design.bounds.width,
                        design.bounds.height,
                    ),
                    "weight": alias.weight,
                },
                support,
                reason=alias.reason,
            )
        )
    elif alias.topology == "stack":
        for index, (source, target) in enumerate(pairwise(members)):
            edges.append(
                make_relation(
                    f"alias_{alias_index}_stack_{index}",
                    "stack",
                    source,
                    target,
                    {
                        "axis": "y",
                        "gap": 0.0,
                        "tolerance": tolerance,
                        "weight": alias.weight,
                        "scale": max(
                            design.bounds.width,
                            design.bounds.height,
                        ),
                    },
                    support,
                    reason=alias.reason,
                )
            )
    return edges


def _sparse_pairs(members: list[str], design: Design) -> list[tuple[str, str]]:
    if len(members) < 2:
        return []
    member_set = set(members)
    weighted = [
        (edge.source, edge.target, edge.weight)
        for edge in design.affinity
        if edge.source in member_set and edge.target in member_set
    ]
    parent = {macro: macro for macro in members}

    def find(macro: str) -> str:
        while parent[macro] != macro:
            parent[macro] = parent[parent[macro]]
            macro = parent[macro]
        return macro

    pairs: list[tuple[str, str]] = []
    for source, target, _ in sorted(
        weighted, key=lambda item: (-item[2], item[0], item[1])
    ):
        source_root = find(source)
        target_root = find(target)
        if source_root == target_root:
            continue
        parent[target_root] = source_root
        pairs.append((source, target))
    roots = {}
    for macro in sorted(members):
        roots.setdefault(find(macro), []).append(macro)
    groups = sorted(roots.values(), key=lambda group: min(group))
    for first_group, second_group in pairwise(groups):
        source = min(first_group)
        target = min(second_group)
        pairs.append((source, target))
        parent[find(target)] = find(source)
    return pairs


def _pair_distance(source: str, target: str, design: Design) -> float:
    first = design.macro_map[source]
    second = design.macro_map[target]
    return (
        max(
            math.hypot(*first.dimensions),
            math.hypot(*second.dimensions),
        )
        * 2.0
    )


def _valid_signatures(graph: RPCG, design: Design) -> bool:
    macros = set(design.macro_map)
    regions = set(design.region_map)
    for edge in graph.edges:
        if edge.type not in EDGE_TYPES or edge.source == edge.target:
            return False
        if edge.type in MACRO_EDGE_TYPES:
            if edge.source not in macros or edge.target not in macros:
                return False
        elif edge.source not in macros or edge.target not in regions:
            return False
    return True


def _compatible_labels(edges: tuple[Relation, ...]) -> bool:
    anchors: dict[str, set[str]] = {}
    pair_labels: dict[tuple[str, str], set[str]] = {}
    stacks: set[tuple[str, str]] = set()
    for edge in edges:
        if edge.type == "anchor":
            anchors.setdefault(edge.source, set()).add(edge.target)
        elif edge.type in ("cluster", "avoid"):
            pair_labels.setdefault(edge.canonical_endpoints(), set()).add(edge.type)
        elif edge.type == "stack":
            if (edge.target, edge.source) in stacks:
                return False
            stacks.add((edge.source, edge.target))
    return all(len(targets) <= 1 for targets in anchors.values()) and all(
        not {"cluster", "avoid"}.issubset(labels) for labels in pair_labels.values()
    )


def _tighten_relations(edges: tuple[Relation, ...]) -> tuple[Relation, ...]:
    strongest: dict[tuple[str, str, str], Relation] = {}
    for edge in edges:
        key = edge.canonical_key()
        if key not in strongest:
            strongest[key] = edge
            continue
        current = strongest[key]
        parameters = dict(current.parameters)
        incoming = edge.parameters
        if edge.type in ("cluster", "align_x", "align_y"):
            field_name = "distance" if edge.type == "cluster" else "tolerance"
            values = [
                _number(value, math.inf, 0.0)
                for value in (
                    parameters.get(field_name),
                    incoming.get(field_name),
                )
                if value is not None
            ]
            if values:
                parameters[field_name] = min(values)
        elif edge.type == "avoid":
            parameters["distance"] = max(
                _number(parameters.get("distance"), 0.0, 0.0),
                _number(incoming.get("distance"), 0.0, 0.0),
            )
        elif edge.type == "stack":
            parameters["gap"] = max(
                _number(parameters.get("gap"), 0.0, 0.0),
                _number(incoming.get("gap"), 0.0, 0.0),
            )
        parameters["weight"] = max(current.weight, edge.weight)
        parameters["scale"] = max(
            _number(parameters.get("scale"), 1.0, 1e-12),
            _number(incoming.get("scale"), 1.0, 1e-12),
        )
        strongest[key] = Relation(
            relation_id=min(current.relation_id, edge.relation_id),
            type=current.type,
            source=key[1] if current.type in SYMMETRIC_EDGE_TYPES else current.source,
            target=key[2] if current.type in SYMMETRIC_EDGE_TYPES else current.target,
            parameters=parameters,
            support=tuple(sorted(set(current.support) | set(edge.support))),
            compatibility=max(current.compatibility, edge.compatibility),
            reason=current.reason or edge.reason,
        )
    return tuple(strongest[key] for key in sorted(strongest))


def _number(
    value: Any,
    default: float,
    lower: float | None = None,
) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(lower, parsed) if lower is not None else parsed
