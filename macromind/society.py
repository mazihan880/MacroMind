from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from .llm import RoleModelRouter, StructuredModel
from .model import Cluster, Design
from .prompts import (
    ROLE_NAMES,
    ROLE_PRINCIPLES,
    ROLE_SCOPES,
    critique_prompt,
    proposal_prompt,
    revision_prompt,
)
from .rpcg import (
    RPCG,
    TOPOLOGIES,
    add_relations,
    expand_aliases,
    make_relation,
    rpcg_distance,
)


class RelationParameterizer(Protocol):
    def parameters(
        self,
        relation: Mapping[str, Any],
        design: Design,
    ) -> Mapping[str, float | str]: ...


@dataclass(frozen=True)
class RoleAgent:
    name: str
    scope: str
    principle: str


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    author: str
    graph: RPCG
    rationale: str
    confidence: float
    evidence: tuple[Mapping[str, Any], ...]
    parent_id: str | None
    resolved_critique_ids: tuple[str, ...]


@dataclass(frozen=True)
class Critique:
    critique_id: str
    critic: str
    target_proposal_id: str
    severity: float
    issue: str
    target_object: str | None
    evidence: str
    edit: Mapping[str, str]
    suggested_fix: str


@dataclass(frozen=True)
class SocietyResult:
    fragments: tuple[RPCG, ...]
    proposals: tuple[Proposal, ...]
    critiques: tuple[Critique, ...]
    revisions: tuple[Proposal, ...]
    trace: Mapping[str, Any]


def build_agents() -> tuple[RoleAgent, ...]:
    return tuple(
        RoleAgent(
            name=role,
            scope=ROLE_SCOPES[role],
            principle=ROLE_PRINCIPLES[role],
        )
        for role in ROLE_NAMES
    )


def run_society(
    design: Design,
    models: RoleModelRouter,
    parameterizer: RelationParameterizer,
    design_observation: Mapping[str, Any],
    role_observations: Mapping[str, Mapping[str, Any]],
    critique_topology: tuple[tuple[str, str], ...],
) -> SocietyResult:
    agents = build_agents()
    agent_map = {agent.name: agent for agent in agents}
    _validate_inputs(agent_map, role_observations, critique_topology)
    with ThreadPoolExecutor(max_workers=len(agents)) as executor:
        proposals = tuple(
            executor.map(
                lambda agent: propose(
                    agent,
                    design,
                    models.model_for(agent.name),
                    parameterizer,
                    design_observation,
                    role_observations[agent.name],
                ),
                agents,
            )
        )
    proposal_map = {proposal.author: proposal for proposal in proposals}
    critique_jobs = tuple(
        (agent_map[critic], proposal_map[target])
        for critic, target in critique_topology
    )
    with ThreadPoolExecutor(max_workers=max(len(critique_jobs), 1)) as executor:
        critiques = tuple(
            executor.map(
                lambda job: critique(
                    job[0],
                    job[1],
                    proposals,
                    models.model_for(job[0].name),
                    role_observations[job[0].name],
                    design,
                ),
                critique_jobs,
            )
        )
    by_target: dict[str, list[Critique]] = {}
    for item in critiques:
        by_target.setdefault(item.target_proposal_id, []).append(item)
    with ThreadPoolExecutor(max_workers=len(agents)) as executor:
        revisions = tuple(
            executor.map(
                lambda proposal: revise(
                    agent_map[proposal.author],
                    proposal,
                    tuple(by_target.get(proposal.proposal_id, ())),
                    models.model_for(proposal.author),
                    parameterizer,
                    role_observations[proposal.author],
                    design,
                ),
                proposals,
            )
        )
    distances = tuple(
        rpcg_distance(original.graph, revision.graph)
        for original, revision in zip(proposals, revisions)
    )
    return SocietyResult(
        fragments=tuple(revision.graph for revision in revisions),
        proposals=proposals,
        critiques=critiques,
        revisions=revisions,
        trace={
            "proposal_count": len(proposals),
            "critique_count": len(critiques),
            "revision_count": len(revisions),
            "graph_distances": distances,
        },
    )


def propose(
    agent: RoleAgent,
    design: Design,
    model: StructuredModel,
    parameterizer: RelationParameterizer,
    design_observation: Mapping[str, Any],
    role_observation: Mapping[str, Any],
) -> Proposal:
    prompt = proposal_prompt(
        agent.name,
        design_observation,
        {"scope": agent.scope} | dict(role_observation),
    )
    response = model.complete_json(system=prompt.system, user=prompt.user)
    graph = _graph_from_response(
        response,
        design,
        agent.name,
        parameterizer,
    )
    return Proposal(
        proposal_id=f"proposal_{_role_key(agent.name)}",
        author=agent.name,
        graph=graph,
        rationale=_require_string(response, "rationale"),
        confidence=_require_number(response, "confidence"),
        evidence=_evidence(response),
        parent_id=None,
        resolved_critique_ids=(),
    )


def critique(
    agent: RoleAgent,
    target: Proposal,
    peers: tuple[Proposal, ...],
    model: StructuredModel,
    role_observation: Mapping[str, Any],
    design: Design,
) -> Critique:
    id_to_index = _id_to_index(design)
    prompt = critique_prompt(
        agent.name,
        {"scope": agent.scope} | dict(role_observation),
        target.author,
        _indexed_graph(target.graph, id_to_index),
        tuple(
            _indexed_graph(peer.graph, id_to_index)
            for peer in peers
            if peer.proposal_id != target.proposal_id
        ),
    )
    response = model.complete_json(system=prompt.system, user=prompt.user)
    edit = _require_mapping(response, "edit")
    target_object = response.get("target_object")
    if target_object is not None and not isinstance(target_object, str):
        raise TypeError("invalid target object")
    return Critique(
        critique_id=(
            f"critique_{_role_key(agent.name)}_to_{_role_key(target.author)}"
        ),
        critic=agent.name,
        target_proposal_id=target.proposal_id,
        severity=_require_number(response, "severity"),
        issue=_require_string(response, "issue"),
        target_object=target_object,
        evidence=_require_string(response, "evidence"),
        edit={
            "op": _require_string(edit, "op"),
            "detail": _require_string(edit, "detail"),
        },
        suggested_fix=_require_string(response, "suggested_fix"),
    )


def revise(
    agent: RoleAgent,
    proposal: Proposal,
    critiques: tuple[Critique, ...],
    model: StructuredModel,
    parameterizer: RelationParameterizer,
    role_observation: Mapping[str, Any],
    design: Design,
) -> Proposal:
    id_to_index = _id_to_index(design)
    prompt = revision_prompt(
        agent.name,
        {"scope": agent.scope} | dict(role_observation),
        _indexed_graph(proposal.graph, id_to_index),
        tuple(_critique_payload(item) for item in critiques),
    )
    response = model.complete_json(system=prompt.system, user=prompt.user)
    graph = _graph_from_response(
        response,
        design,
        agent.name,
        parameterizer,
    )
    return Proposal(
        proposal_id=f"{proposal.proposal_id}_revised",
        author=proposal.author,
        graph=graph,
        rationale=_require_string(response, "rationale"),
        confidence=_require_number(response, "confidence"),
        evidence=_evidence(response),
        parent_id=proposal.proposal_id,
        resolved_critique_ids=tuple(item.critique_id for item in critiques),
    )


def _graph_from_response(
    response: Mapping[str, Any],
    design: Design,
    role: str,
    parameterizer: RelationParameterizer,
) -> RPCG:
    index_to_id = {
        index: macro.macro_id for index, macro in enumerate(design.macros)
    }
    aliases = tuple(
        _cluster(item, index_to_id, design)
        for item in _mapping_sequence(response, "clusters")
    )
    graph = expand_aliases(
        aliases,
        design,
        support=(role,),
        provenance={"role": role},
    )
    relations = tuple(
        _relation(item, index_to_id, design, role, parameterizer)
        for item in _mapping_sequence(response, "relations")
    )
    return add_relations(graph, relations)


def _cluster(
    item: Mapping[str, Any],
    index_to_id: Mapping[int, str],
    design: Design,
) -> Cluster:
    members = tuple(
        _macro_reference(value, index_to_id)
        for value in _require_sequence(item, "members")
    )
    topology = _require_string(item, "topology")
    if topology not in TOPOLOGIES:
        raise ValueError("invalid topology")
    region = item.get("region")
    if region is not None:
        if not isinstance(region, str) or region not in design.region_map:
            raise ValueError("invalid region")
    return Cluster(
        cluster_id=_require_string(item, "id"),
        members=members,
        topology=topology,
        region=region,
        weight=_require_number(item, "weight"),
        reason="",
    )


def _relation(
    item: Mapping[str, Any],
    index_to_id: Mapping[int, str],
    design: Design,
    role: str,
    parameterizer: RelationParameterizer,
):
    relation_type = _require_string(item, "type")
    source = _macro_reference(item.get("source"), index_to_id)
    if relation_type == "anchor":
        target = item.get("target")
        if not isinstance(target, str) or target not in design.region_map:
            raise ValueError("invalid anchor target")
    else:
        target = _macro_reference(item.get("target"), index_to_id)
    parameters = dict(parameterizer.parameters(item, design))
    return make_relation(
        relation_id=_require_string(item, "id"),
        relation_type=relation_type,
        source=source,
        target=target,
        parameters=parameters,
        support=(role,),
        compatibility=1.0,
        reason=_require_string(item, "reason"),
    )


def _indexed_graph(
    graph: RPCG,
    id_to_index: Mapping[str, int],
) -> dict[str, Any]:
    return {
        "clusters": [
            {
                "id": alias.cluster_id,
                "members": [id_to_index[macro] for macro in alias.members],
                "topology": alias.topology,
                "region": alias.region,
                "weight": alias.weight,
            }
            for alias in graph.aliases
        ],
        "relations": [
            {
                "id": relation.relation_id,
                "type": relation.type,
                "source": id_to_index.get(relation.source, relation.source),
                "target": id_to_index.get(relation.target, relation.target),
                "parameters": relation.parameters,
                "reason": relation.reason,
            }
            for relation in graph.edges
        ],
    }


def _critique_payload(item: Critique) -> dict[str, Any]:
    return {
        "issue": item.issue,
        "severity": item.severity,
        "target_object": item.target_object,
        "evidence": item.evidence,
        "edit": dict(item.edit),
        "suggested_fix": item.suggested_fix,
    }


def _evidence(
    response: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        dict(item) for item in _mapping_sequence(response, "evidence")
    )


def _validate_inputs(
    agents: Mapping[str, RoleAgent],
    role_observations: Mapping[str, Mapping[str, Any]],
    critique_topology: tuple[tuple[str, str], ...],
) -> None:
    if set(role_observations) != set(agents):
        raise ValueError("role observations do not cover the role set")
    for critic, target in critique_topology:
        if critic not in agents or target not in agents or critic == target:
            raise ValueError("invalid critique topology")


def _id_to_index(design: Design) -> dict[str, int]:
    return {
        macro.macro_id: index for index, macro in enumerate(design.macros)
    }


def _macro_reference(
    value: Any,
    index_to_id: Mapping[int, str],
) -> str:
    if isinstance(value, bool):
        raise TypeError("invalid macro reference")
    if isinstance(value, int) and value in index_to_id:
        return index_to_id[value]
    raise ValueError("unknown macro reference")


def _mapping_sequence(
    payload: Mapping[str, Any],
    key: str,
) -> tuple[Mapping[str, Any], ...]:
    values = _require_sequence(payload, key)
    if any(not isinstance(value, Mapping) for value in values):
        raise TypeError(f"invalid {key}")
    return tuple(value for value in values if isinstance(value, Mapping))


def _require_mapping(
    payload: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"invalid {key}")
    return value


def _require_sequence(
    payload: Mapping[str, Any],
    key: str,
) -> Sequence[Any]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"invalid {key}")
    return value


def _require_string(
    payload: Mapping[str, Any],
    key: str,
) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise TypeError(f"invalid {key}")
    return value


def _require_number(
    payload: Mapping[str, Any],
    key: str,
) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"invalid {key}")
    return float(value)


def _role_key(role: str) -> str:
    return role.lower().replace(" ", "_")
