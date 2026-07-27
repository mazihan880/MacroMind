from dataclasses import dataclass
from typing import Any, Mapping

from .cqa import CQAConfig, realize
from .llm import RoleModelRouter, StructuredModel
from .model import Design, Placement
from .rpcg import (
    AggregationRule,
    ConsensusResolver,
    IntegratorAgent,
    MergeResult,
    RPCG,
    initial_rpcg,
    merge_graph,
    rpcg_distance,
)
from .selector import selector_key
from .society import (
    RelationParameterizer,
    SocietyResult,
    run_society,
)


@dataclass(frozen=True)
class MacroMindConfig:
    critique_topology: tuple[tuple[str, str], ...]
    aggregation_rules: tuple[AggregationRule, ...]
    cqa: CQAConfig

    def __post_init__(self) -> None:
        if not self.aggregation_rules:
            raise ValueError("empty aggregation family")


@dataclass(frozen=True)
class Candidate:
    graph: RPCG
    placement: Placement
    rank_key: tuple[int, float, float, float, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict(),
            "placement": self.placement.to_dict(),
            "rank_key": list(self.rank_key),
        }


@dataclass(frozen=True)
class MacroMindResult:
    design_id: str
    success: bool
    graph: RPCG | None
    placement: Placement | None
    candidates: tuple[Candidate, ...]
    selected_rule: str
    consensus_distance: float
    trace: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "success": self.success,
            "graph": self.graph.to_dict() if self.graph is not None else None,
            "placement": (
                self.placement.to_dict() if self.placement is not None else None
            ),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selected_rule": self.selected_rule,
            "consensus_distance": self.consensus_distance,
            "trace": dict(self.trace),
        }


class MacroMind:
    def __init__(
        self,
        model: StructuredModel | RoleModelRouter,
        parameterizer: RelationParameterizer,
        config: MacroMindConfig,
    ) -> None:
        self.models = (
            model
            if isinstance(model, RoleModelRouter)
            else RoleModelRouter.shared(model)
        )
        self.parameterizer = parameterizer
        self.config = config

    def run(
        self,
        design: Design,
        design_observation: Mapping[str, Any],
        role_observations: Mapping[str, Mapping[str, Any]],
    ) -> MacroMindResult:
        society = run_society(
            design=design,
            models=self.models,
            parameterizer=self.parameterizer,
            design_observation=design_observation,
            role_observations=role_observations,
            critique_topology=self.config.critique_topology,
        )
        consensus = ConsensusResolver().merge(list(society.fragments))
        increments = IntegratorAgent().variants(
            consensus,
            design,
            self.config.aggregation_rules,
        )
        base = initial_rpcg(design)
        candidates: list[Candidate] = []
        for increment in increments:
            graph = merge_graph(
                base,
                increment,
                design,
                self.config.cqa.density_target,
            )
            if graph is None:
                continue
            placement = realize(graph, design, self.config.cqa)
            if placement is None or not self._admissible(placement):
                continue
            candidates.append(
                Candidate(
                    graph=graph,
                    placement=placement,
                    rank_key=selector_key(graph, placement),
                )
            )
        trace = self._trace(society, consensus, increments, candidates)
        if not candidates:
            return MacroMindResult(
                design_id=design.design_id,
                success=False,
                graph=None,
                placement=None,
                candidates=(),
                selected_rule="",
                consensus_distance=0.0,
                trace=trace,
            )
        selected = min(candidates, key=lambda candidate: candidate.rank_key)
        distance = min(
            (
                rpcg_distance(selected.graph, fragment)
                for fragment in society.fragments
            ),
            default=0.0,
        )
        return MacroMindResult(
            design_id=design.design_id,
            success=True,
            graph=selected.graph,
            placement=selected.placement,
            candidates=tuple(candidates),
            selected_rule=str(
                selected.graph.provenance.get("aggregation_rule", "")
            ),
            consensus_distance=distance,
            trace=trace,
        )

    @staticmethod
    def _admissible(placement: Placement) -> bool:
        return (
            placement.legal
            and placement.certificate_valid
            and placement.illegal_count == 0
        )

    @staticmethod
    def _trace(
        society: SocietyResult,
        merge: MergeResult,
        increments: list[RPCG],
        candidates: list[Candidate],
    ) -> dict[str, Any]:
        return {
            "society": dict(society.trace),
            "proposals": [
                {
                    "proposal_id": proposal.proposal_id,
                    "role": proposal.author,
                    "cluster_alias_count": len(proposal.graph.aliases),
                    "formal_edge_count": len(proposal.graph.edges),
                }
                for proposal in society.proposals
            ],
            "critiques": [
                {
                    "critique_id": critique.critique_id,
                    "critic": critique.critic,
                    "target_proposal_id": critique.target_proposal_id,
                    "severity": critique.severity,
                    "issue": critique.issue,
                    "suggested_fix": critique.suggested_fix,
                }
                for critique in society.critiques
            ],
            "revisions": [
                {
                    "proposal_id": revision.proposal_id,
                    "role": revision.author,
                    "resolved_critique_ids": list(
                        revision.resolved_critique_ids
                    ),
                    "cluster_alias_count": len(revision.graph.aliases),
                    "formal_edge_count": len(revision.graph.edges),
                }
                for revision in society.revisions
            ],
            "aggregation": {
                "voter_count": merge.voter_count,
                "contested_relation_count": merge.contested_relation_count,
                "increment_count": len(increments),
                "feasible_candidate_count": len(candidates),
            },
        }
