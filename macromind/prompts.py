import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

ROLE_NAMES = (
    "Wirelength",
    "Congestion",
    "Timing",
    "Power",
    "Legality",
    "Solver Consistency",
)

ROLE_SCOPES = {
    "Wirelength": (
        "Connectivity, macro affinity, and fixed endpoint locations; "
        "cluster, alignment, and region-anchor relations."
    ),
    "Congestion": (
        "Regional demand, macro area, and channel pressure; "
        "avoid, region-anchor, and stack revisions."
    ),
    "Timing": (
        "Macro criticality, critical endpoints, and slack risk; "
        "cluster, region-anchor, and avoid revisions."
    ),
    "Power": (
        "Fanout, connectivity, and buffering pressure; "
        "cluster, region-anchor, and avoid preferences."
    ),
    "Legality": (
        "Macro dimensions, blockages, boundaries, and region capacity; "
        "drop, reweight, or region revisions."
    ),
    "Solver Consistency": (
        "Typed relations and CQA assumptions; "
        "type correction, parameter repair, and conflict removal."
    ),
}

ROLE_PRINCIPLES = {
    "Wirelength": (
        "Infer sparse locality and alignment relations from connectivity "
        "and fixed endpoints."
    ),
    "Congestion": (
        "Identify density conflicts, routing pressure, and structural "
        "separations that preserve channels."
    ),
    "Timing": (
        "Prioritize relations among critical endpoints while respecting "
        "regional capacity."
    ),
    "Power": (
        "Use fanout, connectivity, and buffering pressure to propose "
        "power-aware structure."
    ),
    "Legality": (
        "Check region capacity, macro dimensions, blockages, and constructive "
        "geometric feasibility."
    ),
    "Solver Consistency": (
        "Check that typed relations are compatible with deterministic "
        "physical realization."
    ),
}


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


def rpcg_schema() -> dict[str, Any]:
    return {
        "role": (
            "wirelength | congestion | timing | power | legality | "
            "solver_consistency"
        ),
        "rationale": "string",
        "confidence": "number",
        "clusters": [
            {
                "id": "short_name",
                "members": ["integer macro index"],
                "topology": "row | column | grid | ring | stack | free",
                "region": "region id | null",
                "weight": "number",
            }
        ],
        "relations": [
            {
                "id": "short_name",
                "type": (
                    "cluster | align_x | align_y | avoid | stack | anchor"
                ),
                "source": "integer macro index",
                "target": "integer macro index | region id",
                "parameters": {
                    "distance": "number",
                    "tolerance": "number",
                    "axis": "x | y | null",
                    "gap": "number",
                    "weight": "number",
                },
                "reason": "string",
            }
        ],
        "evidence": [{"signal": "string", "scope": "string"}],
    }


def critique_schema() -> dict[str, Any]:
    return {
        "severity": "number",
        "issue": "string",
        "target_object": "cluster id | relation id | null",
        "evidence": "string",
        "edit": {
            "op": "drop | retype | add | reweight | move_region",
            "detail": "string",
        },
        "suggested_fix": "string",
    }


def proposal_prompt(
    role: str,
    design: Mapping[str, Any],
    role_slice: Mapping[str, Any],
) -> Prompt:
    payload = {
        "you_are": _role_key(role),
        "your_slice": dict(role_slice),
        "design": dict(design),
        "principles": [ROLE_PRINCIPLES[role]],
        "schema": rpcg_schema(),
        "rules": (
            "Return ONLY JSON. Emit an RPCG with clusters and typed relations. "
            "Emit NO x/y coordinates. Reference every macro by its INTEGER idx "
            "from design.macros. Cover your slice; other roles cover "
            "complementary objectives."
        ),
    }
    return Prompt(
        system=(
            f"You are the {_role_key(role)} agent in a macro-placement society. "
            "You decide STRUCTURE (clusters, typed relations, topology, region) "
            "-- never coordinates. Return only JSON."
        ),
        user="Emit your RPCG fragment.\n" + _encode(payload),
    )


def critique_prompt(
    role: str,
    role_slice: Mapping[str, Any],
    target_author: str,
    target_rpcg: Mapping[str, Any],
    peer_fragments: Sequence[Mapping[str, Any]],
) -> Prompt:
    payload = {
        "you_are": _role_key(role),
        "your_slice": dict(role_slice),
        "target_author": _role_key(target_author),
        "target_rpcg": dict(target_rpcg),
        "peer_fragments": [dict(fragment) for fragment in peer_fragments],
        "principles": [ROLE_PRINCIPLES[role]],
        "schema": critique_schema(),
    }
    return Prompt(
        system=(
            "You are a strict EDA structural reviewer. Critique the target RPCG "
            "from your objective USING the peer fragments as evidence. Return "
            "only JSON; severity 0 if there is no physical issue."
        ),
        user=_encode(payload),
    )


def revision_prompt(
    role: str,
    role_slice: Mapping[str, Any],
    original_rpcg: Mapping[str, Any],
    critiques: Sequence[Mapping[str, Any]],
) -> Prompt:
    payload = {
        "you_are": _role_key(role),
        "your_slice": dict(role_slice),
        "original_rpcg": dict(original_rpcg),
        "critiques": [dict(critique) for critique in critiques],
        "principles": [ROLE_PRINCIPLES[role]],
        "schema": rpcg_schema(),
        "rules": (
            "Return ONLY one JSON RPCG. Address each valid critique by changing "
            "the relevant cluster or relation. If a critique is not supported "
            "by the shared evidence, retain the structure and record the reason "
            "in rationale."
        ),
    }
    return Prompt(
        system=(
            "You revise your RPCG fragment after peer critiques. Return only "
            "JSON; make real edits where valid."
        ),
        user=_encode(payload),
    )


def _encode(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def _role_key(role: str) -> str:
    return role.lower().replace(" ", "_")
