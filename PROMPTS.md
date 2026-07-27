# Prompt Interface

The six roles share macro, canvas, basic-connectivity fields, and the same RPCG
grammar. Each role receives an additional observation slice corresponding to
its physical responsibility. The language model returns structural relations,
not continuous coordinates.

## Shared RPCG Response

```json
{
  "role": "wirelength | congestion | timing | power | legality | solver_consistency",
  "rationale": "string",
  "confidence": 0.0,
  "clusters": [
    {
      "id": "short_name",
      "members": ["INT macro indices from design.macros"],
      "topology": "row | column | grid | ring | stack | free",
      "region": "region id | null",
      "weight": 0.0
    }
  ],
  "relations": [
    {
      "id": "short_name",
      "type": "cluster | align_x | align_y | avoid | stack | anchor",
      "source": "INT macro index",
      "target": "INT macro index or region id",
      "parameters": {
        "distance": 0.0,
        "tolerance": 0.0,
        "axis": "x | y | null",
        "gap": 0.0,
        "weight": 0.0
      },
      "reason": "string"
    }
  ],
  "evidence": [
    {
      "signal": "string",
      "scope": "string"
    }
  ]
}
```

## Propose

```text
[SYSTEM]
You are the <ROLE> agent in a macro-placement society. You decide STRUCTURE
(clusters, typed relations, topology, region) -- never coordinates.
Return only JSON.

[USER]
Emit your RPCG fragment.
{
  "you_are": "<ROLE>",
  "your_slice": "<ROLE_SLICE>",
  "design": {
    "design_id": "<DESIGN_ID>",
    "canvas": [<WIDTH>, <HEIGHT>],
    "n_macros_total": <INT>,
    "macro_fields": ["idx", "w", "h", "degree", "crit"],
    "macros": [[<idx>, <w>, <h>, <degree>, <crit>], ...],
    "affinity_fields": ["src_idx", "dst_idx", "weight", "crit"],
    "affinity": [[<src>, <dst>, <weight>, <crit>], ...],
    "regions": ["NW", "N", "NE", "W", "C", "E", "SW", "S", "SE"],
    "region_congestion": {"NW": <FLOAT>, ..., "SE": <FLOAT>}
  },
  "principles": ["<ROLE-RELEVANT PHYSICAL PRINCIPLE>", ...],
  "schema": "<RPCG_SCHEMA>",
  "rules": "Return ONLY JSON. Emit an RPCG with clusters and typed relations.
            Emit NO x/y coordinates. Reference every macro by its INTEGER idx
            from design.macros. Cover your slice; other roles cover
            complementary objectives."
}
```

## Critique

```text
[SYSTEM]
You are a strict EDA structural reviewer. Critique the target RPCG from your
objective USING the peer fragments as evidence. Return only JSON; severity 0
if there is no physical issue.

[USER]
{
  "you_are": "<ROLE>",
  "your_slice": "<ROLE_SLICE>",
  "target_author": "<TARGET_ROLE>",
  "target_rpcg": "<INDEXED_RPCG>",
  "peer_fragments": ["<INDEXED_RPCG>", "..."],
  "principles": ["<ROLE-RELEVANT PHYSICAL PRINCIPLE>", "..."],
  "schema": {
    "severity": 0.0,
    "issue": "string",
    "target_object": "cluster id | relation id | null",
    "evidence": "string",
    "edit": {
      "op": "drop | retype | add | reweight | move_region",
      "detail": "string"
    },
    "suggested_fix": "string"
  }
}
```

## Revise

```text
[SYSTEM]
You revise your RPCG fragment after peer critiques. Return only JSON;
make real edits where valid.

[USER]
{
  "you_are": "<ROLE>",
  "your_slice": "<ROLE_SLICE>",
  "original_rpcg": "<INDEXED_RPCG>",
  "critiques": [
    {
      "issue": "string",
      "severity": 0.0,
      "target_object": "cluster id | relation id | null",
      "evidence": "string",
      "edit": {"op": "string", "detail": "string"},
      "suggested_fix": "string"
    }
  ],
  "principles": ["<ROLE-RELEVANT PHYSICAL PRINCIPLE>", "..."],
  "schema": "<RPCG_SCHEMA>",
  "rules": "Return ONLY one JSON RPCG. Address each valid critique by changing
            the relevant cluster or relation. If a critique is not supported
            by the shared evidence, retain the structure and record the reason
            in rationale."
}
```

## Role Scopes

| Role | Observation slice and structural response |
| --- | --- |
| Wirelength | Connectivity, macro affinity, and fixed endpoint locations; cluster, alignment, and region-anchor relations. |
| Congestion | Regional demand, macro area, and channel pressure; avoid, region-anchor, and stack revisions. |
| Timing | Macro criticality, critical endpoints, and slack risk; cluster, region-anchor, and avoid revisions. |
| Power | Fanout, connectivity, and buffering pressure; cluster, region-anchor, and avoid preferences. |
| Legality | Macro dimensions, blockages, boundaries, and region capacity; drop, reweight, or region revisions. |
| Solver Consistency | Typed relations and CQA assumptions; type correction, parameter repair, and conflict removal. |

