# MacroMind Interface

## Prepared Design

`Design` is the boundary between the data pipeline and MacroMind. The caller
provides:

- die bounds and oriented macro dimensions;
- movable macro identifiers and fixed endpoint coordinates;
- weighted nets and prepared macro-affinity records;
- blockages and any explicit region rectangles;
- placement-grid pitches and a positive reference HPWL;
- caller-owned metadata.

MacroMind validates identifiers, endpoint references, and geometric bounds. It
does not derive criticality, affinity, regional demand, endpoint placement,
normalization constants, or design classes.

## Model Observation

`MacroMind.run` receives a shared design observation and one role-specific
observation for each of the six paper roles. These mappings are inserted into
the published Prompt templates without data-dependent feature generation
inside the package.

`StructuredModel.complete_json` is the provider-neutral model boundary:

```python
complete_json(*, system: str, user: str) -> Mapping[str, Any]
```

Authentication, model selection, transport, retries, and decoding settings
belong to the adapter.

The public launcher in `scripts/run_macromind.sh` binds this boundary to a
chat-completions-compatible JSON API. It assigns one backend to every role by
default and accepts role-specific model, endpoint, and key overrides. The
selected backend is reused for that role's propose, critique, and revise calls.

## Relation Parameters

The Prompt returns relation type, endpoints, and physical attributes.
`RelationParameterizer.parameters` converts one structured relation into the
complete parameter map consumed by RPCG and CQA:

```python
parameters(
    relation: Mapping[str, Any],
    design: Design,
) -> Mapping[str, float | str]
```

The returned map must include a positive `scale` and a `weight`. Relation-type
specific fields follow the grammar in [PROMPTS.md](PROMPTS.md).

## Protocol

`run_society` executes the propose, cross-review, and revise stages. The caller
supplies the ordered critique topology. Roles share one model adapter by
default, or receive independent adapters through `RoleModelRouter`; each still
differs through its role instruction and observation slice. Invalid structured
responses raise an error rather than falling back to a hidden local policy.

## RPCG

`RPCG` contains macro and region nodes, cluster aliases, typed relations, and
provenance. Its formal relation types are:

```text
cluster, align_x, align_y, avoid, stack, anchor
```

The first five connect macro pairs. `anchor` connects a macro to a region.
Cluster aliases expand through the sparse templates implemented in `rpcg.py`.
`merge_graph` checks endpoint signatures, incompatible labels, unique active
anchors, capacity, and the occupancy certificate before accepting an
increment.

`AggregationRule` supplies one deterministic aggregation policy. A
`MacroMindConfig` contains an ordered family of these rules; the package does
not create or tune that family.

## CQA

`realize` implements the paper's two-stage deterministic executor:

1. assemble and solve the local quadratic soft objective using full-netlist
   wirelength and RPCG relation terms;
2. project through the occupancy certificate and verify non-overlap, boundary,
   and blockage constraints.

`CQAConfig` is mandatory. The integration supplies the density target,
iteration limits, proximal coefficient, and numerical tolerance.

## Selection

`selector_key` implements the paper's routing-free lexicographic key:

```text
structural span,
negative structural prior,
normalized full-netlist HPWL,
negative occupancy-certificate margin,
graph identifier
```

Only legal candidates enter this selector. The package does not invoke routing
or consume post-route metrics.
