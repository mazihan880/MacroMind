from __future__ import annotations

from .model import Placement
from .rpcg import (
    RPCG,
    rpcg_graph_hash,
    structural_prior,
    structural_span_bucket,
)


def selector_key(
    graph: RPCG,
    placement: Placement,
) -> tuple[int, float, float, float, str]:
    span = int(
        graph.provenance.get(
            "structural_span_bucket",
            structural_span_bucket(graph),
        )
    )
    prior = float(
        graph.provenance.get(
            "structural_prior",
            structural_prior(graph),
        )
    )
    return (
        span,
        -prior,
        placement.normalized_hpwl,
        -placement.certificate_margin,
        rpcg_graph_hash(graph),
    )
