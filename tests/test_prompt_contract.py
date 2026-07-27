import json

from macromind import (
    EDGE_TYPES,
    ROLE_NAMES,
    proposal_prompt,
    rpcg_schema,
)


def test_paper_roles_are_exposed() -> None:
    assert ROLE_NAMES == (
        "Wirelength",
        "Congestion",
        "Timing",
        "Power",
        "Legality",
        "Solver Consistency",
    )


def test_paper_edge_types_are_exposed() -> None:
    assert EDGE_TYPES == (
        "cluster",
        "align_x",
        "align_y",
        "avoid",
        "stack",
        "anchor",
    )


def test_proposal_prompt_is_structured() -> None:
    prompt = proposal_prompt("Wirelength", {}, {})
    payload = json.loads(prompt.user.split("\n", 1)[1])
    assert payload["you_are"] == "wirelength"
    assert payload["schema"] == rpcg_schema()
    assert "never coordinates" in prompt.system

