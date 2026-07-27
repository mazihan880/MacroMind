import json

from macromind import (
    ChatCompletionsModel,
    ROLE_NAMES,
    RoleModelRouter,
)


class StubModel:
    def __init__(self, name: str) -> None:
        self.name = name

    def complete_json(self, *, system: str, user: str):
        return {"system": system, "user": user, "model": self.name}


def test_shared_role_model_router() -> None:
    shared = StubModel("shared")
    router = RoleModelRouter.shared(shared)
    assert all(router.model_for(role) is shared for role in ROLE_NAMES)


def test_role_model_overrides() -> None:
    shared = StubModel("shared")
    timing = StubModel("timing")
    router = RoleModelRouter.with_overrides(
        shared,
        {"Timing": timing},
    )
    assert router.model_for("Timing") is timing
    assert router.model_for("Wirelength") is shared


def test_six_independent_role_models() -> None:
    models = {role: StubModel(role) for role in ROLE_NAMES}
    router = RoleModelRouter(models)
    assert tuple(
        router.model_for(role).name for role in ROLE_NAMES
    ) == ROLE_NAMES


def test_chat_completions_adapter() -> None:
    captured = {}

    def transport(**request):
        captured.update(request)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"accepted": True})
                    }
                }
            ]
        }

    model = ChatCompletionsModel(
        endpoint="test-endpoint",
        model="test-model",
        api_key="test-key",
        transport=transport,
    )
    result = model.complete_json(system="system", user="user")
    assert result == {"accepted": True}
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    assert captured["headers"]["Authorization"] == "Bearer test-key"
