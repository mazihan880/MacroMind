import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .prompts import ROLE_NAMES


class StructuredModel(Protocol):
    def complete_json(
        self,
        *,
        system: str,
        user: str,
    ) -> Mapping[str, Any]: ...


class JSONTransport(Protocol):
    def __call__(
        self,
        *,
        endpoint: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]: ...


class ChatCompletionsModel:
    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        headers: Mapping[str, str] | None = None,
        transport: JSONTransport | None = None,
    ) -> None:
        if not endpoint or not model:
            raise ValueError("endpoint and model are required")
        if timeout <= 0.0:
            raise ValueError("timeout must be positive")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.headers = dict(headers or {})
        self.transport = transport or _post_json

    def complete_json(
        self,
        *,
        system: str,
        user: str,
    ) -> Mapping[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = dict(self.headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = self.transport(
            endpoint=self.endpoint,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
        choices = response.get("choices")
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
            or not isinstance(choices[0], Mapping)
        ):
            raise ValueError("invalid chat-completions response")
        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            raise ValueError("invalid chat-completions message")
        content = message.get("content")
        if isinstance(content, Mapping):
            return dict(content)
        if not isinstance(content, str):
            raise ValueError("chat-completions content is not JSON")
        parsed = json.loads(content)
        if not isinstance(parsed, Mapping):
            raise ValueError("chat-completions content is not an object")
        return dict(parsed)


class RoleModelRouter:
    def __init__(self, models: Mapping[str, StructuredModel]) -> None:
        expected = set(ROLE_NAMES)
        provided = set(models)
        if provided != expected:
            missing = ", ".join(sorted(expected - provided))
            extra = ", ".join(sorted(provided - expected))
            raise ValueError(
                f"invalid role model map; missing=[{missing}] extra=[{extra}]"
            )
        self._models = dict(models)

    @classmethod
    def shared(cls, model: StructuredModel) -> "RoleModelRouter":
        return cls({role: model for role in ROLE_NAMES})

    @classmethod
    def with_overrides(
        cls,
        model: StructuredModel,
        overrides: Mapping[str, StructuredModel],
    ) -> "RoleModelRouter":
        unknown = set(overrides) - set(ROLE_NAMES)
        if unknown:
            raise ValueError(f"unknown model roles: {sorted(unknown)}")
        return cls(
            {role: overrides.get(role, model) for role in ROLE_NAMES}
        )

    def model_for(self, role: str) -> StructuredModel:
        try:
            return self._models[role]
        except KeyError as error:
            raise ValueError(f"unknown role: {role}") from error


def _post_json(
    *,
    endpoint: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> Mapping[str, Any]:
    request_headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    request_headers.update(headers)
    request = Request(
        endpoint,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers=request_headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            parsed = json.loads(response.read().decode())
    except HTTPError as error:
        raise RuntimeError(
            f"model API returned HTTP {error.code}"
        ) from error
    except URLError as error:
        raise RuntimeError("model API request failed") from error
    if not isinstance(parsed, Mapping):
        raise ValueError("model API response is not an object")
    return dict(parsed)
