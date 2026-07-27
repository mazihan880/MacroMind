import argparse
import importlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import ChatCompletionsModel, RoleModelRouter
from .model import Design
from .pipeline import MacroMind, MacroMindConfig
from .prompts import ROLE_NAMES
from .society import RelationParameterizer


@dataclass(frozen=True)
class IntegrationBundle:
    design: Design
    design_observation: Mapping[str, Any]
    role_observations: Mapping[str, Mapping[str, Any]]
    parameterizer: RelationParameterizer
    config: MacroMindConfig


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    endpoint = arguments.endpoint or os.getenv("MACROMIND_API_ENDPOINT")
    model_name = arguments.model or os.getenv("MACROMIND_MODEL")
    if not endpoint:
        parser.error(
            "set --endpoint or MACROMIND_API_ENDPOINT"
        )
    if not model_name:
        parser.error("set --model or MACROMIND_MODEL")
    role_models = _role_values(
        arguments.role_model,
        "--role-model",
        parser,
    )
    role_endpoints = _role_values(
        arguments.role_endpoint,
        "--role-endpoint",
        parser,
    )
    role_key_envs = _role_values(
        arguments.role_key_env,
        "--role-key-env",
        parser,
    )
    shared = ChatCompletionsModel(
        endpoint=endpoint,
        model=model_name,
        api_key=os.getenv(arguments.api_key_env),
        timeout=arguments.timeout,
    )
    overrides = {
        role: ChatCompletionsModel(
            endpoint=role_endpoints.get(role, endpoint),
            model=role_models.get(role, model_name),
            api_key=os.getenv(
                role_key_envs.get(role, arguments.api_key_env)
            ),
            timeout=arguments.timeout,
        )
        for role in set(role_models) | set(role_endpoints) | set(role_key_envs)
    }
    models = RoleModelRouter.with_overrides(shared, overrides)
    factory = _integration_factory(arguments.integration)
    bundle = factory()
    if not isinstance(bundle, IntegrationBundle):
        raise TypeError(
            "integration factory must return IntegrationBundle"
        )
    engine = MacroMind(
        model=models,
        parameterizer=bundle.parameterizer,
        config=bundle.config,
    )
    result = engine.run(
        bundle.design,
        bundle.design_observation,
        bundle.role_observations,
    )
    serialized = json.dumps(
        result.to_dict(),
        indent=2,
        sort_keys=True,
    )
    if arguments.output == "-":
        sys.stdout.write(serialized + "\n")
    else:
        Path(arguments.output).write_text(
            serialized + "\n",
            encoding="utf-8",
        )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="macromind-llm")
    parser.add_argument(
        "--integration",
        required=True,
        metavar="MODULE:FACTORY",
    )
    parser.add_argument("--endpoint")
    parser.add_argument("--model")
    parser.add_argument(
        "--api-key-env",
        default="MACROMIND_API_KEY",
    )
    parser.add_argument(
        "--role-model",
        action="append",
        default=[],
        metavar="ROLE=MODEL",
    )
    parser.add_argument(
        "--role-endpoint",
        action="append",
        default=[],
        metavar="ROLE=URL",
    )
    parser.add_argument(
        "--role-key-env",
        action="append",
        default=[],
        metavar="ROLE=ENV",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", default="-")
    return parser


def _role_values(
    values: Sequence[str],
    option: str,
    parser: argparse.ArgumentParser,
) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        key, separator, active = value.partition("=")
        if not separator or not active:
            parser.error(f"{option} expects ROLE=VALUE")
        role = _role_name(key)
        if role is None:
            parser.error(f"unknown role in {option}: {key}")
        if role in parsed:
            parser.error(f"duplicate role in {option}: {key}")
        parsed[role] = active
    return parsed


def _role_name(value: str) -> str | None:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    for role in ROLE_NAMES:
        candidate = role.lower().replace(" ", "_")
        if normalized == candidate:
            return role
    return None


def _integration_factory(
    specification: str,
) -> Callable[[], IntegrationBundle]:
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(
            "integration must use MODULE:FACTORY"
        )
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise TypeError("integration factory is not callable")
    return factory
