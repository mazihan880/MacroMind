from inspect import Parameter, signature
from pathlib import Path

from macromind import AggregationRule, CQAConfig, MacroMindConfig


def test_method_configuration_has_no_defaults() -> None:
    for contract in (AggregationRule, CQAConfig, MacroMindConfig):
        parameters = signature(contract).parameters.values()
        assert all(
            parameter.default is Parameter.empty for parameter in parameters
        )


def test_release_runtime_surface() -> None:
    package = Path(__file__).parents[1] / "macromind"
    assert not (package / "__main__.py").exists()
    assert not (package / "cli.py").exists()
    scripts = Path(__file__).parents[1] / "scripts"
    assert (scripts / "run_macromind.sh").exists()


def test_release_contains_no_example_dataset() -> None:
    root = Path(__file__).parents[1]
    assert not (root / "examples").exists()
    assert not (root / "data").exists()
    assert not (root / "configs").exists()
