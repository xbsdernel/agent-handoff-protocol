"""Clean-install import smoke tests (R-01).

Every shipped module must import without optional hardware-specific packages
being installed. Optional integrations (for example ``pynvml``) must guard
their imports internally instead of relying on the test suite to skip them.
"""

from __future__ import annotations

import importlib
import pkgutil
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_PACKAGES = ("ahp", "engine", "telemetry", "harness", "bench")


def _discover_modules() -> list[str]:
    modules: list[str] = []
    for package_name in SHIPPED_PACKAGES:
        package = importlib.import_module(package_name)
        modules.append(package_name)
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{package_name}."):
            modules.append(info.name)
    return sorted(set(modules))


@pytest.mark.parametrize("module_name", _discover_modules())
def test_every_module_imports(module_name: str) -> None:
    """Importing a shipped module must never raise ``ImportError``."""

    module = importlib.import_module(module_name)
    assert module is not None
    assert module.__name__ == module_name


def _project_config() -> dict:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_runtime_dependencies_are_declared() -> None:
    """Third-party runtime imports must be declared, test tooling must not be."""

    project = _project_config()["project"]
    runtime = {requirement.split(">=")[0].split("==")[0] for requirement in project["dependencies"]}
    dev = {
        requirement.split(">=")[0].split("==")[0]
        for requirement in _project_config()["dependency-groups"]["dev"]
    }
    gpu = {
        requirement.split(">=")[0].split("==")[0]
        for requirement in project.get("optional-dependencies", {}).get("gpu", [])
    }

    assert "pyarrow" in runtime, "telemetry/duckdb_pipeline.py imports pyarrow at runtime"
    assert "hypothesis" in dev, "Hypothesis is test tooling and belongs in the dev group"
    assert "pynvml" in gpu, "pynvml must be available through the optional gpu extra"
    assert "pytest" not in runtime, "pytest is test tooling, not a runtime dependency"
    assert "pytest-asyncio" not in runtime, (
        "pytest-asyncio is test tooling, not a runtime dependency"
    )
