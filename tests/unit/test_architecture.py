"""Static checks for the Clean Architecture dependency rule.

The domain and application packages are parsed with ``ast`` so these tests do
not require the optional GUI/rendering stack to be installed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "neuroview"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def package_files(package: str) -> list[Path]:
    return sorted((SRC / package).rglob("*.py"))


FORBIDDEN_IN_DOMAIN = {
    "nibabel",
    "dipy",
    "scipy",
    "PySide6",
    "pyvista",
    "pyvistaqt",
    "vtk",
    "neuroview.application",
    "neuroview.infrastructure",
    "neuroview.presentation",
}
FORBIDDEN_IN_APPLICATION = {
    "nibabel",
    "dipy",
    "PySide6",
    "pyvista",
    "pyvistaqt",
    "vtk",
    "neuroview.infrastructure",
    "neuroview.presentation",
}
FORBIDDEN_IN_SHARED = {
    "neuroview.domain",
    "neuroview.application",
    "neuroview.infrastructure",
    "neuroview.presentation",
}


@pytest.mark.parametrize(
    ("package", "forbidden"),
    [
        ("domain", FORBIDDEN_IN_DOMAIN),
        ("application", FORBIDDEN_IN_APPLICATION),
        ("shared", FORBIDDEN_IN_SHARED),
    ],
)
def test_layer_imports_respect_dependency_rule(package: str, forbidden: set[str]) -> None:
    violations: list[str] = []
    for path in package_files(package):
        for module in imported_modules(path):
            for banned in forbidden:
                if module == banned or module.startswith(f"{banned}."):
                    violations.append(f"{path.relative_to(SRC)} imports {module}")
    assert violations == []


def test_domain_does_not_import_concrete_readers() -> None:
    for path in package_files("domain"):
        for module in imported_modules(path):
            assert not module.startswith("neuroview.infrastructure"), path
