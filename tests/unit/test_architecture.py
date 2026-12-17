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


def all_source_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


GRAPHICS_STACK = {
    "pyvista",
    "pyvistaqt",
    "vtk",
    "PySide6",
}
FORBIDDEN_IN_ENTRYPOINTS = GRAPHICS_STACK | {
    "neuroview.infrastructure.rendering",
    "neuroview.render_demo",
}


def _imports_any(modules: set[str], banned: set[str]) -> list[str]:
    return [
        module
        for module in sorted(modules)
        if any(module == name or module.startswith(f"{name}.") for name in banned)
    ]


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


@pytest.mark.parametrize(
    "relative_path",
    [
        "main.py",
    ],
)
def test_cli_entry_point_does_not_import_rendering_or_gui_stack(relative_path: str) -> None:
    violations = _imports_any(imported_modules(SRC / relative_path), FORBIDDEN_IN_ENTRYPOINTS)
    assert violations == []


def test_readers_do_not_import_rendering_or_gui_stack() -> None:
    violations: list[str] = []
    for path in package_files("infrastructure/readers"):
        for module in _imports_any(imported_modules(path), FORBIDDEN_IN_ENTRYPOINTS):
            violations.append(f"{path.relative_to(SRC)} imports {module}")
    assert violations == []


def test_only_rendering_infrastructure_imports_graphics_stack() -> None:
    rendering_root = SRC / "infrastructure" / "rendering"
    violations: list[str] = []
    for path in all_source_files():
        modules = _imports_any(imported_modules(path), GRAPHICS_STACK)
        if not modules:
            continue
        if not path.is_relative_to(rendering_root):
            violations.append(f"{path.relative_to(SRC)} imports {', '.join(modules)}")
    assert violations == []


def test_demo_module_imports_rendering_lazily() -> None:
    """``neuroview.render_demo`` must parse/run headless until run_demo executes."""
    path = SRC / "render_demo.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module)
    violations = _imports_any(
        top_level,
        GRAPHICS_STACK | {"neuroview.infrastructure.rendering"},
    )
    assert violations == []
