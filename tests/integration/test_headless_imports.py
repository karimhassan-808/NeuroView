"""Subprocess tests proving core CLI and demo start-up do not need rendering deps."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

_BLOCKED_DEPENDENCIES = ("pyvista", "pyvistaqt", "vtk", "PySide6", "slippery")


def _blocked_script() -> str:
    blocked = repr(_BLOCKED_DEPENDENCIES)
    return f"""
import sys

_BLOCKED = set({blocked})


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _BLOCKED:
            raise ImportError(f"optional dependency blocked for test: {{fullname}}")
        return None


sys.meta_path.insert(0, _Blocker())
"""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC_DIR) if not existing else os.pathsep.join([str(SRC_DIR), existing])
    return env


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_env(),
        cwd=REPO_ROOT,
        timeout=120,
    )


def test_cli_inspect_works_when_rendering_imports_are_blocked(
    nifti_writer,
    trk_writer,
) -> None:
    volume_path = nifti_writer("T1.nii.gz")
    trk_path = trk_writer("tracts.trk")
    script = (
        _blocked_script()
        + """
from neuroview.main import main

rc = main(["inspect", sys.argv[1], "--trk", sys.argv[2], "--json"])
loaded = sorted(
    name for name in sys.modules if name.split(".")[0] in _BLOCKED
)
if loaded:
    print("BLOCKED_MODULES_LOADED:" + ",".join(loaded), file=sys.stderr)
    raise SystemExit(3)
raise SystemExit(rc)
"""
    )
    result = _run(script, str(volume_path), str(trk_path))
    assert result.returncode == 0, result.stderr
    assert "BLOCKED_MODULES_LOADED" not in result.stderr
    assert '"verdict": "compatible"' in result.stdout


def test_demo_gives_actionable_error_when_rendering_dependencies_are_missing(
    nifti_writer,
) -> None:
    volume_path = nifti_writer("T1.nii.gz")
    script = (
        _blocked_script()
        + """
from neuroview.render_demo import main

rc = main([sys.argv[1], "--off-screen"])
loaded = sorted(
    name for name in sys.modules if name.split(".")[0] in _BLOCKED
)
if loaded:
    print("BLOCKED_MODULES_LOADED:" + ",".join(loaded), file=sys.stderr)
    raise SystemExit(3)
raise SystemExit(rc)
"""
    )
    result = _run(script, str(volume_path))
    assert result.returncode == 2, result.stderr
    assert "error: rendering dependencies are not installed" in result.stderr
    assert ".[gui]" in result.stderr
    assert "BLOCKED_MODULES_LOADED" not in result.stderr
