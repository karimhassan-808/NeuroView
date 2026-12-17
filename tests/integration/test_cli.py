"""CLI smoke and behaviour tests (headless, no Qt import)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroview import __version__
from neuroview.main import main
from neuroview.shared.logging import reset_logging


@pytest.fixture(autouse=True)
def isolated_app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NEUROVIEW_DATA_DIR", str(tmp_path / "appdata"))
    yield
    reset_logging()


def test_no_command_prints_help(capsys) -> None:
    assert main([]) == 0
    assert "usage: neuroview" in capsys.readouterr().out


def test_version_flag(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_inspect_volume_text(nifti_writer, capsys) -> None:
    path = nifti_writer("T1.nii.gz")
    assert main(["inspect", str(path)]) == 0
    captured = capsys.readouterr()
    output = captured.out
    assert "Volume: T1.nii.gz" in output
    assert "Shape: 4 x 5 x 6" in output
    assert "Orientation: RAS" in output
    assert "Voxel spacing: 2.000 x 2.000 x 2.000 mm" in output
    assert "Intensity range: 0.000 .. 119.000" in output
    assert "Description:" not in output
    assert captured.err == ""


def test_inspect_volume_and_tractogram_json(nifti_writer, trk_writer, capsys) -> None:
    volume_path = nifti_writer("T1.nii.gz")
    trk_path = trk_writer("WholeBrain.trk")
    assert main(["inspect", str(volume_path), "--trk", str(trk_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["volume"]["shape"] == [4, 5, 6]
    assert payload["volume"]["orientation"] == "RAS"
    assert payload["tractogram"]["streamline_count"] == 2
    assert payload["tractogram"]["has_reference"] is True
    assert payload["alignment"]["verdict"] == "compatible"
    assert payload["alignment"]["is_overlay_safe"] is True


def test_inspect_tractogram_text(trk_writer, capsys) -> None:
    path = trk_writer("bundle.trk")
    assert main(["inspect", str(path)]) == 0
    output = capsys.readouterr().out
    assert "Tractogram: bundle.trk" in output
    assert "Streamlines: 2" in output
    assert "Reference geometry: present" in output


def test_inspect_incompatible_overlay_is_reported(nifti_writer, trk_writer, capsys) -> None:
    import numpy as np

    volume_path = nifti_writer()
    shifted = np.array(
        [
            [2.0, 0.0, 0.0, 5.0],
            [0.0, 2.0, 0.0, -20.0],
            [0.0, 0.0, 2.0, -30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    trk_path = trk_writer("shifted.trk", header_affine=shifted)
    assert main(["inspect", str(volume_path), "--trk", str(trk_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["alignment"]["verdict"] == "incompatible"


def test_missing_file_returns_error_code(tmp_path: Path, capsys) -> None:
    assert main(["inspect", str(tmp_path / "missing.nii.gz")]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "not found" in captured.err.lower()


def test_unsupported_file_returns_error_code(tmp_path: Path, capsys) -> None:
    path = tmp_path / "image.dcm"
    path.write_bytes(b"placeholder")
    assert main(["inspect", str(path)]) == 2
    assert "Unsupported" in capsys.readouterr().err


def test_trk_option_requires_volume(trk_writer, capsys) -> None:
    path = trk_writer()
    assert main(["inspect", str(path), "--trk", str(path)]) == 2
    assert "--trk" in capsys.readouterr().err


def test_log_file_is_created(nifti_writer, tmp_path: Path) -> None:
    path = nifti_writer()
    assert main(["inspect", str(path)]) == 0
    log_file = tmp_path / "appdata" / "logs" / "neuroview.log"
    assert log_file.exists()
    assert "Loaded volume" in log_file.read_text(encoding="utf-8")
