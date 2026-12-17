"""Off-screen tests for the Release 0.2 rendering demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroview.render_demo import main

pytestmark = pytest.mark.rendering


def test_demo_renders_compatible_overlay_to_png(
    nifti_writer,
    trk_writer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROVIEW_DATA_DIR", str(tmp_path / "appdata"))
    volume_path = nifti_writer("T1.nii.gz")
    trk_path = trk_writer("tracts.trk")
    output = tmp_path / "render.png"

    code = main(
        [
            str(volume_path),
            "--trk",
            str(trk_path),
            "--output",
            str(output),
            "--width",
            "320",
            "--height",
            "240",
            "--colormap",
            "viridis",
            "--tract-color",
            "#ff6600",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Loaded volume T1.nii.gz" in captured.out
    assert "Alignment: COMPATIBLE" in captured.out
    assert "Displayed 2 of 2 streamlines" in captured.out
    assert "Saved rendering screenshot" in captured.out
    assert "Scene datasets (displayed overlay): volume, tractogram" in captured.out
    assert output.is_file()
    data = output.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 1_000


def test_demo_does_not_display_incompatible_overlay(
    nifti_writer,
    trk_writer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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
    output = tmp_path / "nested" / "render.png"
    code = main(
        [
            str(volume_path),
            "--trk",
            str(trk_path),
            "--off-screen",
            "--output",
            str(output),
            "--width",
            "320",
            "--height",
            "240",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Alignment: INCOMPATIBLE" in captured.out
    assert "Tractogram overlay not displayed" in captured.out
    assert "Scene datasets (not displayed overlay): volume" in captured.out
    assert output.is_file()
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_demo_minimal_flags_render_volume_only(
    nifti_writer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    volume_path = nifti_writer("only.nii.gz")
    output = tmp_path / "volume.png"
    code = main(
        [
            str(volume_path),
            "--output",
            str(output),
            "--width",
            "320",
            "--height",
            "240",
            "--max-streamlines",
            "5000",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Loaded volume only.nii.gz" in captured.out
    assert "Scene datasets (not displayed overlay): volume" in captured.out
    assert output.is_file()
    assert output.stat().st_size > 1_000


def test_demo_reports_invalid_arguments(
    nifti_writer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    volume_path = nifti_writer()
    code = main(
        [
            str(volume_path),
            "--output",
            str(tmp_path / "bad.png"),
            "--width",
            "0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert "positive" in captured.err.lower()

    code = main([str(tmp_path / "missing.nii.gz"), "--off-screen"])
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
