"""Headless tests for the demo module's parsing and data loading helpers.

These tests ensure the demo's configuration and reader reuse do not require a
graphics context or a rendering dependency import.
"""

from __future__ import annotations

from pathlib import Path

from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.render_demo import _load_tractogram, _load_volume, build_parser


def test_demo_parser_defaults_and_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["input.nii.gz"])
    assert args.volume == "input.nii.gz"
    assert args.trk is None
    assert args.off_screen is False
    assert args.output is None
    assert args.width == 1024
    assert args.height == 768
    assert args.colormap == "gray"
    assert args.opacity == 1.0

    args = parser.parse_args(
        [
            "input.nii.gz",
            "--trk",
            "tracts.trk",
            "--off-screen",
            "--output",
            "out.png",
            "--width",
            "640",
            "--height",
            "480",
            "--colormap",
            "hot",
            "--opacity",
            "0.5",
            "--tract-color",
            "cyan",
            "--tract-line-width",
            "2.5",
            "--max-streamlines",
            "500",
        ]
    )
    assert args.trk == "tracts.trk"
    assert args.off_screen is True
    assert args.output == Path("out.png")
    assert args.width == 640
    assert args.height == 480
    assert args.colormap == "hot"
    assert args.opacity == 0.5
    assert args.tract_color == "cyan"
    assert args.tract_line_width == 2.5
    assert args.max_streamlines == 500


def test_demo_loaders_reuse_existing_readers(nifti_writer, trk_writer) -> None:
    volume_path = nifti_writer("T1.nii.gz")
    trk_path = trk_writer("tracts.trk")

    volume = _load_volume(volume_path)
    assert isinstance(volume, Volume)
    assert volume.name == "T1.nii.gz"
    assert volume.shape == (4, 5, 6)

    tractogram = _load_tractogram(trk_path)
    assert isinstance(tractogram, Tractogram)
    assert tractogram.count == 2
    assert tractogram.reference is not None
