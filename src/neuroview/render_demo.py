"""Release 0.2 rendering demonstration application.

This is a small, independent scene viewer that reuses the production readers,
use cases, spatial compatibility service, and rendering components.  It is
deliberately not the final desktop GUI (Release 0.3): it opens a single VTK
window with mouse camera controls and keyboard shortcuts, or renders
off-screen for automated tests and screenshots.

Run with::

    neuroview-demo path/to/T1.nii.gz --trk path/to/WholeBrain.trk
    neuroview-demo path/to/T1.nii.gz --off-screen --output render.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from neuroview.application.services.spatial_compatibility import (
    AlignmentReport,
    SpatialCompatibilityService,
)
from neuroview.application.session import SessionManager
from neuroview.application.use_cases import (
    LoadTractogramUseCase,
    LoadVolumeUseCase,
    ValidateAlignmentUseCase,
)
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.readers import default_registry
from neuroview.shared.exceptions import DatasetValidationError, NeuroViewError

if TYPE_CHECKING:
    from neuroview.infrastructure.rendering import SceneManager

logger = logging.getLogger(__name__)

_DEPENDENCY_HINT = "Install the optional rendering/GUI dependencies with: pip install -e '.[gui]'"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuroview-demo",
        description=(
            "NeuroView Release 0.2 rendering demo: display a NIfTI volume and an "
            "optional validated TRK tractogram in a 3D scene."
        ),
    )
    parser.add_argument("volume", help="path to a .nii or .nii.gz volume")
    parser.add_argument(
        "--trk",
        metavar="PATH",
        help="optional .trk tractogram to overlay (displayed only if alignment is safe)",
    )
    parser.add_argument(
        "--off-screen",
        action="store_true",
        help="render without opening an interactive window",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PNG",
        help="save an off-screen screenshot to this path (implies --off-screen)",
    )
    parser.add_argument("--width", type=int, default=1024, help="window width in pixels")
    parser.add_argument("--height", type=int, default=768, help="window height in pixels")
    parser.add_argument("--colormap", default="gray", help="volume colormap (default: gray)")
    parser.add_argument(
        "--opacity",
        type=float,
        default=1.0,
        help="global volume opacity multiplier in [0, 1] (default: 1.0)",
    )
    parser.add_argument(
        "--tract-color",
        default="#f28c33",
        help="tractogram color as an RGB triple, name, or hex string",
    )
    parser.add_argument(
        "--tract-line-width",
        type=float,
        default=1.5,
        help="tractogram line width in pixels (default: 1.5)",
    )
    parser.add_argument(
        "--max-streamlines",
        type=int,
        default=None,
        metavar="N",
        help="display at most N streamlines using deterministic subsampling",
    )
    return parser


def _load_volume(path: Path) -> Volume:
    registry = default_registry()
    session = SessionManager()
    snapshot = LoadVolumeUseCase(registry.volume_reader_for(path), session).execute(path)
    if not isinstance(snapshot.dataset, Volume):
        raise DatasetValidationError("Loaded entry does not contain a volume.")
    return snapshot.dataset


def _load_tractogram(path: Path) -> Tractogram:
    registry = default_registry()
    session = SessionManager()
    snapshot = LoadTractogramUseCase(registry.tractogram_reader_for(path), session).execute(path)
    if not isinstance(snapshot.dataset, Tractogram):
        raise DatasetValidationError("Loaded entry does not contain a tractogram.")
    return snapshot.dataset


def _print_volume_summary(volume: Volume) -> None:
    bounds = volume.world_bounds
    print(
        f"Loaded volume {volume.name}: shape={'x'.join(str(v) for v in volume.shape)}, "
        f"spacing={'x'.join(f'{v:.2f}' for v in volume.spacing)} mm, "
        f"orientation={''.join(volume.orientation)}, "
        "bounds=["
        f"{bounds.minimum[0]:.1f}, {bounds.minimum[1]:.1f}, {bounds.minimum[2]:.1f}] .. "
        f"[{bounds.maximum[0]:.1f}, {bounds.maximum[1]:.1f}, {bounds.maximum[2]:.1f}] mm"
    )


def _print_alignment_report(report: AlignmentReport) -> None:
    print(f"Alignment: {report.verdict.value.upper()}")
    print(f"  {report.summary}")
    for issue in report.issues:
        print(f"  [{issue.severity.value}] {issue.code}: {issue.message}")


def _bind_camera_controls(scene: SceneManager) -> None:
    plotter = scene.plotter

    def reset_view() -> None:
        scene.reset_camera()
        scene.render()

    def show_preset(preset: str) -> Callable[[], None]:
        def callback() -> None:
            scene.set_view(preset)
            scene.render()

        return callback

    plotter.add_key_event("r", reset_view)
    plotter.add_key_event("i", show_preset("isometric"))
    plotter.add_key_event("1", show_preset("xy"))
    plotter.add_key_event("2", show_preset("xz"))
    plotter.add_key_event("3", show_preset("yz"))


def run_demo(args: argparse.Namespace) -> int:
    """Load datasets, build the scene, and display or render it."""
    from neuroview.infrastructure.rendering import (
        SceneManager as SceneManagerClass,
    )
    from neuroview.infrastructure.rendering import (
        TractogramProperties,
        VolumeProperties,
    )
    from neuroview.infrastructure.rendering import (
        TractRenderer as TractRendererClass,
    )

    if args.width <= 0 or args.height <= 0:
        raise DatasetValidationError("Window width and height must be positive.")

    volume = _load_volume(Path(args.volume))
    _print_volume_summary(volume)

    tractogram: Tractogram | None = None
    report: AlignmentReport | None = None
    if args.trk is not None:
        tractogram = _load_tractogram(Path(args.trk))
        report = ValidateAlignmentUseCase(SpatialCompatibilityService()).execute(volume, tractogram)
        _print_alignment_report(report)

    off_screen = bool(args.off_screen or args.output is not None)
    window_size = (args.width, args.height)
    with SceneManagerClass(
        off_screen=off_screen,
        window_size=window_size,
    ) as scene:
        scene.add_volume(
            "volume",
            volume,
            VolumeProperties(colormap=args.colormap, opacity=args.opacity),
        )
        for warning in scene.warnings_for("volume"):
            print(f"Render warning: {warning}")

        overlay_displayed = False
        if tractogram is not None and report is not None and report.is_overlay_safe:
            scene.add_tractogram(
                "tractogram",
                tractogram,
                TractogramProperties(
                    color=args.tract_color,
                    line_width=args.tract_line_width,
                    max_streamlines=args.max_streamlines,
                ),
            )
            overlay_displayed = True
            for warning in scene.warnings_for("tractogram"):
                print(f"Render warning: {warning}")
            tract_renderer = scene.renderer_for("tractogram")
            if isinstance(tract_renderer, TractRendererClass):
                report_info = tract_renderer.report
                if report_info is not None:
                    print(
                        f"Displayed {report_info.displayed_streamlines} of "
                        f"{report_info.source_streamlines} streamlines "
                        f"({report_info.displayed_points} points)."
                    )
        elif tractogram is not None and report is not None:
            print(
                "Tractogram overlay not displayed because spatial alignment is "
                f"{report.verdict.value.upper()}."
            )

        plotter = scene.plotter
        plotter.add_axes(interactive=not off_screen)
        instructions = (
            "NeuroView 0.2 rendering demo\n"
            "Mouse: rotate (left), pan (middle), zoom (right)\n"
            "Keys: r reset camera | i isometric | 1 axial | 2 coronal | 3 sagittal"
        )
        plotter.add_text(
            instructions,
            position="upper_left",
            font_size=10,
            color="#e6e6e6",
            render=False,
        )
        scene.reset_camera()

        if off_screen:
            scene.render()
            if args.output is not None:
                output = Path(args.output)
                if str(output.parent) not in ("", "."):
                    output.parent.mkdir(parents=True, exist_ok=True)
                plotter.screenshot(str(output))
                print(f"Saved rendering screenshot: {output}")
            else:
                print("Rendered scene off-screen successfully.")
            datasets = ", ".join(scene.dataset_ids) if scene.dataset_ids else "(none)"
            overlay_text = "displayed" if overlay_displayed else "not displayed"
            print(f"Scene datasets ({overlay_text} overlay): {datasets}")
            return 0

        print(
            "Interactive 3D window opened. Mouse: rotate/pan/zoom; "
            "keys: r reset, i isometric, 1 axial, 2 coronal, 3 sagittal."
        )
        _bind_camera_controls(scene)
        plotter.show(
            title="NeuroView 0.2 Rendering Demo",
            interactive=True,
            auto_close=True,
        )
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_demo(args)
    except ImportError as exc:
        print(
            f"error: rendering dependencies are not installed ({exc}). {_DEPENDENCY_HINT}",
            file=sys.stderr,
        )
        return 2
    except NeuroViewError as exc:
        print(f"error: {exc.user_message}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        logger.exception("Unexpected failure in the rendering demo")
        print(
            "error: an unexpected failure occurred in the rendering demo. "
            "See the application log for details.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
