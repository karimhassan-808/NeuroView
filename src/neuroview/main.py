"""NeuroView command-line entry point.

Release 0.1 is intentionally headless: the CLI exercises the same readers,
domain entities, session manager, and compatibility validator that the GUI
will use in later releases.  The composition root lives here so no layer has
to import concrete readers from inside the domain or application code.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from neuroview import __version__
from neuroview.application.services.spatial_compatibility import (
    AlignmentReport,
    SpatialCompatibilityService,
)
from neuroview.application.session import DatasetKind, DatasetSnapshot, SessionManager
from neuroview.application.use_cases import (
    LoadTractogramUseCase,
    LoadVolumeUseCase,
    ValidateAlignmentUseCase,
)
from neuroview.domain.entities.tractogram import Tractogram
from neuroview.domain.entities.volume import Volume
from neuroview.infrastructure.readers import ReaderRegistry, default_registry
from neuroview.shared.config import default_log_file
from neuroview.shared.exceptions import DatasetValidationError, NeuroViewError
from neuroview.shared.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _json_safe(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _volume_summary(volume: Volume) -> dict[str, object]:
    intensity = volume.intensity_range()
    return {
        "kind": "volume",
        "name": volume.name,
        "shape": list(volume.shape),
        "spacing_mm": list(volume.spacing),
        "orientation": "".join(volume.orientation),
        "data_dtype": str(volume.dtype),
        "voxel_count": volume.voxel_count,
        "world_bounds": volume.world_bounds.as_dict(),
        "intensity_range": list(intensity) if intensity is not None else None,
        "metadata": volume.metadata.to_dict(),
    }


def _tractogram_summary(tractogram: Tractogram) -> dict[str, object]:
    bounds = tractogram.world_bounds
    reference = tractogram.reference
    return {
        "kind": "tractogram",
        "name": tractogram.name,
        "streamline_count": tractogram.count,
        "point_count": tractogram.total_points,
        "data_dtype": str(tractogram.streamlines.dtype),
        "has_reference": tractogram.has_reference,
        "reference_shape": list(reference.shape) if reference and reference.shape else None,
        "reference_spacing_mm": list(reference.spacing) if reference else None,
        "reference_affine": (
            [[float(value) for value in row] for row in reference.affine]
            if reference is not None
            else None
        ),
        "world_bounds": bounds.as_dict() if bounds is not None else None,
        "metadata": tractogram.metadata.to_dict(),
    }


def _print_volume(volume: Volume) -> None:
    intensity = volume.intensity_range()
    bounds = volume.world_bounds
    print(f"Volume: {volume.name}")
    print(f"  Shape: {' x '.join(str(value) for value in volume.shape)}")
    print(f"  Voxel spacing: {' x '.join(f'{value:.3f}' for value in volume.spacing)} mm")
    print(f"  Orientation: {''.join(volume.orientation)}")
    print(f"  Data type: {volume.dtype}")
    print(f"  Voxel count: {volume.voxel_count:,}")
    print(
        "  World bounds: "
        f"[{bounds.minimum[0]:.2f}, {bounds.minimum[1]:.2f}, {bounds.minimum[2]:.2f}] .. "
        f"[{bounds.maximum[0]:.2f}, {bounds.maximum[1]:.2f}, {bounds.maximum[2]:.2f}] mm"
    )
    if intensity is not None:
        print(f"  Intensity range: {intensity[0]:.3f} .. {intensity[1]:.3f}")
    print(f"  Format: {volume.metadata.format} ({volume.metadata.affine_source})")
    if volume.metadata.description:
        print(f"  Description: {volume.metadata.description}")


def _print_tractogram(tractogram: Tractogram) -> None:
    reference = tractogram.reference
    bounds = tractogram.world_bounds
    print(f"Tractogram: {tractogram.name}")
    print(f"  Streamlines: {tractogram.count:,}")
    print(f"  Points: {tractogram.total_points:,}")
    print(f"  Data type: {tractogram.streamlines.dtype}")
    print(f"  Reference geometry: {'present' if reference is not None else 'missing'}")
    if reference is not None:
        print(
            "  Reference shape: "
            + (
                " x ".join(str(value) for value in reference.shape)
                if reference.shape is not None
                else "unknown"
            )
        )
        print(
            "  Reference spacing: "
            + " x ".join(f"{value:.3f}" for value in reference.spacing)
            + " mm"
        )
    if bounds is not None:
        print(
            "  World bounds: "
            f"[{bounds.minimum[0]:.2f}, {bounds.minimum[1]:.2f}, {bounds.minimum[2]:.2f}] .. "
            f"[{bounds.maximum[0]:.2f}, {bounds.maximum[1]:.2f}, {bounds.maximum[2]:.2f}] mm"
        )
    declared = tractogram.metadata.declared_streamline_count
    if declared is not None:
        print(f"  Declared streamlines: {declared:,}")
    print(f"  Format: {tractogram.metadata.format}")


def _print_report(report: AlignmentReport) -> None:
    print(f"Alignment: {report.verdict.value.upper()}")
    print(f"  {report.summary}")
    if report.origin_delta_mm is not None:
        print(f"  Origin offset: {report.origin_delta_mm:.3f} mm")
    if report.affine_max_delta_mm is not None:
        print(f"  Largest affine element difference: {report.affine_max_delta_mm:.6f} mm")
    if report.fraction_outside_fov is not None:
        print(
            f"  Outside volume FOV: {report.fraction_outside_fov * 100.0:.1f}% "
            f"of {report.sampled_points:,} sampled points"
        )
    for issue in report.issues:
        print(f"  [{issue.severity.value}] {issue.code}: {issue.message}")


def _inspect(args: argparse.Namespace) -> int:
    registry: ReaderRegistry = default_registry()
    session = SessionManager()
    source = Path(args.path)
    kind = registry.detect_kind(source)

    volume: Volume | None = None
    tractogram: Tractogram | None = None
    report: AlignmentReport | None = None

    if kind is DatasetKind.VOLUME:
        volume_entry: DatasetSnapshot = LoadVolumeUseCase(
            registry.volume_reader_for(source), session
        ).execute(source)
        volume = _require_volume(volume_entry)
        if args.trk is not None:
            trk_path = Path(args.trk)
            trk_entry = LoadTractogramUseCase(
                registry.tractogram_reader_for(trk_path), session
            ).execute(trk_path)
            tractogram = _require_tractogram(trk_entry)
            report = ValidateAlignmentUseCase(SpatialCompatibilityService()).execute(
                volume, tractogram
            )
    else:
        if args.trk is not None:
            raise ValueError("--trk can only be combined with a volume path.")
        trk_entry = LoadTractogramUseCase(registry.tractogram_reader_for(source), session).execute(
            source
        )
        tractogram = _require_tractogram(trk_entry)

    if args.json:
        payload: dict[str, object] = {}
        if volume is not None:
            payload["volume"] = _volume_summary(volume)
        if tractogram is not None:
            payload["tractogram"] = _tractogram_summary(tractogram)
        if report is not None:
            payload["alignment"] = report.to_dict()
        print(json.dumps(_json_safe(payload), indent=2, sort_keys=True))
    else:
        if volume is not None:
            _print_volume(volume)
        if tractogram is not None:
            if volume is not None:
                print()
            _print_tractogram(tractogram)
        if report is not None:
            print()
            _print_report(report)
    return 0


def _require_volume(snapshot: DatasetSnapshot) -> Volume:
    if not isinstance(snapshot.dataset, Volume):
        raise DatasetValidationError("Session entry does not contain a volume.")
    return snapshot.dataset


def _require_tractogram(snapshot: DatasetSnapshot) -> Tractogram:
    if not isinstance(snapshot.dataset, Tractogram):
        raise DatasetValidationError("Session entry does not contain a tractogram.")
    return snapshot.dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuroview",
        description="Inspect NIfTI volumes and TRK tractography from the command line.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="enable debug logging",
    )
    subparsers = parser.add_subparsers(dest="command")

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="load a dataset and print its spatial and metadata summary",
    )
    inspect_parser.add_argument("path", help="path to a .nii, .nii.gz, or .trk file")
    inspect_parser.add_argument(
        "--trk",
        metavar="PATH",
        help="optional TRK file to validate against a volume",
    )
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON instead of a text summary",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    verbose = bool(args.verbose)
    configure_logging(
        logging.DEBUG if verbose else logging.INFO,
        log_file=default_log_file(),
        console_level=logging.DEBUG if verbose else logging.WARNING,
    )

    try:
        if args.command == "inspect":
            return _inspect(args)
    except NeuroViewError as exc:
        print(f"error: {exc.user_message}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        logger.exception("Unexpected failure in command '%s'", args.command)
        print(
            "error: an unexpected failure occurred. See the application log for details.",
            file=sys.stderr,
        )
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
