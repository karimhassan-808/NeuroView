"""Initial performance benchmarks for the Release 0.2 rendering engine.

The script builds synthetic datasets in memory - no external data files are
required - and reports timings for:

- domain volume -> VTK ImageData conversion
- domain tractogram -> single VTK PolyData conversion
- volume and tractogram actor creation (on an off-screen plotter)
- first and steady off-screen scene renders (volume + tractogram)
- narrow property updates on existing actors
- representative conversion and scene memory (RSS delta + tracemalloc peak)

Run from the repository root after installing the optional rendering stack::

    python benchmarks/benchmark_rendering.py
    python benchmarks/benchmark_rendering.py --json

These are baseline engineering measurements, not a GPU or production-dataset
benchmark suite.  See the "Limitations" section in docs/user_guide/rendering.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

_MB = 1024.0 * 1024.0


@dataclass(slots=True)
class TimingResult:
    name: str
    description: str
    repeats: int
    median_ms: float
    min_ms: float
    max_ms: float


@dataclass(slots=True)
class MemoryResult:
    name: str
    description: str
    rss_delta_mb: float | None
    peak_python_mb: float | None
    input_mb: float | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--volume-shape",
        nargs=3,
        type=int,
        metavar=("NX", "NY", "NZ"),
        default=(128, 128, 64),
        help="synthetic volume dimensions (default: 128 128 64)",
    )
    parser.add_argument(
        "--streamlines",
        type=int,
        default=20_000,
        help="number of synthetic streamlines (default: 20000)",
    )
    parser.add_argument(
        "--points-per-streamline",
        type=int,
        default=50,
        help="points per synthetic streamline (default: 50)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="timed repetitions per benchmark (default: 5)",
    )
    parser.add_argument("--json", action="store_true", help="emit results as JSON")
    return parser


def _stats(name: str, description: str, samples_ms: list[float]) -> TimingResult:
    return TimingResult(
        name=name,
        description=description,
        repeats=len(samples_ms),
        median_ms=statistics.median(samples_ms),
        min_ms=min(samples_ms),
        max_ms=max(samples_ms),
    )


def _time_ms(operation: Callable[[], object]) -> float:
    start = time.perf_counter()
    operation()
    return (time.perf_counter() - start) * 1000.0


def _measure_timings(
    name: str,
    description: str,
    operation: Callable[[], object],
    repeats: int,
    *,
    warmup: bool = True,
) -> TimingResult:
    if warmup:
        operation()
        gc.collect()
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_ms(operation))
    return _stats(name, description, samples)


def _rss_bytes() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


def _measure_memory(
    name: str,
    description: str,
    operation: Callable[[], object],
    *,
    input_bytes: int | None = None,
    cleanup: Callable[[object], None] | None = None,
) -> MemoryResult:
    gc.collect()
    rss_before = _rss_bytes()
    tracemalloc.start()
    result: object | None = None
    try:
        result = operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        rss_after = _rss_bytes()
        if cleanup is not None and result is not None:
            cleanup(result)
        del result
        gc.collect()

    rss_delta = None
    if rss_before is not None and rss_after is not None:
        rss_delta = (rss_after - rss_before) / _MB
    return MemoryResult(
        name=name,
        description=description,
        rss_delta_mb=rss_delta,
        peak_python_mb=peak / _MB,
        input_mb=None if input_bytes is None else input_bytes / _MB,
    )


def _build_synthetic_datasets(
    shape: tuple[int, int, int],
    streamline_count: int,
    points_per_streamline: int,
) -> tuple[Any, Any]:
    import numpy as np

    from neuroview.domain.entities.streamlines import Streamlines
    from neuroview.domain.entities.tractogram import Tractogram
    from neuroview.domain.entities.volume import Volume
    from neuroview.domain.spatial.reference import SpatialReference

    if any(size <= 0 for size in shape):
        raise ValueError(f"Volume shape must be positive, got {shape}.")
    if streamline_count < 1 or points_per_streamline < 2:
        raise ValueError("Need at least 1 streamline with at least 2 points per streamline.")

    spacing = (1.0, 0.8, 1.2)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    affine[:3, 3] = (
        -shape[0] * spacing[0] / 2.0,
        -shape[1] * spacing[1] / 2.0,
        -shape[2] * spacing[2] / 2.0,
    )
    rng = np.random.default_rng(2026)
    volume_data = rng.normal(500.0, 120.0, size=shape).astype(np.float32)
    volume = Volume(
        data=volume_data,
        reference=SpatialReference(affine, shape),
        name="synthetic-benchmark-volume",
    )

    # World-space streamlines in RAS+ mm.  Random points give a conservative
    # conversion cost because all points are retained (no geometric culling).
    world_points = rng.uniform(-70.0, 70.0, size=(streamline_count, points_per_streamline, 3))
    points = np.ascontiguousarray(world_points.reshape(-1, 3), dtype=np.float32)
    offsets = np.arange(
        0,
        streamline_count * points_per_streamline + 1,
        points_per_streamline,
        dtype=np.int64,
    )
    tractogram = Tractogram(
        streamlines=Streamlines(points, offsets),
        reference=SpatialReference(affine, shape),
        name="synthetic-benchmark-tractogram",
    )
    return volume, tractogram


def _run_benchmarks(args: argparse.Namespace) -> int:
    try:
        import numpy as np
        import pyvista as pv
        import vtk

        from neuroview import __version__
        from neuroview.infrastructure.rendering import (
            SceneManager,
            TractRenderer,
            VolumeRenderer,
            convert_tractogram,
            convert_volume,
        )
    except ImportError as exc:
        print(
            f"error: rendering dependencies are not installed ({exc}). "
            "Install with: pip install -e '.[gui]'",
            file=sys.stderr,
        )
        return 2

    if args.repeats < 1:
        print("error: --repeats must be at least 1", file=sys.stderr)
        return 2

    pv.OFF_SCREEN = True
    shape = tuple(args.volume_shape)
    volume, tractogram = _build_synthetic_datasets(
        shape,
        args.streamlines,
        args.points_per_streamline,
    )
    window_size = (1024, 768)
    repeats = int(args.repeats)
    timings: list[TimingResult] = []
    memory: list[MemoryResult] = []

    timings.append(
        _measure_timings(
            "volume_conversion",
            "Volume -> pv.ImageData (affine geometry, scalar upload)",
            lambda: convert_volume(volume),
            repeats,
        )
    )
    timings.append(
        _measure_timings(
            "tractogram_conversion",
            "Tractogram -> one pv.PolyData (packed line cells)",
            lambda: convert_tractogram(tractogram),
            repeats,
        )
    )

    memory.append(
        _measure_memory(
            "volume_conversion_memory",
            "Volume -> ImageData conversion (new buffers + VTK wrapper)",
            lambda: convert_volume(volume),
            input_bytes=int(volume.data.nbytes),
        )
    )
    memory.append(
        _measure_memory(
            "tractogram_conversion_memory",
            "Tractogram -> PolyData conversion (new point/offset buffers)",
            lambda: convert_tractogram(tractogram),
            input_bytes=int(tractogram.streamlines.points.nbytes),
        )
    )

    plotter = pv.Plotter(off_screen=True, window_size=window_size, border=False)

    def add_volume_once() -> None:
        renderer = VolumeRenderer(plotter)
        renderer.add(volume)
        renderer.cleanup()

    def add_tract_once() -> None:
        renderer = TractRenderer(plotter)
        renderer.add(tractogram)
        renderer.cleanup()

    try:
        timings.append(
            _measure_timings(
                "volume_actor_creation",
                "VolumeRenderer.add on existing off-screen plotter (no render)",
                add_volume_once,
                repeats,
            )
        )
        timings.append(
            _measure_timings(
                "tractogram_actor_creation",
                "TractRenderer.add on existing off-screen plotter (no render)",
                add_tract_once,
                repeats,
            )
        )

        volume_renderer = VolumeRenderer(plotter)
        tact_renderer = TractRenderer(plotter)
        volume_renderer.add(volume)
        tact_renderer.add(tractogram)
        try:
            timings.append(
                _measure_timings(
                    "volume_property_update",
                    "Existing volume actor property update (same actor)",
                    lambda: volume_renderer.update_properties({"opacity": 0.7}),
                    repeats,
                    warmup=False,
                )
            )
            timings.append(
                _measure_timings(
                    "tractogram_property_update",
                    "Existing tractogram actor property update (same actor)",
                    lambda: tact_renderer.update_properties({"line_width": 2.5}),
                    repeats,
                    warmup=False,
                )
            )
        finally:
            volume_renderer.cleanup()
            tact_renderer.cleanup()
    finally:
        plotter.close()

    first_render_samples: list[float] = []
    steady_render_samples: list[float] = []
    for _ in range(repeats):
        scene = SceneManager(
            off_screen=True,
            window_size=window_size,
            background="#14171d",
        )
        try:
            scene.add_volume("volume", volume)
            scene.add_tractogram("tractogram", tractogram)
            scene.set_view("isometric")
            scene.reset_camera()
            gc.collect()
            first_render_samples.append(_time_ms(scene.render))
            steady_render_samples.append(_time_ms(scene.render))
        finally:
            scene.cleanup()
    timings.append(
        _stats(
            "scene_first_render",
            "Fresh off-screen scene with volume + tractogram, first render (ms)",
            first_render_samples,
        )
    )
    timings.append(
        _stats(
            "scene_second_render",
            "Same scene, second render (ms)",
            steady_render_samples,
        )
    )

    def build_scene() -> SceneManager:
        scene = SceneManager(
            off_screen=True,
            window_size=window_size,
            background="#14171d",
        )
        scene.add_volume("volume", volume)
        scene.add_tractogram("tractogram", tractogram)
        scene.reset_camera()
        return scene

    memory.append(
        _measure_memory(
            "scene_setup_memory",
            "Off-screen plotter + volume/tractogram actors (RSS delta includes VTK)",
            build_scene,
            input_bytes=int(volume.data.nbytes + tractogram.streamlines.points.nbytes),
            cleanup=lambda scene: scene.cleanup(),  # type: ignore[union-attr]
        )
    )

    report: dict[str, object] = {
        "environment": {
            "neuroview": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pyvista": pv.__version__,
            "vtk": str(vtk.vtkVersion.GetVTKVersion()),
            "repeats": repeats,
            "window_size": list(window_size),
        },
        "inputs": {
            "volume_shape": list(shape),
            "volume_dtype": str(volume.data.dtype),
            "volume_mb": int(volume.data.nbytes) / _MB,
            "streamlines": tractogram.count,
            "points_per_streamline": int(args.points_per_streamline),
            "tractogram_points": tractogram.total_points,
            "tractogram_mb": int(tractogram.streamlines.points.nbytes) / _MB,
        },
        "timings": [asdict(result) for result in timings],
        "memory": [asdict(result) for result in memory],
        "limitations": [
            "Synthetic in-memory data; not a clinical or GPU throughput benchmark.",
            "Timings are wall-clock on the invoking machine and vary with CPU/GPU/drivers.",
            "First render includes VTK/OpenGL pipeline initialization; repeat renders show steady cost.",
            "RSS deltas are noisy and include allocator caching; tracemalloc does not capture native VTK/GPU memory.",
        ],
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    env = report["environment"]
    assert isinstance(env, dict)
    inputs = report["inputs"]
    assert isinstance(inputs, dict)
    print(f"NeuroView {env['neuroview']} rendering benchmark (off-screen synthetic data)")
    print(
        f"Environment: Python {env['python']}, PyVista {env['pyvista']}, "
        f"VTK {env['vtk']}, NumPy {env['numpy']}, repeats={repeats}"
    )
    print(
        f"Volume: shape={tuple(shape)}, {inputs['volume_mb']:.1f} MiB float32; "
        f"Tractogram: {inputs['streamlines']:,} streamlines x "
        f"{inputs['points_per_streamline']} points = {inputs['tractogram_points']:,} "
        f"points ({inputs['tractogram_mb']:.1f} MiB float32)"
    )
    print()
    print(f"{'Timing benchmark':<28} {'median ms':>10} {'min ms':>10} {'max ms':>10}")
    print("-" * 64)
    for result in timings:
        print(
            f"{result.name:<28} {result.median_ms:10.2f} "
            f"{result.min_ms:10.2f} {result.max_ms:10.2f}"
        )
    print()
    print(f"{'Memory probe':<28} {'RSS delta MB':>13} {'tracemalloc MB':>15} {'input MB':>10}")
    print("-" * 72)
    for memory_result in memory:
        rss = "n/a" if memory_result.rss_delta_mb is None else f"{memory_result.rss_delta_mb:+.2f}"
        peak = (
            "n/a" if memory_result.peak_python_mb is None else f"{memory_result.peak_python_mb:.2f}"
        )
        input_mb = "n/a" if memory_result.input_mb is None else f"{memory_result.input_mb:.2f}"
        print(f"{memory_result.name:<28} {rss:>13} {peak:>15} {input_mb:>10}")
    print()
    print("Limitations:")
    for limitation in report["limitations"]:
        print(f"- {limitation}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run_benchmarks(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
