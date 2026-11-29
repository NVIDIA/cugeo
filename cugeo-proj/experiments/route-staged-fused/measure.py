#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the staged-versus-fused route runner and measure every route shape.

Run from the cugeo-proj directory under the GPU admission tool, for example
``gpu_run --exclusive -- uv run python experiments/route-staged-fused/measure.py
--library target/release/libcugeo_proj.so --grids GRIDS --evidence OUT``.
GRIDS holds the published PROJ-data files ``us_noaa_g2018u0.tif`` and
``us_nga_egm96_15.tif``. OUT receives the build record, corpora, requests,
runner responses and logs; it must be outside the source tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python_tests"))

from tools.cugeo_proj_dev.build.contract import load as load_contract

COUNTS = (1, 32, 1024, 32768, 1048576)
CORPUS_ROWS = 1 << 20
NULL_FRACTION = 0.01
NONFINITE_FRACTION = 0.001
EDGE_HEIGHTS = (0.0, 10.0, -30.0, 4000.0, 1e308)
FLORIDA_EPOCH = "2006.0429245276637"


@dataclass(frozen=True)
class Shape:
    """One route direction: CRS pair, grid, corpus region and comparison metric."""

    name: str
    family: str
    source: str
    target: str
    region: tuple[float, float, float, float]
    grid: str | None = None
    extra: str = ""
    cartesian: bool = False
    synthetic_nodata: bool = False
    heights: tuple[float, float] = (-500.0, 9000.0)
    notes: str = ""


EPOCH_2010 = ',"epoch":{"choice":"supplied","decimal_year":"2010.0"}'
CONUS = (-130.0, -60.0, 20.0, 54.0)
WORLD = (-180.0, 180.0, -90.0, 90.0)
FLORIDA = (-83.0, -77.0, 23.0, 29.0)

SHAPES = (
    Shape(
        "geoid18-vertical-fwd",
        "vertical",
        "EPSG:6318+5703",
        "EPSG:6319",
        CONUS,
        "us_noaa_g2018u0.tif",
    ),
    Shape(
        "geoid18-vertical-inv",
        "vertical",
        "EPSG:6319",
        "EPSG:6318+5703",
        CONUS,
        "us_noaa_g2018u0.tif",
    ),
    Shape(
        "egm96-vertical-fwd",
        "vertical",
        "EPSG:4326+5773",
        "EPSG:4979",
        WORLD,
        "us_nga_egm96_15.tif",
    ),
    Shape(
        "egm96-vertical-inv",
        "vertical",
        "EPSG:4979",
        "EPSG:4326+5773",
        WORLD,
        "us_nga_egm96_15.tif",
    ),
    Shape(
        "geoid18-frame-fwd",
        "frame",
        "EPSG:6318+5703",
        "EPSG:9754",
        CONUS,
        "us_noaa_g2018u0.tif",
        EPOCH_2010,
    ),
    Shape(
        "geoid18-frame-inv",
        "frame",
        "EPSG:9754",
        "EPSG:6318+5703",
        CONUS,
        "us_noaa_g2018u0.tif",
        EPOCH_2010,
    ),
    Shape(
        "wgs84-geocentric-fwd", "frame", "EPSG:4979", "EPSG:4978", WORLD, cartesian=True
    ),
    Shape(
        "nodata-frame-fwd",
        "frame",
        "EPSG:6318+5703",
        "EPSG:9754",
        FLORIDA,
        "us_noaa_g2018u0.tif",
        ',"area_of_interest":[-83,24,-78,29],"epoch":{"choice":"supplied","decimal_year":"'
        + FLORIDA_EPOCH
        + '"}',
        synthetic_nodata=True,
        notes="synthetic 13x13 GEOID18-named grid with nodata cells, from python_tests/test_cuda_route.py",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str], **kwargs) -> str:
    return subprocess.run(
        command, check=True, capture_output=True, text=True, **kwargs
    ).stdout


def build_runner(library: Path, out: Path, architecture: str) -> dict:
    """Compile runner.cu with the library's CUDA build contract flags."""

    contract = load_contract()
    flags = [
        flag
        for flag in contract["compiler"]["flags"]
        if flag not in ("-c", "-Iinclude", "-Xcompiler", "-fPIC")
    ]
    nvcc = shutil.which("nvcc") or contract["compiler"]["fallback"]
    binary = out / "route-staged-fused-runner"
    command = [
        nvcc,
        *flags,
        f"-arch=sm_{architecture}",
        f"-I{ROOT / 'include'}",
        str(HERE / "runner.cu"),
        f"-L{library.parent}",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        str(library.parent),
        "-lcugeo_proj",
        "-lcuda",
        "-lcudart",
        "-o",
        str(binary),
    ]
    started = time.perf_counter()
    run(command)
    cuobjdump = Path(nvcc).parent / "cuobjdump"
    resources = {
        "runner": run([str(cuobjdump), "--dump-resource-usage", str(binary)]),
        "library": run([str(cuobjdump), "--dump-resource-usage", str(library)]),
    }
    (out / "resources-runner.txt").write_text(resources["runner"])
    (out / "resources-library.txt").write_text(resources["library"])
    return {
        "nvcc": nvcc,
        "nvcc_version": run([nvcc, "--version"]).strip().splitlines()[-1],
        "command": command,
        "compile_seconds": time.perf_counter() - started,
        "runner_sha256": sha256(binary),
        "binary": str(binary),
        "route_kernel_resources": route_resources(resources["library"])
        + route_resources(resources["runner"]),
    }


def route_resources(dump: str) -> list[dict]:
    """Registers, stack, shared and local bytes of route and fused kernels."""

    kernels, name = [], None
    for line in dump.splitlines():
        line = line.strip()
        if line.startswith("Function "):
            name = line[len("Function ") : -1]
        elif line.startswith("REG:") and name and ("route" in name or "spin" in name):
            fields = dict(item.split(":", 1) for item in line.split() if ":" in item)
            kernels.append({"kernel": name, **fields})
            name = None
    return kernels


def explain(binary: Path, shape: Shape, directory: Path, scratch: Path) -> dict:
    """Run the runner on one row to read the route's explain record."""

    corpus = scratch / f"{shape.name}-probe.bin"
    x0 = 0.5 * (shape.region[0] + shape.region[1])
    y0 = 0.5 * (shape.region[2] + shape.region[3])
    write_corpus(
        corpus,
        np.array([x0]),
        np.array([y0]),
        np.array([0.0]),
        np.array([1], np.uint8),
        np.array([0], np.uint64),
    )
    request = scratch / f"{shape.name}-probe.txt"
    response = scratch / f"{shape.name}-probe.json"
    write_request(
        request,
        shape,
        directory,
        corpus,
        counts=(1,),
        pairs=(),
        boundaries=(),
        warmup=0,
        samples=0,
        args=None,
    )
    subprocess.run(
        [str(binary), str(request), str(response)], check=True, capture_output=True
    )
    return json.loads(response.read_text())


def edge_rows(shape: Shape, route: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid edges, half-cell offsets, region box edges and their adjacent values."""

    longitudes, latitudes = set(), set()
    for grid in route["route"]["grids"]:
        g = grid["geometry"]
        west, east = math.degrees(g["west"]), math.degrees(g["east"])
        south, north = math.degrees(g["south"]), math.degrees(g["north"])
        if west > 180.0:
            west, east = west - 360.0, east - 360.0
        half_x, half_y = (
            0.5 * math.degrees(g["resolution_x"]),
            0.5 * math.degrees(g["resolution_y"]),
        )
        longitudes.update(
            (west, east, west + half_x, east - half_x, west - half_x, east + half_x)
        )
        latitudes.update(
            (
                south,
                north,
                south + half_y,
                north - half_y,
                south - half_y,
                north + half_y,
            )
        )
    region = route["route"].get("region") or {}
    for box in region.get("boxes", []):
        longitudes.update((box["min_x"], box["max_x"]))
        latitudes.update((box["min_y"], box["max_y"]))
    longitudes.update((-180.0, 180.0, 0.5 * (shape.region[0] + shape.region[1])))
    latitudes.update(
        (-90.0, 90.0, -90.5, 90.5, 0.5 * (shape.region[2] + shape.region[3]))
    )
    for values in (longitudes, latitudes):
        for value in list(values):
            values.update(
                (math.nextafter(value, math.inf), math.nextafter(value, -math.inf))
            )
    xs, ys = [], []
    for lon in sorted(longitudes):
        for lat in sorted(latitudes):
            xs.append(lon)
            ys.append(lat)
    zs = [EDGE_HEIGHTS[k % len(EDGE_HEIGHTS)] for k in range(len(xs))]
    return np.array(xs), np.array(ys), np.array(zs)


def corpus_rows(shape: Shape, route: dict, seed: int) -> tuple[np.ndarray, ...]:
    """Uniform random rows over the shape region with edge, null and non-finite rows.

    Rows are in a seeded random order, so every prefix count is a random
    sample. The oracle order sorts rows by 5-degree latitude band and
    longitude, which keeps PROJ's grid tile cache warm.
    """

    rng = np.random.default_rng(seed)
    ex, ey, ez = edge_rows(shape, route)
    n_random = CORPUS_ROWS - len(ex)
    west, east, south, north = shape.region
    rx = rng.uniform(west, east, n_random)
    ry = rng.uniform(south, north, n_random)
    rz = rng.uniform(*shape.heights, n_random)
    x = np.concatenate([rx, ex])
    y = np.concatenate([ry, ey])
    z = np.concatenate([rz, ez])
    order = rng.permutation(CORPUS_ROWS)
    x, y, z = x[order], y[order], z[order]
    present = np.ones(CORPUS_ROWS, np.uint8)
    present[rng.random(CORPUS_ROWS) < NULL_FRACTION] = 0
    nonfinite = np.flatnonzero(rng.random(CORPUS_ROWS) < NONFINITE_FRACTION)
    values = np.array([np.nan, np.inf, -np.inf])
    for k, row in enumerate(nonfinite):
        (x, y, z)[k % 3][row] = values[(k // 3) % 3]
    band = np.floor(np.nan_to_num(y, nan=0.0, posinf=1e3, neginf=-1e3) / 5.0)
    oracle_order = np.lexsort(
        (np.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3), band)
    ).astype(np.uint64)
    return x, y, z, present, oracle_order


def write_corpus(path: Path, x, y, z, present, oracle_order) -> None:
    with path.open("wb") as handle:
        handle.write(np.uint64(len(x)).tobytes())
        for column in (x, y, z):
            handle.write(np.ascontiguousarray(column, "<f8").tobytes())
        handle.write(np.ascontiguousarray(present, np.uint8).tobytes())
        handle.write(np.ascontiguousarray(oracle_order, "<u8").tobytes())


def write_request(
    path, shape, directory, corpus, *, counts, pairs, boundaries, warmup, samples, args
) -> None:
    lines = {
        "corpus": str(corpus),
        "counts": ",".join(str(c) for c in counts),
        "boundaries": ",".join(boundaries),
        "pairs": ",".join(pairs),
        "warmup_pairs": str(warmup),
        "sample_pairs": str(samples),
        "calibration_chunks": str(args.calibration_chunks if args else 4),
        "target_ms": str(args.target_ms if args else 0.5),
        "maximum_repeats": str(args.maximum_repeats if args else 1),
        "cartesian": "1" if shape.cartesian else "0",
        "source": shape.source,
        "target": shape.target,
        "resource_directory": str(directory),
        "extra": shape.extra,
    }
    path.write_text("".join(f"{key} {value}\n" for key, value in lines.items()))


def grid_directory(shape: Shape, grids: Path, out: Path) -> tuple[Path, dict]:
    """A directory holding only the shape's grid, so no other grid can change the selection."""

    directory = out / "grids" / shape.name
    directory.mkdir(parents=True, exist_ok=True)
    if shape.grid is None:
        return directory, {}
    target = directory / shape.grid
    if shape.synthetic_nodata:
        from test_cuda_route import FLORIDA as GRID
        from test_cuda_route import _florida_value, _write_grid

        _write_grid(target, GRID, _florida_value)
    elif not target.exists():
        shutil.copyfile(grids / shape.grid, target)
    return directory, {shape.grid: sha256(target)}


def gpu_state() -> str:
    query = "name,driver_version,compute_cap,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate"
    try:
        return run(["nvidia-smi", f"--query-gpu={query}", "--format=csv"]).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable: {error}"


def source_identity() -> dict:
    files = [
        "kernels/cuda/operations/route.cu",
        "include/cugeo/proj/experimental/device/detail/route_row.cuh",
        "include/cugeo/proj/experimental/device/route.cuh",
        "include/cugeo/proj/device_route_experimental.h",
        "experiments/route-staged-fused/runner.cu",
        "experiments/route-staged-fused/measure.py",
    ]
    return {
        "commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT).strip(),
        "working_tree_dirty": bool(
            run(["git", "status", "--porcelain", "--", "."], cwd=ROOT).strip()
        ),
        "files_sha256": {name: sha256(ROOT / name) for name in files},
    }


def proj_identity(library: Path) -> dict:
    linked = [
        line.split("=>")[1].split("(")[0].strip()
        for line in run(["ldd", str(library)]).splitlines()
        if "libproj" in line
    ]
    identity = {"linked": linked}
    if linked:
        identity["sha256"] = sha256(Path(linked[0]))
    try:
        identity["pkg_config_version"] = run(
            ["pkg-config", "--modversion", "proj"]
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        identity["pkg_config_version"] = "unavailable"
    return identity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        default=None,
        help="SASS architecture, such as 110; default: the device's",
    )
    parser.add_argument("--shape", action="append", choices=[s.name for s in SHAPES])
    parser.add_argument("--counts", default=",".join(str(c) for c in COUNTS))
    parser.add_argument("--pairs", default="staged-fused")
    parser.add_argument("--boundaries", default="device-ready,enqueue")
    parser.add_argument("--warmup-pairs", type=int, default=20)
    parser.add_argument("--sample-pairs", type=int, default=102)
    parser.add_argument("--calibration-chunks", type=int, default=8)
    parser.add_argument("--target-ms", type=float, default=0.1)
    parser.add_argument(
        "--maximum-repeats",
        type=int,
        default=64,
        help="staged repeats queue (launches + 1) commands each behind the spin; about 1,000 fit",
    )
    parser.add_argument("--seed", type=int, default=407)
    parser.add_argument("--label", default="run")
    args = parser.parse_args()

    library = args.library.resolve()
    out = args.evidence.resolve()
    if out.is_relative_to(ROOT):
        parser.error("--evidence must be outside the source tree")
    out.mkdir(parents=True, exist_ok=True)
    architecture = args.architecture or run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    ).splitlines()[0].strip().replace(".", "")
    build_dir = out / "build"
    build_dir.mkdir(exist_ok=True)
    build = build_runner(library, build_dir, architecture)
    binary = Path(build["binary"])
    counts = tuple(int(c) for c in args.counts.split(","))

    run_dir = out / args.label
    run_dir.mkdir(exist_ok=True)
    identity = {
        "schema": "cugeo.proj.route-staged-fused-identity.v1",
        "source": source_identity(),
        "library": {"path_name": library.name, "sha256": sha256(library)},
        "proj": proj_identity(library),
        "build": {k: v for k, v in build.items() if k != "binary"},
        "gpu_before": gpu_state(),
        "load_average_before": os.getloadavg(),
        "arguments": {
            k: str(v)
            for k, v in vars(args).items()
            if k not in ("library", "grids", "evidence")
        },
        "shapes": {},
    }
    failed = False
    selected = [s for s in SHAPES if not args.shape or s.name in args.shape]
    for index, shape in enumerate(selected):
        directory, grid_digests = grid_directory(shape, args.grids, out)
        probe = explain(binary, shape, directory, run_dir)
        x, y, z, present, oracle_order = corpus_rows(
            shape, probe["route_explain"], args.seed + index
        )
        corpus = run_dir / f"{shape.name}.corpus.bin"
        write_corpus(corpus, x, y, z, present, oracle_order)
        request = run_dir / f"{shape.name}.request.txt"
        write_request(
            request,
            shape,
            directory,
            corpus,
            counts=counts,
            pairs=args.pairs.split(","),
            boundaries=args.boundaries.split(","),
            warmup=args.warmup_pairs,
            samples=args.sample_pairs,
            args=args,
        )
        response = run_dir / f"{shape.name}.response.json"
        log = run_dir / f"{shape.name}.log"
        started = time.perf_counter()
        with log.open("w") as handle:
            status = subprocess.run(
                [str(binary), str(request), str(response)],
                check=False,
                stdout=handle,
                stderr=subprocess.STDOUT,
            ).returncode
        identity["shapes"][shape.name] = {
            "family": shape.family,
            "source": shape.source,
            "target": shape.target,
            "extra": shape.extra,
            "region": shape.region,
            "notes": shape.notes,
            "grids_sha256": grid_digests,
            "corpus_sha256": sha256(corpus),
            "corpus_rows": CORPUS_ROWS,
            "seed": args.seed + index,
            "exit_status": status,
            "seconds": time.perf_counter() - started,
        }
        print(
            f"{shape.name}: exit {status} in {time.perf_counter() - started:.1f} s",
            flush=True,
        )
        failed |= status != 0
        corpus.unlink()
    identity["gpu_after"] = gpu_state()
    identity["load_average_after"] = os.getloadavg()
    (run_dir / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
