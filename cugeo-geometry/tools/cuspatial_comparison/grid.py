# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cells of the point-in-polygon comparison grid and their deterministic planar inputs (numpy only).

Both engines' processes import this module, so each generates the same cell in memory, chunk by chunk, and
reports the same input digest. Every chunk draws from its own Philox stream keyed by the seed, the input kind
and the chunk index, and uses only `Generator.random` (53-bit doubles), whose bits numpy keeps stable. A chunk
draws its coordinates axis by axis, so a point's coordinates depend on how many points its chunk holds: cells
of different `n` hold different points. A cell's reference sample (`sample_ids`) is therefore chosen from the
cell's own points and polygons, by id.

A cell is written as `key=value` pairs joined by commas (`Cell.spec`):

- `n` points in [0, EXTENT]^2, drawn `d`: `uniform`, `clustered` (64 Gaussian clusters, sigma EXTENT/256,
  clipped to the extent) or `skewed` (each coordinate EXTENT * u^3, dense toward the origin);
- `p` star-shaped polygons of `v` vertices, one per cell of a square grid over the extent, radii 0.55 to 1.0
  of 0.45 of the grid cell, exterior rings counterclockwise or clockwise by a hashed bit of the id; with `h=1`
  each has one regular hole of radius 0.135 of the grid cell, oriented opposite its exterior;
- `ps`, a polygon stride: the cell holds polygons 0, ps, 2 ps, ... of the `p` generated;
- `b=within` or `b=intersects`: the boundary family instead (fixed polygons, points on and one ulp beside
  their boundaries); `n`, `p`, `v`, `d`, `h` and `ps` are then unused.

Point and polygon ids are their generated indexes. Each cell's predicate is ST_Within of point and polygon,
except a boundary cell's, which is `b`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass, fields

import numpy as np

EXTENT = 1000.0
SEED = 2110
CHUNK = 1 << 22
POLYGON_CHUNK = 4096
DISTRIBUTIONS = ("uniform", "clustered", "skewed")
CLUSTERS = 64
SAMPLED_POINTS_TARGET = 1 << 18


@dataclass(frozen=True)
class Cell:
    n: int = 1 << 24
    p: int = 4096
    v: int = 64
    d: str = "uniform"
    h: int = 0
    ps: int = 1
    b: str = ""

    def __post_init__(self) -> None:
        if self.b:
            if self.b not in ("within", "intersects"):
                raise ValueError(f"boundary predicate {self.b!r}: expected within or intersects")
            return
        if self.d not in DISTRIBUTIONS:
            raise ValueError(f"distribution {self.d!r}: expected one of {', '.join(DISTRIBUTIONS)}")
        if not (1 <= self.n < 2**31 and 1 <= self.p < 2**31 and 3 <= self.v and self.h in (0, 1)
                and 1 <= self.ps <= self.p):
            raise ValueError(f"cell out of range: {self}")

    @property
    def predicate(self) -> str:
        return self.b or "within"

    def spec(self) -> str:
        if self.b:
            return f"b={self.b}"
        return ",".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self) if f.name != "b")

    @classmethod
    def parse(cls, text: str) -> "Cell":
        values = {}
        for item in text.split(","):
            key, sep, value = item.partition("=")
            names = {f.name: f.type for f in fields(cls)}
            if not sep or key not in names or key in values:
                raise ValueError(f"cell {text!r}: {item!r} is not one of {', '.join(names)} given once")
            values[key] = value if key in ("d", "b") else int(eval_power(value))
        return cls(**values)

    def polygon_ids(self) -> np.ndarray:
        if self.b:
            return np.arange(len(BOUNDARY_RINGS), dtype=np.int64)
        return np.arange(0, self.p, self.ps, dtype=np.int64)

    def point_count(self) -> int:
        return len(boundary_points()) if self.b else self.n


SAMPLE_POINTS = 1 << 16
SAMPLE_SCAN = CHUNK


def wkb_size(points=0, polygons=0, rings=0, vertices=0):
    """Bytes of the little-endian two-dimensional WKB of that many points and polygons: 21 per point, 9 per
    polygon, 4 per ring and 16 per vertex. Elementwise on numpy arrays."""
    return 21 * points + 9 * polygons + 4 * rings + 16 * vertices


def sample_ids(cell: Cell, budget: int) -> tuple[np.ndarray, np.ndarray]:
    """The (point ids, polygon ids) of the cell's reference sample, both sorted, within `budget` WKB bytes
    (`wkb_size`).

    The sample is a square window W of the polygon grid, centered on the polygon's grid square that holds the
    most of the cell's first SAMPLE_SCAN points. Its polygons are every polygon whose bounding box meets W, and
    its points the lowest-id of those first points inside W (closed), at most SAMPLE_POINTS and as many as the
    budget leaves after the polygons. Every polygon whose box holds a sampled point is therefore in the sample,
    so the sample's pairs are exactly the cell's pairs of the sampled points. W is one grid square, or the
    largest window whose polygons take at most half of `budget`. A boundary cell is its own sample.
    """
    if cell.b:
        return np.arange(cell.point_count(), dtype=np.int64), cell.polygon_ids()
    scanned = points_at(cell, np.arange(min(cell.n, SAMPLE_SCAN)))
    polys = polygons(cell)
    boxes = polygon_boxes(polys)
    grid = math.ceil(math.sqrt(cell.p))
    size = EXTENT / grid
    square = np.minimum(scanned // size, grid - 1).astype(np.int64)
    density = np.bincount(square[:, 0] + square[:, 1] * grid, minlength=grid * grid)[:cell.p]
    densest = int(np.argmax(density))
    col, row = densest % grid, densest // grid
    polygon_bytes = wkb_size(polygons=1, rings=polys.ring_offsets[1:] - polys.ring_offsets[:-1],
                             vertices=np.add.reduceat(polys.vertex_offsets[1:] - polys.vertex_offsets[:-1],
                                                      polys.ring_offsets[:-1]))

    def window(k: int) -> tuple[np.ndarray, np.ndarray, int]:
        lo = np.array([max(col - k // 2, 0), max(row - k // 2, 0)], float) * size
        hi = np.minimum(lo + k * size, EXTENT)
        meets = np.flatnonzero(np.all((boxes[:, :2] <= hi) & (boxes[:, 2:] >= lo), axis=1))
        shapes = int(polygon_bytes[meets].sum())
        room = min(SAMPLE_POINTS, max(0, budget - shapes) // 21)
        inside = np.flatnonzero(np.all((scanned >= lo) & (scanned <= hi), axis=1))[:room]
        return inside.astype(np.int64), polys.ids[meets], wkb_size(points=len(inside)) + shapes

    best = window(1)
    if best[2] > budget or not len(best[0]):
        raise ValueError(f"cell {cell.spec()}: one grid square's polygons leave no room for a point in {budget} "
                         "bytes")
    low, high = 1, grid
    while low < high:
        middle = (low + high + 1) // 2
        candidate = window(middle)
        if candidate[2] - wkb_size(points=len(candidate[0])) <= budget // 2:
            low, best = middle, candidate
        else:
            high = middle - 1
    return best[0], best[1]


def polygon_boxes(polys: "Polygons") -> np.ndarray:
    """Each polygon's (xmin, ymin, xmax, ymax) over its vertices."""
    starts = polys.vertex_offsets[polys.ring_offsets[:-1]]
    return np.stack([np.minimum.reduceat(polys.x, starts), np.minimum.reduceat(polys.y, starts),
                     np.maximum.reduceat(polys.x, starts), np.maximum.reduceat(polys.y, starts)], axis=1)


def eval_power(value: str) -> int:
    """An integer written as digits or as `2^k`."""
    base, sep, exponent = value.partition("^")
    return int(base) ** int(exponent) if sep else int(value)


def generator(*key: int) -> np.random.Generator:
    return np.random.Generator(np.random.Philox(np.random.SeedSequence([SEED, *key])))


def chunk_xy(cell: Cell, index: int) -> tuple[np.ndarray, np.ndarray]:
    """x and y of the cell's points index * CHUNK onward, at most CHUNK of them."""
    if cell.b:
        xy = boundary_points()
        return xy[:, 0].copy(), xy[:, 1].copy()
    rows = min(CHUNK, cell.n - index * CHUNK)
    kind = DISTRIBUTIONS.index(cell.d)
    u = generator(0, kind, index).random((4 if cell.d == "clustered" else 2, rows))
    if cell.d == "uniform":
        return EXTENT * u[0], EXTENT * u[1]
    if cell.d == "skewed":
        return EXTENT * u[0] ** 3, EXTENT * u[1] ** 3
    centers = generator(1, 0).random((CLUSTERS, 2)) * 0.8 * EXTENT + 0.1 * EXTENT
    which = np.minimum((u[0] * CLUSTERS).astype(np.int64), CLUSTERS - 1)
    radius = np.sqrt(-2.0 * np.log1p(-u[1])) * (EXTENT / 256)
    return (np.clip(centers[which, 0] + radius * np.cos(2 * math.pi * u[2]), 0.0, EXTENT),
            np.clip(centers[which, 1] + radius * np.sin(2 * math.pi * u[3]), 0.0, EXTENT))


def point_chunks(cell: Cell, chunk: int = CHUNK) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """(first id, x, y) of each chunk of the cell's points, in id order."""
    for index in range(0, 1 if cell.b else math.ceil(cell.n / CHUNK)):
        x, y = chunk_xy(cell, index)
        for start in range(0, len(x), chunk):
            yield index * CHUNK + start, x[start:start + chunk], y[start:start + chunk]


def points_at(cell: Cell, ids: np.ndarray) -> np.ndarray:
    """The (x, y) rows of the points `ids`, generating only the chunks that hold them."""
    ids = np.asarray(ids, np.int64)
    out = np.empty((len(ids), 2))
    for index in np.unique(ids // CHUNK):
        x, y = chunk_xy(cell, int(index))
        mine = ids // CHUNK == index
        out[mine, 0], out[mine, 1] = x[ids[mine] - index * CHUNK], y[ids[mine] - index * CHUNK]
    return out


@dataclass
class Polygons:
    """Single-part polygons, GeoArrow-shaped: polygon i holds rings ring_offsets[i]:ring_offsets[i + 1], and
    ring r holds vertices vertex_offsets[r]:vertex_offsets[r + 1] of x and y, each ring closed."""
    ids: np.ndarray
    ring_offsets: np.ndarray
    vertex_offsets: np.ndarray
    x: np.ndarray
    y: np.ndarray


def polygons(cell: Cell) -> Polygons:
    if cell.b:
        rings = [[np.asarray(r, float) for r in poly] for poly in BOUNDARY_RINGS]
        return assemble(cell.polygon_ids(), rings)
    ids = cell.polygon_ids()
    grid = math.ceil(math.sqrt(cell.p))
    size = EXTENT / grid
    angles = np.linspace(0.0, 2 * math.pi, cell.v, endpoint=False)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    radii = np.empty((len(ids), cell.v))
    for chunk in np.unique(ids // POLYGON_CHUNK):
        drawn = generator(2, cell.p, cell.v, int(chunk)).random((POLYGON_CHUNK, cell.v))
        mine = ids // POLYGON_CHUNK == chunk
        radii[mine] = drawn[ids[mine] % POLYGON_CHUNK]
    centers = np.stack([(ids % grid + 0.5) * size, (ids // grid + 0.5) * size], axis=1)
    outer = centers[:, None, :] + (0.45 * size * (0.55 + 0.45 * radii))[:, :, None] * unit[None]
    inner = centers[:, None, :] + 0.135 * size * unit[None, ::-1]
    flip = orientation_flipped(ids)
    outer[flip], inner[flip] = outer[flip, ::-1], inner[flip, ::-1]
    rings = [outer, inner] if cell.h else [outer]
    closed = [np.concatenate([r, r[:, :1]], axis=1) for r in rings]
    coords = np.stack(closed, axis=1).reshape(-1, 2)
    count = len(rings)
    return Polygons(ids, np.arange(0, len(ids) * count + 1, count, dtype=np.int64),
                    np.arange(0, len(ids) * count * (cell.v + 1) + 1, cell.v + 1, dtype=np.int64),
                    coords[:, 0].copy(), coords[:, 1].copy())


def select(polys: Polygons, ids: np.ndarray) -> Polygons:
    """The polygons `ids` of `polys`, in the order given; KeyError when one is not in `polys`."""
    index = np.searchsorted(polys.ids, ids)
    if np.any(index >= len(polys.ids)) or np.any(polys.ids[np.minimum(index, len(polys.ids) - 1)] != ids):
        raise KeyError("a polygon id is not in the cell")
    rings = [[np.stack([polys.x[a:b], polys.y[a:b]], axis=1)
              for a, b in zip(polys.vertex_offsets[polys.ring_offsets[i]:polys.ring_offsets[i + 1]],
                              polys.vertex_offsets[polys.ring_offsets[i] + 1:polys.ring_offsets[i + 1] + 1])]
             for i in index]
    return assemble(np.asarray(ids, np.int64), rings) if len(rings) else Polygons(
        np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(0), np.zeros(0))


def orientation_flipped(ids: np.ndarray) -> np.ndarray:
    """Whether each polygon's exterior runs clockwise: one bit of a multiplicative hash of its id, so every
    stride of ids keeps both orientations."""
    return ((ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) & np.uint64(1) == 1


def assemble(ids: np.ndarray, polys: list[list[np.ndarray]]) -> Polygons:
    rings = [ring for poly in polys for ring in poly]
    ring_offsets = np.concatenate([[0], np.cumsum([len(p) for p in polys])]).astype(np.int64)
    vertex_offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])]).astype(np.int64)
    coords = np.concatenate(rings)
    return Polygons(ids, ring_offsets, vertex_offsets, coords[:, 0].copy(), coords[:, 1].copy())


BOUNDARY_RINGS = (
    [[(0, 0), (8, 0), (8, 8), (0, 8), (0, 0)]],
    [[(8, 0), (16, 0), (16, 8), (8, 8), (8, 0)]],
    [[(0, 8), (8, 8), (0, 16), (0, 8)]],
    [[(16, 0), (32, 0), (32, 16), (16, 16), (16, 0)], [(20, 4), (20, 12), (28, 12), (28, 4), (20, 4)]],
)


def boundary_points() -> np.ndarray:
    """Each ring's vertices, edge midpoints and quarter points, those points one ulp away along each axis,
    and clear interior and exterior points, sorted and unique."""
    base = []
    for poly in BOUNDARY_RINGS:
        for ring in poly:
            coords = np.asarray(ring, float)
            base.extend([coords[:-1], (coords[:-1] + coords[1:]) / 2, coords[:-1] + (coords[1:] - coords[:-1]) / 4])
    base = np.unique(np.concatenate(base), axis=0)
    moved = [base]
    for axis in (0, 1):
        for direction in (-np.inf, np.inf):
            shifted = base.copy()
            shifted[:, axis] = np.nextafter(shifted[:, axis], direction)
            moved.append(shifted)
    moved.append(np.array([[4.0, 4.0], [12.0, 4.0], [2.0, 10.0], [18.0, 2.0], [24.0, 8.0], [40.0, 40.0]]))
    return np.unique(np.concatenate(moved), axis=0)


def points_digest(cell: Cell) -> str:
    """SHA-256 over each chunk's little-endian x bytes then y bytes, in id order."""
    digest = hashlib.sha256()
    for _, x, y in point_chunks(cell):
        digest.update(np.ascontiguousarray(x, "<f8").tobytes())
        digest.update(np.ascontiguousarray(y, "<f8").tobytes())
    return digest.hexdigest()


def subset_points_digest(ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> str:
    """SHA-256 over a point subset's ids, x and y, little-endian, in the order given."""
    digest = hashlib.sha256()
    for array, kind in ((ids, "<i8"), (x, "<f8"), (y, "<f8")):
        digest.update(np.ascontiguousarray(array, kind).tobytes())
    return digest.hexdigest()


def polygons_digest(polys: Polygons) -> str:
    """SHA-256 over ids, ring offsets, vertex offsets, x and y, little-endian."""
    digest = hashlib.sha256()
    for array, kind in ((polys.ids, "<i8"), (polys.ring_offsets, "<i8"), (polys.vertex_offsets, "<i8"),
                        (polys.x, "<f8"), (polys.y, "<f8")):
        digest.update(np.ascontiguousarray(array, kind).tobytes())
    return digest.hexdigest()


def sample_stride(cell: Cell) -> int:
    """The point-id stride of the pairs a full-size run keeps: every pair of a point whose id it divides."""
    return max(1, cell.point_count() // SAMPLED_POINTS_TARGET)


def pair_digest(point_ids: np.ndarray, poly_ids: np.ndarray) -> str:
    """SHA-256 of the (point_id, poly_id) int64 pairs, sorted by point then polygon, little-endian."""
    order = np.lexsort((poly_ids, point_ids))
    pairs = np.stack([np.asarray(point_ids)[order], np.asarray(poly_ids)[order]], axis=1).astype("<i8")
    return hashlib.sha256(np.ascontiguousarray(pairs).tobytes()).hexdigest()
