#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check cuGeo/cuSpatial point-in-polygon records against independent sample pairs.

Reads OUT/records.jsonl and optional OUT/samples with caller-supplied
postgis.parquet; runs no reference. Samples must be bit-exact subsets of
their full-size inputs. Pair comparisons are bags, including multiplicity.
cuGeo samples must equal the independent SQL pairs. Full-size differences
without a deciding reference are UNDECIDED, including equal sampled pairs
with different counts. Unstable cuGeo results fail.

Sample classes are boundary, precision (within 1e-9 of extent), holes,
orientation, other. Orientation requires differences on clockwise polygons,
none on any counter-clockwise polygon, and at least one counter-clockwise control.
Tab-separated cell verdicts: exit 0 for all compared cells passing; 1 for
differences, unstable/error samples or UNDECIDED; 2 for malformed/missing
evidence, inconsistent inputs/digests, or no comparisons.

    check.py --out OUT
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuspatial_comparison import grid, workloads  # noqa: E402

HEX = re.compile(r"[0-9a-f]{64}")
SIDES = ("cuspatial", "cugeo")
STATUSES = {"cuspatial": ("ok", "out_of_memory", "size_limit", "invalid_output", "error"),
            "cugeo": ("ok", "out_of_memory", "error")}
CLASSES = ("boundary", "precision", "holes", "orientation", "other")

Pair = tuple[int, int]


class Unrecognized(Exception):
    """Input the checker does not recognize or cannot read: exit 2."""


def recognized(record) -> bool:
    if not isinstance(record, dict) or record.get("record") != 1 or record.get("side") not in SIDES:
        return False
    if (record.get("status") not in STATUSES[record["side"]] or not isinstance(record.get("cell"), str)
            or not isinstance(record.get("sample"), bool)):
        return False
    try:
        grid.Cell.parse(record["cell"])
    except (ValueError, TypeError):
        return False
    if record["status"] != "ok":
        return True
    iterations = record.get("iterations")
    context = record.get("context")
    return (all(isinstance(record.get(k), str) and HEX.fullmatch(record[k]) for k in ("points_digest",
                                                                                    "polygons_digest"))
            and isinstance(context, dict) and isinstance(context.get("pairs_file"), str)
            and type(record.get("sample_stride")) is int and record["sample_stride"] >= 1
            and isinstance(iterations, list) and iterations
            and all(isinstance(i, dict) and type(i.get("pairs")) is int and i["pairs"] >= 0
                    and isinstance(i.get("pair_digest"), str) and HEX.fullmatch(i["pair_digest"])
                    for i in iterations))


def read_records(path: Path, sample: bool) -> list[dict]:
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise Unrecognized(f"{path}: unreadable ({error})") from error
    records = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except ValueError as error:
            raise Unrecognized(f"{path}:{number}: not JSON") from error
        if not recognized(record):
            raise Unrecognized(f"{path}:{number}: not a record this checker recognizes")
        if record["sample"] != sample:
            raise Unrecognized(f"{path}:{number}: a {'sample' if record['sample'] else 'full-size'} record here")
        records.append(record)
    return records


def read_pairs(path: Path) -> np.ndarray:
    """(point_id, poly_id) rows, lexsorted; Unrecognized unless both columns are integers that int64 holds."""
    try:
        table = pq.ParquetFile(path).read()
    except (OSError, ValueError) as error:
        raise Unrecognized(f"{path}: unreadable ({error})") from error
    if table.column_names != ["point_id", "poly_id"]:
        raise Unrecognized(f"{path}: columns {table.column_names}, expected point_id and poly_id")
    columns = []
    for name in ("point_id", "poly_id"):
        column = table.column(name)
        if not pa.types.is_integer(column.type) or column.null_count:
            raise Unrecognized(f"{path}: {name} is {column.type} with {column.null_count} nulls, expected integers")
        try:
            columns.append(column.cast(pa.int64(), safe=True).to_numpy())
        except pa.ArrowInvalid as error:
            raise Unrecognized(f"{path}: {name} does not fit int64 ({error})") from error
    pairs = np.stack(columns, axis=1).reshape(-1, 2)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def side_pairs(out: Path, records: list[dict]) -> np.ndarray | None:
    """The pairs the side's first `ok` record kept, None without one, after checking every `ok` record's pairs
    file holds its iteration 0 digest and, at sample stride 1, its pair count."""
    kept = []
    for record in records:
        if record["status"] != "ok":
            continue
        first = record["iterations"][0]
        pairs = read_pairs(out / record["context"]["pairs_file"])
        where = f"{record['side']} {record['cell']} rep {record['context'].get('rep')}"
        if grid.pair_digest(pairs[:, 0], pairs[:, 1]) != first["pair_digest"]:
            raise Unrecognized(f"{where}: pairs file does not hold its digest")
        if record["sample_stride"] == 1 and len(pairs) != first["pairs"]:
            raise Unrecognized(f"{where}: pairs file holds {len(pairs)} pairs, the record {first['pairs']}")
        kept.append(pairs)
    return kept[0] if kept else None


def unstable(records: list[dict]) -> str:
    """Empty when every iteration of every record of a side has the same pair count and digest, else the
    distinct pair counts it returned."""
    runs = {(i["pairs"], i["pair_digest"]) for r in records for i in r["iterations"]}
    return "" if len(runs) == 1 else "unstable counts " + "/".join(str(c) for c in sorted({c for c, _ in runs}))


def bag(pairs: np.ndarray) -> Counter[Pair]:
    return Counter(map(tuple, pairs.tolist()))


def difference(found: Counter[Pair], truth: Counter[Pair]) -> tuple[int, int, list[Pair]]:
    """Extra and missing pair counts of `found` against `truth`, and the distinct pairs whose count differs."""
    extra, missing = found - truth, truth - found
    return sum(extra.values()), sum(missing.values()), sorted(set(extra) | set(missing))


def polygon_shape(polys: grid.Polygons, poly_id: int) -> shapely.Polygon:
    index = int(np.searchsorted(polys.ids, poly_id))
    if index >= len(polys.ids) or polys.ids[index] != poly_id:
        raise Unrecognized(f"polygon {poly_id} is not in the input")
    rings = [np.stack([polys.x[a:b], polys.y[a:b]], axis=1)
             for a, b in zip(polys.vertex_offsets[polys.ring_offsets[index]:polys.ring_offsets[index + 1]],
                             polys.vertex_offsets[polys.ring_offsets[index] + 1:polys.ring_offsets[index + 1] + 1])]
    return shapely.Polygon(rings[0], rings[1:])


def clockwise(polys: grid.Polygons) -> np.ndarray:
    """Whether each polygon's exterior ring runs clockwise (negative shoelace area)."""
    if not len(polys.ids):
        return np.zeros(0, bool)
    cross = np.append(polys.x[:-1] * polys.y[1:] - polys.x[1:] * polys.y[:-1], 0.0)
    cross[polys.vertex_offsets[1:] - 1] = 0.0
    rings = np.add.reduceat(cross, polys.vertex_offsets[:-1])
    return rings[polys.ring_offsets[:-1]] < 0


def classify(cell: grid.Cell, polys: grid.Polygons, found: Counter[Pair], truth: Counter[Pair]) -> dict[str, int]:
    """Counts by class of the distinct pairs on which `found` and `truth` differ (module docstring)."""
    counts = dict.fromkeys(CLASSES, 0)
    _, _, differing = difference(found, truth)
    if not differing:
        return counts
    xy = grid.points_at(cell, np.array([p for p, _ in differing], np.int64))
    rest = []
    for (_, poly_id), (x, y) in zip(differing, xy):
        polygon = polygon_shape(polys, poly_id)
        point = shapely.Point(x, y)
        if polygon.boundary.intersects(point):
            counts["boundary"] += 1
        elif polygon.boundary.distance(point) <= 1e-9 * grid.EXTENT:
            counts["precision"] += 1
        elif any(shapely.Polygon(ring).intersects(point) for ring in polygon.interiors):
            counts["holes"] += 1
        else:
            rest.append(poly_id)
    if rest:
        cw = set(polys.ids[clockwise(polys)].tolist())

        def on(pairs: Counter[Pair], turning: bool) -> Counter[Pair]:
            return Counter({k: v for k, v in pairs.items() if (k[1] in cw) == turning})

        evidence = (all(z in cw for z in rest) and bool(on(truth, False)) and on(found, False) == on(truth, False)
                    and not on(found, True) & on(truth, True))
        counts["orientation" if evidence else "other"] += len(rest)
    return counts


def by_cell(records: list[dict]) -> dict[str, dict[str, list[dict]]]:
    cells: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {side: [] for side in SIDES})
    for record in records:
        cells[record["cell"]][record["side"]].append(record)
    return cells


def statuses(sides: dict[str, list[dict]]) -> dict[str, str]:
    """`error` for a side with any error record, else `ok` when every record is ok, else the first other
    status; `missing` without records."""
    out = {}
    for side, records in sides.items():
        bad = [r["status"] for r in records if r["status"] != "ok"]
        out[side] = ("missing" if not records else "error" if "error" in bad else bad[0] if bad else "ok")
    return out


def same_input(cell: str, sides: dict[str, list[dict]]) -> tuple[str, str] | None:
    ok = [r for rs in sides.values() for r in rs if r["status"] == "ok"]
    digests = {(r["points_digest"], r["polygons_digest"]) for r in ok}
    if len(digests) > 1:
        raise Unrecognized(f"{cell}: records disagree on their input digests")
    if len({r["sample_stride"] for r in ok}) > 1:
        raise Unrecognized(f"{cell}: records kept pairs at different sample strides")
    return next(iter(digests), None)


def subset(directory: Path, recorded: str) -> tuple[dict, grid.Polygons]:
    """The sample's manifest and polygons, after checking that the manifest names the `recorded` cell, that
    the sample holds that cell's own points and polygons by id, and that the manifest's counts and digests are
    the sample's; Unrecognized otherwise."""
    try:
        manifest, ids, x, y, polys = workloads.read_sample(directory)
        cell = grid.Cell.parse(manifest["cell"])
    except (workloads.NotASample, KeyError, TypeError, ValueError) as error:
        raise Unrecognized(f"{directory}: not a readable sample ({error})") from error
    if cell != grid.Cell.parse(recorded):
        raise Unrecognized(f"{directory.name}: the sample's manifest names {cell.spec()}, the records {recorded}")
    where = f"{directory.name}: the sample is not a subset of {cell.spec()}'s input"
    if (manifest.get("predicate") != cell.predicate or np.any(np.diff(ids) <= 0) or np.any(np.diff(polys.ids) <= 0)
            or (len(ids) and (ids[0] < 0 or ids[-1] >= cell.point_count()))):
        raise Unrecognized(f"{where}: ids out of order or range, or another predicate")
    own = grid.points_at(cell, ids)
    if not (np.array_equal(own[:, 0].view(np.uint64), x.view(np.uint64))
            and np.array_equal(own[:, 1].view(np.uint64), y.view(np.uint64))):
        raise Unrecognized(f"{where}: its points are not the cell's points of those ids")
    try:
        cells = grid.select(grid.polygons(cell), polys.ids)
    except KeyError as error:
        raise Unrecognized(f"{where}: polygon {error} is not the cell's") from error
    if not all(np.array_equal(np.asarray(a).view(np.uint64) if np.asarray(a).dtype == np.float64 else a,
                              np.asarray(b).view(np.uint64) if np.asarray(b).dtype == np.float64 else b)
               for a, b in ((cells.ring_offsets, polys.ring_offsets), (cells.vertex_offsets, polys.vertex_offsets),
                            (cells.x, polys.x), (cells.y, polys.y))):
        raise Unrecognized(f"{where}: its polygons are not the cell's polygons of those ids")
    if (manifest.get("points") != len(ids) or manifest.get("polygons") != len(polys.ids)
            or manifest.get("points_digest") != grid.subset_points_digest(ids, x, y)
            or manifest.get("polygons_digest") != grid.polygons_digest(polys)):
        raise Unrecognized(f"{directory.name}: the manifest's counts or digests are not the sample's")
    return manifest, polys


def check_sample(out: Path, cell: str, sides: dict[str, list[dict]]) -> tuple[list[str], int, bool]:
    state = statuses(sides)
    digests = same_input(cell, sides)
    if any(r["sample_stride"] != 1 for rs in sides.values() for r in rs if r["status"] == "ok"):
        raise Unrecognized(f"{cell}: a record kept a strided sample of a reference sample")
    kept = {side: side_pairs(out, sides[side]) for side in SIDES}
    manifest, polys = subset(out / cell, cell)
    if digests is not None and digests != (manifest["points_digest"], manifest["polygons_digest"]):
        raise Unrecognized(f"{cell}: the records' input is not the sample PostGIS graded")
    oracle = bag(read_pairs(out / cell / "postgis.parquet"))
    spec = grid.Cell.parse(cell)
    verdicts, failed = {}, int("error" in state.values())
    for side in SIDES:
        if state[side] != "ok":
            verdicts[side] = state[side]
            failed |= int(side == "cugeo" or state[side] in ("error", "missing"))
            continue
        found = bag(kept[side])
        extra, missing, _ = difference(found, oracle)
        shaky = unstable(sides[side])
        if side == "cugeo":
            verdicts[side] = (f"UNSTABLE {shaky}" if shaky else "match" if not (extra or missing)
                              else f"MISMATCH extra {extra} missing {missing}")
            failed |= int(bool(extra or missing or shaky))
        elif shaky:
            verdicts[side] = shaky
        else:
            classes = classify(spec, polys, found, oracle)
            verdicts[side] = ("match" if not (extra or missing) else
                              f"differs extra {extra} missing {missing} "
                              + " ".join(f"{k} {v}" for k, v in classes.items() if v))
    done = any(state[side] == "ok" for side in SIDES)
    return [cell, f"postgis {sum(oracle.values())} pairs", verdicts["cugeo"], verdicts["cuspatial"]], failed, done


def check_full(out: Path, cell: str, sides: dict[str, list[dict]]) -> tuple[list[str], int, bool]:
    state = statuses(sides)
    same_input(cell, sides)
    kept = {side: side_pairs(out, sides[side]) for side in SIDES}
    failed = int("error" in state.values())
    if state["cugeo"] != "ok" or state["cuspatial"] != "ok":
        return [cell, "not compared", state["cugeo"], state["cuspatial"]], failed, False
    counts = {side: sides[side][0]["iterations"][0]["pairs"] for side in SIDES}
    pairs = {side: bag(kept[side]) for side in SIDES}
    shaky = {side: unstable(sides[side]) for side in SIDES}
    failed |= int(bool(shaky["cugeo"]))
    flag = f" UNSTABLE {shaky['cugeo']}" if shaky["cugeo"] else ""
    if counts["cugeo"] == counts["cuspatial"] and pairs["cugeo"] == pairs["cuspatial"]:
        return [cell, f"cuspatial {counts['cugeo']} pairs", "match" + flag,
                shaky["cuspatial"] or "match"], failed, True
    _, _, disputed = difference(pairs["cugeo"], pairs["cuspatial"])
    spatial = (shaky["cuspatial"] or f"differs count {counts['cuspatial']} vs {counts['cugeo']}")
    if not disputed:
        return [cell, "cuspatial", f"UNDECIDED count {counts['cugeo']} vs {counts['cuspatial']}" + flag,
                spatial], 1, True
    return [cell, "cuspatial", f"UNDECIDED {len(disputed)} disputed pairs" + flag, spatial], 1, True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    failed, compared = 0, 0
    try:
        for base, sample in ((args.out, False), (args.out / "samples", True)):
            path = base / "records.jsonl"
            if not path.exists():
                continue
            for cell, sides in sorted(by_cell(read_records(path, sample)).items()):
                line, bad, done = (check_sample if sample else check_full)(base, cell, sides)
                compared += int(done)
                failed |= bad
                print("\t".join(line), flush=True)
    except Unrecognized as error:
        print(f"check: {error}", file=sys.stderr)
        return 2
    if not compared:
        print("check: nothing was compared", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
