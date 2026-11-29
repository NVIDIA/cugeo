# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand corrected-boundary composition/transparency check on original inputs.

Separate full-domain native single-product primitives supply seven-field rows.
A scalar host scan selects complete rows; native terrain/correction primitives
consume the composed halo on the unchanged full correction domain. This checks
composition, not independent physical, interpolation or atmospheric truth.
"""

import argparse
import copy
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

import numpy as np

MODES = ("nearest", "bilinear")
ANGLES = {"solar_zenith", "relative_azimuth", "grid_solar_azimuth", "viewing_zenith"}
FIELDS = ("solar_zenith", "relative_azimuth", "grid_solar_azimuth", "elevation_m",
          "elevation_km", "illumination", "viewing_zenith")
OUTPUTS = {"surface", "encoded", "status", "validity", "toa", "source_toa",
           "solar_vectors", *FIELDS[:5]}
FORBIDDEN = {"osgeo", "rasterio", "scipy", "erfa", "pyerfa"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_complete(candidates):
    """Scalar first-complete Float32 [product,7,height,width] oracle; gaps NaN/-1."""
    values = np.asarray(candidates)
    if values.dtype != np.float32 or values.ndim != 4 or values.shape[1] != 7 or not all(values.shape):
        raise ValueError("Expected nonempty Float32 product/seven-fields/height/width")
    output = np.full(values.shape[1:], np.nan, np.float32)
    selected = np.full(values.shape[2:], -1, np.int32)
    for at in np.ndindex(selected.shape):
        for index, product in enumerate(values):
            row = product[(slice(None), *at)]
            if all(math.isfinite(v) for v in row):
                output[(slice(None), *at)] = row
                selected[at] = index
                break
    return output, selected


def regions(destination, axis, coordinate):
    """Pixel-center side/seam masks in a north-up destination's projected units."""
    transform = destination["transform"]
    width, height = destination["width"], destination["height"]
    if (axis not in ("x", "y") or not math.isfinite(coordinate) or min(width, height) <= 0
            or not np.isfinite(transform).all() or transform[2] != 0 or transform[4] != 0
            or transform[1] <= 0 or transform[5] != -transform[1]):
        raise ValueError("Boundary check requires finite square north-up registration")
    yy, xx = np.indices((height, width))
    location = (transform[0] + (xx + .5) * transform[1] if axis == "x" else
                transform[3] + (yy + .5) * transform[5])
    sides = (location < coordinate, location > coordinate)
    seam = np.abs(location - coordinate) <= transform[1]
    if not all((side & seam).any() for side in sides):
        raise ValueError("Destination must sample both sides immediately beside the boundary")
    return sides, seam


def compare_array(actual, expected, name, shape):
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not actual.size:
        raise AssertionError(f"Shape/dtype/empty mismatch: {name}")
    if name == "validity":
        count = math.prod(shape)
        if actual.dtype != np.uint8 or actual.size != (count + 7) // 8:
            raise AssertionError("Invalid packed validity extent/type")
        np.testing.assert_array_equal(np.unpackbits(actual, bitorder="little")[:count],
                                      np.unpackbits(expected, bitorder="little")[:count])
        delta = 0.
    elif actual.dtype.kind in "bui":
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        delta = 0.
    elif actual.dtype.kind == "f":
        valid = np.isfinite(expected)
        if not valid.any():
            raise AssertionError(f"Empty finite comparison: {name}")
        np.testing.assert_array_equal(np.isfinite(actual), valid, err_msg=name)
        tolerance = 5e-5 if name in ANGLES else 1e-6
        if name == "illumination":
            tolerance = 2e-7
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True, err_msg=name)
        delta = float(np.max(np.abs(actual[valid] - expected[valid])))
    else:
        raise AssertionError(f"Unknown comparison dtype: {name}/{actual.dtype}")
    return {"elements": actual.size, "dtype": str(actual.dtype), "max_abs_error": delta,
            "sha256": hashlib.sha256(actual.tobytes()).hexdigest()}


def check_final_validity(outputs, shape):
    """Independently require finite surface == successful status == live bitmap."""
    for mode in MODES:
        surface, status = outputs[f"{mode}/surface"], outputs[f"{mode}/status"]
        bits = np.unpackbits(outputs[f"{mode}/validity"], bitorder="little")[:math.prod(shape)].reshape(shape)
        np.testing.assert_array_equal(np.isfinite(surface), status == 0, err_msg=f"{mode} finite/status")
        np.testing.assert_array_equal(bits, status == 0, err_msg=f"{mode} bitmap/status")
        np.testing.assert_array_equal(np.isnan(surface), status != 0, err_msg=f"{mode} invalid NaN")
        np.testing.assert_array_equal(outputs[f"{mode}/encoded"] == 0, status != 0, err_msg=f"{mode} encoded NoData")


def compare_outputs(actual, expected, destination, axis, coordinate):
    required = {f"{mode}/{name}" for mode in MODES for name in OUTPUTS}
    if set(actual) != required or set(expected) != required:
        raise AssertionError("Missing or unknown corrected output inventory")
    shape = (destination["height"], destination["width"])
    sides, seam = regions(destination, axis, coordinate)
    dtypes = {name: np.dtype("float32") for name in OUTPUTS}
    dtypes.update(encoded=np.dtype("uint16"), status=np.dtype("uint8"),
                  validity=np.dtype("uint8"), solar_vectors=np.dtype("float64"))
    for key in required:
        name = key.split("/")[1]
        if actual[key].dtype != dtypes[name]:
            raise AssertionError(f"Output contract dtype mismatch: {key}")
        if name not in ("source_toa", "solar_vectors", "validity") and actual[key].shape != shape:
            raise AssertionError(f"Output contract shape mismatch: {key}")
    check_final_validity(actual, shape)
    check_final_validity(expected, shape)
    checks = {key: compare_array(actual[key], expected[key], key.split("/")[1], shape)
              for key in sorted(required)}
    populations = {}
    for mode in MODES:
        surface, status = actual[f"{mode}/surface"], actual[f"{mode}/status"]
        if surface.shape != shape or status.shape != shape or status.dtype != np.uint8:
            raise AssertionError("Corrected surface/status registration mismatch")
        valid = np.isfinite(surface) & (status == 0)
        counts = [[int((valid & side).sum()), int((valid & side & seam).sum())] for side in sides]
        if not all(total and edge for total, edge in counts):
            raise AssertionError("No accepted corrected pixels on a side or at the seam")
        populations[mode] = {"less": counts[0], "greater": counts[1]}
    return {"arrays": checks, "accepted_total_and_seam": populations}


def check_registration(actual, expected):
    for field in ("registration", "grid_shape"):
        if field not in actual or actual[field] != expected.get(field):
            raise AssertionError(f"Physical registration mismatch: {field}")


def mean_configuration(configuration):
    result = copy.deepcopy(configuration)
    result["geometry"].pop("viewing", None)
    result["geometry"].pop("detector", None)
    return result


def check_baseline(report, baseline_input, configuration, grid_step):
    if (report.get("passed") is not True or not re.fullmatch(r"[0-9a-f]{40}", report.get("source_head", ""))
            or report.get("global_correction_context_preserved") is not True
            or report.get("native_owners_closed_before_comparison") is not True):
        raise ValueError("Baseline needs committed source and closed-owner full-context evidence")
    if mean_configuration(baseline_input) != mean_configuration(configuration):
        raise ValueError("Baseline input/closure differs")
    for name, wanted in (("destination", configuration["destination"]), ("correction", "terrain"),
                         ("ordering", "ortho-first"), ("grid_step", grid_step),
                         ("candidate_primary", configuration["l1c"]),
                         ("candidate_neighbor", configuration["l1c_neighbors"])):
        if report.get(name) != wanted:
            raise ValueError(f"Baseline context differs: {name}")


def check_baseline_arrays(report, arrays):
    manifest = report["checks"]
    if set(manifest) != set(arrays) or not arrays:
        raise ValueError("Baseline manifest/archive population differs")
    for key, array in arrays.items():
        record = manifest[key]
        if (record["elements"] != array.size or record["dtype"] != str(array.dtype)
                or record["sha256"] != hashlib.sha256(array.tobytes()).hexdigest()):
            raise ValueError(f"Baseline archive does not match committed-run manifest: {key}")


def xml_value(root, name):
    found = [n for n in root.iter() if n.tag.rsplit("}", 1)[-1] == name]
    if len(found) != 1:
        raise ValueError(f"Expected one XML {name}")
    return found[0].text.strip()


def input_provenance(configuration, axis, coordinate, detector):
    roots = [Path(p).resolve() for p in (configuration["l1c"], *configuration["l1c_neighbors"])]
    if len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError("Declare a primary and distinct ordered neighboring products")
    if (configuration["geometry"].get("source_solar", "l1b") != "l1b"
            or configuration["geometry"].get("solar", "spatial") != "spatial"):
        raise ValueError("This boundary control requires spatial solar and L1B source illumination")
    identities = configuration["geometry"]["resource_sha256"]
    for path, wanted in identities.items():
        if sha(path) != wanted:
            raise ValueError(f"Changed supplied geometry resource: {path}")
    metadata = list(Path(configuration["paths"]["granule"]).glob("*MTD_L1B_GR*.xml"))
    if len(metadata) != 1 or int(xml_value(ET.parse(metadata[0]).getroot(), "DETECTOR_ID")) != detector:
        raise ValueError("Explicit detector differs from original L1B metadata")
    products = []
    for root in roots:
        tiles = list(root.glob("GRANULE/*/MTD_TL.xml"))
        if len(tiles) != 1:
            raise ValueError("Select one original tile per product")
        tile = ET.parse(tiles[0]).getroot()
        if xml_value(tile, "HORIZONTAL_CS_CODE") != configuration["destination"]["crs"]:
            raise ValueError("Boundary coordinates require product/destination CRS equality")
        positions = [n for n in tile.iter() if n.tag.rsplit("}", 1)[-1] == "Geoposition"]
        position = next(n for n in positions if n.get("resolution") == "10")
        size = next(n for n in tile.iter() if n.tag.rsplit("}", 1)[-1] == "Size" and n.get("resolution") == "10")
        left, top = (float(xml_value(position, name)) for name in ("ULX", "ULY"))
        right = left + float(xml_value(size, "NCOLS")) * float(xml_value(position, "XDIM"))
        bottom = top + float(xml_value(size, "NROWS")) * float(xml_value(position, "YDIM"))
        paths = (root / "MTD_MSIL1C.xml", tiles[0])
        if any(str(p) not in identities for p in paths):
            raise ValueError("Original product/tile XML identities must be declared")
        products.append({"root": str(root), "extent": [left, bottom, right, top],
                         "xml": {str(p): sha(p) for p in paths}})
    primary = products[0]["extent"]
    if coordinate not in ((primary[0], primary[2]) if axis == "x" else (primary[1], primary[3])):
        raise ValueError("Declared boundary is not an original primary XML image edge")
    regions(configuration["destination"], axis, coordinate)
    return {"products": products, "resources": identities,
            "detector": detector, "l1b_metadata": {str(metadata[0]): sha(metadata[0])}}


def closed(tile):
    if not tile._closed or tile.plan._handle or tile.prepared._handle:
        raise AssertionError("A native geometry owner remained open")


def primitive_rows(configuration, stream):
    import cupy as cp
    from geometry import BANDS, _TileGeometry

    roots = [Path(p).resolve() for p in (configuration["l1c"], *configuration["l1c_neighbors"])]
    band = configuration["calibration"]["band"]
    rows, receipts = [], []
    for root in roots:
        child = copy.deepcopy(configuration)
        child.update(l1c=str(root))
        child.pop("l1c_neighbors")
        child["geometry"]["resource_sha256"] = {
            p: h for p, h in configuration["geometry"]["resource_sha256"].items()
            if Path(p).resolve().is_relative_to(root) or not any(Path(p).resolve().is_relative_to(r) for r in roots)
        }
        with stream, _TileGeometry(child, stream=stream) as tile:
            arrays = list(tile.halo._arrays())
            if child["geometry"].get("viewing", "mean") == "nodal":
                viewing, arrays[1] = tile._view_pair(band)
            else:
                arrays[1] = cp.empty(tile.halo_shape, cp.float32)
                tile.prepared.relative_azimuth(out=arrays[1], workspace=tile.scratch, band=band, stream=stream)
                viewing = cp.full(tile.halo_shape, tile.plan.viewing_zenith[BANDS.index(band)], cp.float32)
            arrays.append(viewing)
            receipt = copy.deepcopy(tile.receipt)
        closed(tile)
        rows.append(np.stack([a.get(stream=stream) for a in arrays]))
        receipts.append(receipt)
    return select_complete(np.stack(rows)), receipts


class SerialGeometry:
    """Supplied full-domain scalar composition; owns only caller CuPy results."""

    def __init__(self, configuration, merged, stream):
        import cupy as cp
        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryFields, terrain_illumination

        self.band = configuration["calibration"]["band"]
        self.stream = stream
        self._closed = False
        with stream:
            self.halo = SurfaceGeometryFields(*(cp.asarray(a) for a in merged[:6]))
            self.fields = SurfaceGeometryFields(*(a[1:-1, 1:-1] for a in self.halo._arrays()))
            self.viewing = cp.asarray(merged[6, 1:-1, 1:-1])
            shape = merged.shape[1:]
            t = configuration["destination"]["transform"]
            self.terms = tuple(a[1:-1, 1:-1] for a in terrain_illumination(
                self.halo.elevation_m, self.halo.solar_zenith, self.halo.grid_solar_azimuth,
                pixel_spacing_m=(t[1], -t[5]), gradient=configuration["geometry"].get("gradient", "central"),
                out=tuple(cp.empty(shape, cp.float32) for _ in range(2)), stream=stream.ptr))
        self.receipt = {"oracle": "scalar first-complete full-domain primitive rows",
                        "reference_h2d_bytes": sum(a.nbytes for a in self.halo._arrays()) + self.viewing.nbytes,
                        "destination": configuration["destination"]}

    def for_band(self, band):
        if band != self.band or self._closed:
            raise ValueError("Closed serial geometry or undeclared band")
        return self.fields

    def coordinates(self, band):
        g = self.for_band(band)
        return {"solar_zenith_deg": g.solar_zenith, "relative_azimuth_deg": g.relative_azimuth,
                "view_zenith_deg": self.viewing, "elevation_km": g.elevation_km}

    def terrain(self, band):
        self.for_band(band)
        return self.terms

    def source_illumination(self, *args, **kwargs):
        raise AssertionError("Boundary control requires the L1B source-solar path")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.synchronize()
        self._closed = True


def execute(configuration, geometry, stream, args):
    from file_runner import run_file

    return run_file(configuration, stream=stream, geometry=geometry,
                        session_library=args.session_library, inverse_library=args.inverse_library,
                        helper_library=args.helper_library, grid_step=args.grid_step,
                        correction="terrain", ordering="ortho-first")


def snapshot(result, stream):
    return {f"{mode}/{name}": array.get(stream=stream)
            for mode, planes in result.items() for name, array in planes.items()}


def variant(configuration, label, stream, args):
    from geometry import NativeGeometry

    (merged, selected), primitives = primitive_rows(configuration, stream)
    folder = args.work_dir / label
    folder.mkdir()
    np.savez(folder / "serial-geometry.npz", fields=merged, selected=selected)
    with stream, SerialGeometry(configuration, merged, stream) as reference:
        expected, _grid, reference_receipt = execute(configuration, reference, stream, args)
    if not reference._closed:
        raise AssertionError("Serial geometry did not close")
    expected = snapshot(expected, stream)
    np.savez(folder / "serial-corrected.npz", **expected)
    with stream, NativeGeometry(configuration, stream=stream, detector=args.detector) as actual_geometry:
        if label == "nodal":
            mismatched = copy.deepcopy(configuration)
            mismatched["geometry"]["detector"] = args.detector % 12 + 1
            try:
                execute(mismatched, actual_geometry, stream, args)
            except ValueError:
                pass
            else:
                raise AssertionError("Processing accepted a different declared source detector")
        actual, _grid, actual_receipt = execute(configuration, actual_geometry, stream, args)
        halo = actual_geometry._halo_for_band(configuration["calibration"]["band"])
        actual_fields = (*halo._arrays(), actual_geometry.coordinates(configuration["calibration"]["band"])["view_zenith_deg"])
        actual_selection = actual_geometry._selection if configuration["calibration"]["band"] == "B04" else None
    for tile in (actual_geometry, *actual_geometry._neighbors):
        closed(tile)
    actual = snapshot(actual, stream)
    np.savez(folder / "actual-corrected.npz", **actual)
    check_registration(actual_receipt, reference_receipt)
    spatial = actual_receipt["spatial_geometry"]
    if spatial["resources"] != configuration["geometry"]["resource_sha256"]:
        raise AssertionError("Actual geometry resource identities differ")
    order = [spatial["safe"], *(tile["safe"] for tile in spatial["supplemental_geometry"])]
    if order != [str(Path(p).resolve()) for p in (configuration["l1c"], *configuration["l1c_neighbors"])]:
        raise AssertionError("Actual product order differs")
    shape = (configuration["destination"]["height"], configuration["destination"]["width"])
    geometry_checks = {}
    for index, (name, array) in enumerate(zip(FIELDS, actual_fields, strict=True)):
        wanted = merged[index] if index < 6 else merged[index, 1:-1, 1:-1]
        geometry_checks[name] = compare_array(array.get(stream=stream), wanted, name, shape)
    if actual_selection is not None:
        np.testing.assert_array_equal(actual_selection.get(stream=stream), selected)
    crop = selected[1:-1, 1:-1]
    if not ((crop == 0).any() and (crop > 0).any()):
        raise AssertionError("Boundary fixture exercises no primary or supplemental contribution")
    checks = compare_outputs(actual, expected, configuration["destination"], args.boundary_axis, args.boundary_coordinate)
    for name, receipt in (("serial", reference_receipt), ("actual", actual_receipt)):
        (folder / f"{name}-receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    report = {"checks": checks, "geometry": geometry_checks, "primitive_receipts": primitives,
              "primitive_field_d2h_bytes": len(primitives) * merged.nbytes,
              "scalar_selection_counts": {str(k): int(v) for k, v in zip(*np.unique(crop, return_counts=True))},
              "native_selection_checked": actual_selection is not None,
              "registration": actual_receipt["registration"], "grid_shape": actual_receipt["grid_shape"],
              "native_owners_closed_before_comparison": True}
    return report, actual


class ForbiddenReference(ImportError):
    """A forbidden processing dependency, rather than a missing optional input."""


class NoReference(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            raise ForbiddenReference(f"Reference engine forbidden in this processing check: {fullname}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--session-library", type=Path, required=True)
    parser.add_argument("--inverse-library", type=Path, required=True)
    parser.add_argument("--helper-library", type=Path, required=True)
    parser.add_argument("--detector", type=int, choices=range(1, 13), required=True)
    parser.add_argument("--boundary-axis", choices=("x", "y"), required=True)
    parser.add_argument("--boundary-coordinate", type=float, required=True)
    parser.add_argument("--grid-step", type=float, default=64)
    parser.add_argument("--gpu-run", type=Path, default=os.environ.get("CUGEO_GPU_RUN"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--baseline-arrays", type=Path)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--baseline-input", type=Path)
    parser.add_argument("--baseline-receipt", type=Path)
    args = parser.parse_args()
    if args.report.exists() or args.work_dir.exists():
        parser.error("Report and working directory must be fresh")
    if not args.gpu_run or not math.isfinite(args.grid_step) or args.grid_step <= 0:
        parser.error("Supply the admission executable and a positive finite grid step")
    if sum(p is not None for p in (args.baseline_arrays, args.baseline_report, args.baseline_input, args.baseline_receipt)) not in (0, 4):
        parser.error("Supply all four explicit baseline paths or none")
    report = {"passed": False, "scope": "corrected boundary composition and optional mean transparency",
              "variants": {}, "baseline": "not_supplied", "physical_truth_or_parity": False}
    try:
        raw = args.input.read_bytes()
        c = json.loads(raw)
        report.update(input_sha256=hashlib.sha256(raw).hexdigest(), input=c,
                      provenance=input_provenance(c, args.boundary_axis, args.boundary_coordinate, args.detector))
        args.work_dir.mkdir(parents=True)
        loaded = [n for n in sys.modules if n.split(".")[0] in FORBIDDEN]
        if loaded:
            raise RuntimeError(f"Reference engines already loaded: {loaded}")
        sys.meta_path.insert(0, NoReference())
        subprocess.run([sys.executable, str(args.gpu_run), "--held", "--exclusive"], check=True)
        for name in ("session_library", "inverse_library", "helper_library"):
            setattr(args, name, getattr(args, name).resolve(strict=True))
        os.environ["CUGEO_RASTER_LIBRARY"] = str(args.session_library)
        libraries = {"session": args.session_library, "inverse": args.inverse_library, "helper": args.helper_library}
        for key in ("CUGEO_PROJ_LIBRARY", "CUGEO_PHYSICAL_MODEL_LIBRARY", "CUGEO_PHYSICAL_TERRAIN_LIBRARY"):
            libraries[key] = Path(os.environ[key]).resolve(strict=True)
            os.environ[key] = str(libraries[key])
        report["libraries"] = {key: {"path": str(path.resolve()), "sha256": sha(path)} for key, path in libraries.items()}
        import cupy as cp
        import run as pipeline
        report["source_sha256"] = pipeline.source_hashes(Path(__file__).name, "adjacent_geometry.py")
        report["software"] = {"python": sys.version, "numpy": np.__version__, "cupy": cp.__version__}
        stream = cp.cuda.Stream(non_blocking=True)
        for label in ("mean", "nodal"):
            configuration = mean_configuration(c)
            if label == "nodal":
                configuration["geometry"].update(viewing="nodal", detector=args.detector)
            (args.work_dir / f"{label}-input.json").write_text(json.dumps(configuration, indent=2) + "\n")
            report["variants"][label], actual = variant(configuration, label, stream, args)
            if label == "mean" and args.baseline_arrays:
                baseline_report = json.loads(args.baseline_report.read_text())
                baseline_input = json.loads(args.baseline_input.read_text())
                check_baseline(baseline_report, baseline_input, c, args.grid_step)
                check_registration(report["variants"][label], json.loads(args.baseline_receipt.read_text()))
                with np.load(args.baseline_arrays, allow_pickle=False) as archive:
                    baseline = {key: archive[key] for key in archive.files}
                check_baseline_arrays(baseline_report, baseline)
                report["baseline"] = {
                    "files": {str(p): sha(p) for p in (args.baseline_arrays, args.baseline_report, args.baseline_input, args.baseline_receipt)},
                    "source_head": baseline_report["source_head"],
                    "checks": compare_outputs(actual, baseline, c["destination"], args.boundary_axis, args.boundary_coordinate)}
        if sha(args.input) != report["input_sha256"]:
            raise ValueError("Input configuration changed during check")
        if pipeline.source_hashes(Path(__file__).name, "adjacent_geometry.py") != report["source_sha256"]:
            raise ValueError("Processing source changed during check")
        for key, path in libraries.items():
            if sha(path) != report["libraries"][key]["sha256"]:
                raise ValueError(f"Native library changed during check: {key}")
        for path, wanted in report["provenance"]["resources"].items():
            if sha(path) != wanted:
                raise ValueError(f"Geometry resource changed during check: {path}")
        report["runtime_reference_imports"] = [n for n in sys.modules if n.split(".")[0] in FORBIDDEN]
        if report["runtime_reference_imports"]:
            raise AssertionError("Processing imported a reference engine")
        report["passed"] = True
        return 0
    except subprocess.CalledProcessError as error:
        report["admission_exit"] = error.returncode
        return error.returncode
    except ForbiddenReference:
        report["failure"] = traceback.format_exc()
        print(report["failure"], file=sys.stderr)
        return 1
    except (FileNotFoundError, ImportError) as error:
        report["skip"] = str(error)
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    except Exception:
        report["failure"] = traceback.format_exc()
        print(report["failure"], file=sys.stderr)
        return 1
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
