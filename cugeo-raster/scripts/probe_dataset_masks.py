# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check reference-only mask behavior on temporary synthetic TIFFs.

Requires an explicitly pinned Rasterio/GDAL build, never imports cuGeo, and
writes checked results as JSON to stdout. Reproduce with CPython 3.12:

uv run --python 3.12 --project cugeo-raster --locked --no-sync \
    --with rasterio==1.3.10 --with numpy==1.26.4 python \
    cugeo-raster/scripts/probe_dataset_masks.py \
    --rasterio-version 1.3.10 --gdal-version 3.8.4

The Rasterio 1.4.4 reference uses the source-built GDAL 3.8.4 and NumPy
2.2.6 environment in docs/qualification-contract.md. The Rasterio 1.3.10
comparison retains NumPy 1.26.4. Negative controls change one expectation
and must fail. This is not a cuGeo runtime qualification or a merge-tier test.
"""

import argparse
import json
import platform
import tempfile
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.windows import Window

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rasterio-version", required=True)
parser.add_argument("--gdal-version", required=True)
parser.add_argument("--negative-control", choices=["value-mask", "precedence"])
args = parser.parse_args()
if rasterio.__version__ != args.rasterio_version:
    parser.error(
        f"Rasterio {args.rasterio_version} required; found {rasterio.__version__}"
    )
if rasterio.__gdal_version__ != args.gdal_version:
    parser.error(
        f"GDAL {args.gdal_version} required; found {rasterio.__gdal_version__}"
    )
if (args.rasterio_version, args.gdal_version) == ("1.3.10", "3.8.4"):
    expected_numpy = "1.26.4"
elif (args.rasterio_version, args.gdal_version) == ("1.4.4", "3.8.4"):
    expected_numpy = "2.2.6"
else:
    parser.error("unsupported reference pair")
if np.__version__ != expected_numpy:
    parser.error(f"NumPy {expected_numpy} required; found {np.__version__}")
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def snapshot(p):
    with rasterio.open(p) as s:
        a = s.read(masked=True)
        return {
            "flags": [[int(f) for f in fs] for fs in s.mask_flag_enums],
            "pixels": s.read().tolist(),
            "band_masks": s.read_masks().tolist(),
            "dataset_mask": s.dataset_mask().tolist(),
            "invalid": np.ma.getmaskarray(a).tolist(),
            "fill": str(a.fill_value),
        }


def check_masks(record, masks, flags):
    np.testing.assert_array_equal(record["band_masks"], masks)
    if record["flags"] != flags:
        raise AssertionError((record["flags"], flags))


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    results = {
        "reference": {
            "python": platform.python_version(),
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "numpy": np.__version__,
        },
        "cases": {},
    }

    def write(name, a, nodata=None, mask=None, internal=False, rgba=False):
        p = root / (name + ".tif")
        with (
            rasterio.Env(GDAL_TIFF_INTERNAL_MASK=internal),
            rasterio.open(
                p,
                "w",
                driver="GTiff",
                height=a.shape[1],
                width=a.shape[2],
                count=a.shape[0],
                dtype=a.dtype,
                nodata=nodata,
            ) as s,
        ):
            s.write(a)
            if rgba:
                s.colorinterp = (
                    ColorInterp.red,
                    ColorInterp.green,
                    ColorInterp.blue,
                    ColorInterp.alpha,
                )
            if mask is not None:
                s.write_mask(mask)
        return p

    a = np.array([[[0, 1, 0], [7, 7, 3]], [[2, 0, 0], [7, 4, 3]]], dtype="uint8")
    rgba = np.array(
        [[[0, 1, 7]], [[3, 0, 7]], [[4, 5, 7]], [[0, 128, 255]]], dtype="uint8"
    )
    for name, p in [
        ("all_valid", write("all_valid", a)),
        ("nodata", write("nodata", a, nodata=0)),
        (
            "external",
            write(
                "external",
                a,
                nodata=0,
                mask=np.array([[255, 0, 255], [0, 255, 255]], dtype="uint8"),
            ),
        ),
        (
            "internal",
            write(
                "internal",
                a,
                nodata=0,
                internal=True,
                mask=np.array([[255, 0, 255], [0, 255, 255]], dtype="uint8"),
            ),
        ),
        ("alpha", write("alpha", rgba, rgba=True)),
        ("alpha_nodata", write("alpha_nodata", rgba, nodata=0, rgba=True)),
        (
            "nan",
            write(
                "nan",
                np.array([[[np.nan, 0, 3]], [[1, np.nan, 3]]], dtype="float32"),
                nodata=float("nan"),
            ),
        ),
    ]:
        results["cases"][name] = snapshot(p)
    alpha16 = np.full((4, 1, 6), 1000, dtype="uint16")
    alpha16[3] = [0, 1, 128, 256, 32768, 65535]
    results["cases"]["alpha16"] = snapshot(write("alpha16", alpha16, rgba=True))
    for label, nodata in [("below", -1), ("above", 300), ("integer_nan", float("nan"))]:
        p = write("nodata_" + label, rgba, rgba=True)
        with rasterio.open(p, "r+") as s:
            s.nodata = nodata
        results["cases"]["nodata_" + label] = snapshot(p)
    p = write(
        "conflict",
        a,
        nodata=0,
        internal=True,
        mask=np.array([[255, 0, 255], [0, 255, 255]], dtype="uint8"),
    )
    with rasterio.open(
        str(p) + ".msk", "w", driver="GTiff", height=2, width=3, count=1, dtype="uint8"
    ) as s:
        s.write(np.full((1, 2, 3), 255, dtype="uint8"))
        s.update_tags(INTERNAL_MASK_FLAGS_1="2", INTERNAL_MASK_FLAGS_2="2")
    results["cases"]["internal_external_conflict"] = snapshot(p)
    p = write("per_band", a, nodata=0)
    with rasterio.open(
        str(p) + ".msk", "w", driver="GTiff", height=2, width=3, count=2, dtype="uint8"
    ) as s:
        s.write(
            np.array(
                [[[0, 255, 255], [255, 0, 255]], [[255, 0, 255], [0, 255, 255]]],
                dtype="uint8",
            )
        )
        s.update_tags(INTERNAL_MASK_FLAGS_1="0", INTERNAL_MASK_FLAGS_2="0")
    results["cases"]["per_band"] = snapshot(p)
    records = results["cases"]
    all_valid = np.full(a.shape, 255, dtype="uint8")
    nodata_masks = (a != 0).astype("uint8") * 255
    internal = np.array([[255, 0, 255], [0, 255, 255]], dtype="uint8")
    check_masks(records["all_valid"], all_valid, [[1], [1]])
    check_masks(records["nodata"], nodata_masks, [[8], [8]])
    for name in ["internal", "external", "internal_external_conflict"]:
        check_masks(records[name], np.broadcast_to(internal, a.shape), [[2], [2]])
        expected = internal.copy()
        if (
            name == "internal_external_conflict"
            and args.negative_control == "precedence"
        ):
            expected[0, 1] = 255
        np.testing.assert_array_equal(records[name]["dataset_mask"], expected)
    p = write("explicit_fill", a, nodata=0, internal=True, mask=internal)
    with rasterio.open(p) as s:
        filled = s.read(fill_value=9)
        np.testing.assert_array_equal(filled, np.where(internal != 0, a, 9))
        np.testing.assert_array_equal(s.read(), a)
        results["explicit_mask_fill"] = filled.tolist()
    per_band = np.array(
        [[[0, 255, 255], [255, 0, 255]], [[255, 0, 255], [0, 255, 255]]],
        dtype="uint8",
    )
    check_masks(records["per_band"], per_band, [[], []])
    np.testing.assert_array_equal(
        records["per_band"]["dataset_mask"], np.any(per_band != 0, axis=0) * 255
    )
    alpha_masks = np.broadcast_to(rgba[3], rgba.shape).copy()
    alpha_masks[3] = 255
    for name in ["alpha", "nodata_below", "nodata_above", "nodata_integer_nan"]:
        check_masks(records[name], alpha_masks, [[2, 4]] * 3 + [[1]])
        np.testing.assert_array_equal(records[name]["dataset_mask"], rgba[3])
    check_masks(records["alpha_nodata"], (rgba != 0) * 255, [[8]] * 4)
    np.testing.assert_array_equal(
        records["alpha_nodata"]["dataset_mask"], (rgba[3] != 0) * 255
    )
    alpha_values = alpha16[3].astype("uint32")
    normalized = np.where(
        alpha_values == 0, 0, np.maximum(1, alpha_values * 255 // 65535)
    )
    expected_alpha16 = np.broadcast_to(normalized, alpha16.shape).copy()
    expected_alpha16[3] = 255
    check_masks(records["alpha16"], expected_alpha16, [[2, 4]] * 3 + [[1]])
    np.testing.assert_array_equal(records["alpha16"]["dataset_mask"], normalized)
    check_masks(records["nan"], [[[0, 255, 255]], [[255, 0, 255]]], [[8], [8]])
    np.testing.assert_array_equal(records["nan"]["dataset_mask"], [[255, 255, 255]])
    p = write("fill", a, nodata=0)
    with rasterio.open(p) as s:
        cases = {}
        for masked in [False, True]:
            for boundless in [False, True]:
                for fill in [None, 7]:
                    out = np.full(
                        (3, 4, 5) if boundless else (3, 2, 3), 99, dtype="uint8"
                    )
                    r = s.read(
                        [2, 1, 2],
                        masked=masked,
                        boundless=boundless,
                        window=Window(-1, -1, 5, 4) if boundless else None,
                        fill_value=fill,
                        out=out,
                    )
                    cases[f"{masked=},{boundless=},{fill=}"] = {
                        "pixels": np.ma.getdata(r).tolist(),
                        "invalid": np.ma.getmaskarray(r).tolist(),
                        "identity": r is out,
                        "shares": np.shares_memory(r, out),
                        "fill": str(getattr(r, "fill_value", None)),
                    }
        results["fill"] = cases
        no_window = s.read([2, 1, 2], boundless=True, fill_value=7)
        np.testing.assert_array_equal(
            no_window, np.where(nodata_masks[[1, 0, 1]] != 0, a[[1, 0, 1]], 7)
        )
        results["omitted_window_fill"] = no_window.tolist()
        results["selection"] = {
            str(k): {
                "shape": list(s.read(k, masked=True).shape),
                "invalid": np.ma.getmaskarray(s.read(k, masked=True)).tolist(),
                "band_masks": s.read_masks(k).tolist(),
            }
            for k in [1, [1], [2, 1, 2]]
        }
        for selection in [1, [1], [2, 1, 2]]:
            index = (
                selection - 1 if isinstance(selection, int) else np.array(selection) - 1
            )
            selected = s.read_masks(selection)
            np.testing.assert_array_equal(selected, nodata_masks[index])
            if selected.shape != a[index].shape:
                raise AssertionError((selected.shape, a[index].shape))
        mask_out = np.full((3, 4, 5), 99, dtype="uint8")
        mask_result = s.read_masks(
            [2, 1, 2], out=mask_out, boundless=True, window=Window(-1, -1, 5, 4)
        )
        results["boundless_masks"] = {
            "values": mask_result.tolist(),
            "identity": mask_result is mask_out,
        }
        selected_data = a[[1, 0, 1]]
        expected_boundless = np.zeros(mask_out.shape, dtype="uint8")
        expected_boundless[:, 1:3, 1:4] = nodata_masks[[1, 0, 1]]
        expected = expected_boundless.copy()
        fill_equal_sample = cases["masked=False,boundless=True,fill=7"]["pixels"][0][2][
            1
        ]
        if fill_equal_sample != 7:
            raise AssertionError("source fill-equal sample changed")
        if args.negative_control == "value-mask":
            expected[0, 2, 1] = 255 if fill_equal_sample != 7 else 0
        np.testing.assert_array_equal(mask_result, expected)
        if mask_result is not mask_out:
            raise AssertionError("read_masks replaced the supplied output")
        for boundless in [False, True]:
            for fill in [None, 7]:
                actual = cases[f"masked=False,{boundless=},{fill=}"]["pixels"]
                expected_data = selected_data.copy()
                if fill is not None and (
                    not boundless or args.rasterio_version == "1.3.10"
                ):
                    expected_data[nodata_masks[[1, 0, 1]] == 0] = fill
                if boundless:
                    padded = np.full(
                        mask_out.shape, 0 if fill is None else fill, dtype="uint8"
                    )
                    padded[:, 1:3, 1:4] = expected_data
                    expected_data = padded
                np.testing.assert_array_equal(actual, expected_data)
        results["resampled"] = {
            m.name: {
                "pixels": s.read(out_shape=(2, 4, 6), resampling=m).tolist(),
                "masks": s.read_masks(out_shape=(2, 4, 6), resampling=m).tolist(),
            }
            for m in [Resampling.nearest, Resampling.bilinear]
        }
        nearest = results["resampled"]["nearest"]
        np.testing.assert_array_equal(
            nearest["pixels"], np.repeat(np.repeat(a, 2, axis=1), 2, axis=2)
        )
        np.testing.assert_array_equal(
            nearest["masks"], np.repeat(np.repeat(nodata_masks, 2, axis=1), 2, axis=2)
        )
    print(json.dumps(plain(results), indent=2, allow_nan=False))
