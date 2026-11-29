# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe read conversion using Rasterio 1.4.4 / GDAL 3.8.4 / NumPy 2.2.6.

Run on demand through the raster uv project with UV_PROJECT_ENVIRONMENT set
to a private source-built reference environment. No cuGeo library is loaded.
JSON on stdout records reference observations; failed checks exit nonzero.
The optional negative control deliberately changes an expected result.
This design probe does not qualify cuGeo runtime behavior.
"""

import argparse
import json
import math
import platform
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window


from dtype_model import integer_result, converted, classify_integer


def check(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def error_type(call):
    try:
        call()
    except (TypeError, ValueError, OverflowError) as error:
        return type(error).__name__
    raise AssertionError("reference accepted an input expected to fail")


def json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "+Inf" if value > 0 else "-Inf"
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--negative-control", choices=("wrapping", "precedence", "order")
    )
    args = parser.parse_args()
    versions = {
        "python": platform.python_version(),
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "numpy": np.__version__,
    }
    if (versions["rasterio"], versions["gdal"], versions["numpy"]) != (
        "1.4.4",
        "3.8.4",
        "2.2.6",
    ):
        parser.error(f"wrong reference versions: {versions}")
    float32_max = float.fromhex("0x1.fffffep+127")
    inputs = {
        "uint8": [0, 1, 127, 128, 254, 255],
        "uint16": [0, 1, 255, 256, 32767, 32768, 65535],
        "int16": [-32768, -256, -1, 0, 1, 255, 256, 32767],
        "int32": [-2147483648, -32769, -1, 0, 1, 65536, 16777217, 2147483647],
        "float32": [
            -math.inf,
            -8388609.0,
            8388609.0,
            -32769,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            255.5,
            65535.5,
            2147483648.0,
            math.inf,
            math.nan,
        ],
        "float64": [
            -math.inf,
            -1e40,
            -math.nextafter(float32_max, math.inf),
            math.nextafter(float32_max, 0.0),
            float32_max,
            math.nextafter(float32_max, math.inf),
            float32_max * (1 + 2**-26),
            -2147483649.0,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            255.5,
            65535.5,
            2147483648.0,
            16777217.0,
            1e-45,
            1e-46,
            1e40,
            math.inf,
            math.nan,
        ],
    }
    records = {
        "versions": versions,
        "pairs": {},
        "argument_cases": [],
        "fill_cases": [],
        "resampling": [],
        "rounding_boundaries": [],
        "reference_defects": [],
        "mask_collision": None,
        "overview": None,
        "floating_fill": None,
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def write(name, data, **options):
            path = root / (name + ".tif")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=data.shape[2],
                height=data.shape[1],
                count=data.shape[0],
                dtype=data.dtype,
                transform=from_origin(0, 10, 1, 1),
                **options,
            ) as dataset:
                dataset.write(data)
            return path

        for source, values in inputs.items():
            data = np.array(values, dtype=source).reshape(1, 1, -1)
            with rasterio.open(write(source, data)) as dataset:
                for destination in inputs:
                    actual = dataset.read(out_dtype=destination)
                    expected = np.array(
                        [converted(float(v), destination) for v in data.ravel()],
                        dtype=destination,
                    ).reshape(data.shape)
                    if args.negative_control == "wrapping" and (
                        source,
                        destination,
                    ) == ("uint16", "uint8"):
                        expected = data.astype("uint8")
                    if np.dtype(destination).kind in "iu":
                        for value, observed, defined in zip(
                            data.ravel(), actual.ravel(), expected.ravel(), strict=True
                        ):
                            if observed != defined:
                                classify_integer(float(value), int(observed), source, destination)
                                records["reference_defects"].append(
                                    {
                                        "pair": source + "->" + destination,
                                        "input": float(value),
                                        "reference": int(observed),
                                        "defined_result": int(defined),
                                    }
                                )
                        if np.dtype(source).kind in "iu":
                            check(actual, expected)
                    else:
                        check(actual, expected)
                    if destination in ("float32", "float64"):
                        np.testing.assert_array_equal(
                            np.signbit(actual[actual == 0]),
                            np.signbit(expected[expected == 0]),
                        )
                    records["pairs"][source + "->" + destination] = actual.tolist()

        data = np.array(
            [[[4, 0, 300], [1, 2, 3]], [[500, 5, 6], [7, 8, 9]]], dtype="uint16"
        )
        path = write("arguments", data, nodata=0)
        with rasterio.open(path, "r+") as dataset:
            dataset.scales = (2.0, 3.0)
            dataset.offsets = (10.0, 20.0)
        with rasterio.open(path) as dataset:
            for indexes in (1, [1], [2, 1, 2]):
                selected = (
                    data[indexes - 1]
                    if isinstance(indexes, int)
                    else data[np.array(indexes) - 1]
                )
                expected = np.minimum(selected, 255).astype("uint8")
                for spelling in ("uint8", "u1", np.uint8, np.dtype("uint8")):
                    check(dataset.read(indexes, out_dtype=spelling), expected)
                backing = np.full(
                    (*expected.shape[:-1], expected.shape[-1] * 2), 17, dtype="uint8"
                )
                out = backing[..., ::2]
                actual = dataset.read(indexes, out=out, out_dtype="float32")
                assert actual is out
                check(actual, expected)
                assert np.all(backing[..., 1::2] == 17)
                assert str(actual.dtype) == (
                    "float32" if args.negative_control == "precedence" else "uint8"
                )
                records["argument_cases"].append(
                    {
                        "indexes": indexes,
                        "dtype": str(actual.dtype),
                        "shape": actual.shape,
                        "identity": actual is out,
                    }
                )
            out = np.zeros(data.shape, "uint8")
            for spelling in ("float16", "bool", "complex128"):
                check(
                    dataset.read(out=out, out_dtype=spelling),
                    np.minimum(data, 255).astype("uint8"),
                )
            assert (
                error_type(lambda: dataset.read(out=out, out_dtype="invalid"))
                == "TypeError"
            )
            assert (
                error_type(lambda: dataset.read(out=out, out_shape=data.shape))
                == "ValueError"
            )
            assert error_type(lambda: dataset.read(dtype="uint8")) == "TypeError"
            assert dataset.dtypes == ("uint16", "uint16")
            check(dataset.read(out_dtype="float64"), data.astype("float64"))
            assert dataset.scales == (2.0, 3.0) and dataset.offsets == (10.0, 20.0)

        for source in ("uint16", "float32", "float64"):
            ramp = np.array([[[0, 1], [0, 1]]], dtype=source)
            with rasterio.open(write("ramp_" + source, ramp)) as dataset:
                actual = dataset.read(
                    out_dtype="float64",
                    out_shape=(1, 2, 4),
                    resampling=Resampling.bilinear,
                )
                row = (
                    [0.0, 0.0, 1.0, 1.0]
                    if source == "uint16"
                    else [0.0, 0.25, 0.75, 1.0]
                )
                if args.negative_control == "order" and source == "uint16":
                    row = [0.0, 0.25, 0.75, 1.0]
                check(actual, np.array([[row, row]], dtype="float64"))
                records["resampling"].append(
                    {"source": source, "values": actual.tolist()}
                )

        fill_source = np.array([[[4, 0, 300]]], dtype="uint16")
        with rasterio.open(write("fills", fill_source, nodata=0)) as dataset:
            for fill in (None, -1, 256, 300, 1.5, math.nan, math.inf):
                for boundless in (False, True):
                    options = {
                        "out_dtype": "uint8",
                        "fill_value": fill,
                        "boundless": boundless,
                    }
                    if boundless:
                        options["window"] = Window(-1, 0, 5, 1)
                    if not boundless and fill is not None and fill != 1.5:
                        result = error_type(
                            lambda options=options: dataset.read(**options)
                        )
                        assert result == "TypeError"
                    else:
                        actual = dataset.read(**options)
                        if boundless:
                            pad = 0 if fill is None else integer_result(fill, "uint8")
                            expected = [[[pad, 4, 0, 255, pad]]]
                        else:
                            expected = [[[4, 0 if fill is None else 1, 255]]]
                        check(actual, np.array(expected, dtype="uint8"))
                        result = actual.tolist()
                    records["fill_cases"].append(
                        {"fill": fill, "boundless": boundless, "result": result}
                    )

        collision = np.array([[[0.0, 0.49, 0.5]]], dtype="float32")
        with rasterio.open(write("collision", collision, nodata=0)) as dataset:
            actual = dataset.read(out_dtype="uint8")
            mask = dataset.read_masks()
            check(actual, np.array([[[0, 0, 1]]], dtype="uint8"))
            check(mask, np.array([[[0, 255, 255]]], dtype="uint8"))
            records["mask_collision"] = {
                "pixels": actual.tolist(),
                "masks": mask.tolist(),
            }

        overview = np.array([[[0, 255, 0, 255]] * 4], dtype="uint8")
        path = write("overview", overview)
        with rasterio.open(path, "r+") as dataset:
            dataset.build_overviews([2], Resampling.average)
        with rasterio.open(path) as dataset:
            actual = dataset.read(out_shape=(1, 2, 2), out_dtype="float32")
            check(actual, np.full((1, 2, 2), 128.0, dtype="float32"))
            records["overview"] = actual.tolist()

        with rasterio.open(
            write("narrow_fill", np.ones((1, 1, 1), "uint8"))
        ) as dataset:
            actual = dataset.read(
                out_dtype="float32",
                fill_value=300,
                window=Window(-1, 0, 3, 1),
                boundless=True,
            )
            check(actual, np.array([[[300.0, 1.0, 300.0]]], dtype="float32"))
            records["floating_fill"] = actual.tolist()

        for source in ("float32", "float64"):
            below = np.nextafter(
                np.array(0.5, dtype=source), np.array(0.0, dtype=source)
            ).item()
            for width in (1, 32):
                data = np.full((1, 1, width), below, dtype=source)
                with rasterio.open(
                    write(f"boundary_{source}_{width}", data)
                ) as dataset:
                    actual = dataset.read(out_dtype="int16")
                records["rounding_boundaries"].append(
                    {
                        "source": source,
                        "width": width,
                        "input": below,
                        "reference": actual.tolist(),
                        "exact_nearest": integer_result(below, "int16"),
                    }
                )
                assert integer_result(below, "int16") == 0
                assert np.all((actual == 0) | (actual == 1))
    assert records["pairs"] and records["argument_cases"]
    print(json.dumps(json_value(records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
