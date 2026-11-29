#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the T1 kernel to portable TileIR or a target cubin without a GPU."""

from __future__ import annotations

import argparse
import os
import pathlib
import tempfile

os.environ.setdefault(
    "CUDA_TILE_CACHE_DIR", str(pathlib.Path(tempfile.gettempdir()) / "cugeo-raster-cutile-cache")
)

import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    ScalarConstraint,
    export_kernel,
)

from affine_nearest import affine_nearest_u16
from affine_bilinear import affine_bilinear_u16
from layout import interleaved_to_planar_u16


def array(dtype: ct.DType) -> ArrayConstraint:
    return ArrayConstraint(
        dtype,
        1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=0,
        alias_groups=(),
        may_alias_internally=False,
        stride_constant=(1,),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument(
        "--kernel", choices=("nearest", "bilinear", "layout"), default="nearest"
    )
    parser.add_argument("--format", choices=("tileir_bytecode", "cubin"), default="tileir_bytecode")
    parser.add_argument("--gpu-code", help="required for cubin output, for example sm_80")
    arguments = parser.parse_args()
    if arguments.format == "cubin" and not arguments.gpu_code:
        parser.error("--gpu-code is required with --format cubin")
    if arguments.kernel == "layout":
        kernel = interleaved_to_planar_u16
        constraints = (
            array(ct.uint16),
            array(ct.uint16),
            ScalarConstraint(ct.int32),
            3,
        )
        symbol = "cugeo_raster_cutile_interleaved_to_planar_u16_b3"
    else:
        kernel = (
            affine_nearest_u16
            if arguments.kernel == "nearest"
            else affine_bilinear_u16
        )
        constraints = (
            array(ct.uint16),
            array(ct.uint16),
            array(ct.uint8),
            array(ct.uint8),
            array(ct.uint8),
            ScalarConstraint(ct.int32),
            ScalarConstraint(ct.int32),
            ScalarConstraint(ct.int32),
            ScalarConstraint(ct.int32),
            3,
            ScalarConstraint(ct.float64),
            ScalarConstraint(ct.float64),
            ScalarConstraint(ct.float64),
            ScalarConstraint(ct.float64),
            ScalarConstraint(ct.float64),
            ScalarConstraint(ct.float64),
            True,
            ScalarConstraint(ct.uint16),
            ScalarConstraint(ct.uint16),
        )
        symbol = f"cugeo_raster_cutile_affine_{arguments.kernel}_u16_b3_nodata"
    signature = KernelSignature(
        constraints,
        CallingConvention.cutile_python_v1(),
        symbol=symbol,
    )
    export_kernel(
        kernel,
        (signature,),
        arguments.output,
        output_format=arguments.format,
        gpu_code=arguments.gpu_code,
        bytecode_version="13.4" if arguments.format == "tileir_bytecode" else None,
    )
    print(f"wrote {arguments.output} ({arguments.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
