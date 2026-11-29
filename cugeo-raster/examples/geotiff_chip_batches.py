#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a tiled Deflate GeoTIFF as GPU chips, optionally sharing with PyTorch.

Requires a single-band UInt16 image, CuPy, and an nvCOMP-enabled cugeo-raster build.
``DatasetReader.iter_chips`` handles tile grouping, prefetching, edge coverage,
and CUDA output allocation. ``--batch-size`` controls the chips delivered to
``consume``; ``--decode-tiles`` controls the storage tiles decoded together.
Each batch contains NCHW CuPy pixels and their source windows. Retaining a
batch keeps its entire decode wave's output alive without later overwrites.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import pathlib
from typing import Any

import cugeo.raster


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("--chip-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128, help="Chips per consumer batch")
    parser.add_argument("--decode-tiles", type=int, default=128, help="Storage tiles per decode wave")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--torch", action="store_true", help="Share GPU chips with PyTorch")
    args = parser.parse_args()
    for name in ("chip_size", "batch_size", "decode_tiles", "max_batches"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def consume(chips: Any, windows: tuple[cugeo.raster.windows.Window, ...]) -> None:
    """Replace this body with GPU preprocessing and inference.

    ``chips`` has shape (batch, 1, rows, columns): uint16 CuPy pixels by
    default, or a float32 CUDA PyTorch tensor with ``--torch``. Values are
    unnormalized; ``windows`` locates each chip in the source image.
    """
    del chips, windows


def main() -> None:
    args = arguments()
    torch = None
    if args.torch:
        import torch
    chip_count = 0
    shapes: list[list[int]] = []
    tensor_shapes: list[list[int]] = []

    with cugeo.raster.open(args.source) as source, closing(
        source.iter_chips(
            args.chip_size, batch_size=args.batch_size, decode_tiles=args.decode_tiles
        )
    ) as batches:
        for batch_index, batch in enumerate(batches):
            chips = batch.data
            if torch is not None:
                # float32 conversion allocates on the GPU; DLPack shares that
                # allocation with PyTorch without copying pixels to the host.
                chips = torch.from_dlpack(chips.astype("float32"))
                tensor_shapes.append(list(chips.shape))
            consume(chips, batch.windows)
            chip_count += len(batch.windows)
            shapes.append(list(batch.data.shape))
            if args.max_batches is not None and batch_index + 1 >= args.max_batches:
                break

    print(
        json.dumps(
            {
                "batches": len(shapes),
                "chips": chip_count,
                "batch_shapes": shapes,
                **({"torch_tensor_shapes": tensor_shapes} if torch is not None else {}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
