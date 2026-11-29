#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a large JP2 as GPU chip batches, optionally sharing them with PyTorch.

``DatasetReader.iter_chips`` handles native JPEG2000 tile grouping, retained
decoder lanes, edge coverage, and CUDA output allocation. It prefetches up to
two admitted submissions, each with its own output and receipt.
Each delivery has at most ``batch_size`` NCHW chips, default 128. Admission
pressure and the final delivery can produce shorter batches. A view retains
the whole physical output allocation; several deliveries can share that backing
and its submission receipt. Submission statistics count each receipt
accompanying a delivered view once. ``--torch`` shows a device-resident tensor
handoff. Model-specific preparation begins where the example calls ``consume``.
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--torch", action="store_true", help="Share GPU chips with PyTorch")
    args = parser.parse_args()
    for name in ("chip_size", "batch_size", "max_batches"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def consume(chips: Any, windows: tuple[cugeo.raster.windows.Window, ...]) -> None:
    """Replace this body with downstream GPU preprocessing and inference."""
    # `chips` is NCHW CuPy by default, or a CUDA PyTorch tensor with --torch.
    # It remains valid after this function returns and never aliases a later batch.
    del chips, windows


def main() -> None:
    args = arguments()
    torch = None
    if args.torch:
        import torch
    receipts: list[Any] = []
    shapes: list[list[int]] = []
    tensor_shapes: list[list[int]] = []
    previous_receipt = None

    with cugeo.raster.open(args.source) as source, closing(
        source.iter_chips(args.chip_size, batch_size=args.batch_size)
    ) as batches:
        for batch_index, batch in enumerate(batches):
            chips = batch.data
            if torch is not None:
                # float32 conversion allocates on the GPU; DLPack shares that
                # allocation with PyTorch without copying pixels to the host.
                chips = torch.from_dlpack(chips.astype("float32"))
                tensor_shapes.append(list(chips.shape))
            consume(chips, batch.windows)
            if batch.receipt is not previous_receipt:
                receipts.append(batch.receipt)
                previous_receipt = batch.receipt
            shapes.append(list(batch.data.shape))
            if args.max_batches is not None and batch_index + 1 >= args.max_batches:
                break

    print(
        json.dumps(
            {
                "batches": len(shapes),
                "submissions": len(receipts),
                "chips": sum(shape[0] for shape in shapes),
                "batch_shapes": shapes,
                **({"torch_tensor_shapes": tensor_shapes} if torch is not None else {}),
                "routes": sorted({receipt.route for receipt in receipts}),
                "physical_decodes": sum(
                    receipt.decode_count for receipt in receipts
                ),
                "reused_requests": sum(
                    receipt.reused_request_count for receipt in receipts
                ),
                "decoder_reused_submissions": sum(receipt.decoder_reused for receipt in receipts),
                "lanes_reused_submissions": sum(receipt.lanes_reused for receipt in receipts),
                "device_allocation_calls": max(
                    (receipt.device_allocation_calls for receipt in receipts), default=0
                ),
                "pinned_allocation_calls": max(
                    (receipt.pinned_allocation_calls for receipt in receipts), default=0
                ),
                "device_scratch_high_water_bytes": max(
                    (receipt.device_scratch_high_water_bytes for receipt in receipts), default=0
                ),
                "pinned_scratch_high_water_bytes": max(
                    (receipt.pinned_scratch_high_water_bytes for receipt in receipts), default=0
                ),
                "fallback": any(receipt.fallback for receipt in receipts),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
