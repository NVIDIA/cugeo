# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Borrowed ordinary dataset band references; constructing one reads no pixels."""

from typing import NamedTuple

from ._presentation import _indexes


class Band(NamedTuple):
    """Dataset, one-based selection, dtype and full source HW, retaining its reader."""

    ds: object
    bidx: object
    dtype: str
    shape: tuple[int, int]


def band(ds, bidx):
    """Return a native dataset reference preserving band order and repetitions.

    Indexes are an integer or a nonempty sequence in 1..count. The reader must
    remain open until submission. Native execution retains its source snapshot
    through completion independently of later reader close.
    """
    from ._reader import DatasetReader

    if not isinstance(ds, DatasetReader):
        raise TypeError("band requires a cuGeo DatasetReader")
    ds._require_open("dataset.read")
    indexes, scalar = _indexes(bidx, ds.count)
    dtype = ds.dtypes[indexes[0] - 1]
    if any(ds.dtypes[index - 1] != dtype for index in indexes):
        from ..errors import UnsupportedError
        raise UnsupportedError("missing capability: mixed source band dtypes", code=2)
    return Band(ds, indexes[0] if scalar else tuple(indexes), dtype, ds.shape)
