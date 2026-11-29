# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit post-completion exports for local qualification runners."""
import json
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.profiler import time_range


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2)+'\n')


def export_result(result, directory, *, stream, packet):
    """Export complete owned planes after the resident processing boundary."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digests = []
    with stream, time_range('callable result downstream and export; outside processing'):
        for mode, plane in result.planes.items():
            n = plane.pixels.size
            digest = cp.stack((cp.sum(plane.pixels.view(cp.uint32), dtype=cp.uint64),
                cp.sum(plane.status, dtype=cp.uint64),
                cp.sum(cp.unpackbits(plane.validity, bitorder='little')[:n], dtype=cp.uint64)))
            digests.extend(digest.get(stream=stream).tolist())
            for suffix, a in (('', plane.pixels), ('-status', plane.status), ('-validity', plane.validity)):
                np.save(directory/(mode+suffix+'.npy'), a.get(stream=stream), allow_pickle=False)
    receipt = dict(result.receipt, complete=True, pixels=n, session_pid=__import__('os').getpid(),
        session_context=result.receipt['context'], session_stream=stream.ptr,
        output_residency='device', inverse_route='cuda-local', full_extent=True)
    save(directory/'native-run.json', receipt)
    save(directory/'packet.json', packet)
    return digests, receipt
