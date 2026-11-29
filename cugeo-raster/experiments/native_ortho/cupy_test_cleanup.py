# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final cleanup for successful source-only GPU qualification processes."""

import gc


def release_cupy_pools(devices=None):
    """Require retired caller arrays, then release idle device and pinned caches.

    Call after successful test frames and native owner scopes have ended, only
    when GPU controls ran. Failure paths retain their original exception.
    """
    import cupy as cp

    gc.collect()
    if devices is None:
        devices = (cp.cuda.Device().id,)
    for device in devices:
        with cp.cuda.Device(device):
            pool = cp.get_default_memory_pool()
            assert pool.used_bytes() == 0, "caller device allocations remain live"
            pool.free_all_blocks()
            assert pool.used_bytes() == 0, "caller device allocations remain live"
            assert pool.total_bytes() == 0, "idle device cache remains allocated"
    pinned = cp.get_default_pinned_memory_pool()
    pinned.free_all_blocks()
    assert pinned.n_free_blocks() == 0, "idle pinned cache remains allocated"
