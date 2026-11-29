# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host monotonic phases paired with non-synchronizing NVTX ranges.

Only direct children of the combined span enter the wall reconciliation.
Nested NVTX ranges and CUDA events use separate summaries. A completed span
can be stopped from a synchronous foreign callback without a second pop.
"""
import time
import cupy as cp


class Timeline:
    def __init__(self):
        self.stack = []
        self.records = []

    def phase(self, name):
        return Span(self, name)

    def report(self, total_seconds):
        phases = [r for r in self.records if r['depth'] == 1]
        totals = {}
        for r in phases:
            totals[r['name']] = totals.get(r['name'], 0.) + r['seconds']
        accounted = sum(totals.values())
        assert accounted <= total_seconds + 1e-6, 'overlapping top-level processing clocks'
        return dict(clock='host monotonic; direct serial phases', total_seconds=total_seconds,
                    top_level_seconds=totals, unattributed_seconds=total_seconds-accounted,
                    phases=phases, all_spans=self.records)


class Span:
    def __init__(self, owner, name):
        self.owner, self.name, self.active = owner, name, False

    def __enter__(self):
        self.depth = len(self.owner.stack)
        self.started = time.monotonic_ns()
        cp.cuda.nvtx.RangePush(self.name)
        self.owner.stack.append(self)
        self.active = True
        return self

    def stop(self):
        if self.active:
            assert self.owner.stack[-1] is self, 'unbalanced host phase'
            ended = time.monotonic_ns()
            cp.cuda.nvtx.RangePop()
            self.owner.stack.pop()
            self.active = False
            self.owner.records.append(dict(name=self.name, depth=self.depth,
                start_ns=self.started, end_ns=ended, seconds=(ended-self.started)*1e-9))

    def __exit__(self, *error):
        self.stop()
