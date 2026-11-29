// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "region_union.h"
#include "workspace_scope.h"

namespace cugeo_geometry_cuda::region_union::detail {

// Original row magnitudes and precision from the shared numeric authority.
// The device array belongs to scope; NULL/EMPTY rows demand no coordinates.
int prepare_paired_precision(const Curves& input, Scope& scope,
                             const geometry::planar::NodingPrecision*& precision);

// Visit the failed-row retry policy. attempt returns true on a runtime or
// resource abort; failed reports whether geometry rows remain. Successful
// attempts skip every later visit, including strict self-overlay of that round.
template <class Attempt, class Failed>
bool retry_failed_pairs(Attempt&& attempt, Failed&& failed) {
    for (unsigned round = 0; round < 5 && failed(); ++round)
        if (attempt(round, false) || (failed() && attempt(round, true))) return true;
    return failed() && attempt(5, false);
}

// Original attempt followed by five world-tolerance pair/self/recomposition
// rounds and a final original-pair decimal attempt. Only failed rows retry.
// Scratch and unpublished columns
// retire on the Workspace stream; exhausted rows retain original failures.
Result run_paired_retries(const Curves& input, const Selection& selection,
                          Workspace& workspace, OutputSink& sink, EdgeObserver* observer,
                          const Options& options);

// One strict areal self-overlay attempt of operand 0 or 1. Input selection
// is operand-side; row identity, NULL and EMPTY are preserved. Uses the
// requested noder without automatic retry or operand-area acceptance.
// Output is polygonal or EMPTY and belongs to sink. Scratch uses workspace
// and retires after its last queued use, including exception unwinding.
Result self_overlay_operand(const Curves& input, const Selection& selection,
                              unsigned operand, Workspace& workspace, OutputSink& sink,
                              const Options& options);

}  // namespace cugeo_geometry_cuda::region_union::detail
