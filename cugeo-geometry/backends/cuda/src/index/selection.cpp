// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "selection.h"

#include "../geometry/proximity_morton.h"

namespace cugeo_geometry_cuda::index {

CandidateStrategyDecision select_candidate_strategy(const CandidateSelectionInputs& in,
                                                    const CandidateSelectionSteps& steps) {
    using Decline = CandidateDeclineReason;
    using Kind = CandidateIndexKind;
    constexpr CandidateStrategyDecision bvh{};
    const bool dwithin = in.operation == CandidateOperationShape::ExpandedEnvelope;
    if (in.forced != Kind::Unpruned) {
        if (in.forced == Kind::BinaryBvh ||
            (in.forced == Kind::Quadtree && in.family != CandidateFamilyShape::Point))
            return bvh;
        const auto built = steps.build(in.forced);
        if (built.failure != Decline::None) return {Kind::BinaryBvh, built.failure};
        if (dwithin && built.clamped) return {Kind::BinaryBvh, Decline::Nonfinite};
        return {in.forced, Decline::None};
    }
    if (!in.packed_str_held && !(dwithin && probes_repay_build(in.probe_rows, in.indexed_rows)))
        return bvh;
    const auto right = steps.right_facts();
    if (!right.present_rows) return {Kind::BinaryBvh, Decline::Empty};
    if (dwithin && (right.clamped || !in.finite_radius))
        return {Kind::BinaryBvh, Decline::Nonfinite};
    if (right.degenerate) return {Kind::BinaryBvh, Decline::DegenerateExtent};
    if (in.packed_str_held) return {Kind::PackedStr, Decline::None};
    const auto footprint = steps.packed_str_footprint();
    if (!packed_str_admitted(footprint)) return {Kind::BinaryBvh, Decline::Capacity};
    const auto built = steps.build(Kind::PackedStr);
    if (built.failure != Decline::None) return {Kind::BinaryBvh, built.failure};
    return {Kind::PackedStr, Decline::None};
}

PointRangeDecision select_point_dwithin_range(const PointRangeInputs& in,
                                              const std::function<PointRangeBuild()>& build) {
    if (in.held) return {true, false, false};
    if (!in.proximity_flags || !in.finite_radius ||
        in.indexed_rows < proximity_morton::minimum_index_rows || in.proved_none)
        return {};
    switch (build()) {
        case PointRangeBuild::Built:
            return {true, false, false};
        case PointRangeBuild::Capacity:
            return {false, true, false};
        case PointRangeBuild::ProvedNone:
            break;
    }
    return {false, true, true};
}

}  // namespace cugeo_geometry_cuda::index
