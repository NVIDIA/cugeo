// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: packed STR build sizing (requirement layouts and
// packed_str_build_requirements) and the index storage's release.
// Does not own: the build itself (packed_str_build.cu).

#include "packed_str_build.cuh"

#include <algorithm>
#include <stdexcept>

namespace cugeo_geometry_cuda::index {
using namespace packed_str_detail;

namespace packed_str_detail {

CandidateStatus requirement_layouts(const cugeo_geometry_cuda_primitive_context& context,
                                    std::uint64_t rows,
                                    RequirementLayouts* out) {
    try {
        PackedStrRetainedLayout retained;
        if (!packed_str_retained_layout(rows, &retained))
            throw std::overflow_error("packed STR layout overflow");
        out->source_bounds = retained.source_bounds;
        out->ordered_bounds = retained.ordered_bounds;
        out->order = retained.order;
        out->nodes = retained.nodes;
        out->children = retained.children;

        std::uint64_t primitive_bytes = 0;
        if (rows) {
            cugeo_geometry_cuda_primitive_request request{};
            request.struct_size = sizeof(request);
            request.count = rows;
            cugeo_geometry_cuda_primitive_requirements needs{};
            request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64;
            auto status = cugeo_geometry_cuda_primitive_query(&context, &request, &needs);
            if (status) return primitive_status(status);
            primitive_bytes = needs.scratch_bytes;
            request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
            request.begin_bit = 0;
            request.end_bit = 64;
            status = cugeo_geometry_cuda_primitive_query(&context, &request, &needs);
            if (status) return primitive_status(status);
            primitive_bytes = std::max(primitive_bytes, needs.scratch_bytes);
            request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64;
            status = cugeo_geometry_cuda_primitive_query(&context, &request, &needs);
            if (status) return primitive_status(status);
            primitive_bytes = std::max(primitive_bytes, needs.scratch_bytes);
        }

        Layout scratch;
        out->flags = scratch.slot(multiply(rows, sizeof(std::uint64_t)));
        out->keys_a = scratch.slot(multiply(rows, sizeof(std::uint64_t)));
        out->keys_b = scratch.slot(multiply(rows, sizeof(std::uint64_t)));
        out->values_a = scratch.slot(multiply(rows, sizeof(std::uint64_t)));
        out->values_b = scratch.slot(multiply(rows, sizeof(std::uint64_t)));
        // Top-down renumbering (renumber_levels): new position per node and
        // one renumbered copy of the nodes; the renumbered row order reuses
        // keys_a.
        out->positions =
            scratch.slot(multiply(retained.node_count, sizeof(std::uint64_t)));
        out->renumbered =
            scratch.slot(multiply(retained.node_count, sizeof(PackedStrNode)));
        out->partials = scratch.slot(
            retained.node_count ? packed_str_max_levels * sizeof(std::uint64_t)
                                : 0);
        out->controls = scratch.slot(3 * sizeof(std::uint64_t));
        out->primitive = scratch.slot(primitive_bytes);
        out->primitive_bytes = primitive_bytes;
        if (scratch.bytes > UINT64_MAX - retained.bytes)
            throw std::overflow_error("packed STR peak size overflow");
        out->requirements = {retained.bytes,
                             scratch.bytes,
                             retained.bytes + scratch.bytes,
                             retained.node_count,
                             retained.leaf_count,
                             retained.depth};
        return CandidateStatus::Success;
    } catch (const std::overflow_error&) {
        return CandidateStatus::Capacity;
    } catch (...) {
        return CandidateStatus::DeviceError;
    }
}

}  // namespace packed_str_detail

PackedStrIndexStorage::~PackedStrIndexStorage() noexcept { reset(); }

void PackedStrIndexStorage::reset() noexcept {
    auto* published = static_cast<PackedStrPublication*>(publication);
    // Clear the externally discoverable view before releasing its base
    // reference. Any already-created cursor owns another publication reference
    // and continues against its immutable snapshot.
    view = {};
    publication = nullptr;
    release_publication(published);
}

CandidateStatus packed_str_build_requirements(
    const cugeo_geometry_cuda_primitive_context& context, std::uint64_t rows,
    PackedStrBuildRequirements* output) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::PackedStrSizeQuery);
    if (!output) return CandidateStatus::BadView;
    if (const auto identity = build_context_status(context);
        identity != CandidateStatus::Success)
        return identity;
    RequirementLayouts layouts{};
    const auto status = requirement_layouts(context, rows, &layouts);
    if (status == CandidateStatus::Success) *output = layouts.requirements;
    return status;
}

}  // namespace cugeo_geometry_cuda::index
