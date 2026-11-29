// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "packed_str_build.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>

namespace cugeo_geometry_cuda::index {
using namespace packed_str_detail;
namespace {

__device__ bool finite_box(CandidateBox box) {
    return isfinite(box.xmin) && isfinite(box.ymin) &&
           isfinite(box.xmax) && isfinite(box.ymax);
}

__device__ bool canonical_empty(CandidateBox box) {
    return isinf(box.xmin) && box.xmin > 0 && isinf(box.ymin) &&
           box.ymin > 0 && isinf(box.xmax) && box.xmax < 0 &&
           isinf(box.ymax) && box.ymax < 0;
}

__device__ CandidateBox empty_box() {
    return {INFINITY, INFINITY, -INFINITY, -INFINITY};
}

__device__ CandidateBox merge(CandidateBox a, CandidateBox b) {
    if (!present(a)) return b;
    if (!present(b)) return a;
    return {fmin(a.xmin, b.xmin), fmin(a.ymin, b.ymin),
            fmax(a.xmax, b.xmax), fmax(a.ymax, b.ymax)};
}

__global__ void validate_and_copy_bounds(
    const CandidateBox* input, CandidateBox* output, std::uint64_t rows,
    std::uint64_t* flags, unsigned long long* invalid_bounds) {
    for (std::uint64_t row =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows;
         row += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto box = input[row];
        const bool active = finite_box(box) && present(box);
        const bool finite_empty = finite_box(box) && !present(box);
        const bool empty = finite_empty || canonical_empty(box);
        if (!active && !empty) atomicAdd(invalid_bounds, 1ull);
        output[row] = active ? box : empty_box();
        flags[row] = active;
    }
}

__global__ void copy_original_ids(const std::uint64_t* input,
                                  std::uint64_t rows,
                                  std::uint64_t original_rows,
                                  std::uint64_t* keys,
                                  unsigned long long* invalid_rows) {
    for (std::uint64_t row =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows;
         row += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto value = input[row];
        keys[row] = value;
        if (value >= original_rows) atomicAdd(invalid_rows, 1ull);
    }
}

__global__ void validate_unique_ids(const std::uint64_t* sorted,
                                    std::uint64_t rows,
                                    unsigned long long* invalid_rows) {
    for (std::uint64_t row =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x + 1;
         row < rows;
         row += std::uint64_t(gridDim.x) * blockDim.x)
        if (sorted[row] == sorted[row - 1]) atomicAdd(invalid_rows, 1ull);
}

__global__ void gather_published_rows(
    const CandidateBox* source_bounds, const std::uint64_t* physical_order,
    const std::uint64_t* original_row_ids, std::uint64_t count,
    CandidateBox* ordered_bounds, std::uint64_t* ordered_rows) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto physical = physical_order[i];
        ordered_bounds[i] = source_bounds[physical];
        ordered_rows[i] = original_row_ids ? original_row_ids[physical]
                                            : physical;
    }
}

void sequence(const cugeo_geometry_cuda_primitive_context& context, std::uint64_t* output,
              std::uint64_t first, std::uint64_t count, BuildDrain& drain,
              PackedStrCancellation cancellation) {
    cugeo_geometry_cuda_primitive_request request{};
    request.struct_size = sizeof(request);
    request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64;
    request.count = count;
    request.output = {output, multiply(count, sizeof(std::uint64_t))};
    request.first = first;
    drain.submitted = true;
    {
        const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::PackedStrSequence);
        check_primitive(drain, cugeo_geometry_cuda_primitive_execute(&context, &request, {nullptr, 0}, nullptr));
    }
    checkpoint(cancellation);
}

__global__ void build_leaves(const CandidateBox* bounds,
                             const std::uint64_t* order,
                             std::uint64_t rows,
                             PackedStrNode* nodes,
                             std::uint64_t leaves) {
    for (std::uint64_t leaf =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         leaf < leaves;
         leaf += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto first = leaf * packed_str_leaf_capacity;
        const auto remaining = rows - first;
        const auto count = remaining < packed_str_leaf_capacity
                               ? remaining
                               : packed_str_leaf_capacity;
        auto box = empty_box();
        for (std::uint64_t i = 0; i < count; ++i)
            box = merge(box, bounds[order[first + i]]);
        nodes[leaf] = {box, first, static_cast<std::uint32_t>(count), 1};
    }
}

__global__ void build_parents(PackedStrNode* nodes,
                              const std::uint64_t* child_order,
                              std::uint64_t child_count,
                              std::uint64_t parent_first,
                              std::uint64_t children_first,
                              std::uint64_t parent_count,
                              std::uint64_t* children) {
    for (std::uint64_t parent =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         parent < parent_count;
         parent += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto first = parent * packed_str_fanout;
        const auto remaining = child_count - first;
        const auto count = remaining < packed_str_fanout
                               ? remaining
                               : packed_str_fanout;
        auto box = empty_box();
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto child = child_order[first + i];
            children[children_first + first + i] = child;
            box = merge(box, nodes[child].bounds);
        }
        nodes[parent_first + parent] = {
            box, children_first + first, static_cast<std::uint32_t>(count), 0};
    }
}

// Only the last parent at each height may have fewer than fanout children;
// its position suffices to recover implicit child starts.

__global__ void renumber_root(std::uint64_t* positions, std::uint64_t root) {
    if (!blockIdx.x && !threadIdx.x) positions[root] = 0;
}

// Parents at IDs [first, first + count) place their children.
__global__ void renumber_children(const PackedStrNode* nodes,
                                  const std::uint64_t* children,
                                  std::uint64_t first, std::uint64_t count,
                                  std::uint64_t remainder,
                                  std::uint64_t* positions) {
    const PackedStrLevelShape shape{positions[first + count - 1], remainder};
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto node = nodes[first + i];
        const auto start = packed_str_child_start(shape, positions[first + i]);
        for (std::uint32_t child = 0; child < node.count; ++child)
            positions[children[node.first + child]] = start + child;
    }
}

// Leaves (IDs [0, count)) place their rows.
__global__ void renumber_rows(const PackedStrNode* leaves, std::uint64_t count,
                              std::uint64_t remainder,
                              const std::uint64_t* positions,
                              const std::uint64_t* order,
                              std::uint64_t* renumbered_order) {
    const PackedStrLevelShape shape{positions[count - 1], remainder};
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto leaf = leaves[i];
        const auto start = packed_str_child_start(shape, positions[i]);
        for (std::uint32_t slot = 0; slot < leaf.count; ++slot)
            renumbered_order[start + slot] = order[leaf.first + slot];
    }
}

__global__ void renumber_nodes(const PackedStrNode* nodes,
                               const std::uint64_t* positions,
                               std::uint64_t first, std::uint64_t count,
                               std::uint64_t remainder,
                               std::uint64_t child_base,
                               PackedStrNode* renumbered) {
    const PackedStrLevelShape shape{positions[first + count - 1], remainder};
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        auto node = nodes[first + i];
        const auto position = positions[first + i];
        node.first = child_base + packed_str_child_start(shape, position);
        renumbered[first + position] = node;
    }
}

static_assert(packed_str_leaf_capacity == packed_str_fanout,
              "the implicit layout treats a leaf's rows as its children");

// Renumbers a packed tree into the implicit level layout; each height's
// partial position reaches `host_partials` once the build drains.
void renumber_levels(const cugeo_geometry_cuda_primitive_context& context,
                     const TreeShape& shape,
                     std::uint64_t rows, PackedStrNode* nodes,
                     std::uint64_t* children, std::uint64_t* order,
                     std::uint64_t* positions, PackedStrNode* renumbered,
                     std::uint64_t* renumbered_order, std::uint64_t* partials,
                     std::uint64_t* host_partials, BuildDrain& drain,
                     PackedStrCancellation cancellation) {
    const auto stream = static_cast<cudaStream_t>(context.stream);
    const auto heights = shape.level_counts.size();
    if (heights > packed_str_max_levels)
        throw BuildFailure{CandidateStatus::Capacity,
                           CandidateDeclineReason::Capacity};
    const auto& count = shape.level_counts;
    std::uint64_t first[packed_str_max_levels]{};
    std::uint64_t children_first[packed_str_max_levels]{};
    std::uint64_t remainder[packed_str_max_levels]{};
    for (std::size_t h = 0; h < heights; ++h) {
        first[h] = h ? first[h - 1] + count[h - 1] : 0;
        if (h > 1)
            children_first[h] =
                children_first[h - 1] + count[h - 1] * packed_str_fanout;
        const auto below = h ? count[h - 1] : rows;
        remainder[h] = below - packed_str_fanout * (count[h] - 1);
    }
    launch(drain, cancellation, renumber_root, 1, 1, positions,
           first[heights - 1]);
    for (auto h = heights - 1; h >= 1; --h)
        launch(drain, cancellation, renumber_children, blocks(count[h]), 128,
               nodes, children, first[h], count[h], remainder[h], positions);
    launch(drain, cancellation, renumber_rows, blocks(count[0]), 128, nodes,
           count[0], remainder[0], positions, order, renumbered_order);
    for (std::size_t h = 0; h < heights; ++h) {
        launch(drain, cancellation, renumber_nodes, blocks(count[h]), 128,
               nodes, positions, first[h], count[h], remainder[h],
               h ? children_first[h] : 0, renumbered);
        if (h) {
            sequence(context, children + children_first[h], first[h - 1],
                     count[h - 1], drain, cancellation);
        }
        check_cuda(cudaMemcpyAsync(partials + h,
                                   positions + first[h] + count[h] - 1,
                                   sizeof(std::uint64_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    check_cuda(cudaMemcpyAsync(nodes, renumbered,
                               multiply(shape.nodes, sizeof(PackedStrNode)),
                               cudaMemcpyDeviceToDevice, stream));
    copy_order(stream, order, renumbered_order, rows);
    read_back(drain, host_partials, partials, heights * sizeof(std::uint64_t));
    checkpoint(cancellation);
}

}  // namespace

CandidateStatus build_packed_str(
    const cugeo_geometry_cuda_primitive_context& context, PackedStrBuildInput input,
    CandidateOwnerIdentity owner, std::uint64_t generation,
    PackedStrOwnerOps owner_ops, cugeo_geometry_cuda_primitive_span retained,
    cugeo_geometry_cuda_primitive_span scratch, PackedStrIndexStorage* output,
    CandidateBuildTelemetry* telemetry,
    PackedStrCancellation cancellation) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::PackedStrBuild);
    const auto rows = input.physical_rows;
    CandidateBuildTelemetry build_telemetry{};
    build_telemetry.selected = CandidateIndexKind::PackedStr;
    build_telemetry.view_generation = generation;
    build_telemetry.original_rows = input.original_rows;
    auto fail = [&](CandidateStatus status,
                    CandidateDeclineReason decline) noexcept {
        build_telemetry.decline = decline;
        if (telemetry) *telemetry = build_telemetry;
        return status;
    };
    if (!telemetry)
        return CandidateStatus::BadView;
    if (!output || (!input.bounds && rows))
        return fail(CandidateStatus::BadView, CandidateDeclineReason::Shape);
    if (output->publication || output->view.strategy_payload)
        return fail(CandidateStatus::BadView,
                    CandidateDeclineReason::Unavailable);
    if (!owner_ops.retain || !owner_ops.release)
        return fail(CandidateStatus::BadView,
                    CandidateDeclineReason::Unavailable);
    if (const auto identity = build_context_status(context);
        identity != CandidateStatus::Success)
        return fail(identity, identity == CandidateStatus::DeviceError
                                  ? CandidateDeclineReason::None
                                  : CandidateDeclineReason::Shape);
    if (rows > input.original_rows)
        return fail(CandidateStatus::BadQuery, CandidateDeclineReason::Shape);

    RequirementLayouts layouts{};
    auto status = requirement_layouts(context, rows, &layouts);
    if (status != CandidateStatus::Success)
        return fail(status, primitive_decline(status));
    build_telemetry.build_scratch_bytes = layouts.requirements.scratch_bytes;
    build_telemetry.retained_bytes = layouts.requirements.retained_bytes;
    build_telemetry.build_peak_bytes = layouts.requirements.build_peak_bytes;
    const cugeo_geometry_cuda_primitive_span input_bounds{
        const_cast<CandidateBox*>(input.bounds),
        multiply(rows, sizeof(CandidateBox))};
    const cugeo_geometry_cuda_primitive_span input_rows{
        const_cast<std::uint64_t*>(input.original_row_ids),
        multiply(rows, sizeof(std::uint64_t))};
    if (retained.bytes < layouts.requirements.retained_bytes ||
        scratch.bytes < layouts.requirements.scratch_bytes)
        return fail(CandidateStatus::Capacity,
                    CandidateDeclineReason::Capacity);
    if ((retained.bytes &&
         (!aligned_pointer(retained.data, alignment) ||
          !device_pointer(retained.data, context.device))) ||
        (scratch.bytes &&
         (!aligned_pointer(scratch.data, alignment) ||
          !device_pointer(scratch.data, context.device))) ||
        (rows && !device_pointer(input.bounds, context.device)) ||
        (rows && input.original_row_ids &&
         !device_pointer(input.original_row_ids, context.device)) ||
        overlap(retained, scratch) || overlap(input_bounds, retained) ||
        overlap(input_bounds, scratch) ||
        (input.original_row_ids &&
         (overlap(input_rows, retained) || overlap(input_rows, scratch) ||
          overlap(input_rows, input_bounds))))
        return fail(CandidateStatus::BadView, CandidateDeclineReason::Shape);

    auto stream = static_cast<cudaStream_t>(context.stream);
    BuildDrain drain{stream, false, &build_telemetry.work};
    using packed_str_build_testing::Phase;
    try {
        checkpoint(cancellation);
        mark(Phase::validate, stream);
        if (layouts.requirements.retained_bytes) {
            // Stable construction includes every retained byte, including
            // alignment gaps and unused fanout tails.
            check_cuda(cudaMemsetAsync(retained.data, 0,
                                       layouts.requirements.retained_bytes,
                                       stream));
            drain.submitted = true;
        }
        auto* source_bounds =
            at<CandidateBox>(retained, layouts.source_bounds);
        auto* ordered_bounds =
            at<CandidateBox>(retained, layouts.ordered_bounds);
        auto* order = at<std::uint64_t>(retained, layouts.order);
        auto* nodes = at<PackedStrNode>(retained, layouts.nodes);
        auto* children = at<std::uint64_t>(retained, layouts.children);
        auto* flags = at<std::uint64_t>(scratch, layouts.flags);
        SortBuffers buffers{
            at<std::uint64_t>(scratch, layouts.keys_a),
            at<std::uint64_t>(scratch, layouts.keys_b),
            at<std::uint64_t>(scratch, layouts.values_a),
            at<std::uint64_t>(scratch, layouts.values_b),
            {at<std::uint8_t>(scratch, layouts.primitive),
             layouts.primitive_bytes}};
        auto* controls = at<std::uint64_t>(scratch, layouts.controls);
        auto* invalid_bounds =
            reinterpret_cast<unsigned long long*>(controls);
        auto* invalid_rows =
            reinterpret_cast<unsigned long long*>(controls + 1);
        auto* active_device = controls + 2;

        if (rows) {
            check_cuda(cudaMemsetAsync(controls, 0, 3 * sizeof(std::uint64_t),
                                       stream));
            drain.submitted = true;
            launch(drain, cancellation, validate_and_copy_bounds, blocks(rows),
                   128, input.bounds, source_bounds, rows, flags,
                   invalid_bounds);
            if (input.original_row_ids) {
                launch(drain, cancellation, copy_original_ids, blocks(rows),
                       128, input.original_row_ids, rows, input.original_rows,
                       buffers.keys_a, invalid_rows);
                const auto* sorted = radix_keys(
                    context, drain, rows, buffers.keys_a, buffers.keys_b,
                    buffers.primitive);
                drain.submitted = true;
                checkpoint(cancellation);
                if (rows > 1)
                    launch(drain, cancellation, validate_unique_ids,
                           blocks(rows - 1), 128, sorted, rows, invalid_rows);
            }
            cugeo_geometry_cuda_primitive_request select{};
            select.struct_size = sizeof(select);
            select.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64;
            select.count = rows;
            select.input = {flags, multiply(rows, sizeof(std::uint64_t))};
            select.output = {order, multiply(rows, sizeof(std::uint64_t))};
            select.values_output = {active_device, sizeof(std::uint64_t)};
            check_primitive(drain, cugeo_geometry_cuda_primitive_execute(
                &context, &select, buffers.primitive, nullptr));
            drain.submitted = true;
            checkpoint(cancellation);
        }

        std::uint64_t host_control[3]{};
        if (rows) {
            read_back(drain, host_control, controls, sizeof(host_control));
            check_cuda(cudaStreamSynchronize(stream));
            drain.submitted = false;
        }
        if (host_control[0])
            throw BuildFailure{CandidateStatus::BadQuery,
                               CandidateDeclineReason::Nonfinite};
        if (host_control[1])
            throw BuildFailure{CandidateStatus::BadQuery,
                               CandidateDeclineReason::Shape};
        const auto active = host_control[2];
        if (active > rows)
            throw BuildFailure{CandidateStatus::DeviceError,
                               CandidateDeclineReason::ConstructionFailed};

        const auto shape = tree_shape(active);
        std::uint64_t host_partials[packed_str_max_levels]{};
        if (active) {
            pack_rows(context, source_bounds, nodes, false, order, active,
                      packed_str_leaf_capacity, buffers, drain, cancellation);
            launch(drain, cancellation, build_leaves, blocks(shape.leaves),
                   128, source_bounds, order, active, nodes, shape.leaves);
            mark(Phase::levels, stream);
            std::uint64_t level_first = 0;
            std::uint64_t parent_first = shape.leaves;
            std::uint64_t children_first = 0;
            auto child_count = shape.leaves;
            for (std::size_t level = 1; level < shape.level_counts.size();
                 ++level) {
                const auto parent_count = shape.level_counts[level];
                auto* child_order = children + children_first;
                check_cuda(cudaMemsetAsync(
                    child_order, 0xff,
                    multiply(parent_count,
                             multiply(packed_str_fanout,
                                      sizeof(std::uint64_t))),
                    stream));
                drain.submitted = true;
                sequence(context, child_order, level_first, child_count, drain,
                         cancellation);
                pack_rows(context, source_bounds, nodes, true, child_order,
                          child_count, packed_str_fanout, buffers, drain,
                          cancellation);
                launch(drain, cancellation, build_parents,
                       blocks(parent_count), 128, nodes, child_order,
                       child_count, parent_first, children_first,
                       parent_count, children);
                level_first = parent_first;
                parent_first += parent_count;
                children_first +=
                    multiply(parent_count, packed_str_fanout);
                child_count = parent_count;
            }
            mark(Phase::layout, stream);
            renumber_levels(context, shape, active, nodes, children, order,
                            at<std::uint64_t>(scratch, layouts.positions),
                            at<PackedStrNode>(scratch, layouts.renumbered),
                            buffers.keys_a,
                            at<std::uint64_t>(scratch, layouts.partials),
                            host_partials, drain, cancellation);
            launch(drain, cancellation, gather_published_rows, blocks(active),
                   128, source_bounds, order, input.original_row_ids, active,
                   ordered_bounds, order);
        }
        mark(Phase::end, stream);
        checkpoint(cancellation);
        if (drain.submitted) {
            check_cuda(cudaStreamSynchronize(stream));
            drain.submitted = false;
        }
        checkpoint(cancellation);

        build_telemetry.active_rows = active;
        build_telemetry.nodes = shape.nodes;
        build_telemetry.leaves = shape.leaves;
        build_telemetry.depth = shape.depth;
        std::uint32_t cursor_ctas = 1;
        if (cursor_grid_ctas(context.device, &cursor_ctas) !=
            CandidateStatus::Success)
            throw BuildFailure{CandidateStatus::DeviceError,
                               CandidateDeclineReason::None};
        auto* published = new (std::nothrow) PackedStrPublication;
        if (!published)
            throw BuildFailure{CandidateStatus::Capacity,
                               CandidateDeclineReason::Capacity};
        published->owner = owner_ops;
        auto& candidate_payload = published->payload;
        candidate_payload.publication = published;
        candidate_payload.retained_base = retained.data;
        candidate_payload.ordered_bounds = ordered_bounds;
        candidate_payload.nodes = nodes;
        candidate_payload.children = children;
        candidate_payload.ordered_rows = order;
        candidate_payload.build = build_telemetry;
        candidate_payload.cuda_context = context.context;
        candidate_payload.device = context.device;
        candidate_payload.cursor_ctas = cursor_ctas;
        candidate_payload.physical_rows = rows;
        candidate_payload.original_rows = input.original_rows;
        candidate_payload.active_rows = active;
        candidate_payload.node_count = shape.nodes;
        candidate_payload.leaf_count = shape.leaves;
        candidate_payload.root = shape.nodes ? shape.nodes - 1 : UINT64_MAX;
        candidate_payload.depth = shape.depth;
        candidate_payload.stack_slots = shape.stack_slots;
        for (std::uint32_t h = 0; h < packed_str_max_levels; ++h)
            candidate_payload.level_partial[h] = host_partials[h];
        if (!owner_ops.retain(owner_ops.state)) {
            delete published;
            throw BuildFailure{CandidateStatus::BadView,
                               CandidateDeclineReason::Unavailable};
        }
        CandidateIndexView candidate_view{
            CandidateIndexKind::PackedStr,
            owner,
            generation,
            input.original_rows,
            active,
            layouts.requirements.retained_bytes,
            &published->payload,
            packed_str_cursor_operations(),
            &lifetime};
        output->publication = published;
        // Publish the immutable view last. Rebuilding into a published output
        // is rejected above, so a retained cursor can never observe mutation.
        output->view = candidate_view;
        *telemetry = build_telemetry;
        return CandidateStatus::Success;
    } catch (const BuildFailure& failure) {
        return fail(failure.status, failure.decline);
    } catch (const std::overflow_error&) {
        return fail(CandidateStatus::Capacity,
                    CandidateDeclineReason::Capacity);
    } catch (...) {
        return fail(CandidateStatus::DeviceError, CandidateDeclineReason::None);
    }
}

}  // namespace cugeo_geometry_cuda::index
