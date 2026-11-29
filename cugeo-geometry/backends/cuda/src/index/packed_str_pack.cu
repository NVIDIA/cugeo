// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the sort-tile-recursive packing step of the build: x/y sort keys,
// slicing and the radix sorts through the primitive bridge.
// Does not own: leaf/parent construction, renumbering or publication
// (packed_str_build.cu).

#include "packed_str_build.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <utility>

namespace cugeo_geometry_cuda::index {
using namespace packed_str_detail;
namespace {

__device__ std::uint64_t ordered_double(double value) {
    if (value == 0.0) value = 0.0;
    const auto bits = static_cast<std::uint64_t>(__double_as_longlong(value));
    return bits >> 63 ? ~bits : bits ^ (UINT64_C(1) << 63);
}

__device__ double center(double low, double high) {
    return 0.5 * low + 0.5 * high;
}

__global__ void x_keys(const CandidateBox* bounds,
                       const std::uint64_t* input,
                       std::uint64_t count, std::uint64_t* keys,
                       std::uint64_t* values) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto row = input[i];
        keys[i] = ordered_double(center(bounds[row].xmin, bounds[row].xmax));
        values[i] = row;
    }
}

__global__ void node_x_keys(const PackedStrNode* nodes,
                            const std::uint64_t* input,
                            std::uint64_t count, std::uint64_t* keys,
                            std::uint64_t* values) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto node = input[i];
        keys[i] = ordered_double(
            center(nodes[node].bounds.xmin, nodes[node].bounds.xmax));
        values[i] = node;
    }
}

__global__ void y_keys(const CandidateBox* bounds,
                       const std::uint64_t* base_order,
                       std::uint64_t count, std::uint64_t* keys,
                       std::uint64_t* positions) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto row = base_order[i];
        keys[i] = ordered_double(center(bounds[row].ymin, bounds[row].ymax));
        positions[i] = i;
    }
}

__global__ void node_y_keys(const PackedStrNode* nodes,
                            const std::uint64_t* base_order,
                            std::uint64_t count, std::uint64_t* keys,
                            std::uint64_t* positions) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x) {
        const auto node = base_order[i];
        keys[i] = ordered_double(
            center(nodes[node].bounds.ymin, nodes[node].bounds.ymax));
        positions[i] = i;
    }
}

__global__ void slice_keys(std::uint64_t* keys,
                           const std::uint64_t* x_positions,
                           std::uint64_t count,
                           std::uint64_t slice_size) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x)
        keys[i] = x_positions[i] / slice_size;
}

__global__ void gather_order(const std::uint64_t* base_order,
                             const std::uint64_t* positions,
                             std::uint64_t count,
                             std::uint64_t* output) {
    for (std::uint64_t i =
             std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += std::uint64_t(gridDim.x) * blockDim.x)
        output[i] = base_order[positions[i]];
}

std::pair<std::uint64_t*, std::uint64_t*> radix_pairs(
    const cugeo_geometry_cuda_primitive_context& context, BuildDrain& drain,
    std::uint64_t count,
    std::uint64_t* keys_input, std::uint64_t* keys_output,
    std::uint64_t* values_input, std::uint64_t* values_output,
    cugeo_geometry_cuda_primitive_span primitive) {
    cugeo_geometry_cuda_primitive_request request{};
    request.struct_size = sizeof(request);
    request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
    request.count = count;
    request.input = {keys_input, multiply(count, 8)};
    request.output = {keys_output, multiply(count, 8)};
    request.values_input = {values_input, multiply(count, 8)};
    request.values_output = {values_output, multiply(count, 8)};
    request.begin_bit = 0;
    request.end_bit = 64;
    std::uint32_t selected = 0;
    check_primitive(drain, cugeo_geometry_cuda_primitive_execute(&context, &request,
                                                   primitive, &selected));
    return selected ? std::make_pair(keys_output, values_output)
                    : std::make_pair(keys_input, values_input);
}

}  // namespace

namespace packed_str_detail {

std::uint64_t* radix_keys(const cugeo_geometry_cuda_primitive_context& context,
                          BuildDrain& drain, std::uint64_t count,
                          std::uint64_t* keys_input,
                          std::uint64_t* keys_output,
                          cugeo_geometry_cuda_primitive_span primitive) {
    cugeo_geometry_cuda_primitive_request request{};
    request.struct_size = sizeof(request);
    request.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64;
    request.count = count;
    request.input = {keys_input, multiply(count, sizeof(std::uint64_t))};
    request.output = {keys_output, multiply(count, sizeof(std::uint64_t))};
    request.begin_bit = 0;
    request.end_bit = 64;
    std::uint32_t selected = 0;
    check_primitive(drain, cugeo_geometry_cuda_primitive_execute(&context, &request,
                                                   primitive, &selected));
    return selected ? keys_output : keys_input;
}

void pack_rows(const cugeo_geometry_cuda_primitive_context& context,
               const CandidateBox* bounds, PackedStrNode* nodes,
               bool node_source, std::uint64_t* base_order,
               std::uint64_t count, std::uint64_t width,
               const SortBuffers& buffers, BuildDrain& drain,
               PackedStrCancellation cancellation) {
    if (count <= 1) return;
    auto stream = static_cast<cudaStream_t>(context.stream);
    using packed_str_build_testing::Phase;
    const auto phase = [&](Phase p) {
        if (!node_source) mark(p, stream);
    };
    phase(Phase::keys);
    if (node_source)
        launch(drain, cancellation, node_x_keys, blocks(count), 128, nodes,
               base_order, count, buffers.keys_a, buffers.values_a);
    else
        launch(drain, cancellation, x_keys, blocks(count), 128, bounds,
               base_order, count, buffers.keys_a, buffers.values_a);
    phase(Phase::sort);
    const auto x = radix_pairs(context, drain, count, buffers.keys_a, buffers.keys_b,
                               buffers.values_a, buffers.values_b,
                               buffers.primitive);
    checkpoint(cancellation);
    phase(Phase::pack);
    copy_order(stream, base_order, x.second, count);
    drain.submitted = true;
    checkpoint(cancellation);

    phase(Phase::keys);
    if (node_source)
        launch(drain, cancellation, node_y_keys, blocks(count), 128, nodes,
               base_order, count, buffers.keys_a, buffers.values_a);
    else
        launch(drain, cancellation, y_keys, blocks(count), 128, bounds,
               base_order, count, buffers.keys_a, buffers.values_a);
    phase(Phase::sort);
    auto y = radix_pairs(context, drain, count, buffers.keys_a, buffers.keys_b,
                         buffers.values_a, buffers.values_b,
                         buffers.primitive);
    checkpoint(cancellation);

    const auto groups = divide_up(count, width);
    const auto slices = static_cast<std::uint64_t>(
        std::ceil(std::sqrt(static_cast<long double>(groups))));
    const auto slice_size = multiply(divide_up(count, multiply(slices, width)),
                                     width);
    phase(Phase::keys);
    launch(drain, cancellation, slice_keys, blocks(count), 128, y.first,
           y.second, count, slice_size);
    auto* other_keys = y.first == buffers.keys_a ? buffers.keys_b
                                                  : buffers.keys_a;
    auto* other_values = y.second == buffers.values_a ? buffers.values_b
                                                       : buffers.values_a;
    phase(Phase::sort);
    const auto packed = radix_pairs(context, drain, count, y.first, other_keys,
                                    y.second, other_values,
                                    buffers.primitive);
    checkpoint(cancellation);
    phase(Phase::pack);
    launch(drain, cancellation, gather_order, blocks(count), 128, base_order,
           packed.second, count, buffers.keys_a);
    copy_order(stream, base_order, buffers.keys_a, count);
    drain.submitted = true;
    checkpoint(cancellation);
}

}  // namespace packed_str_detail
}  // namespace cugeo_geometry_cuda::index
