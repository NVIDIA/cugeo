// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the CONVEX_HULL derivation of cugeo_geometry_cuda_geometry_derive_device
// (contracts/geometry-functions.md): the candidate count and the refusals of
// a row with a Z ordinate and of a Point with NaN or infinite X or Y, the
// candidate order, the choice of hull strategy (parallel for a row of more
// than a chunk of candidates, sequential otherwise or when the parallel
// workspace is refused for capacity), the hull and output passes in sequence
// on the context stream through context-owned buffers, and the hulls
// published as a region geometry.
// Does not own: the descriptor, identity and selection checks or the
// producer wait (providers/geometry_functions.cpp) or the passes
// (device/geometry_hull.h).
#include "geometry_hull.hpp"

#include "../device/geometry_hull.h"
#include "../device/segments/workspace.h"
#include "../device/segments/readback.h"
#include "region_union_workspace.hpp"

#include <cstdio>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {

namespace {

// Readback words: the function control (6 words), the candidate total, the
// most candidates of a row and the output counts (parts, rings, vertices).
constexpr int kControl = 0, kCandidates = 6, kLongest = 7, kSum = 8;
static_assert(kSum + 2 < segments::Readback::kWords);
static_assert(sizeof(cugeo_geometry_cuda_cpp_function_control) == 6 * sizeof(uint64_t));
static_assert(sizeof(cugeo_geometry_cuda_cpp_gather_counts) == 3 * sizeof(uint64_t));

// Copies `bytes` of device memory into the words from `first` (stream
// ordered, for the next fetch).
void copy_words(ContextWorkspace& workspace, segments::Readback& read, int first,
                const void* device, uint64_t bytes) {
    launched(int(cudaMemcpyAsync(read.word(first), device, bytes, cudaMemcpyDeviceToDevice,
                                 workspace.stream)),
             "convex hull readback copy failed");
}

// The function control as the last fetch read it.
cugeo_geometry_cuda_cpp_function_control control_of(const segments::Readback& read) {
    uint64_t words[6];
    for (int i = 0; i < 6; ++i) words[i] = read[kControl + i];
    cugeo_geometry_cuda_cpp_function_control control;
    std::memcpy(&control, words, sizeof(control));
    return control;
}

}  // namespace

std::unique_ptr<Geometry> derive_convex_hull(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                             bool members,
                                             const cugeo_geometry_cuda_cuda_geometry_derive_desc& in,
                                             TemporaryScope& temporaries, const Buffer* operand,
                                             cugeo_geometry_cuda_stats* stats) {
    const uint64_t rows = source.rows;
    uint64_t output_scan = 0;
    launched(cugeo_geometry_cuda_cpp_envelope_scan_scratch(rows, &output_scan, c->stream),
             "convex hull scan query failed");

    ContextWorkspace workspace(c, stats);
    Counted counted{workspace, stats};
    // Scratch: [control | candidate offsets rows+1 | counts rows+1 | output scan temp].
    Layout scratch_layout;
    const auto control_offset = scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_function_control));
    const auto offsets_offset = scratch_layout.slot(mul(add(rows, 1), 8));
    const auto counts_offset =
        scratch_layout.slot(mul(add(rows, 1), sizeof(cugeo_geometry_cuda_cpp_gather_counts)));
    const auto scan_offset = scratch_layout.slot(output_scan);
    Buffer scratch(c, scratch_layout.bytes);
    auto* control = at<cugeo_geometry_cuda_cpp_function_control>(scratch, control_offset);
    auto* offsets = at<uint64_t>(scratch, offsets_offset);
    auto* counts = at<cugeo_geometry_cuda_cpp_gather_counts>(scratch, counts_offset);
    auto* scan = at<uint8_t>(scratch, scan_offset);

    auto geometry = std::make_unique<Geometry>();
    geometry->kind = CUGEO_GEOMETRY_CUDA_REGION;
    geometry->allocation_evidence = c->owned_evidence();
    geometry->rows = rows;
    geometry->identity = in.identity;
    cugeo_geometry_cuda_cpp_function_control evidence{};
    uint64_t chunk = 0;
    launched(segments::hull_chunk(&chunk), "convex hull chunk query failed");
    std::unique_ptr<Buffer> work;
    {
        Drain drain{c};
        segments::Readback read(workspace);
        launched(cugeo_geometry_cuda_cpp_function_control_init(control, c->stream, &stats->kernel_launches),
                 "convex hull control launch failed");
        launched(cugeo_geometry_cuda_cpp_hull_candidate_counts(source, offsets, read.word(kLongest), control,
                                                 c->stream, &stats->kernel_launches),
                 "convex hull candidate launch failed");
        launched(segments::exclusive_sum(offsets, rows + 1, workspace),
                 "convex hull candidate scan failed");
        copy_words(workspace, read, kCandidates, offsets + rows, sizeof(uint64_t));
        copy_words(workspace, read, kControl, control, sizeof(*control));
        read.fetch();
        const uint64_t candidates = read[kCandidates], longest = read[kLongest];
        evidence = control_of(read);
        if (evidence.refused_row != UINT64_MAX) {
            char message[160]{};
            std::snprintf(message, sizeof(message),
                          "convex hull of row %llu: a Z ordinate (PostGIS keeps it; this hull "
                          "is planar XY)",
                          static_cast<unsigned long long>(evidence.refused_row));
            drain.retire();
            throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
        }
        if (evidence.nonfinite_row != UINT64_MAX) {
            char message[160]{};
            std::snprintf(message, sizeof(message),
                          "convex hull of row %llu: a Point with NaN or infinite X or Y",
                          static_cast<unsigned long long>(evidence.nonfinite_row));
            drain.retire();
            throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
        }

        // Work: [values ping-pong | keys ping-pong, then the parallel
        // strategy's candidate points or the sequential one's chains | ring
        // (one slot per candidate and per row) | hull counts | sort temp,
        // then the parallel strategy's hull scratch].
        uint64_t* ordered = nullptr;
        uint64_t* ring = nullptr;
        if (candidates) {
            uint64_t sort_bytes = 0, hull_bytes = 0;
            launched(cugeo_geometry_cuda_cpp_hull_order_scratch(candidates, rows, offsets, &sort_bytes),
                     "convex hull order query failed");
            uint64_t parallel_chunk = longest > chunk ? chunk : 0;
            if (parallel_chunk) {
                const int sized =
                    segments::convex_hulls_scratch(candidates, rows, parallel_chunk, &hull_bytes);
                launched(sized == -1 ? 0 : sized, "convex hull scratch query failed");
                if (sized == -1) parallel_chunk = 0;
            }
            Layout work_layout;
            const auto values_offset = work_layout.slot(mul(candidates, 16));
            const auto keys_offset = work_layout.slot(mul(candidates, 16));
            const auto ring_offset = work_layout.slot(mul(add(candidates, rows), 8));
            const auto hulls_offset = work_layout.slot(mul(rows, sizeof(segments::HullCounts)));
            const auto temp_offset = work_layout.slot(sort_bytes);
            const uint64_t sequential_bytes = work_layout.bytes;
            const uint64_t parallel_bytes =
                hull_bytes > sort_bytes ? add(sequential_bytes, hull_bytes - sort_bytes)
                                        : sequential_bytes;
            if (parallel_chunk) {
                try {
                    work = std::make_unique<Buffer>(c, parallel_bytes);
                } catch (const Failure& refused) {
                    if (refused.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                    parallel_chunk = 0;
                }
            }
            if (!work) work = std::make_unique<Buffer>(c, sequential_bytes);
            auto* values_base = at<uint64_t>(*work, values_offset);
            auto* keys_base = at<uint64_t>(*work, keys_offset);
            uint64_t* values[2] = {values_base, values_base + candidates};
            uint64_t* keys[2] = {keys_base, keys_base + candidates};
            launched(cugeo_geometry_cuda_cpp_hull_order(source, offsets, candidates, values, keys,
                                          at<uint8_t>(*work, temp_offset), sort_bytes,
                                          &ordered, c->stream, &stats->kernel_launches,
                                          &stats->primitive_calls),
                     "convex hull order failed");
            ring = at<uint64_t>(*work, ring_offset);
            launched(cugeo_geometry_cuda_cpp_hull_rows(source, members, offsets, candidates, longest,
                                         parallel_chunk, ordered, keys_base, ring,
                                         at<segments::HullCounts>(*work, hulls_offset),
                                         at<uint8_t>(*work, temp_offset), hull_bytes, counts,
                                         control, c->stream, &stats->kernel_launches,
                                         &stats->primitive_calls),
                     "convex hull launch failed");
        } else {
            launched(cugeo_geometry_cuda_cpp_hull_rows(source, members, offsets, 0, 0, 0, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, 0, counts, control,
                                         c->stream, &stats->kernel_launches,
                                         &stats->primitive_calls),
                     "convex hull launch failed");
        }
        launched(cugeo_geometry_cuda_cpp_envelope_scan(counts, rows, scan, output_scan, c->stream,
                                         &stats->primitive_calls),
                 "convex hull output scan failed");
        copy_words(workspace, read, kSum, counts + rows, sizeof(cugeo_geometry_cuda_cpp_gather_counts));
        copy_words(workspace, read, kControl, control, sizeof(*control));
        read.fetch();
        const cugeo_geometry_cuda_cpp_gather_counts sum{read[kSum], read[kSum + 1], read[kSum + 2]};
        evidence = control_of(read);

        Layout layout;
        const auto co = layout.slot(mul(sum.vertices, 32)), ost = layout.slot(rows),
                   odi = layout.slot(rows), ofa = layout.slot(rows),
                   rp = layout.slot(mul(add(rows, 1), 8)),
                   pr = layout.slot(mul(add(sum.parts, 1), 8)),
                   rc = layout.slot(mul(add(sum.rings, 1), 8));
        geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
        auto& output = *geometry->buffer;
        launched(cugeo_geometry_cuda_cpp_hull_fill(source, offsets, ordered, ring, counts, sum.vertices,
                                     {at<uint8_t>(output, ost), at<uint8_t>(output, ofa),
                                      at<uint8_t>(output, odi)},
                                     at<uint64_t>(output, rp), at<uint64_t>(output, pr),
                                     at<uint64_t>(output, rc), at<double>(output, co), c->stream,
                                     &stats->kernel_launches),
                 "convex hull fill launch failed");
        drain.retire();
        geometry->parts = sum.parts;
        geometry->rings = sum.rings;
        geometry->vertices = sum.vertices;
        geometry->zones = {at<double>(output, co), at<uint64_t>(output, rp),
                           at<uint64_t>(output, pr), at<uint64_t>(output, rc),
                           at<uint8_t>(output, ost), at<uint8_t>(output, ofa),
                           at<uint8_t>(output, odi), nullptr, nullptr, rows,
                           sum.parts, sum.rings, sum.vertices, identity(in.identity)};
    }
    workspace.drain();
    geometry->family_mask = evidence.family_mask;
    geometry->axes_mask = evidence.axes_mask;
    geometry->present_family_mask = evidence.present_families;
    geometry->present_axes_mask = evidence.present_axes;
    geometry->present_point_axes_mask = evidence.present_point_axes;
    geometry->empty_parts = evidence.empty_parts;
    stats->output_count = rows;
    stats->retained_bytes = geometry->buffer->bytes;
    require(temporaries.finish(*geometry->buffer, stats->scratch_bytes), CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "convex hull output is not its last allocation");
    stats->context_owned_device_bytes =
        c->owned - reclaimable_bytes({&scratch, work.get(), operand});
    stats->observed_peak = c->observed_residency();
    return geometry;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
