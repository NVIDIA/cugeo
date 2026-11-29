// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_evaluate_region_pairs_device:
// span, stream and index validation, the bad-row, CRS and numeric-envelope
// errors, and the tiling of classification, refinement and scatter.
// Does not own: the public boundary (api/region_pairs.cpp), the
// classification passes (device/region_pairs.cu) or the refinement and its
// topology (device/region_pair_cursor.cu, device/region_pair_relate.cu).
#include "fragment_internal.hpp"
#include "pair_rows.hpp"
#include "region_pair_topology.hpp"

#include "../device/region_pairs.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <utility>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

const char* operation_name(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS: return "ST_Contains";
        case CUGEO_GEOMETRY_CUDA_WITHIN: return "ST_Within";
        case CUGEO_GEOMETRY_CUDA_COVERS: return "ST_Covers";
        case CUGEO_GEOMETRY_CUDA_COVERED_BY: return "ST_CoveredBy";
        case CUGEO_GEOMETRY_CUDA_TOUCHES: return "ST_Touches";
        default: return "ST_Intersects";
    }
}

void span(Context* c, const uint64_t* rows, uint64_t bytes, uint64_t count) {
    require(bytes == mul(count, 8), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "region pair map span/extent mismatch");
    require(reinterpret_cast<uintptr_t>(rows) % 8 == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "misaligned region pair map");
    device_span(c, rows, bytes);
}

}  // namespace

cugeo_geometry_cuda_status evaluate_region_pairs_device(void* context, void* left_resource,
                                          void* right_resource,
                                          const cugeo_geometry_cuda_cuda_region_pairs_desc* request,
                                          void** out, cugeo_geometry_cuda_stats* stats,
                                          cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* left = static_cast<Index*>(left_resource);
        auto* right = static_cast<Index*>(right_resource);
        Scope scope(c);
        const auto& in = *request;
        const auto operation = in.operation;
        require(operation == CUGEO_GEOMETRY_CUDA_INTERSECTS || operation == CUGEO_GEOMETRY_CUDA_CONTAINS ||
                    operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERS ||
                    operation == CUGEO_GEOMETRY_CUDA_COVERED_BY || operation == CUGEO_GEOMETRY_CUDA_TOUCHES,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "region pair evaluation takes a topology predicate");
        const auto count = in.count;
        span(c, in.left_rows, in.left_rows_bytes, count);
        span(c, in.right_rows, in.right_rows_bytes, count);
        require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "region pair map context/device mismatch");
        stream_owner(c, in.producer_stream);
        launched(cugeo_geometry_cuda_cpp_pair_rows_ready(), "pair row range check readiness check failed");
        launched(cugeo_geometry_cuda_cpp_region_pair_ready(), "region-pair kernel readiness check failed");
        launched(cugeo_geometry_cuda_cpp_region_pairs_ready(), "region pair kernel readiness check failed");
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        // Range before every other failure, as the Point/region pairing.
        if (count) {
            Buffer key(c, sizeof(unsigned long long));
            Drain drain{c};
            require_pair_rows(c, {in.left_rows, left->rows}, {in.right_rows, right->rows}, count,
                              static_cast<unsigned long long*>(key.address), "region pair",
                              "left", "right", stats);
            drain.settled();
        }
        cugeo_geometry_cuda_prepared_view left_view{}, right_view{};
        region_pair_view(c, left, &left_view);
        if (right == left) {
            right_view = left_view;
        } else {
            region_pair_view(c, right, &right_view);
        }
        // Map entries name source rows, which are view rows of an index over
        // every row of its geometry.
        require(!left_view.source_rows && !right_view.source_rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "region pair evaluation needs indexes over every geometry row");
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS, count);
        stats->retained_bytes = result->buffer ? result->buffer->bytes : 0;
        if (!count) {
            result->length = 0;
            stats->context_owned_device_bytes = c->owned;
            stats->observed_peak = c->observed_residency();
            *out = result.release();
            return;
        }
        const bool self = left == right;
        const bool sides = operation != CUGEO_GEOMETRY_CUDA_INTERSECTS;
        const cugeo_geometry_cuda_region_pair_predicate predicate{operation, 0, 0.};
        const cugeo_geometry_cuda_region_pairs_maps maps{left_view.regions.states, right_view.regions.states,
                                           in.left_rows, in.right_rows,
                                           left_view.regions.row_srid,right_view.regions.row_srid,
                                           left->identity.srid,right->identity.srid,operation};
        Layout fixed;
        const auto control_at = fixed.slot(sizeof(cugeo_geometry_cuda_region_pair_control));
        const auto pairs_control_at = fixed.slot(sizeof(cugeo_geometry_cuda_region_pairs_control));
        const auto left_slots = plan_region_pair_topology(fixed, left_view, true, sides);
        const auto right_slots =
            self ? left_slots : plan_region_pair_topology(fixed, right_view, true, sides);
        Buffer workspace(c, fixed.bytes);
        auto* control = at<cugeo_geometry_cuda_region_pair_control>(workspace, control_at);
        auto* pairs_control = at<cugeo_geometry_cuda_region_pairs_control>(workspace, pairs_control_at);
        const auto left_topology = bind_region_pair_topology(workspace, left_slots, true, sides);
        const auto right_topology = bind_region_pair_topology(workspace, right_slots, true, sides);
        // A tile stages, per pair, its position, candidate and flag, and the
        // relate scratch of a candidate, in at most an eighth of the room
        // left once the workspace above is resident; the tile counts, one per
        // tile, take at most another eighth. One read of the counts sizes
        // every tile.
        const uint64_t per_pair = 8 + sizeof(cugeo_geometry_cuda_region_pair_candidate) + 1 +
                                  (sides ? kRegionPairRelateBytesPerCandidate : 0);
        const auto share = std::max<uint64_t>(8, c->cap(0) / 8);
        const auto tile = std::min(
            count, std::max({uint64_t{1}, share / per_pair, (count + share / 8 - 1) / (share / 8)}));
        const auto tiles = (count + tile - 1) / tile;
        size_t classify_bytes = 0, select_bytes = 0, relate_bytes = 0;
        cugeo_geometry_cuda_region_pair_work sizing{};
        launched(cugeo_geometry_cuda_cpp_region_pairs_classify(maps, count, tile, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, &classify_bytes, &sizing,
                                                 c->stream),
                 "region pair classification sizing failed");
        launched(cugeo_geometry_cuda_cpp_region_pairs_select(maps, 0, tile, nullptr, nullptr, nullptr,
                                               &select_bytes, &sizing, c->stream),
                 "region pair selection sizing failed");
        if (sides)
            launched(cugeo_geometry_cuda_cpp_region_pair_relate_bytes(tile, &relate_bytes),
                     "region pair relate sizing failed");
        Layout layout;
        const auto counts_at = layout.slot(mul(tiles, 8));
        const auto positions_at = layout.slot(mul(tile, 8));
        const auto candidates_at = layout.slot(mul(tile, sizeof(cugeo_geometry_cuda_region_pair_candidate)));
        const auto flags_at = layout.slot(cugeo_geometry_cuda_region_pair_flag_bytes(tile));
        const auto cub_at = layout.slot(std::max(classify_bytes, select_bytes));
        const auto relate_at = layout.slot(relate_bytes);
        Buffer storage(c, layout.bytes);
        auto* tile_counts = at<uint64_t>(storage, counts_at);
        auto* positions = at<uint64_t>(storage, positions_at);
        auto* candidates = at<cugeo_geometry_cuda_region_pair_candidate>(storage, candidates_at);
        auto* flags = at<uint8_t>(storage, flags_at);
        auto* cub_scratch = at<uint8_t>(storage, cub_at);
        PinnedMirror mirror(c, sizeof(cugeo_geometry_cuda_region_pair_control) +
                                   sizeof(cugeo_geometry_cuda_region_pairs_control) + mul(tiles, 8));
        auto* host = mirror.as<cugeo_geometry_cuda_region_pair_control>();
        auto* host_pairs = reinterpret_cast<cugeo_geometry_cuda_region_pairs_control*>(host + 1);
        auto* host_counts = reinterpret_cast<uint64_t*>(host_pairs + 1);
        auto read = [&](std::initializer_list<std::pair<const void*, void*>> spans,
                        std::initializer_list<uint64_t> sizes) {
            auto size = sizes.begin();
            for (const auto& [from, to] : spans) {
                download(c, to, from, *size);
                stats->d2h_bytes = add(stats->d2h_bytes, *size++);
            }
            ++stats->scalar_reads;
            synchronize(c);
        };
        // Counts the work a pass reports, whether or not it was accepted,
        // before its status can fail the call.
        auto pass = [&](auto&& submit) {
            cugeo_geometry_cuda_region_pair_work work{};
            const auto status = submit(&work);
            add_pass_work(stats, work);
            submitted(status);
        };
        auto* values = static_cast<uint8_t*>(result->values);
        Drain drain{c};
        submitted(cugeo_geometry_cuda_cpp_region_pair_reset(control, c->stream));
        auto bytes = classify_bytes;
        pass([&](cugeo_geometry_cuda_region_pair_work* work) {
            return cugeo_geometry_cuda_cpp_region_pairs_classify(maps, count, tile, values, result->validity,
                                                   tile_counts, pairs_control, cub_scratch, &bytes,
                                                   work, c->stream);
        });
        read({{pairs_control, host_pairs}, {tile_counts, host_counts}},
             {sizeof(*host_pairs), mul(tiles, 8)});
        if (host_pairs->first_mixed != ~0ull) {
            uint64_t l=0,r=0;
            download(c,&l,in.left_rows+host_pairs->first_mixed,sizeof(l));
            download(c,&r,in.right_rows+host_pairs->first_mixed,sizeof(r));
            synchronize(c);
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(l)+sizeof(r));++stats->scalar_reads;
            const auto ls=observed_label(c,left_view.regions.row_srid,left->identity.srid,l,stats);
            const auto rs=observed_label(c,right_view.regions.row_srid,right->identity.srid,r,stats);
            char message[192]{};
            std::snprintf(message, sizeof(message),
                          "%s: Operation on mixed SRID geometries (%d) != (%d)",
                          operation_name(operation), int(ls), int(rs));
            throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
        }
        uint64_t refined = 0;
        for (uint64_t t = 0; t < tiles; ++t) {
            const auto selected = host_counts[t];
            const auto first = t * tile;
            const auto n = std::min(tile, count - first);
            require(selected <= n, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "region pair tile count exceeds its tile");
            if (!selected) continue;
            if (!refined) {
                pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                    return cugeo_geometry_cuda_cpp_region_pair_topology(&left_view, &left_topology, work,
                                                          c->stream);
                });
                if (!self)
                    pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                        return cugeo_geometry_cuda_cpp_region_pair_topology(&right_view, &right_topology, work,
                                                              c->stream);
                    });
            }
            bytes = select_bytes;
            pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                return cugeo_geometry_cuda_cpp_region_pairs_select(maps, first, n, positions, pairs_control,
                                                     cub_scratch, &bytes, work, c->stream);
            });
            pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                return cugeo_geometry_cuda_cpp_region_pairs_candidates(maps, positions, selected, candidates,
                                                         work, c->stream);
            });
            pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                return cugeo_geometry_cuda_cpp_region_pair_flags(&left_view, &left_topology, &right_view,
                                                   &right_topology, predicate, candidates,
                                                   selected, flags,
                                                   at<uint8_t>(storage, relate_at), relate_bytes,
                                                   control, work, c->stream);
            });
            pass([&](cugeo_geometry_cuda_region_pair_work* work) {
                return cugeo_geometry_cuda_cpp_region_pairs_scatter(positions, flags, selected, values, work,
                                                      c->stream);
            });
            refined = add(refined, selected);
        }
        if (refined) {
            read({{control, host}}, {sizeof(*host)});
            if (host->error == CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC) {
                char message[256]{};
                std::snprintf(
                    message, sizeof(message),
                    "%s source pair (%llu, %llu) exceeds the exact region numeric envelope",
                    operation_name(operation), static_cast<unsigned long long>(host->error_left),
                    static_cast<unsigned long long>(host->error_right));
                throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
            }
            require(host->error == CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "region pair refinement reported an unknown device error");
        }
        drain.retire();
        result->length = count;
        stats->candidate_pairs = count;
        stats->refinement_pairs = refined;
        stats->output_count = count;
        stats->scratch_bytes = pin_bytes({&workspace, &storage});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&workspace, &storage});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
