// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pair_rows.hpp"
#include "region_pair_topology.hpp"
#include "geometry_gather.hpp"
#include "../device/selected_region_pairs.h"

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status evaluate_selected_region_pairs_device(
    void* context, void* lresource, void* rresource, cugeo_geometry_cuda_operation operation,
    const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    if (out) *out = nullptr;
    return guarded(diagnostic, [&] {
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const bool sample_residency = stats != nullptr;
        if (!stats) stats = &local;
        auto* c = static_cast<Context*>(context);
        auto* left = static_cast<Geometry*>(lresource);
        auto* right = static_cast<Geometry*>(rresource);
        Scope scope(c); const auto& in = *selection;
        const auto bytes = mul(in.count, 8);
        require(in.left_rows_bytes == bytes && in.right_rows_bytes == bytes &&
                    reinterpret_cast<uintptr_t>(in.left_rows)%8 == 0 &&
                    reinterpret_cast<uintptr_t>(in.right_rows)%8 == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid selected Region map span/alignment");
        require(in.cuda_context == c->context && in.device_ordinal == c->options.device_ordinal,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "selected Region context/device mismatch");
        device_span(c, in.left_rows, bytes); device_span(c, in.right_rows, bytes);
        stream_owner(c, in.producer_stream);
        Event ready; driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        Drain completion{c};
        stats->runtime_baseline = sample_residency ? c->residency() : 0; AllocationPlan allocation(c, stats);
        if (in.count) {
            Buffer key(c, 8); Drain range{c};
            require_pair_rows(c, {in.left_rows, left->rows}, {in.right_rows, right->rows},
                in.count, static_cast<unsigned long long*>(key.address),
                "occurrence", "left", "right", stats);
            range.settled();
        }
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS, in.count);
        if (in.count) {
            launched(cugeo_geometry_cuda_cpp_region_pair_ready(), "Region predicate readiness failed");
            const bool self = left == right, sides = operation == CUGEO_GEOMETRY_CUDA_CONTAINS;
            const unsigned carriers = self ? 1 : 2;
            Buffer sources(c, 2*sizeof(cugeo_geometry_cuda_cpp_gather_source)),
                packet(c, sizeof(cugeo_geometry_cuda_selected_region_plan));
            Drain borrowed{c};
            auto* source = static_cast<cugeo_geometry_cuda_cpp_gather_source*>(sources.address);
            launched(cugeo_geometry_cuda_cpp_selected_region_sources({left->points, left->zones, left->kind == CUGEO_GEOMETRY_CUDA_POINT},
                {right->points, right->zones, right->kind == CUGEO_GEOMETRY_CUDA_POINT}, source, c->stream), "Region source setup failed");
            ++stats->kernel_launches;
            auto* plan = static_cast<cugeo_geometry_cuda_selected_region_plan*>(packet.address);
            auto read = [&] {
                cugeo_geometry_cuda_selected_region_plan host{};
                download(c, &host, plan, sizeof(host)); synchronize(c);
                stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host)); ++stats->scalar_reads;
                require(host.control.error != CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_FAMILY,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "demanded Region family is unsupported");
                require(host.control.error != CUGEO_GEOMETRY_CUDA_REGION_PAIR_CRS_MISMATCH,
                        CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "selected Region operands have different SRIDs");
                require(host.control.error != CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "demanded Region pair exceeds the exact region numeric envelope");
                require(!host.control.error, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "invalid Region refinement state");
                for (unsigned s = 0; s < carriers; ++s)
                    require(host.guards[s].invalid_position == UINT64_MAX, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "invalid compact Region row");
                return host;
            };
            auto run = [&](uint64_t capacity, bool global) {
                const auto rows = mul(capacity, self ? 2 : 1);
                require(rows < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
                        "selected Region metadata exceeds scan capacity");
                Layout slots;
                const auto active_at = slots.slot(capacity), indices_at = slots.slot(mul(capacity, 8));
                uint64_t key_at[2]{}, sort_at[2]{}, base_at[2]{};
                uint64_t* keys[2]{}; uint64_t* sorted[2]{};
                cugeo_geometry_cuda_cpp_gather_counts* bases[2]{};
                for (unsigned s = 0; s < carriers; ++s) {
                    key_at[s] = slots.slot(mul(rows, 8)); sort_at[s] = slots.slot(mul(rows, 8));
                    base_at[s] = slots.slot(mul(add(rows, 1), sizeof(cugeo_geometry_cuda_cpp_gather_counts)));
                }
                size_t select_bytes = 0, plan_bytes = 0;
                cugeo_geometry_cuda_prepared_view original[2]{};
                for (unsigned s = 0; s < 2; ++s) {
                    const auto* g = s ? right : left;
                    auto rows = g->zones;
                    if (g->kind == CUGEO_GEOMETRY_CUDA_POINT) {
                        rows.rows = g->rows;
                        rows.states = g->points.states;
                        rows.dimensions = g->points.dimensions;
                        rows.identity = g->points.identity;
                    }
                    original[s].regions = geometry::ZonesView(rows);
                }
                launched(cugeo_geometry_cuda_cpp_selected_region_select(original, original+1, in.left_rows,
                    in.right_rows, 0, capacity, nullptr, nullptr, &plan->control, nullptr,
                    &select_bytes, nullptr, nullptr, c->stream), "selection sizing failed");
                launched(cugeo_geometry_cuda_cpp_selected_region_plan(in.left_rows, in.right_rows, nullptr,
                    capacity, self, 0, source, keys, sorted, bases, plan->guards, plan,
                    nullptr, &plan_bytes, c->stream, nullptr, nullptr), "Region planning sizing failed");
                const auto temp_at = slots.slot(std::max(select_bytes, plan_bytes));
                Buffer metadata(c, slots.bytes); Drain planned{c};
                auto* active = at<uint8_t>(metadata, active_at);
                auto* indices = at<uint64_t>(metadata, indices_at);
                auto* temp = at<uint8_t>(metadata, temp_at);
                for (unsigned s = 0; s < carriers; ++s) {
                    keys[s] = at<uint64_t>(metadata, key_at[s]);
                    sorted[s] = at<uint64_t>(metadata, sort_at[s]);
                    bases[s] = at<cugeo_geometry_cuda_cpp_gather_counts>(metadata, base_at[s]);
                }
                driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(plan), 0, sizeof(*plan),
                    static_cast<CUstream>(c->stream)));
                auto select = [&](uint64_t base, uint64_t count) {
                    auto available = select_bytes;
                    launched(cugeo_geometry_cuda_cpp_selected_region_select(original, original+1, in.left_rows,
                        in.right_rows, base, count, active, indices, &plan->control, temp,
                        &available, static_cast<uint8_t*>(result->values), result->validity,
                        c->stream), "occurrence selection failed");
                    ++stats->kernel_launches; ++stats->primitive_calls;
                };
                auto shape = [&](unsigned round) {
                    auto available = plan_bytes;
                    launched(cugeo_geometry_cuda_cpp_selected_region_plan(in.left_rows, in.right_rows, indices,
                        capacity, self, round, source, keys, sorted, bases, plan->guards, plan,
                        temp, &available, c->stream, &stats->kernel_launches,
                        &stats->primitive_calls), "demanded Region planning failed");
                    if (self) stats->d2d_bytes = add(stats->d2d_bytes, 8);
                };
                unsigned round = 0;
                for (uint64_t base = 0; base < in.count; base += std::min(capacity, in.count-base)) {
                    select(base, std::min(capacity, in.count-base)); shape(round++ % 2);
                }
                const auto host = read(); planned.settled();
                const auto total_active = add(host.control.total_candidates, host.control.matches);
                if (!total_active) return;
                std::unique_ptr<Geometry> packed[2];
                cugeo_geometry_cuda_prepared_view view[2] = {original[0], original[1]};
                const uint64_t* local[2]{}; const cugeo_geometry_cuda_cpp_gather_counts* extents[2]{};
                Layout layout;
                RegionPairTopologySlots topology_slots[2]{};
                uint64_t bounds_at[2]{}; size_t bounds_bytes[2]{};
                for (unsigned s = 0; s < carriers; ++s) {
                    const bool direct = global && (s ? right : left)->kind == CUGEO_GEOMETRY_CUDA_REGION &&
                                        !view[s].regions.operand_rows.keys &&
                                        host.unique[s] == view[s].regions.rows;
                    if (!direct) {
                        const auto unique = global ? host.unique[s] : rows;
                        const auto* side = s ? right : left;
                        packed[s] = allocate_gather_regions(c, unique, host.maxima[(round-1)%2][s],
                            side->identity, side->zones.source_families != nullptr);
                        view[s].regions = geometry::ZonesView(packed[s]->zones);
                        view[s].source_rows = local[s] = keys[s];
                        if (!global) extents[s] = bases[s]+rows;
                    }
                    bounds_at[s] = layout.slot(mul(view[s].regions.rows, cugeo_geometry_cuda_cpp_region_pair_block_bytes()));
                    topology_slots[s] = plan_region_pair_topology(layout, view[s], true, sides);
                    launched(cugeo_geometry_cuda_cpp_selected_region_bounds(view+s, nullptr, nullptr,
                        bounds_bytes+s, nullptr, c->stream), "Region bounds sizing failed");
                }
                if (self) { view[1] = view[0]; local[1] = local[0]; extents[1] = extents[0]; }
                const auto bounds_temp = layout.slot(std::max(bounds_bytes[0], bounds_bytes[1]));
                Buffer prepared(c, layout.bytes);
                cugeo_geometry_cuda_region_pair_topology topology[2]{};
                for (unsigned s = 0; s < carriers; ++s) {
                    view[s].bounds = at<uint8_t>(prepared, bounds_at[s]);
                    topology[s] = bind_region_pair_topology(prepared, topology_slots[s], true, sides);
                }
                if (self) { view[1] = view[0]; topology[1] = topology[0]; }
                uint64_t budget = global ? std::min(total_active, std::max<uint64_t>(1,
                    c->cap(0)/(sizeof(cugeo_geometry_cuda_region_pair_candidate)+4+
                              (sides ? kRegionPairRelateBytesPerCandidate : 0)))) : capacity;
                size_t relate_bytes = 0; uint64_t flags_at = 0, scratch_at = 0;
                std::unique_ptr<Buffer> batch;
                for (;;) {
                    if (sides) launched(cugeo_geometry_cuda_cpp_region_pair_relate_bytes(budget, &relate_bytes),
                                        "Region relation sizing failed");
                    Layout b; b.slot(mul(budget, sizeof(cugeo_geometry_cuda_region_pair_candidate)));
                    flags_at = b.slot(cugeo_geometry_cuda_region_pair_flag_bytes(budget));
                    scratch_at = b.slot(std::max<size_t>(relate_bytes, 1));
                    try { batch = std::make_unique<Buffer>(c, b.bytes); break; }
                    catch (const Failure& error) {
                        if (!global || error.status != CUGEO_GEOMETRY_CUDA_CAPACITY || budget == 1) throw;
                        budget /= 2;
                    }
                }
                Drain evaluated{c};
                auto prepare = [&] {
                    for (unsigned s = 0; s < carriers; ++s) {
                        if (packed[s]) fill_gather_regions(c, *packed[s],
                            {source+s, 1, keys[s], nullptr, packed[s]->rows}, bases[s],
                            temp, plan_bytes, global ? nullptr : bases[s]+rows,
                            global ? nullptr : &plan->control.error, stats);
                        auto needed = bounds_bytes[s];
                        cugeo_geometry_cuda_region_pair_work work{};
                        const auto bounds_status = cugeo_geometry_cuda_cpp_selected_region_bounds(view+s,
                            const_cast<void*>(view[s].bounds), at<uint8_t>(prepared, bounds_temp),
                            &needed, &work, c->stream);
                        add_pass_work(stats, work);
                        launched(bounds_status, "Region bounds failed");
                        work = {};
                        const auto status = cugeo_geometry_cuda_cpp_region_pair_topology(view+s, topology+s, &work,
                            c->stream, extents[s], &plan->control.error);
                        stats->kernel_launches = add(stats->kernel_launches, work.launches);
                        stats->primitive_calls = add(stats->primitive_calls, work.primitive_calls);
                        launched(status, "Region topology failed");
                    }
                };
                if (global) {
                    prepare();
                    for (unsigned s = 0; s < carriers; ++s) if (packed[s])
                        stats->d2d_bytes = add(stats->d2d_bytes, mul(packed[s]->vertices, 32));
                }
                const auto end = global ? total_active : in.count;
                for (uint64_t base = 0; base < end;) {
                    const auto count = std::min(budget, end-base);
                    if (!global) { select(base, count); shape(UINT32_MAX); prepare(); }
                    auto* selected = global ? indices+base : indices;
                    auto* active = global ? nullptr : &plan->control.matches;
                    auto* candidates = static_cast<cugeo_geometry_cuda_region_pair_candidate*>(batch->address);
                    launched(cugeo_geometry_cuda_cpp_selected_region_candidates(in.left_rows, in.right_rows, selected,
                        count, local[0], local[1], plan, active, candidates, c->stream),
                        "candidate mapping failed");
                    cugeo_geometry_cuda_region_pair_work work{};
                    const auto status = cugeo_geometry_cuda_cpp_region_pair_flags(view, topology, view+1, topology+1,
                        {operation, 0, 0}, candidates, count, at<uint8_t>(*batch, flags_at),
                        at<uint8_t>(*batch, scratch_at), relate_bytes, &plan->control, &work, c->stream,
                        active, extents[0], extents[1]);
                    stats->kernel_launches = add(stats->kernel_launches, work.launches);
                    stats->primitive_calls = add(stats->primitive_calls, work.primitive_calls);
                    launched(status, "exact Region predicate failed");
                    launched(cugeo_geometry_cuda_cpp_selected_region_scatter(selected, at<uint8_t>(*batch, flags_at),
                        count, &plan->control, active, static_cast<uint8_t*>(result->values), c->stream),
                        "occurrence scatter failed");
                    stats->primitive_calls += 2; base += count;
                }
                // Errors stay set on the device. Once one is set, no later
                // window maps a candidate or scatters a flag, and refinement
                // reads only the earlier window's valid candidates, so one
                // read after the last window reports it.
                read(); evaluated.settled();
                stats->candidate_pairs = add(stats->candidate_pairs, total_active);
                if (!global) for (unsigned s = 0; s < carriers; ++s)
                    stats->d2d_bytes = add(stats->d2d_bytes, mul(host.gathered[s], 32));
                stats->scratch_bytes = std::max(stats->scratch_bytes, pin_bytes({&sources, &packet,
                    &metadata, &prepared, batch.get(), packed[0] ? packed[0]->buffer.get() : nullptr,
                    packed[1] ? packed[1]->buffer.get() : nullptr}));
            };
            bool complete = false;
            try { run(in.count, true); complete = true; }
            catch (const Failure& error) { if (error.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw; }
            if (!complete) {
                uint64_t capacity = std::min(in.count, std::max<uint64_t>(1, c->cap(0)/64));
                for (;;) {
                    try { run(capacity, false); break; }
                    catch (const Failure& error) {
                        if (error.status != CUGEO_GEOMETRY_CUDA_CAPACITY || capacity == 1) throw;
                        capacity /= 2;
                    }
                }
            }
            borrowed.settled(); completion.settled();
        } else completion.retire();
        result->length = in.count;
        stats->output_count = in.count; stats->retained_bytes = pin_bytes({result->buffer.get()});
        stats->context_owned_device_bytes = c->owned; stats->observed_peak = sample_residency ? c->observed_residency() : 0;
        *out = result.release();
    });
}
}
