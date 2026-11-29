// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "../../tests/index/reference_traversal.cuh"

#include "benchmark_support.cuh"
#include "fixtures.cuh"

#include "index/candidate_batch.cuh"
#include "index/candidate_index.h"
#include "index/packed_str.h"
#include "index/quadtree.cuh"
#include "index/quadtree.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace traversal_benchmark;

bool smoke = false;
// --only <text> (repeatable): run only scenarios whose name contains one.
std::vector<std::string> only;
// --no-cursors: skip the (slow) legacy and block single-query cursor rows.
bool skip_cursors = false;
// --sweep: schedule-selection data only (walk form x processing order
// around the crossovers, and the automatic schedule as `auto`, under each
// paging).
bool sweep = false;
bool selected(const std::string& name) {
    return only.empty() ||
           std::any_of(only.begin(), only.end(), [&](const std::string& text) {
               return name.find(text) != std::string::npos;
           });
}

// ------------------------------------------------------------------ methods

// The query counts a strategy's walk-form policy read; empty when
// min > max.
struct QueryCounts {
    std::uint64_t min = UINT64_MAX;
    std::uint64_t max = 0;
    void add(std::uint64_t value) {
        min = std::min(min, value);
        max = std::max(max, value);
    }
    std::string text() const {
        return min > max ? "-"
                         : std::to_string(min) + ".." + std::to_string(max);
    }
};

struct BatchRun {
    double ms = 0;
    std::uint64_t pairs = 0;
    std::uint64_t pages = 0;
    // Planned paging: each plan's queries (its count pass's chunk) and each
    // page's batch::planned_queries; the plans' queries with candidates.
    QueryCounts plan_queries, page_queries;
    std::uint64_t selected = 0;
};

// Exact point-in-box refinement of one quadtree candidate page: flags then
// CUB DeviceSelect::Flagged compaction of both pair arrays.
__global__ void point_in_box_flags(const CandidateBox* queries,
                                   const double* xy,
                                   const std::uint64_t* query_ids,
                                   const std::uint64_t* rows,
                                   std::uint64_t count, char* flags) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto q = queries[query_ids[i]];
    const double x = xy[2 * rows[i]];
    const double y = xy[2 * rows[i] + 1];
    flags[i] = x >= q.xmin && x <= q.xmax && y >= q.ymin && y <= q.ymax;
}

struct Refine {
    const double* xy = nullptr;
    Device<char> flags;
    Device<std::uint64_t> exact_query, exact_row, selected;
    Device<std::uint8_t> scratch;
    std::size_t scratch_bytes = 0;

    Refine(const double* points, std::uint64_t capacity)
        : xy(points),
          flags(capacity),
          exact_query(capacity),
          exact_row(capacity),
          selected(1) {
        CUDA(cub::DeviceSelect::Flagged(nullptr, scratch_bytes,
                                        exact_query.data, flags.data,
                                        exact_query.data, selected.data,
                                        capacity));
        scratch = Device<std::uint8_t>(scratch_bytes);
    }

    // Returns the exact pair count of one page.
    std::uint64_t page(const CandidateBox* queries,
                       const std::uint64_t* query_ids,
                       const std::uint64_t* rows, std::uint64_t count) {
        if (!count) return 0;
        point_in_box_flags<<<static_cast<unsigned>((count + 255) / 256),
                             256>>>(queries, xy, query_ids, rows, count,
                                    flags.data);
        auto bytes = scratch_bytes;
        CUDA(cub::DeviceSelect::Flagged(scratch.data, bytes, query_ids,
                                        flags.data, exact_query.data,
                                        selected.data, count));
        CUDA(cub::DeviceSelect::Flagged(scratch.data, bytes, rows,
                                        flags.data, exact_row.data,
                                        selected.data, count));
        std::uint64_t exact = 0;
        CUDA(cudaMemcpy(&exact, selected.data, sizeof(exact),
                        cudaMemcpyDeviceToHost));
        return exact;
    }
};

const char* paging_name(CandidateBatchPaging paging) {
    return paging == CandidateBatchPaging::Planned ? "planned"
                                                   : "continuation";
}

template <class Page>
void planned_pages(CandidateBatchCursor* cursor, std::uint64_t count,
                   std::uint64_t capacity, std::uint64_t* query_out,
                   std::uint64_t* row_out, std::uint32_t* fault,
                   BatchRun* run, Page&& page) {
    for (std::uint64_t first = 0; first < count;) {
        const auto rows =
            std::min(count - first, candidate_batch_plan_limit);
        std::uint64_t pages = 0;
        const auto planned = candidate_batch_cursor_plan(
            cursor, first, rows, capacity, &pages, nullptr);
        REQUIRE(planned == CandidateStatus::Success ||
                planned == CandidateStatus::Done);
        run->plan_queries.add(rows);
        run->selected += cursor->plan_selected;
        for (std::uint64_t i = 0; i < pages; ++i) {
            // The page candidate_batch_cursor_page submits next.
            const auto base = cursor->plan_submitted;
            const CandidateBatchPage next{
                cursor->plan_first, cursor->plan_selected, base,
                std::min(capacity, cursor->plan_total - base),
                base / capacity, cursor->plan_total};
            run->page_queries.add(batch::planned_queries(next));
            std::uint64_t pairs = 0;
            const auto status = candidate_batch_cursor_page(
                cursor, query_out, row_out, &pairs, fault, nullptr);
            REQUIRE(status == (i + 1 == pages ? CandidateStatus::Done
                                              : CandidateStatus::Success));
            REQUIRE(pairs == next.rows);
            ++run->pages;
            page(pairs);
        }
        first += rows;
    }
    CUDA(cudaStreamSynchronize(nullptr));
}

// All pages of one batch cursor under `paging`; optionally collects pairs on
// the host. With `refine` (continuation paging only), each page is refined
// to exact point-in-box pairs and `pairs` counts the exact pairs.
BatchRun run_batch(const CandidateIndexView& view,
                   const Device<CandidateBox>& queries,
                   std::uint64_t capacity, Pairs* collect,
                   Refine* refine = nullptr,
                   CandidateBatchSchedule schedule = {},
                   CandidateBatchResult result =
                       CandidateBatchResult::Candidates,
                   CandidateBatchPaging paging =
                       CandidateBatchPaging::Continuation) {
    const bool planned = paging == CandidateBatchPaging::Planned;
    REQUIRE(!planned ||
            (!refine && result == CandidateBatchResult::Candidates));
    CandidateCursorRequirements required{};
    REQUIRE(candidate_batch_requirements(view, queries.count, paging,
                                         &required) ==
                CandidateStatus::Success &&
            required.bytes);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity);
    Device<std::uint64_t> row_out(capacity);
    Device<std::uint32_t> fault(1);
    CUDA(cudaMemset(fault.data, 0, sizeof(std::uint32_t)));
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    CandidateBatchCursor cursor{};
    CandidateBatchQueries batch_queries{queries.data, queries.count};
    batch_queries.schedule = schedule;
    batch_queries.result = result;
    batch_queries.paging = paging;
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, batch_queries,
                storage.data, storage.count, nullptr,
                &cursor) == CandidateStatus::Success);
    BatchRun run;
    if (planned) {
        const auto collect_page = [&](std::uint64_t count) {
            run.pairs += count;
            if (!collect || !count) return;
            const auto q = query_out.download(count);
            const auto r = row_out.download(count);
            for (std::uint64_t i = 0; i < count; ++i)
                collect->push_back({q[i], r[i]});
        };
        planned_pages(&cursor, queries.count, capacity, query_out.data,
                      row_out.data, fault.data, &run, collect_page);
        run.ms = 1e3 * seconds_since(start);
        destroy_candidate_batch_cursor(&cursor, nullptr);
        REQUIRE(fault.download(1)[0] == 0);
        return run;
    }
    for (;;) {
        std::uint64_t count = 0;
        const auto status = candidate_batch_cursor_next(
            &cursor, query_out.data, row_out.data, capacity, &count, nullptr);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        ++run.pages;
        if (refine) {
            const auto exact =
                refine->page(queries.data, query_out.data, row_out.data, count);
            run.pairs += exact;
            if (collect && exact) {
                const auto q = refine->exact_query.download(exact);
                const auto r = refine->exact_row.download(exact);
                for (std::uint64_t i = 0; i < exact; ++i)
                    collect->push_back({q[i], r[i]});
            }
        } else {
            run.pairs += count;
        }
        if (!refine && collect && count) {
            const auto q = query_out.download(count);
            const auto r = row_out.download(count);
            for (std::uint64_t i = 0; i < count; ++i)
                collect->push_back({q[i], r[i]});
        }
        if (status == CandidateStatus::Done) break;
    }
    run.ms = 1e3 * seconds_since(start);
    destroy_candidate_batch_cursor(&cursor, nullptr);
    return run;
}

BatchRun time_batch(const CandidateIndexView& view,
                    const Device<CandidateBox>& queries,
                    std::uint64_t capacity, Refine* refine = nullptr,
                    CandidateBatchSchedule schedule = {},
                    CandidateBatchResult result =
                        CandidateBatchResult::Candidates,
                    CandidateBatchPaging paging =
                        CandidateBatchPaging::Continuation) {
    run_batch(view, queries, capacity, nullptr, refine, schedule, result,
              paging);  // warm
    std::vector<double> ms;
    BatchRun run;
    for (int i = 0; i < timed_runs; ++i) {
        run = run_batch(view, queries, capacity, nullptr, refine, schedule,
                        result, paging);
        ms.push_back(run.ms);
    }
    run.ms = median(ms);
    return run;
}

// The single-query cursor, one query at a time.
double time_block_cursor(const CandidateIndexView& view,
                         const std::vector<CandidateBox>& queries,
                         std::uint64_t prefix, std::uint64_t* pairs) {
    const auto required = view.operations->requirements(view);
    Device<std::uint8_t> storage(required.bytes);
    const std::uint64_t capacity = 1 << 16;
    Device<std::uint64_t> output(capacity);
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    *pairs = 0;
    for (std::uint64_t q = 0; q < prefix; ++q) {
        CandidateCursor cursor{};
        REQUIRE(create_candidate_cursor(view, view.owner, view.generation,
                                        queries[q], storage.data,
                                        storage.count, nullptr, &cursor) ==
                CandidateStatus::Success);
        for (;;) {
            std::uint64_t count = 0;
            const auto status = candidate_cursor_next(
                &cursor, output.data, capacity, &count, nullptr);
            *pairs += count;
            if (status == CandidateStatus::Done) break;
            REQUIRE(status == CandidateStatus::Success ||
                    status == CandidateStatus::Progress);
        }
        destroy_candidate_cursor(&cursor, nullptr);
    }
    return seconds_since(start);
}

double time_legacy_str(const PackedStrPayload& payload,
                       std::uint64_t generation,
                       const std::vector<CandidateBox>& queries,
                       std::uint64_t prefix, std::uint64_t* pairs) {
    Device<legacy::str::Control> control(1);
    Device<std::uint64_t> stack(payload.stack_slots + 1);
    const std::uint64_t capacity = 1 << 16;
    Device<std::uint64_t> output(capacity);
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    *pairs = 0;
    for (std::uint64_t q = 0; q < prefix; ++q) {
        legacy::str::initialize_cursor<<<1, 1>>>(
            control.data, stack.data, queries[q], generation,
            reinterpret_cast<std::uint64_t>(payload.publication),
            payload.root, !payload.node_count);
        CUDA(cudaStreamSynchronize(nullptr));
        for (;;) {
            legacy::str::next_page<<<1, 1>>>(payload, generation,
                                             control.data, stack.data,
                                             output.data, capacity);
            legacy::str::Control host{};
            CUDA(cudaMemcpy(&host, control.data, sizeof(host),
                            cudaMemcpyDeviceToHost));
            *pairs += host.page_count;
            if (host.done) break;
        }
    }
    return seconds_since(start);
}

double time_legacy_quadtree(const qt::DeviceView& view,
                            const std::vector<CandidateBox>& queries,
                            std::uint64_t prefix, std::uint64_t* pairs) {
    Device<legacy::qt::State> state(1);
    const std::uint64_t capacity = 1 << 16;
    Device<std::uint64_t> output(capacity);
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    *pairs = 0;
    for (std::uint64_t q = 0; q < prefix; ++q) {
        const auto& box = queries[q];
        legacy::qt::initialize<<<1, 1>>>(
            view, {box.xmin, box.ymin, box.xmax, box.ymax}, state.data);
        CUDA(cudaStreamSynchronize(nullptr));
        for (;;) {
            legacy::qt::advance<<<1, 1>>>(view, output.data, capacity,
                                          state.data);
            qt::BatchResult last{};
            CUDA(cudaMemcpy(&last, &state.data->last, sizeof(last),
                            cudaMemcpyDeviceToHost));
            *pairs += last.telemetry.emitted;
            if (last.status != qt::CursorStatus::active) break;
        }
    }
    return seconds_since(start);
}

// ------------------------------------------------------------- scenarios

// `paging`: paging_name of a batch row, or "none".
void report(const std::string& scenario, const char* method,
            const char* paging, std::uint64_t queries, double seconds,
            std::uint64_t pairs, const std::string& note = "") {
    std::printf("%-38s %-15s paging=%-12s queries=%-9llu time_ms=%-11.3f "
                "qps=%-12.4g pairs=%-10llu %s\n",
                scenario.c_str(), method, paging,
                static_cast<unsigned long long>(queries), 1e3 * seconds,
                queries / seconds, static_cast<unsigned long long>(pairs),
                note.c_str());
    std::fflush(stdout);
}

// Candidate sequences of the timed prefix must equal the legacy oracle.
template <class Oracle>
void check_prefix(const Pairs& batch_pairs, std::uint64_t prefix,
                  Oracle oracle, const std::vector<CandidateBox>& queries) {
    Pairs expected;
    for (std::uint64_t q = 0; q < prefix; ++q)
        for (auto row : oracle(queries[q]).rows) expected.push_back({q, row});
    Pairs actual;
    for (const auto& pair : batch_pairs)
        if (pair.first < prefix) actual.push_back(pair);
    REQUIRE(actual == expected);
}

constexpr std::uint64_t page_capacity = std::uint64_t{1} << 24;

// A planned row's pages and the query counts its walk forms were chosen
// from.
std::string walk_queries(const BatchRun& run) {
    return "pages=" + std::to_string(run.pages) +
           " plan_queries=" + run.plan_queries.text() +
           " page_queries=" + run.page_queries.text();
}

// The batch's sequence under planned paging, which must equal `expected`,
// the continuation sequence.
void check_planned(const CandidateIndexView& view,
                   const Device<CandidateBox>& queries,
                   const Pairs& expected) {
    Pairs planned;
    const auto run =
        run_batch(view, queries, page_capacity, &planned, nullptr, {},
                  CandidateBatchResult::Candidates,
                  CandidateBatchPaging::Planned);
    REQUIRE(planned == expected);
    // The plans partition the queries, so their selected counts, which every
    // page descriptor carries, sum to the queries with a candidate.
    std::vector<bool> seen(queries.count);
    std::uint64_t with_candidates = 0;
    for (const auto& pair : expected) {
        REQUIRE(pair.first < queries.count);
        if (!seen[pair.first]) {
            seen[pair.first] = true;
            ++with_candidates;
        }
    }
    REQUIRE(run.selected == with_candidates);
}

// Times the automatic schedule under planned paging as `method`; its pairs
// must number `total`.
void report_planned(const std::string& name, const char* method,
                    const CandidateIndexView& view,
                    const Device<CandidateBox>& queries, std::uint64_t total,
                    const std::string& note) {
    const auto run =
        time_batch(view, queries, page_capacity, nullptr, {},
                   CandidateBatchResult::Candidates,
                   CandidateBatchPaging::Planned);
    REQUIRE(run.pairs == total);
    report(name, method, "planned", queries.count, run.ms / 1e3, run.pairs,
           note + "; " + walk_queries(run));
}

// Times the batch with each walk form and processing order forced
// (schedule selection data), under continuation paging and, for Candidates
// results without refinement, each walk form under planned paging.
void report_walk_forms(const std::string& name, const CandidateIndexView& view,
                       const Device<CandidateBox>& queries,
                       Refine* refine = nullptr,
                       CandidateBatchResult result =
                           CandidateBatchResult::Candidates) {
    struct Form {
        const char* method;
        CandidateBatchWalk walk;
        std::uint64_t sort;
        const char* note;
    };
    const Form forms[] = {
        {"batch-thread", CandidateBatchWalk::Thread, 0,
         "forced thread-per-query walk"},
        {"batch-coop", CandidateBatchWalk::Cooperative, 0,
         "forced lane-group-per-query walk"},
        {"batch-thread-u", CandidateBatchWalk::Thread, UINT64_MAX,
         "forced thread walk, never sorted"},
        {"batch-coop-u", CandidateBatchWalk::Cooperative, UINT64_MAX,
         "forced lane-group walk, never sorted"},
        {"batch-thread-s", CandidateBatchWalk::Thread, 1,
         "forced thread walk, always sorted"},
        {"batch-coop-s", CandidateBatchWalk::Cooperative, 1,
         "forced lane-group walk, always sorted"},
    };
    const bool plans = !refine && result == CandidateBatchResult::Candidates;
    std::uint64_t pairs = UINT64_MAX;
    for (const auto paging :
         {CandidateBatchPaging::Continuation, CandidateBatchPaging::Planned})
        for (const auto& form : forms) {
            const bool planned = paging == CandidateBatchPaging::Planned;
            if (planned && (!plans || form.sort)) continue;
            CandidateBatchSchedule schedule{};
            schedule.walk = form.walk;
            schedule.sort_threshold = form.sort;
            const auto run = time_batch(view, queries, page_capacity, refine,
                                        schedule, result, paging);
            if (pairs != UINT64_MAX) REQUIRE(run.pairs == pairs);
            pairs = run.pairs;
            report(name, form.method, paging_name(paging), queries.count,
                   run.ms / 1e3, run.pairs,
                   planned ? std::string(form.note) + ", never sorted; " +
                                 walk_queries(run)
                           : form.note);
        }
}

// Packed STR (exact bbox overlap).
void str_scenario(const std::string& name,
                  const std::vector<CandidateBox>& index_boxes,
                  const std::vector<CandidateBox>& queries,
                  std::uint64_t legacy_prefix) {
    if (!selected(name)) return;
    double build_ms = 0;
    auto tree = build_str(index_boxes, &build_ms);
    const auto view = tree->storage.view;
    std::printf("# %s: packed STR over %zu boxes (build %.2f ms), %zu "
                "queries\n",
                name.c_str(), index_boxes.size(), build_ms, queries.size());
    Device<CandidateBox> device_queries(queries.size());
    device_queries.upload(queries);

    Pairs batch_pairs;
    run_batch(view, device_queries, page_capacity, &batch_pairs);
    const auto prefix = std::min<std::uint64_t>(legacy_prefix, queries.size());
    check_prefix(batch_pairs, prefix,
                 [&](CandidateBox q) {
                     return legacy::str::enumerate(tree->payload(),
                                                   view.generation, q);
                 },
                 queries);
    check_planned(view, device_queries, batch_pairs);
    const auto total = batch_pairs.size();
    Pairs().swap(batch_pairs);

    std::uint64_t pairs = 0;
    if (prefix && !skip_cursors) {
        const auto legacy_s = time_legacy_str(
            tree->payload(), view.generation, queries, prefix, &pairs);
        report(name, "legacy-cursor", "none", prefix, legacy_s, pairs,
               "(prefix)");
        std::vector<double> block_s;
        for (int i = 0; i < timed_runs; ++i)
            block_s.push_back(time_block_cursor(view, queries, prefix, &pairs));
        report(name, "block-cursor", "none", prefix, median(block_s), pairs,
               "(prefix)");
    }
    const auto batch = time_batch(view, device_queries, page_capacity);
    REQUIRE(batch.pairs == total);
    report(name, "batch", "continuation", queries.size(), batch.ms / 1e3,
           batch.pairs, "exact; pages=" + std::to_string(batch.pages));
    report_planned(name, "batch", view, device_queries, total, "exact");
    if (!smoke) report_walk_forms(name, view, device_queries);
}

void quadtree_scenario(const std::string& name, const std::vector<double>& xy,
                       const std::vector<CandidateBox>& queries,
                       std::uint64_t legacy_prefix, double extent,
                       qt::Config config) {
    if (!selected(name)) return;
    double build_ms = 0;
    auto tree = build_quadtree(xy, {-extent, -extent, extent, extent},
                               config, &build_ms);
    const auto view = tree->view();
    Device<CandidateBox> device_queries(queries.size());
    device_queries.upload(queries);
    Device<double> device_xy(xy.size());
    device_xy.upload(xy);
    const auto directory_ms = build_directory(*tree, device_xy);
    const auto dir_view = tree->directory_view();
    std::printf("# %s: quadtree over %zu points (depth %u, leaf %llu, "
                "build %.2f ms; directory level %u, %.2f MiB, build %.2f "
                "ms), %zu queries\n",
                name.c_str(), xy.size() / 2, config.max_depth,
                static_cast<unsigned long long>(config.leaf_capacity),
                build_ms, tree->directory_level,
                tree->directory_storage.count / 1048576.0, directory_ms,
                queries.size());
    Refine refine(device_xy.data, page_capacity);

    Pairs superset;
    run_batch(view, device_queries, page_capacity, &superset);
    const auto prefix = std::min<std::uint64_t>(legacy_prefix, queries.size());
    const auto device = tree->device_view();
    check_prefix(superset, prefix,
                 [&](CandidateBox q) {
                     return legacy::qt::enumerate_all(
                         device, {q.xmin, q.ymin, q.xmax, q.ymax});
                 },
                 queries);
    check_planned(view, device_queries, superset);
    {
        Pairs directory_superset;
        run_batch(dir_view, device_queries, page_capacity,
                  &directory_superset);
        REQUIRE(directory_superset == superset);
    }
    check_planned(dir_view, device_queries, superset);
    const auto superset_total = superset.size();
    std::sort(superset.begin(), superset.end());
    Pairs exact;
    run_batch(view, device_queries, page_capacity, &exact, &refine);
    {
        // Fused refinement publishes the refined sequence, in order.
        Pairs fused;
        run_batch(dir_view, device_queries, page_capacity, &fused, nullptr,
                  {}, CandidateBatchResult::ExactPoints);
        REQUIRE(fused == exact);
    }
    std::sort(exact.begin(), exact.end());
    Pairs cells;
    run_batch(dir_view, device_queries, page_capacity, &cells, nullptr, {},
              CandidateBatchResult::CellSuperset);
    const auto cell_total = cells.size();
    std::sort(cells.begin(), cells.end());
    REQUIRE(std::includes(cells.begin(), cells.end(), exact.begin(),
                          exact.end()));
    Pairs().swap(cells);
    REQUIRE(std::includes(superset.begin(), superset.end(), exact.begin(),
                          exact.end()));
    const auto exact_total = exact.size();
    Pairs().swap(superset);
    Pairs().swap(exact);

    std::uint64_t pairs = 0;
    if (prefix && !skip_cursors) {
        const auto legacy_s =
            time_legacy_quadtree(device, queries, prefix, &pairs);
        report(name, "legacy-cursor", "none", prefix, legacy_s, pairs,
               "superset (prefix)");
        std::vector<double> block_s;
        for (int i = 0; i < timed_runs; ++i)
            block_s.push_back(time_block_cursor(view, queries, prefix, &pairs));
        report(name, "block-cursor", "none", prefix, median(block_s), pairs,
               "superset (prefix)");
    }
    const auto batch = time_batch(view, device_queries, page_capacity);
    REQUIRE(batch.pairs == superset_total);
    report(name, "batch", "continuation", queries.size(), batch.ms / 1e3,
           batch.pairs,
           "SUPERSET whole leaves; pages=" + std::to_string(batch.pages));
    report_planned(name, "batch", view, device_queries, superset_total,
                   "SUPERSET whole leaves");
    const auto batch_dir = time_batch(dir_view, device_queries, page_capacity);
    REQUIRE(batch_dir.pairs == superset_total);
    report(name, "batch-dir", "continuation", queries.size(),
           batch_dir.ms / 1e3, batch_dir.pairs,
           "SUPERSET whole leaves, directory walk");
    report_planned(name, "batch-dir", dir_view, device_queries,
                   superset_total, "SUPERSET whole leaves, directory walk");
    const auto cell = time_batch(dir_view, device_queries, page_capacity,
                                 nullptr, {},
                                 CandidateBatchResult::CellSuperset);
    REQUIRE(cell.pairs == cell_total);
    report(name, "cell", "continuation", queries.size(), cell.ms / 1e3,
           cell.pairs, "SUPERSET whole cells (" +
               std::to_string(1u << tree->directory_level) + "^2)");
    const auto refined =
        time_batch(view, device_queries, page_capacity, &refine);
    REQUIRE(refined.pairs == exact_total);
    report(name, "batch+refine", "continuation", queries.size(),
           refined.ms / 1e3, refined.pairs, "EXACT point-in-box");
    const auto fused = time_batch(dir_view, device_queries, page_capacity,
                                  nullptr, {},
                                  CandidateBatchResult::ExactPoints);
    REQUIRE(fused.pairs == exact_total);
    report(name, "exact", "continuation", queries.size(), fused.ms / 1e3,
           fused.pairs, "EXACT; refinement fused into the directory walk");
    if (!smoke) {
        report_walk_forms(name, view, device_queries);
        report_walk_forms(name + " [exact]", dir_view, device_queries,
                          nullptr, CandidateBatchResult::ExactPoints);
        report_walk_forms(name + " [cell]", dir_view, device_queries,
                          nullptr, CandidateBatchResult::CellSuperset);
    }
}

// One large query: the case the single-thread traversal serialized.
void large_query_latency() {
    if (!selected("str 1M boxes, one whole-domain query")) return;
    const double extent = 1000;
    double build_ms = 0;
    auto boxes = regions(1000000, extent);
    auto tree = build_str(boxes, &build_ms);
    const CandidateBox all{-2 * extent, -2 * extent, 2 * extent, 2 * extent};
    std::uint64_t legacy_pairs = 0, block_pairs = 0;
    std::vector<double> legacy_s, block_s;
    for (int i = 0; i < timed_runs; ++i) {
        legacy_s.push_back(time_legacy_str(tree->payload(),
                                           tree->storage.view.generation,
                                           {all}, 1, &legacy_pairs));
        block_s.push_back(
            time_block_cursor(tree->storage.view, {all}, 1, &block_pairs));
    }
    REQUIRE(legacy_pairs == block_pairs);
    const std::string name = "str 1M boxes, one whole-domain query";
    report(name, "legacy-cursor", "none", 1, median(legacy_s), legacy_pairs);
    report(name, "block-cursor", "none", 1, median(block_s), block_pairs);
}

void quadtree_wide_queries() {
    if (skip_cursors) return;
    const double extent = 1000;
    const std::pair<const char*, CandidateBox> shapes[] = {
        {"root-box", {-2 * extent, -2 * extent, 2 * extent, 2 * extent}},
        {"quarter-box", {0, 0, extent, extent}},
        {"line", {-extent, 0, extent, 0}}};
    for (const bool clustered : {false, true}) {
        const std::string data =
            clustered ? "quadtree 1M clustered" : "quadtree 1M uniform";
        bool wanted = false;
        for (const auto& shape : shapes)
            wanted = wanted || selected(data + ", one " + shape.first +
                                        " query");
        if (!wanted) continue;
        std::vector<double> xy;
        if (clustered) {
            // 64 clusters; each point is a mean of four uniform offsets.
            const auto centers = uniform_xy(64, 0.8 * extent);
            std::mt19937_64 random(11);
            std::uniform_real_distribution<double> offset(-extent / 16,
                                                          extent / 16);
            for (std::uint64_t i = 0; i < 1000000; ++i) {
                const auto c = 2 * (random() % 64);
                for (int axis = 0; axis < 2; ++axis)
                    xy.push_back(centers[c + axis] +
                                 (offset(random) + offset(random) +
                                  offset(random) + offset(random)) /
                                     4);
            }
        } else {
            xy = uniform_xy(1000000, extent);
        }
        const qt::Config config =
            clustered ? qt::Config{24, 4} : qt::Config{16, 16};
        double build_ms = 0;
        auto tree = build_quadtree(xy, {-extent, -extent, extent, extent},
                                   config, &build_ms);
        const auto view = tree->view();
        for (const auto& shape : shapes) {
            const auto name = data + ", one " + shape.first + " query";
            if (!selected(name)) continue;
            std::uint64_t pairs = 0;
            time_block_cursor(view, {shape.second}, 1, &pairs);  // Warm-up.
            std::vector<double> block_s;
            for (int i = 0; i < timed_runs; ++i)
                block_s.push_back(
                    time_block_cursor(view, {shape.second}, 1, &pairs));
            report(name, "block-cursor", "none", 1, median(block_s), pairs,
                   "superset");
        }
    }
}

std::string count_label(std::uint64_t n) {
    if (n >= 1000000 && n % 1000000 == 0)
        return std::to_string(n / 1000000) + "M";
    if (n >= 1000 && n % 1000 == 0) return std::to_string(n / 1000) + "K";
    return std::to_string(n);
}

// One cell: under continuation paging each walk form unsorted (-u) and
// sorted (-s), then `auto`; for Candidates results, under planned paging
// each walk form (which never sorts), then `auto`. Every row's pairs agree.
void sweep_forms(const std::string& name, const CandidateIndexView& view,
                 const Device<CandidateBox>& queries,
                 CandidateBatchResult result) {
    if (!selected(name)) return;
    std::uint64_t pairs = UINT64_MAX;
    const auto row = [&](const std::string& method,
                         CandidateBatchSchedule schedule,
                         CandidateBatchPaging paging) {
        const auto run = time_batch(view, queries, page_capacity, nullptr,
                                    schedule, result, paging);
        if (pairs != UINT64_MAX) REQUIRE(run.pairs == pairs);
        pairs = run.pairs;
        report(name, method.c_str(), paging_name(paging), queries.count,
               run.ms / 1e3, run.pairs,
               paging == CandidateBatchPaging::Planned ? walk_queries(run)
                                                       : "");
    };
    const auto walk_name = [](CandidateBatchWalk walk) {
        return std::string(walk == CandidateBatchWalk::Thread ? "thread"
                                                              : "coop");
    };
    for (auto walk :
         {CandidateBatchWalk::Thread, CandidateBatchWalk::Cooperative})
        for (std::uint64_t sort : {UINT64_MAX, std::uint64_t{1}}) {
            CandidateBatchSchedule schedule{};
            schedule.walk = walk;
            schedule.sort_threshold = sort;
            row(walk_name(walk) + (sort == 1 ? "-s" : "-u"), schedule,
                CandidateBatchPaging::Continuation);
        }
    row("auto", {}, CandidateBatchPaging::Continuation);
    if (result != CandidateBatchResult::Candidates) return;
    for (auto walk :
         {CandidateBatchWalk::Thread, CandidateBatchWalk::Cooperative}) {
        CandidateBatchSchedule schedule{};
        schedule.walk = walk;
        row(walk_name(walk), schedule, CandidateBatchPaging::Planned);
    }
    row("auto", {}, CandidateBatchPaging::Planned);
}

void schedule_sweep(double extent) {
    for (std::uint64_t index_rows :
         {std::uint64_t{1} << 16, std::uint64_t{1} << 18,
          std::uint64_t{1} << 19, std::uint64_t{1} << 20,
          std::uint64_t{1} << 21, std::uint64_t{1} << 22,
          std::uint64_t{1} << 23}) {
        const auto boxes = regions(index_rows, extent);
        double build_ms = 0;
        auto tree = build_str(boxes, &build_ms);
        for (std::uint64_t n = std::uint64_t{1} << 13; n <= (1u << 20);
             n <<= 1) {
            Device<CandidateBox> queries(n);
            queries.upload(points(n, extent));
            sweep_forms("sweep str " + std::to_string(index_rows) + " x " +
                            std::to_string(n),
                        tree->storage.view, queries,
                        CandidateBatchResult::Candidates);
        }
    }
    for (std::uint64_t index_points :
         {std::uint64_t{1} << 18, std::uint64_t{1} << 20,
          std::uint64_t{1} << 21, std::uint64_t{1} << 22,
          std::uint64_t{1} << 23}) {
        const auto xy = uniform_xy(index_points, extent);
        double build_ms = 0;
        auto tree = build_quadtree(xy, {-extent, -extent, extent, extent},
                                   {16, 16}, &build_ms);
        Device<double> device_xy(xy.size());
        device_xy.upload(xy);
        build_directory(*tree, device_xy);
        for (std::uint64_t n = std::uint64_t{1} << 10; n <= (1u << 20);
             n <<= 1) {
            Device<CandidateBox> queries(n);
            queries.upload(regions(n, extent, 20000));
            const auto label = "sweep quadtree " +
                               std::to_string(index_points) + " x " +
                               std::to_string(n);
            if (n <= (1u << 17)) {
                sweep_forms(label + " leaves", tree->view(), queries,
                            CandidateBatchResult::Candidates);
                sweep_forms(label + " leaves-dir", tree->directory_view(),
                            queries, CandidateBatchResult::Candidates);
            }
            if (n >= (1u << 13)) {
                sweep_forms(label + " exact", tree->directory_view(),
                            queries, CandidateBatchResult::ExactPoints);
                sweep_forms(label + " cell", tree->directory_view(),
                            queries, CandidateBatchResult::CellSuperset);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--smoke"))
            smoke = true;
        else if (!std::strcmp(argv[i], "--only") && i + 1 < argc)
            only.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-cursors"))
            skip_cursors = true;
        else if (!std::strcmp(argv[i], "--sweep"))
            sweep = true;
        else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc)
            timed_runs = std::atoi(argv[++i]);
    if (smoke) timed_runs = 1;
    const double extent = 1000;
    if (sweep) {
        schedule_sweep(extent);
        return 0;
    }
    if (smoke) {
        str_scenario("smoke-str-points", regions(2000, extent),
                     points(20000, extent), 200);
        quadtree_scenario("smoke-quadtree-regions", uniform_xy(20000, extent),
                          regions(2000, extent), 200, extent, {16, 16});
        std::puts("index traversal benchmark smoke: PASS");
        return 0;
    }
    for (std::uint64_t index_rows : {std::uint64_t{20000},
                                     std::uint64_t{1000000}}) {
        const auto index_boxes = regions(index_rows, extent);
        for (std::uint64_t query_count :
             {std::uint64_t{100}, std::uint64_t{1000}, std::uint64_t{10000},
              std::uint64_t{20000}, std::uint64_t{50000},
              std::uint64_t{100000}, std::uint64_t{1000000},
              std::uint64_t{6000000}})
            str_scenario("str " + count_label(index_rows) + " regions x " +
                             count_label(query_count) + " points",
                         index_boxes, points(query_count, extent),
                         std::min<std::uint64_t>(query_count, 2000));
    }
    {
        // Both sets come from one generator, and the order a call evaluates
        // its arguments in is unspecified, so they are drawn in statement
        // order.
        const auto query_boxes = regions(1000000, extent);
        const auto index_boxes = regions(1000000, extent);
        str_scenario("str 1M boxes x 1M boxes", index_boxes, query_boxes,
                     2000);
    }
    for (std::uint64_t index_points : {std::uint64_t{1000000},
                                       std::uint64_t{6000000}}) {
        const auto xy = uniform_xy(index_points, extent);
        for (std::uint64_t query_count :
             {std::uint64_t{100}, std::uint64_t{1000}, std::uint64_t{10000},
              std::uint64_t{20000}, std::uint64_t{50000},
              std::uint64_t{1000000}})
            quadtree_scenario("quadtree " + count_label(index_points) +
                                  " points x " + count_label(query_count) +
                                  " regions",
                              xy,
                              regions(query_count, extent,
                                      std::max<std::uint64_t>(query_count,
                                                              20000)),
                              std::min<std::uint64_t>(query_count, 500),
                              extent, {16, 16});
    }
    large_query_latency();
    quadtree_wide_queries();
    return 0;
}
