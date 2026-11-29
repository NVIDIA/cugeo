// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the contract of cugeo_geometry_cuda_evaluate_region_pairs_device: each topology
// predicate's answer per pair against an independent CPU oracle over every
// region-layout family, NULL and EMPTY rows and absent map entries, one
// index on both sides (a row against itself) and two indexes in either
// order, pairs spread over several tiles by a small owned budget, the SRID
// mismatch, an out-of-range entry, more pairs than the context's
// output_rows, a selected index, an index whose rows are all NULL or
// EMPTY, and the call's scratch and context-ownership accounting.
// Does not own: the prepared region-pair cursor (region_pair_cursor*.cpp),
// whose refinement this call shares.
//
// The oracle is exact for its rows (region_pair_relation_model.hpp): areal
// rows are rectilinear with integer vertices, Points sit on the half grid
// and LineStrings have integer vertices.

#include "region_pair_relation_model.hpp"

#include "cugeo/geometry/cuda/cuda_interop/geometry_operations.h"

#include <random>

namespace {

using namespace region_pair_fixture;

constexpr uint64_t kAbsent = UINT64_MAX;
constexpr cugeo_geometry_cuda_operation kOperations[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                           CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};

void driver(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) fail(std::string(operation) + " failed");
}

// Pair expectations use the CPU topology model, with 2 for NULL.
uint8_t expected(cugeo_geometry_cuda_operation operation, const HostRegions& left, uint64_t l,
                 const HostRegions& right, uint64_t r) {
    if (l == kAbsent || r == kAbsent) return 2;
    const auto& a = left.rows[l];
    const auto& b = right.rows[r];
    if (a.state == CUGEO_GEOMETRY_CUDA_NULL || b.state == CUGEO_GEOMETRY_CUDA_NULL) return 2;
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_INTERSECTS: return reference_intersects(a, b);
        case CUGEO_GEOMETRY_CUDA_TOUCHES: return region_pair_relation_model::touches(a, b);
        default: return region_pair_relation_model::qualifies(operation, a, b);
    }
}

std::vector<Row> designed_rows() {
    return {
        polygon(rectangle(0, 0, 4, 4)),
        polygon(rectangle(1, 1, 2, 2)),
        polygon(rectangle(4, 0, 6, 4)),
        linestring({{0, 0}, {4, 0}}),
        linestring({{1, 1}, {3, 3}}),
        point(2, 2),
        point(4, 2),
        multipolygon({rectangle(10, 10, 11, 11), rectangle(12, 12, 13, 13)}),
        polygon(rectangle(0, 0, 6, 6), {rectangle(2, 2, 4, 4)}),
        null_polygon(),
        empty_polygon(),
        empty_linestring(),
        point(0.5, 0.5),
        linestring({{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}),
    };
}

std::vector<Row> other_rows() {
    return {
        polygon(rectangle(2, 2, 3, 3)),
        multipolygon({rectangle(0, 0, 1, 1), rectangle(3, 3, 4, 4)}),
        linestring({{4, 4}, {8, 4}}),
        point(3, 3),
        empty_polygon(),
        null_linestring(),
        polygon(rectangle(-2, -2, 8, 8)),
    };
}

struct Fixture {
    Handles left;
    cugeo_geometry_cuda_geometry* right_geometry = nullptr;
    cugeo_geometry_cuda_index* right_index = nullptr;
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = 0;
    CUstream producer = nullptr;
    CUdeviceptr maps = 0;
    uint64_t map_capacity = 0;

    explicit Fixture(cugeo_geometry_cuda_context* context) { left.context = context; }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        if (native) cuCtxSetCurrent(native);
        if (maps) cuMemFree(maps);
        if (producer) cuStreamDestroy(producer);
        if (native) cuCtxSetCurrent(previous);
        cugeo_geometry_cuda_index_release(right_index);
        cugeo_geometry_cuda_geometry_release(right_geometry);
    }

    void bind() {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_context_cuda_identity(left.context, &native, &ordinal, &diagnostic), diagnostic,
             "context identity");
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
    }

    void upload_right(const HostRegions& regions) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto geometry = regions.geometry();
        call(cugeo_geometry_cuda_geometry_upload(left.context, &geometry, &right_geometry, &diagnostic),
             diagnostic, "right geometry upload");
        call(row_ordinal_index::prepare(left.context, right_geometry, &right_index, nullptr,
                                        &diagnostic),
             diagnostic, "right index prepare");
    }

    // Writes both maps on the producer stream, which the call waits for.
    cugeo_geometry_cuda_cuda_region_pairs_desc request(cugeo_geometry_cuda_operation operation,
                                         const std::vector<uint64_t>& l,
                                         const std::vector<uint64_t>& r) {
        const uint64_t count = l.size();
        if (count > map_capacity) {
            if (maps) driver(cuMemFree(maps), "map free");
            driver(cuMemAlloc(&maps, 16 * count), "map alloc");
            map_capacity = count;
        }
        auto out = descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();
        out.operation = operation;
        out.count = count;
        if (count) {
            driver(cuMemcpyHtoDAsync(maps, l.data(), 8 * count, producer), "left map upload");
            driver(cuMemcpyHtoDAsync(maps + 8 * map_capacity, r.data(), 8 * count, producer),
                   "right map upload");
            out.left_rows = reinterpret_cast<const uint64_t*>(maps);
            out.right_rows = reinterpret_cast<const uint64_t*>(maps + 8 * map_capacity);
        }
        out.left_rows_bytes = out.right_rows_bytes = 8 * count;
        out.cuda_context = native;
        out.producer_stream = producer;
        out.device_ordinal = ordinal;
        return out;
    }

    cugeo_geometry_cuda_status evaluate(cugeo_geometry_cuda_index* a, cugeo_geometry_cuda_index* b, const cugeo_geometry_cuda_cuda_region_pairs_desc& in,
                          std::vector<uint8_t>* answers, cugeo_geometry_cuda_diagnostic* diagnostic) {
        cugeo_geometry_cuda_result* result = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        const auto status =
            cugeo_geometry_cuda_evaluate_region_pairs_device(left.context, a, b, &in, &result, &stats, diagnostic);
        if (status) {
            expect(result == nullptr, "a failed call published a result");
            return status;
        }
        auto info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(result, &info, diagnostic), *diagnostic, "result info");
        expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == in.count,
               "the result is not one boolean per pair");
        std::vector<uint8_t> values(in.count), validity(in.count);
        call(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), in.count,
                                             diagnostic),
             *diagnostic, "copy booleans");
        cugeo_geometry_cuda_result_release(result);
        answers->resize(in.count);
        for (uint64_t i = 0; i < in.count; ++i) (*answers)[i] = validity[i] ? values[i] != 0 : 2;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }

    void check(const char* label, cugeo_geometry_cuda_operation operation, cugeo_geometry_cuda_index* a, const HostRegions& ra,
               cugeo_geometry_cuda_index* b, const HostRegions& rb, const std::vector<uint64_t>& l,
               const std::vector<uint64_t>& r) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        std::vector<uint8_t> answers;
        call(evaluate(a, b, request(operation, l, r), &answers, &diagnostic), diagnostic, label);
        for (size_t i = 0; i < l.size(); ++i) {
            const auto want = expected(operation, ra, l[i], rb, r[i]);
            expect(answers[i] == want,
                   std::string(label) + ": operation " + std::to_string(operation) + " pair " +
                       std::to_string(i) + " (" + std::to_string(l[i]) + ", " +
                       std::to_string(r[i]) + ") is " + std::to_string(answers[i]) +
                       ", PostGIS gives " + std::to_string(want));
        }
    }
};

// output_rows bounds each result (api.h): a call over more pairs is
// CUGEO_GEOMETRY_CUDA_CAPACITY.
cugeo_geometry_cuda_context* context_with(uint64_t owned_device_bytes, uint64_t output_rows) {
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = owned_device_bytes;
    options.host_output_bytes = 1ull << 24;
    options.output_rows = output_rows;
    options.point_tile = 3;
    options.work_per_launch = 2;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic, "context create");
    return context;
}

// Every ordered pair of designed rows, each row against itself among them,
// and absent entries on either side, through one index on both sides; then
// designed rows against other rows through two indexes in both orders.
void designed_pairs() {
    const HostRegions rows(designed_rows());
    const HostRegions others(other_rows());
    Fixture f(context_with(1ull << 30, 1 << 10));
    upload_and_prepare(f.left, rows);
    f.upload_right(others);
    f.bind();
    std::vector<uint64_t> l, r;
    for (uint64_t a = 0; a < rows.rows.size(); ++a)
        for (uint64_t b = 0; b < rows.rows.size(); ++b) l.push_back(a), r.push_back(b);
    l.insert(l.end(), {kAbsent, 0, kAbsent, 5});
    r.insert(r.end(), {0, kAbsent, kAbsent, 5});
    std::vector<uint64_t> cl, cr;
    for (uint64_t a = 0; a < rows.rows.size(); ++a)
        for (uint64_t b = 0; b < others.rows.size(); ++b) cl.push_back(a), cr.push_back(b);
    for (const auto operation : kOperations) {
        f.check("one index", operation, f.left.index, rows, f.left.index, rows, l, r);
        f.check("two indexes", operation, f.left.index, rows, f.right_index, others, cl, cr);
        f.check("two indexes swapped", operation, f.right_index, others, f.left.index, rows, cr,
                cl);
    }
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<uint8_t> answers;
    call(f.evaluate(f.left.index, f.left.index, f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, {}, {}), &answers,
                    &diagnostic),
         diagnostic, "no pairs");
    expect(answers.empty(), "no pairs gave answers");
}

// Pairs spread over several tiles: a tile takes at most an eighth of the
// owned budget's room at 25 to 53 bytes a pair, under 80000 pairs here.
void tiled_pairs() {
    const HostRegions rows(designed_rows());
    Fixture f(context_with(16ull << 20, 1 << 18));
    upload_and_prepare(f.left, rows);
    f.bind();
    std::mt19937_64 random(788);
    std::uniform_int_distribution<uint64_t> pick(0, rows.rows.size());
    std::vector<uint64_t> l(200000), r(200000);
    for (size_t i = 0; i < l.size(); ++i) {
        l[i] = pick(random);
        r[i] = pick(random);
        if (l[i] == rows.rows.size()) l[i] = kAbsent;
        if (r[i] == rows.rows.size()) r[i] = kAbsent;
    }
    for (const auto operation : kOperations)
        f.check("tiled", operation, f.left.index, rows, f.left.index, rows, l, r);
}

void failures() {
    const HostRegions rows(designed_rows());
    const HostRegions projected(other_rows(), 3857, 72);
    Fixture f(context_with(1ull << 30, 1 << 10));
    upload_and_prepare(f.left, rows);
    f.upload_right(projected);
    f.bind();
    std::vector<uint8_t> answers;

    // The SQL oracle raises on mixed SRIDs once both operands are non-NULL, EMPTY
    // included; a pair with a NULL operand stays NULL.
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(f.evaluate(f.left.index, f.right_index,
                      f.request(CUGEO_GEOMETRY_CUDA_CONTAINS, {9, 10, kAbsent}, {0, 4, 1}), &answers,
                      &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
           "an EMPTY pair of mixed SRIDs did not fail with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH");
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(f.evaluate(f.left.index, f.right_index,
                    f.request(CUGEO_GEOMETRY_CUDA_CONTAINS, {9, 0, kAbsent}, {0, 5, 1}), &answers, &diagnostic),
         diagnostic, "mixed SRIDs with a NULL operand in every pair");
    expect(answers == std::vector<uint8_t>{2, 2, 2},
           "pairs with a NULL operand of mixed SRIDs are not NULL");

    // An out-of-range entry fails before the SRID check.
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(f.evaluate(f.left.index, f.right_index,
                      f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, {0, rows.rows.size()}, {0, 0}), &answers,
                      &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an out-of-range left entry is not CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(f.evaluate(f.left.index, f.left.index,
                      f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, {0, 1}, {0, rows.rows.size() + 3}), &answers,
                      &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an out-of-range right entry is not CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");

    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const std::vector<uint64_t> beyond((1 << 10) + 1, 0);
    expect(f.evaluate(f.left.index, f.left.index, f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, beyond, beyond),
                      &answers, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "pairs beyond output_rows are not CUGEO_GEOMETRY_CUDA_CAPACITY");

    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(f.evaluate(f.left.index, f.left.index, f.request(CUGEO_GEOMETRY_CUDA_DWITHIN, {0}, {0}), &answers,
                      &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a distance operation is not CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");

    // An index over selected rows names selection positions, not rows.
    const std::vector<uint64_t> selected{0, 2, 4};
    auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    auto in = f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, selected, selected);
    selection.count = selected.size();
    selection.rows = in.left_rows;
    selection.rows_bytes = in.left_rows_bytes;
    selection.cuda_context = f.native;
    selection.producer_stream = f.producer;
    selection.device_ordinal = f.ordinal;
    cugeo_geometry_cuda_result* mask = nullptr;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_selection_create_device(f.left.context, f.left.geometry, &selection, &mask,
                                              nullptr, &diagnostic),
         diagnostic, "selection");
    cugeo_geometry_cuda_index* subset = nullptr;
    call(row_ordinal_index::prepare_selected(f.left.context, f.left.geometry, mask, &subset,
                                             nullptr, nullptr, &diagnostic),
         diagnostic, "selected index");
    cugeo_geometry_cuda_result_release(mask);
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = f.evaluate(subset, f.left.index, f.request(CUGEO_GEOMETRY_CUDA_INTERSECTS, {0}, {0}),
                                   &answers, &diagnostic);
    cugeo_geometry_cuda_index_release(subset);
    expect(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a selected index is not CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
}

cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context) {
    auto info = descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic), diagnostic, "memory info");
    return info;
}

// allocation-accounting.md: scratch_bytes is the physical union of the call's
// simultaneous temporaries and context_owned_device_bytes the context total
// once they are released. Topologies over 400000 rows outgrow a shared page,
// so the call's temporaries span separate physical allocations; the context's
// memory_info after the call, with the result still held, is the oracle.
void accounting() {
    std::vector<Row> shapes;
    for (int i = 0; i < 400000; ++i) shapes.push_back(polygon(rectangle(i, 0, i + 1, 1)));
    const HostRegions rows(std::move(shapes));
    Fixture f(context_with(1ull << 31, 1 << 10));
    upload_and_prepare(f.left, rows);
    f.bind();
    const auto before = memory(f.left.context);
    auto in = f.request(CUGEO_GEOMETRY_CUDA_CONTAINS, {0, 1}, {0, 0});
    cugeo_geometry_cuda_result* result = nullptr;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_evaluate_region_pairs_device(f.left.context, f.left.index, f.left.index, &in,
                                            &result, &stats, &diagnostic),
         diagnostic, "accounting");
    const auto after = memory(f.left.context);
    cugeo_geometry_cuda_result_release(result);
    expect(stats.context_owned_device_bytes == after.owned_device_bytes,
           "context_owned_device_bytes " + std::to_string(stats.context_owned_device_bytes) +
               " is not the context's " + std::to_string(after.owned_device_bytes) +
               " after the call");
    expect(after.owned_device_peak_bytes > before.owned_device_peak_bytes,
           "the call did not raise the context's peak, so its temporaries are unmeasured");
    const auto temporaries = after.owned_device_peak_bytes - after.owned_device_bytes;
    expect(stats.scratch_bytes >= temporaries,
           "scratch_bytes " + std::to_string(stats.scratch_bytes) + " is under the " +
               std::to_string(temporaries) + " temporary bytes the call held at its peak");
}

// A column with no NONEMPTY row: every pair is NULL or FALSE.
void no_shapes() {
    const HostRegions rows({null_polygon(), empty_polygon(), empty_linestring(), null_linestring()});
    Fixture f(context_with(1ull << 30, 1 << 10));
    upload_and_prepare(f.left, rows);
    f.bind();
    std::vector<uint64_t> l, r;
    for (uint64_t a = 0; a < rows.rows.size(); ++a)
        for (uint64_t b = 0; b < rows.rows.size(); ++b) l.push_back(a), r.push_back(b);
    for (const auto operation : kOperations)
        f.check("no shapes", operation, f.left.index, rows, f.left.index, rows, l, r);
}

}  // namespace

int main() {
    try {
        designed_pairs();
        tiled_pairs();
        failures();
        no_shapes();
        accounting();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS region pairs\n";
    return 0;
}
