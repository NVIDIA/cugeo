// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The per-row areal unary union (contracts/areal-unary-union.md) through the
// provider helper the SDK compiles, on real Context and Geometry storage,
// against the retained reference corpus: each record alone; mixed, repeated
// and permuted columns and separate row ranges of them; selection, NULL,
// typed EMPTY and singleton rows; capability refusals by family, dimension
// and layout; the output's lifetime through a storage lease; a failure at
// every device allocation; and copy and fence failures at retirement.
//
// The bridge establishes the helper's caller precondition (owner, identity,
// SRID and a ready input on the context stream) as the SDK's derivations do,
// and publishes the helper's geometry through the SDK's resource owner.
#include "../../src/api/api_internal.hpp"
#include "../../src/device/grouped_region_union.h"
#include "../../src/providers/geometry_unary_union.hpp"
#include "../../examples/sample_data.h"
#include "../metadata/native_fence.hpp"
#include "../sdk/host_allocator.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "unary_union_rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace {
namespace cc = cugeo_geometry_cuda::cuda_cpp;
namespace ur = unary_union_rows;
namespace uf = unary_union_fixture;
using native_fence::Fault;
using native_fence::Join;

unsigned checks = 0;
// Calls of grouped_region_union::run_cascade, which the target's link wraps
// (cmake/MetadataTargets.cmake).
std::atomic<unsigned> cascades{0};

void expect(bool ok, const std::string& message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

cc::Context* state(const cugeo::geometry::cuda::context& context) {
    return static_cast<cc::Context*>(context.get()->state);
}

// A device selection mask, outside the context's accounting.
struct Selection {
    uint8_t* bytes = nullptr;
    explicit Selection(const std::vector<uint8_t>& mask) {
        if (mask.empty()) return;
        expect(cudaMalloc(&bytes, mask.size()) == cudaSuccess &&
                   cudaMemcpy(bytes, mask.data(), mask.size(), cudaMemcpyHostToDevice) == cudaSuccess,
               "SETUP selection mask");
    }
    ~Selection() { cudaFree(bytes); }
};

// The output identity differs from the input's in its words, keeps its SRID.
cugeo_geometry_cuda_geometry_identity derived_identity(const cugeo_geometry_cuda_geometry_identity& input) {
    auto out = input;
    out.hi += 1184;
    out.assurance_hi += 1184;
    return out;
}

struct Derived {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    cugeo_geometry_cuda_diagnostic diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_stats stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    cugeo::geometry::cuda::geometry geometry;
    bool mapped = false;  // the source reached the helper with a row map
};

Derived derive(const cugeo::geometry::cuda::context& context, const cugeo::geometry::cuda::geometry& input,
               const uint8_t* selected = nullptr) {
    Derived out;
    auto* handle = context.get();
    auto* c = state(context);
    auto derived = std::make_unique<cugeo_geometry_cuda_geometry>(handle, CUGEO_GEOMETRY_CUDA_REGION, input.get()->rows);
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        out.status = cc::guarded(&out.diagnostic, [&] {
            cc::Scope scope(c);
            auto* g = static_cast<cc::Geometry*>(input.get()->state);
            const auto identity = derived_identity(g->identity);
            out.stats.runtime_baseline = c->residency();
            cc::AllocationPlan plan(c, &out.stats);
            cc::Operands operands(c, &out.stats);
            operands.use(g, selected);
            cugeo_geometry_cuda_cpp_function_source source{};
            source.points = operands.points(g);
            source.zones = operands.zones(g);
            source.region = g->kind == CUGEO_GEOMETRY_CUDA_REGION ? 1u : 0u;
            source.rows = operands.extent(g);
            source.selected = selected;
            out.mapped = source.zones.operand_rows.keys != nullptr;
            auto geometry = cc::derive_unary_union(c, source, identity, &out.stats);
            out.stats.context_owned_device_bytes = c->owned;
            derived->state = geometry.release();
        });
    }
    if (!out.status) out.geometry = cugeo::geometry::cuda::geometry(derived.release());
    return out;
}

// One consumer stream on the context's device, for output reads.
struct Consumer {
    CUstream stream = nullptr;
    explicit Consumer(const cugeo::geometry::cuda::context& context) {
        cc::Scope scope(state(context));
        ur::driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "consumer stream");
    }
    ~Consumer() { cuStreamDestroy(stream); }
};

using ur::Column;
using ur::Corpus;
using ur::answered_column;
using ur::expect_rows;

std::string status_text(const Derived& d) {
    return std::to_string(d.status) + " (" + d.diagnostic.message + ")";
}

void expect_refused(const Derived& d, cugeo_geometry_cuda_status status, const std::string& what) {
    expect(d.status == status && d.diagnostic.status == status && !d.geometry,
           what + ": expected status " + std::to_string(status) + ", got " + status_text(d));
}

// Whether a sampled run skips the next item of a kind of which it has seen
// `seen`: it keeps every eighth, the first included.
bool sampled_out(bool sampled, unsigned& seen) { return sampled && seen++ % 8 != 0; }

// Every record as a column of its own, selected; sampled, every eighth
// answer, reference error and Z/M record.
void records_alone(const cugeo::geometry::cuda::context& context, const Corpus& corpus, bool sampled) {
    Consumer consumer(context);
    unsigned answers = 0, errors = 0, axes = 0, skipped = 0, seen[3] = {};
    for (const auto* o : corpus.all) {
        const auto srid = Corpus::srid(*o);
        const auto expectation = uf::bounded_expectation(o->input, true);
        const int kind = expectation == uf::Expectation::unsupported ? 0
                         : o->outcome == uf::Outcome::reference_error ? 1
                                                                        : 2;
        if (sampled_out(sampled, seen[kind])) {
            ++skipped;
            continue;
        }
        auto input = ur::decode(context, {corpus.hex.at(o->name)}, srid);
        const auto d = derive(context, input);
        if (expectation == uf::Expectation::unsupported) {
            expect_refused(d, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, o->name + " (Z/M axes)");
            ++axes;
            continue;
        }
        if (o->outcome == uf::Outcome::reference_error) {
            expect_refused(d, CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED,
                           o->name + " (reference error " + o->sqlstate + ")");
            ++errors;
            continue;
        }
        expect(!d.status, o->name + ": " + status_text(d));
        const auto info = cugeo::geometry::cuda::info(context, d.geometry);
        const auto identity = derived_identity(cugeo::geometry::cuda::info(context, input).identity);
        expect(info.rows == 1 && info.identity.hi == identity.hi &&
                   info.identity.assurance_hi == identity.assurance_hi &&
                   info.identity.srid == srid && info.kind == CUGEO_GEOMETRY_CUDA_REGION,
               o->name + ": output rows and identity");
        const auto rows = ur::read(d.geometry.get(), consumer.stream, srid);
        ur::expect_answer(*o, rows[0], srid, "alone");
        ++answers;
    }
    expect(answers + errors + axes + skipped == corpus.all.size() && answers && errors && axes,
           "every record ran");
    std::cout << "records alone: " << answers << " answers, " << errors
              << " reference errors failed with CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, " << axes
              << " Z/M rows refused, " << skipped << " sampled out PASS\n";
}

void mixed_columns(const cugeo::geometry::cuda::context& context, const Corpus& corpus) {
    Consumer consumer(context);
    const auto column = answered_column(corpus);
    auto input = ur::decode(context, column.hex(corpus), 0);
    const auto whole = derive(context, input);
    expect(!whole.status, "answered column: " + status_text(whole));
    const auto rows = ur::read(whole.geometry.get(), consumer.stream, 0);
    expect_rows(column, {}, rows, "answered column");

    // The comparison discriminates: a row checked against another record's
    // answer with a different member count fails.
    const auto with_members = [&](int members) {
        size_t r = 0;
        while (r < column.rows.size() && !(column.rows[r] && column.rows[r]->output.members == members)) ++r;
        expect(r < column.rows.size(), "SETUP discriminating rows");
        return r;
    };
    const size_t a = with_members(2), b = with_members(1);
    bool caught = false;
    try {
        ur::expect_answer(*column.rows[b], rows[a], 0, "wrong expected row");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    expect(caught, "a wrong expected row fails the comparison");

    // Separate row ranges select the same rows' answers, bit for bit.
    const size_t n = column.rows.size(), cut = n / 3;
    for (const auto& range : {std::pair<size_t, size_t>{0, cut}, {cut, n}, {cut / 2, n - cut / 2}}) {
        std::vector<uint8_t> mask(n, 0);
        std::fill(mask.begin() + range.first, mask.begin() + range.second, 1);
        Selection selected(mask);
        const auto part = derive(context, input, selected.bytes);
        expect(!part.status, "row range: " + status_text(part));
        const auto ranged = ur::read(part.geometry.get(), consumer.stream, 0);
        expect_rows(column, mask, ranged, "row range");
        for (size_t r = range.first; r < range.second; ++r)
            expect(ranged[r].null == rows[r].null && uf::same_sequence(ranged[r], rows[r]),
                   "row range row " + std::to_string(r) + " equals the whole column's");
    }
    std::cout << "answered column: " << n << " rows, three row ranges PASS\n";
}

// Every SRID 0 record in one column, suppressed rows outside the selection.
void suppression(const cugeo::geometry::cuda::context& context, const Corpus& corpus) {
    Consumer consumer(context);
    Column column;
    std::vector<uint8_t> mask;
    size_t index = 0, axes = 0, errors = 0, error_row = 0, axes_row = 0;
    for (const auto* o : corpus.all) {
        if (Corpus::srid(*o) != 0) continue;
        column.rows.push_back(o->input.null ? nullptr : o);
        // Answered rows are selected except every fifth one.
        const bool answered = Corpus::answered(*o);
        mask.push_back(answered && ++index % 5 != 0);
        if (o->input.zm) axes_row = column.rows.size() - 1, ++axes;
        else if (!answered) error_row = column.rows.size() - 1, ++errors;
    }
    expect(axes && errors, "SETUP suppressed refusals");
    auto input = ur::decode(context, column.hex(corpus), 0);
    {
        Selection selected(mask);
        const auto d = derive(context, input, selected.bytes);
        expect(!d.status, "suppressed refusals raise nothing: " + status_text(d));
        expect_rows(column, mask, ur::read(d.geometry.get(), consumer.stream, 0), "suppressed column");
    }
    {
        Selection none(std::vector<uint8_t>(mask.size(), 0));
        const auto d = derive(context, input, none.bytes);
        expect(!d.status, "all suppressed: " + status_text(d));
        const auto rows = ur::read(d.geometry.get(), consumer.stream, 0);
        expect(rows.size() == mask.size() &&
                   std::all_of(rows.begin(), rows.end(), [](const auto& g) { return g.null; }),
               "all suppressed rows NULL");
    }
    for (const auto& [row, status, what] :
         {std::tuple<size_t, cugeo_geometry_cuda_status, const char*>{axes_row, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "Z/M row"},
          {error_row, CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, "reference-error row"}}) {
        auto selected_mask = mask;
        selected_mask[row] = 1;
        Selection selected(selected_mask);
        expect_refused(derive(context, input, selected.bytes), status,
                       std::string("a selected ") + what + " in a mixed column");
    }
    std::cout << "suppression: " << mask.size() << " rows, " << axes << " Z/M and " << errors
              << " reference-error rows suppressed PASS\n";
}

// The same columns as CUGEO_GEOMETRY_CUDA_WKB storage, which reaches the helper as a
// selection-compacted operand whose rows map to storage slots.
void wkb_storage(const cugeo::geometry::cuda::context& context, const Corpus& corpus, bool sampled) {
    Consumer consumer(context);
    const auto cuda = state(context)->context;
    const auto answered = answered_column(corpus);
    {
        auto input = ur::wkb_storage(context, answered.hex(corpus), 0, cuda, consumer.stream);
        const auto d = derive(context, input);
        expect(!d.status, "WKB storage answered column: " + status_text(d));
        expect_rows(answered, {}, ur::read(d.geometry.get(), consumer.stream, 0), "WKB storage");
    }
    // A sparse selection, which the operand compacts to its selected rows.
    Column column;
    std::vector<uint8_t> mask;
    for (const auto* o : corpus.all) {
        if (Corpus::srid(*o) != 0) continue;
        column.rows.push_back(o->input.null ? nullptr : o);
        mask.push_back(Corpus::answered(*o) && column.rows.size() % 7 == 0);
    }
    auto input = ur::wkb_storage(context, column.hex(corpus), 0, cuda, consumer.stream);
    Selection selected(mask);
    const auto d = derive(context, input, selected.bytes);
    expect(!d.status, "WKB storage suppressed refusals raise nothing: " + status_text(d));
    expect(d.mapped, "SETUP the sparse selection reaches the helper as a row-mapped operand");
    expect_rows(column, mask, ur::read(d.geometry.get(), consumer.stream, 0), "WKB storage selected");
    // Each reference-error row (sampled, every eighth) selected with the
    // sparse rows fails the call, which names the column's row, not its
    // storage slot.
    unsigned errors = 0, seen = 0;
    for (size_t e = 0; e < column.rows.size(); ++e) {
        const auto* o = column.rows[e];
        if (!o || o->outcome != uf::Outcome::reference_error || o->input.zm || sampled_out(sampled, seen))
            continue;
        auto with_error = mask;
        with_error[e] = 1;
        Selection selected_error(with_error);
        const auto f = derive(context, input, selected_error.bytes);
        const auto where = "WKB storage selected error row " + std::to_string(e) + " " + o->name;
        expect(f.mapped, "SETUP " + where + " reaches the helper row-mapped");
        expect_refused(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, where);
        const auto named = "unary union of row " + std::to_string(e) + ":";
        expect(std::strstr(f.diagnostic.message, named.c_str()) != nullptr,
               where + ": the failure names another row: " + f.diagnostic.message);
        ++errors;
    }
    expect(errors > 0, "SETUP the sparse column holds reference-error rows");
    std::cout << "WKB storage: " << answered.rows.size() << " and " << column.rows.size()
              << " rows through mapped operands, " << errors << " selected error rows named PASS\n";
}

// Point, LineString and MultiPoint rows; NULL, EMPTY and zero-row columns.
void layouts(const cugeo::geometry::cuda::context& context, const Corpus& corpus) {
    Consumer consumer(context);
    const std::string point = "0101000000000000000000f03f0000000000000040",
                      line = "010200000002000000000000000000000000000000000000000000000000000000000000000000f03f",
                      multipoint = "0104000000010000000101000000000000000000f03f0000000000000040",
                      square = corpus.hex.at("polygon-ccw");
    const auto& ccw = *std::find_if(corpus.all.begin(), corpus.all.end(),
                                    [](const auto* o) { return o->name == "polygon-ccw"; });
    {
        auto input = ur::decode(context, {}, 0);
        const auto d = derive(context, input);
        expect(!d.status && cugeo::geometry::cuda::info(context, d.geometry).rows == 0, "zero rows");
        expect(ur::read(d.geometry.get(), consumer.stream, 0).empty(), "zero rows read");
    }
    {
        auto input = ur::decode(context, {"NULL", "NULL", "NULL"}, 0);
        const auto d = derive(context, input);
        expect(!d.status, "all NULL: " + status_text(d));
        const auto rows = ur::read(d.geometry.get(), consumer.stream, 0);
        expect(rows.size() == 3 && rows[0].null && rows[1].null && rows[2].null, "all NULL rows");
    }
    for (const auto& points : {std::vector<std::string>{"NULL", point, "NULL"},
                               std::vector<std::string>{"NULL"}}) {
        auto input = ur::decode(context, points, 0, CUGEO_GEOMETRY_CUDA_POINT);
        expect(cugeo::geometry::cuda::info(context, input).kind == CUGEO_GEOMETRY_CUDA_POINT, "SETUP Point layout");
        const std::vector<uint8_t> mask(points.size(), 0);
        Selection none(mask);
        for (const auto* selected : {none.bytes, static_cast<uint8_t*>(nullptr)}) {
            const auto d = derive(context, input, selected);
            if (!selected && points.size() > 1) {
                expect_refused(d, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "a selected Point-layout row");
                continue;
            }
            expect(!d.status, "Point layout without a selected point: " + status_text(d));
            const auto rows = ur::read(d.geometry.get(), consumer.stream, 0);
            expect(rows.size() == points.size() &&
                       std::all_of(rows.begin(), rows.end(), [](const auto& g) { return g.null; }),
                   "Point layout rows NULL");
        }
    }
    {
        auto input = ur::decode(context, {square, line, multipoint, "NULL", square}, 0);
        for (size_t row : {1, 2}) {
            std::vector<uint8_t> mask{1, 0, 0, 1, 1};
            mask[row] = 1;
            Selection selected(mask);
            expect_refused(derive(context, input, selected.bytes), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                           "a selected non-areal row of family row " + std::to_string(row));
        }
        Selection areal(std::vector<uint8_t>{1, 0, 0, 1, 1});
        const auto d = derive(context, input, areal.bytes);
        expect(!d.status, "non-areal rows suppressed: " + status_text(d));
        const auto rows = ur::read(d.geometry.get(), consumer.stream, 0);
        ur::expect_answer(*ccw, rows[0], 0, "mixed families");
        ur::expect_answer(*ccw, rows[4], 0, "mixed families");
        expect(rows[1].null && rows[2].null && rows[3].null, "mixed families suppressed rows NULL");
    }
    std::cout << "layouts: zero rows, all NULL, Point layout, mixed families PASS\n";
}

// A small column with copied, unioned, singleton and NULL rows.
Column fault_column(const Corpus& corpus) {
    Column column;
    for (const char* name : {"members-forward", "ringless-two", "null", "singleton-hole", "two-squares",
                             "multipolygon-empty"})
        for (const auto* o : corpus.all)
            if (o->name == name) column.rows.push_back(o->input.null ? nullptr : o);
    return column;
}

// Output lifetime and allocation accounting through a host allocator: the
// output outlives its input, its handle and its context handle through a
// storage lease, and the final release returns every byte.
void lifetime(const Corpus& corpus) {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    const auto column = fault_column(corpus);
    {
        auto context = cugeo::geometry::cuda::create_context(options);
        Consumer consumer(context);
        auto input = ur::decode(context, column.hex(corpus), 0);
        const auto before = allocator.live.load();
        auto d = derive(context, input);
        expect(!d.status, "lifetime derive: " + status_text(d));
        const auto info = cugeo::geometry::cuda::info(context, d.geometry);
        expect(info.rows == column.rows.size() &&
                   info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) &&
                   info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && info.empty_parts == 2 &&
                   info.allocation_evidence == CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR,
               "output masks, ringless parts and allocation evidence");
        expect(allocator.live > before && d.stats.retained_bytes == allocator.live - before &&
                   d.stats.output_count == column.rows.size(),
               "output retained bytes are the bytes the output holds");
        input.reset();
        const auto rows = ur::read(d.geometry.get(), consumer.stream, 0, [&] {
            d.geometry.reset();  // the output holds device bytes the accounting check counts
            context.reset();
        });
        expect_rows(column, {}, rows, "after input, handle and context release");
        expect(!allocator.live && !allocator.outstanding(),
               "the lease's release returns every allocation");
    }
    expect(allocator.releases == 1, "allocator state released once");
    std::cout << "lifetime: output read after input, handle and context release PASS\n";
}

// A refusal at each device allocation of a call: CUGEO_GEOMETRY_CUDA_CAPACITY with nothing
// published and every allocation returned, then the same answer.
void allocation_failures(const Corpus& corpus, bool sampled) {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    auto context = cugeo::geometry::cuda::create_context(options);
    auto* c = state(context);
    Consumer consumer(context);
    const auto column = fault_column(corpus);
    auto input = ur::decode(context, column.hex(corpus), 0);
    const auto live = allocator.live.load(), owned = c->owned, host = c->host_reserved;
    const auto first = allocator.requested().size();
    std::vector<uf::Geometry> expected;
    {
        const auto d = derive(context, input);
        expect(!d.status, "SETUP allocation count: " + status_text(d));
        expected = ur::read(d.geometry.get(), consumer.stream, 0);
    }
    const auto positions = allocator.requested().size() - first;
    expect(positions > 4 && allocator.live == live, "SETUP allocation positions");
    unsigned refused = 0, absorbed = 0;
    for (uint64_t k = 0; k < positions; k += sampled ? std::max<uint64_t>(1, positions / 8) : 1) {
        allocator.refuse_request = allocator.requested().size() + k;
        auto d = derive(context, input);
        allocator.refuse_request = UINT64_MAX;
        const auto where = "allocation " + std::to_string(k) + " of " + std::to_string(positions);
        if (d.status) {
            expect_refused(d, CUGEO_GEOMETRY_CUDA_CAPACITY, where);
            ++refused;
        } else {
            const auto rows = ur::read(d.geometry.get(), consumer.stream, 0);
            for (size_t r = 0; r < rows.size(); ++r)
                expect(rows[r].null == expected[r].null && uf::same_sequence(rows[r], expected[r]),
                       where + ": a retried call gives the same rows");
            d.geometry.reset();  // the output holds device bytes the accounting check counts
            ++absorbed;
        }
        expect(allocator.live == live && c->owned == owned && c->host_reserved == host,
               where + ": every allocation returned");
    }
    expect(refused > 0, "an allocation refusal fails the call");
    const auto d = derive(context, input);
    expect(!d.status, "after refusals: " + status_text(d));
    expect_rows(column, {}, ur::read(d.geometry.get(), consumer.stream, 0), "after refusals");
    std::cout << "allocation failures: " << positions << " positions, " << refused
              << " refused with CUGEO_GEOMETRY_CUDA_CAPACITY, " << absorbed << " absorbed PASS\n";
}

// A host allocator that logs each allocation (its bytes) and release (its
// bytes, negated) in order, and counts releases made while a gate holds the
// context stream.
struct ObservedAllocator {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    cugeo_geometry_cuda_device_allocator inner = allocator.callbacks();
    cugeo::geometry::cuda::test_support::StreamGate* gate = nullptr;
    std::atomic<unsigned> early{0};
    std::mutex mutex;
    std::vector<int64_t> events;
    cugeo_geometry_cuda_device_allocator callbacks() {
        auto out = inner;
        out.user_data = this;
        out.allocate = [](void* self, uint64_t bytes, uint64_t alignment, CUstream stream, void** block) {
            auto& g = *static_cast<ObservedAllocator*>(self);
            const auto status = g.inner.allocate(g.inner.user_data, bytes, alignment, stream, block);
            std::lock_guard<std::mutex> lock(g.mutex);
            if (!status) g.events.push_back(int64_t(bytes));
            return status;
        };
        out.deallocate = [](void* self, void* block, uint64_t bytes, uint64_t alignment, CUstream stream) {
            auto& g = *static_cast<ObservedAllocator*>(self);
            if (g.gate && g.gate->held()) ++g.early;
            {
                std::lock_guard<std::mutex> lock(g.mutex);
                g.events.push_back(-int64_t(bytes));
            }
            g.inner.deallocate(g.inner.user_data, block, bytes, alignment, stream);
        };
        out.release = [](void* self) {
            auto& g = *static_cast<ObservedAllocator*>(self);
            g.inner.release(g.inner.user_data);
        };
        return out;
    }
};

// The call's scratch_bytes: at most the context's physical high-water during
// the call, on a context that shares pages; and, on a context through a host
// allocator with no room for a page descriptor (every buffer its own
// allocation), the largest sum of the call's live allocations before its last
// one, the output.
void scratch(const Corpus& corpus) {
    const std::vector<std::pair<std::string, std::vector<std::string>>> columns{
        {"three NULL rows", {"NULL", "NULL", "NULL"}},
        {"copied and unioned rows", fault_column(corpus).hex(corpus)}};
    {
        auto context = cugeo::geometry::cuda::create_context(sample_options());
        auto* c = state(context);
        expect(c->granularity > 256, "SETUP the context shares pages");
        for (const auto& [name, hex] : columns) {
            auto input = ur::decode(context, hex, 0);
            c->owned_peak = c->owned;
            const auto d = derive(context, input);
            const auto where = "paged " + name;
            expect(!d.status, where + ": " + status_text(d));
            const uint64_t scratch = d.stats.scratch_bytes;
            expect(scratch && scratch <= c->owned_peak,
                   where + ": scratch " + std::to_string(scratch) + " against the context's high-water " +
                       std::to_string(c->owned_peak));
        }
    }
    ObservedAllocator observed;
    const auto callbacks = observed.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    options.host_output_bytes = 512;
    auto context = cugeo::geometry::cuda::create_context(options);
    expect(options.host_output_bytes < sizeof(cc::LivePage),
           "SETUP the dedicated context has no room for a page descriptor");
    for (const auto& [name, hex] : columns) {
        auto input = ur::decode(context, hex, 0);
        const size_t first = observed.events.size();
        const auto d = derive(context, input);
        const auto where = "dedicated " + name;
        expect(!d.status, where + ": " + status_text(d));
        const std::vector<int64_t> events(observed.events.begin() + first, observed.events.end());
        const auto output = std::find_if(events.rbegin(), events.rend(), [](int64_t e) { return e > 0; });
        expect(output != events.rend(), "SETUP " + where + " allocates");
        int64_t live = 0, peak = 0;
        for (auto e = events.begin(); e != std::prev(output.base()); ++e) peak = std::max(peak, live += *e);
        expect(d.stats.scratch_bytes == uint64_t(peak),
               where + ": scratch " + std::to_string(d.stats.scratch_bytes) +
                   ", allocator union before the output " + std::to_string(peak));
    }
    std::cout << "scratch: " << columns.size() << " paged calls within the context high-water, "
              << columns.size() << " dedicated calls equal to the allocator union PASS\n";
}

// The polygons of `o`'s input whose shell has a vertex.
int leaves(const uf::Geometry& g) {
    int n = 0;
    for (const auto& polygon : g.polygons) n += !polygon.empty() && !polygon[0].empty();
    for (const auto& child : g.children) n += leaves(child);
    return n;
}

// A column of rows with at most one leaf (EMPTY, Polygon and one-leaf
// MultiPolygon rows, and a NULL row) answers each row without the cascade,
// which runs only for a row with two or more leaves
// (contracts/areal-unary-union.md, Execution). The cascade's entry is
// observed through the link-time wrap below; the answered column, whose
// multi-leaf rows reach it, shows the observation is live.
void leaf_rows(const cugeo::geometry::cuda::context& context, const Corpus& corpus) {
    Column column{{nullptr}};
    unsigned polygons = 0, multipolygons = 0;
    for (const auto* o : corpus.all) {
        if (!Corpus::answered(*o) || Corpus::srid(*o) || o->input.null || leaves(o->input) > 1)
            continue;
        column.rows.push_back(o);
        if (leaves(o->input) == 1) ++(o->input.family == 3 ? polygons : multipolygons);
    }
    expect(polygons && multipolygons, "SETUP one-leaf Polygon and MultiPolygon rows");
    Consumer consumer(context);
    const auto cascades_for = [&](const Column& rows, const std::string& what) {
        auto input = ur::decode(context, rows.hex(corpus), 0);
        const unsigned before = cascades;
        const auto d = derive(context, input);
        expect(!d.status, what + ": " + status_text(d));
        expect_rows(rows, {}, ur::read(d.geometry.get(), consumer.stream, 0), what);
        return cascades - before;
    };
    expect(cascades_for(answered_column(corpus), "answered column") != 0,
           "SETUP the answered column reaches the cascade");
    expect(cascades_for(column, "leaf rows") == 0, "leaf rows: the cascade ran");
    std::cout << "leaf rows: " << polygons << " Polygon and " << multipolygons
              << " MultiPolygon one-leaf rows answered without the cascade PASS\n";
}

// A refusal at each device allocation while the context stream is held from
// that allocation on: the call returns only after the held work retires, and
// releases nothing while it is held.
void held_refusals(const Corpus& corpus, bool sampled) {
    ObservedAllocator releases;
    auto& allocator = releases.allocator;
    const auto callbacks = releases.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    auto context = cugeo::geometry::cuda::create_context(options);
    auto* c = state(context);
    const auto column = fault_column(corpus);
    auto input = ur::decode(context, column.hex(corpus), 0);
    const auto live = allocator.live.load(), first = allocator.requested().size();
    { expect(!derive(context, input).status, "SETUP held refusal count"); }
    const auto positions = allocator.requested().size() - first;
    unsigned held = 0, tried = 0;
    for (uint64_t k = 0; k < positions; k += sampled ? std::max<uint64_t>(1, positions / 8) : 1) {
        cugeo::geometry::cuda::test_support::StreamGate gate(std::chrono::seconds(10));
        releases.gate = &gate;
        releases.early = 0;
        allocator.before_refusal = [&] { gate.hold(static_cast<cudaStream_t>(c->stream)); };
        allocator.refuse_request = allocator.requested().size() + k;
        std::atomic<bool> done{false};
        Derived d;
        std::thread worker([&] {
            d = derive(context, input);
            done.store(true, std::memory_order_release);
        });
        const bool entered = gate.wait_entered(std::chrono::seconds(5));
        // Time for an unwind to release what it would release before retiring.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const bool blocked = !done.load(std::memory_order_acquire);
        const unsigned early = releases.early;
        gate.open();
        worker.join();
        releases.gate = nullptr;
        allocator.before_refusal = nullptr;
        allocator.refuse_request = UINT64_MAX;
        const auto where = "held refusal at allocation " + std::to_string(k);
        expect(!gate.expired(), where + ": the gate opened before it expired");
        expect_refused(d, CUGEO_GEOMETRY_CUDA_CAPACITY, where);
        expect(entered, where + ": the context stream reached the gate");
        expect(early == 0, where + ": " + std::to_string(early) + " releases while the stream was held");
        expect(allocator.live == live, where + ": every allocation returned");
        held += blocked;
        ++tried;
    }
    // A refusal before the call queues work has nothing to wait for; later ones do.
    expect(held > 0, "SETUP some held refusal waits for the held stream");
    std::cout << "held refusals: " << tried << " positions, " << held
              << " waited for the held stream, 0 releases while held PASS\n";
}

// A copy or fence failure while the call's work is held on the stream: the
// call returns only after retirement, with the original failure, nothing
// published, nothing freed early and every reservation restored; then the
// same call succeeds.
void retirement_failures(const Corpus& corpus) {
    auto context = cugeo::geometry::cuda::create_context(sample_options());
    auto* c = state(context);
    Consumer consumer(context);
    const auto column = fault_column(corpus);
    auto input = ur::decode(context, column.hex(corpus), 0);
    { expect(!derive(context, input).status, "SETUP warm call"); }
    const auto owned = c->owned, host = c->host_reserved;
    for (int mode : {6, 1, 7}) {
        const auto what = "fault mode " + std::to_string(mode);
        {
            Fault fault(mode, c->stream);
            std::atomic<bool> done{false};
            Derived d;
            std::thread worker([&] {
                d = derive(context, input);
                done.store(true, std::memory_order_release);
            });
            Join join{worker};
            fault.pending(&done);
            const bool blocked = !done.load(std::memory_order_acquire);
            const bool retained = !fault.info(2) && !fault.info(3);
            cugeo_geometry_cuda_test_fence_release();
            worker.join();
            expect(blocked && retained, what + ": the call waits with its storage live");
            expect_refused(d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, what);
            expect(std::strcmp(d.diagnostic.message, "injected pending stream fence failure") == 0,
                   what + ": original diagnostic");
            expect(fault.info(2) && !fault.info(3) && !fault.info(4) && !fault.info(native_fence::early_host),
                   what + ": storage and host destinations retired before release");
            expect(bool(fault.info(native_fence::copy_errors)) == (mode == 7),
                   what + ": the selected copy failure");
            expect(fault.info(native_fence::copies) && fault.info(native_fence::fences) &&
                       fault.info(native_fence::diagnostics),
                   what + ": native interception");
            expect(c->owned == owned && c->host_reserved == host, what + ": reservations restored");
        }
        const auto retry = derive(context, input);
        expect(!retry.status, what + " retry: " + status_text(retry));
        expect_rows(column, {}, ur::read(retry.geometry.get(), consumer.stream, 0), what + " retry");
        std::cout << what << " PASS\n";
    }
}

}  // namespace

namespace ru = cugeo_geometry_cuda::region_union;
extern "C" {
ru::Result
__real__ZN19cugeo_geometry_cuda20grouped_region_union11run_cascadeERKNS_8geometry14GeometryColumnEPKmmRNS_8segments9WorkspaceERNS_12region_union10OutputSinkERKNSA_7OptionsE(
    const cugeo_geometry_cuda::geometry::GeometryColumn&, const uint64_t*, uint64_t, ru::Workspace&,
    ru::OutputSink&, const ru::Options&);
ru::Result
__wrap__ZN19cugeo_geometry_cuda20grouped_region_union11run_cascadeERKNS_8geometry14GeometryColumnEPKmmRNS_8segments9WorkspaceERNS_12region_union10OutputSinkERKNSA_7OptionsE(
    const cugeo_geometry_cuda::geometry::GeometryColumn& members, const uint64_t* offsets, uint64_t groups,
    ru::Workspace& workspace, ru::OutputSink& sink, const ru::Options& options) {
    ++cascades;
    return __real__ZN19cugeo_geometry_cuda20grouped_region_union11run_cascadeERKNS_8geometry14GeometryColumnEPKmmRNS_8segments9WorkspaceERNS_12region_union10OutputSinkERKNSA_7OptionsE(
        members, offsets, groups, workspace, sink, options);
}
}

// Arguments: the fixture directory, then --part <part> (one part only: rows,
// the decoded-storage row checks; wkb, WKB storage; resources, lifetime,
// allocation, scratch and retirement), --sampled (records alone, selected
// error rows and allocation positions: every eighth only) and --after-copy
// (fence faults held after the copy, for initcheck, which synchronizes copies
// itself).
int main(int argc, char** argv) {
    try {
        expect(argc >= 2, "usage: private_unary_union <fixtures> [--part rows|wkb|resources] [--sampled] "
                          "[--after-copy]");
        bool sampled = false, after_copy = false;
        std::string part;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--sampled") == 0) sampled = true;
            else if (std::strcmp(argv[i], "--after-copy") == 0) after_copy = true;
            else if (std::strcmp(argv[i], "--part") == 0 && i + 1 < argc) part = argv[++i];
            else expect(false, std::string("unknown argument ") + argv[i]);
        }
        expect(part.empty() || part == "rows" || part == "wkb" || part == "resources", "unknown part " + part);
        const auto runs = [&](const char* name) { return part.empty() || part == name; };
        if (after_copy) setenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY", "1", 1);
        else unsetenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY");
        const Corpus corpus(argv[1]);
        if (runs("rows")) {
            auto context = cugeo::geometry::cuda::create_context(sample_options());
            records_alone(context, corpus, sampled);
            mixed_columns(context, corpus);
            suppression(context, corpus);
            layouts(context, corpus);
            leaf_rows(context, corpus);
        }
        if (runs("wkb")) wkb_storage(cugeo::geometry::cuda::create_context(sample_options()), corpus, sampled);
        if (runs("resources")) {
            lifetime(corpus);
            allocation_failures(corpus, sampled);
            held_refusals(corpus, sampled);
            scratch(corpus);
            retirement_failures(corpus);
        }
        std::cout << "private unary union checks=" << checks << " PASS\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
