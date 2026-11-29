// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/api/wkb_private.hpp"
#include "../../src/device/geometry_gather.h"
#include "../sdk/wkb_result_fixture.hpp"
#include "../sdk/host_allocator.hpp"
#include "../sdk/geometry_spans.hpp"
#include "native_fence.hpp"
#include "../../examples/sample_data.h"
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include "../../src/io/geometry_export.h"
#include <atomic>
#include <functional>
#include <new>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <thread>

namespace launch_probe {
struct Kernel { int resident = 0; unsigned grid = 0; };
std::map<const void*, Kernel> kernels;
std::mutex mutex;
int sms = 0;
bool fail = false;
bool awaiting = false;
unsigned queries = 0;
// Each bridge starts with its private pass; later CUB launches keep their
// own policy and are outside this probe's hardware-sizing contract.
struct Call {
    bool armed = sms != 0;
    bool before = false;
    Call() {
        if (armed) {
            before = awaiting;
            awaiting = true;
        }
    }
    ~Call() { if (armed) awaiting = before; }
};
struct Scope {
    Scope() { sms = 1; }
    ~Scope() { sms = 0; fail = false; }
};
void reset() { for (auto& entry : kernels) entry.second.grid = 0; }
}
extern "C" cudaError_t __real_cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
    if (launch_probe::sms && attribute == cudaDevAttrMultiProcessorCount) {
        ++launch_probe::queries;
        if (launch_probe::fail) return cudaErrorUnknown;
        if (launch_probe::sms > 0) {
            *value = launch_probe::sms;
            return cudaSuccess;
        }
    }
    return __real_cudaDeviceGetAttribute(value, attribute, device);
}
extern "C" cudaError_t __real_cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int*, const void*, int, size_t, unsigned);
extern "C" cudaError_t __wrap_cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* blocks, const void* kernel, int threads, size_t shared, unsigned flags) {
    const auto status = __real_cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        blocks, kernel, threads, shared, flags);
    if (!status) {
        std::lock_guard<std::mutex> lock(launch_probe::mutex);
        launch_probe::kernels[kernel].resident = *blocks;
        cudaKernel_t handle = nullptr;
        if (cudaGetKernel(&handle, kernel) == cudaSuccess)
            launch_probe::kernels[handle].resident = *blocks;
    }
    return status;
}
void observed_launch(const void* kernel, dim3 grid) {
    if (!launch_probe::sms || !launch_probe::awaiting) return;
    launch_probe::awaiting = false;
    std::lock_guard<std::mutex> lock(launch_probe::mutex);
    launch_probe::kernels[kernel].grid = grid.x;
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(
    const void* kernel, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    observed_launch(kernel, grid);
    return __real_cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap___cudaLaunchKernel(
    cudaKernel_t kernel, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    observed_launch(kernel, grid);
    return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
// Order probe for private gather refusals: counts context retains and, while
// armed, fails every global operator new of exactly fail_size bytes.
namespace order_probe {
std::atomic<uint64_t> retains{0};
std::atomic<size_t> fail_size{0};
struct Armed {
    explicit Armed(size_t bytes) { fail_size = bytes; }
    ~Armed() { fail_size = 0; }
};
}
extern "C" void __real_cugeo_geometry_cuda_context_retain(cugeo_geometry_cuda_context*);
extern "C" void __wrap_cugeo_geometry_cuda_context_retain(cugeo_geometry_cuda_context* context) {
    ++order_probe::retains;
    __real_cugeo_geometry_cuda_context_retain(context);
}
void* operator new(std::size_t bytes) {
    if (bytes && bytes == order_probe::fail_size.load()) throw std::bad_alloc();
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
extern "C" int __real_cugeo_geometry_cuda_cpp_wkb_validate(cugeo_geometry_cuda_cpp_wkb_view, int32_t,
    cugeo_geometry_cuda_cpp_wkb_validation*, void*, uint64_t*);
extern "C" int __wrap_cugeo_geometry_cuda_cpp_wkb_validate(cugeo_geometry_cuda_cpp_wkb_view view, int32_t srid,
    cugeo_geometry_cuda_cpp_wkb_validation* out, void* stream, uint64_t* launches) {
    launch_probe::Call call;
    return __real_cugeo_geometry_cuda_cpp_wkb_validate(view, srid, out, stream, launches);
}
extern "C" int __real_cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(cugeo_geometry_cuda_cpp_wkb_gather_selection,
    cugeo_geometry_cuda_cpp_wkb_gather_counts*, cugeo_geometry_cuda_cpp_gather_control*, void*, uint64_t, void*, uint64_t*, uint64_t*);
extern "C" int __wrap_cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(cugeo_geometry_cuda_cpp_wkb_gather_selection selection,
    cugeo_geometry_cuda_cpp_wkb_gather_counts* counts, cugeo_geometry_cuda_cpp_gather_control* control, void* scratch,
    uint64_t bytes, void* stream, uint64_t* launches, uint64_t* primitives) {
    launch_probe::Call call;
    return __real_cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(selection, counts, control, scratch,
                                                  bytes, stream, launches, primitives);
}
extern "C" decltype(cugeo_geometry_cuda_cpp_wkb_gather_fill) __real_cugeo_geometry_cuda_cpp_wkb_gather_fill;
extern "C" int __wrap_cugeo_geometry_cuda_cpp_wkb_gather_fill(cugeo_geometry_cuda_cpp_wkb_gather_selection selection,
    const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases, cugeo_geometry_cuda_cpp_wkb_view out,
    uint8_t* source_families, uint64_t* ring_bytes, uint64_t vertices, void* scratch,
    uint64_t bytes, void* stream, uint64_t* launches, uint64_t* primitives) {
    launch_probe::Call call;
    return __real_cugeo_geometry_cuda_cpp_wkb_gather_fill(selection, bases, out, source_families, ring_bytes, vertices, scratch, bytes, stream, launches, primitives);
}

namespace {
namespace cc = cugeo_geometry_cuda::cuda_cpp;
namespace wire = wkb_result_fixture;
using Geometry = cugeo_geometry_cuda::private_wkb::Geometry;
using Path = std::vector<unsigned>;
struct Fact {
    Path path;
    int state;
    int64_t npoints;
    int family, zm, srid;
    const char* ewkb;
    std::array<const char*, 4> bits;
};
struct Header { Path path; uint64_t offset; };
struct ConstructorRecord {
    const char *name, *sqlstate, *ewkb;
    std::vector<Fact> nodes, components;
    std::vector<Header> headers;
    const char* input_wkb = nullptr;
};
#include "wkb_constructor_records.hpp"
using wire::Record;
#include "wkb_result_records.hpp"
size_t checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    wire::require(ok, what);
}
template<class Call>
void rejects(cugeo_geometry_cuda_status expected, const char* what, Call call) {
    try { call(); }
    catch (const cc::Failure& error) {
        check(error.status == expected, std::string(what) + ": wrong status");
        return;
    }
    throw std::runtime_error(std::string(what) + ": accepted");
}
std::vector<uint8_t> bytes(const char* hex) {
    std::vector<uint8_t> out;
    if (hex) for (size_t i = 0; hex[i]; i += 2)
        out.push_back(uint8_t(std::stoul(std::string(hex + i, 2), nullptr, 16)));
    return out;
}
bool nan(uint64_t bits) {
    return (bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}
struct Row {
    std::vector<uint8_t> payload;
    uint8_t state = CUGEO_GEOMETRY_CUDA_NULL, dimensions = CUGEO_GEOMETRY_CUDA_XY, family = 0;
    std::vector<uint64_t> exceptions;
    cugeo_geometry_cuda_cpp_wkb_summary summary{};
    int32_t srid = 0;
};
Row model(const char* hex, const ConstructorRecord* record = nullptr) {
    Row out;
    out.payload = bytes(hex);
    out.summary.payload_bytes = out.payload.size();
    const auto tree = wire::decode(hex);
    if (!tree) {
        out.summary.axes_mask = 1;
        return out;
    }
    out.family = tree->family;
    out.dimensions = tree->axes;
    out.srid = tree->srid;
    out.summary.root_facts = 1U << (out.family - 1);
    out.summary.axes_mask = 1U << out.dimensions;
    std::map<Path, const Fact*> facts;
    if (record) {
        for (const auto& f : record->nodes) facts[f.path] = &f;
        for (const auto& f : record->components) facts[f.path] = &f;
    }
    const auto root = facts.find({});
    const bool observed_empty = root != facts.end() && root->second->state == CUGEO_GEOMETRY_CUDA_EMPTY;
    std::vector<Header> headers;
    wire::visit(*tree, [&](const Path& path, const wire::Tree& node) {
        const auto found = facts.find(path);
        const Fact* fact = found == facts.end() ? nullptr : found->second;
        if (fact && fact->state != -1) {
            check(fact->family == int(node.family), "observed family/path");
            check(((fact->zm & 1) * 2 + (fact->zm >> 1)) == int(node.axes), "observed axes/path");
            check(fact->srid == int(node.srid), "observed SRID/path");
            if (fact->ewkb) check(wire::equal(node, wire::decode(fact->ewkb)), "component bytes/path");
            if (node.family == 1) for (unsigned axis = 0; axis < 4; ++axis) {
                if (!fact->bits[axis]) continue;
                const unsigned at = axis == 3 ? 2 + (node.axes & 1) : axis;
                check(at < node.rings[0][0].size() && node.rings[0][0][at] ==
                      std::stoull(fact->bits[axis], nullptr, 16), "observed ordinate bits/path");
            }
        }
        ++out.summary.fields;
        if (node.family!=1) ++out.summary.fields;
        if (node.family==1) ++out.summary.fields;
        else if (node.family==2) out.summary.fields+=!node.rings.empty() && !node.rings[0].empty();
        else if (node.family==3) for (const auto& ring:node.rings) out.summary.fields+=1+!ring.empty();
        if (node.family >= 4) return;
        ++out.summary.parts;
        bool empty = node.rings.empty() || node.rings[0].empty();
        uint64_t vertices = 0;
        if (node.family == 1) {
            headers.push_back({path, node.header_offset});
            const auto& p = node.rings[0][0];
            const bool ambiguous = nan(p[0]) && nan(p[1]);
            if (record) {
                check((fact && fact->state != -1) || observed_empty || !ambiguous,
                      "Point lacks independent logical observation");
                empty = fact && fact->state != -1 ? fact->state == CUGEO_GEOMETRY_CUDA_EMPTY : observed_empty;
            } else empty = ambiguous;
            if (!empty && ambiguous) out.exceptions.push_back(node.header_offset);
            vertices = !empty;
        } else {
            for (const auto& ring : node.rings) vertices += ring.size();
            if (node.family == 3) out.summary.rings += node.rings.size();
        }
        out.summary.empty_parts += empty;
        out.summary.vertices += vertices;
    });
    out.summary.max_fields=out.summary.fields;
    out.state = out.summary.vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
    if (out.family==7 && out.state==CUGEO_GEOMETRY_CUDA_NONEMPTY)
        out.summary.root_facts |= cugeo_geometry_cuda_cpp_wkb_summary::nonempty_collection;
    if (record) {
        check(root != facts.end() && root->second->state == out.state &&
              root->second->npoints == int64_t(out.summary.vertices), "root logical inventory");
        check(headers.size() == record->headers.size(), "Point header inventory");
        for (size_t i = 0; i < headers.size(); ++i)
            check(headers[i].path == record->headers[i].path && headers[i].offset == record->headers[i].offset,
                  "Point header/path association");
    }
    return out;
}
struct Column {
    std::vector<int64_t> offsets{0};
    std::vector<uint8_t> payload, states, dimensions, families;
    std::vector<uint64_t> exceptions;
    cugeo_geometry_cuda_cpp_wkb_summary summary{};
    void append(const Row& row) {
        for (auto point : row.exceptions) exceptions.push_back(payload.size() + point);
        payload.insert(payload.end(), row.payload.begin(), row.payload.end());
        offsets.push_back(int64_t(payload.size()));
        states.push_back(row.state);
        dimensions.push_back(row.dimensions);
        families.push_back(row.family);
        summary.fields+=row.summary.fields;
        summary.max_fields=std::max(summary.max_fields,row.summary.max_fields);
        summary.parts += row.summary.parts;
        summary.empty_parts += row.summary.empty_parts;
        summary.rings += row.summary.rings;
        summary.vertices += row.summary.vertices;
        summary.payload_bytes += row.payload.size();
        summary.root_facts |= row.summary.root_facts;
        summary.axes_mask |= row.summary.axes_mask;
    }
};
using Corpus = std::map<int32_t, std::vector<Row>>;
Corpus corpus() {
    Corpus result;
    size_t constructors = 0, invalid = 0, repairs = 0;
    for (const auto& record : constructor_records) {
        if (!record.ewkb) {
            check(std::string(record.sqlstate) != "00000", "separate reference-invalid input");
            ++invalid;
            continue;
        }
        auto row = model(record.ewkb, &record);
        result[row.srid].push_back(std::move(row));
        ++constructors;
    }
    for (const auto& record : records) {
        if (std::string(record.scope) == "semantic_error") continue;
        std::vector<const char*> values{record.input, record.output};
        values.insert(values.end(), record.controls.begin(), record.controls.end());
        for (auto value : values) {
            auto row = model(value);
            if (!value) row.srid = 4326;
            result[row.srid].push_back(std::move(row));
            ++repairs;
        }
    }
    check(constructors && invalid && repairs, "nonempty independent fixture selections");
    std::cout << "fixtures constructor=" << constructors << " reference-invalid=" << invalid
              << " MakeValid-values=" << repairs << '\n';
    return result;
}
struct Fixture {
    cugeo::geometry::cuda::context handle;
    cc::Context* context;
    cc::Scope scope;
    explicit Fixture(cugeo_geometry_cuda_context_options options = sample_options())
        : handle(cugeo::geometry::cuda::create_context(options)), context(static_cast<cc::Context*>(handle.get()->state)),
          scope(context) {}
};
struct Packed {
    std::unique_ptr<cc::Buffer> storage;
    cugeo_geometry_cuda_cpp_wkb_view view;
};
Packed pack(Fixture& f, const Column& column, bool omit_null_payload = false) {
    std::lock_guard<std::mutex> lock(f.handle.get()->mutex);
    cc::Scope scope(f.context);
    cc::Layout layout;
    Packed p;
    auto copy = [&](const auto& values, auto& pointer, uint64_t& extent) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        extent = values.size() * sizeof(T);
        const auto offset = layout.slot(extent);
        return offset;
    };
    const auto o = copy(column.offsets, p.view.offsets, p.view.offsets_bytes);
    const auto b = copy(column.payload, p.view.payload, p.view.payload_bytes);
    const auto s = copy(column.states, p.view.states, p.view.states_bytes);
    const auto d = copy(column.dimensions, p.view.dimensions, p.view.dimensions_bytes);
    const auto g = copy(column.families, p.view.families, p.view.families_bytes);
    const auto n = copy(column.exceptions, p.view.nan_points, p.view.nan_points_bytes);
    p.storage = std::make_unique<cc::Buffer>(f.context, layout.bytes);
    auto upload = [&](const auto& values, auto& pointer, uint64_t offset) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        pointer = cc::at<T>(*p.storage, offset);
        cc::upload(f.context, const_cast<T*>(pointer), values.data(), values.size() * sizeof(T));
    };
    upload(column.offsets, p.view.offsets, o);
    if (omit_null_payload) {
        p.view.payload = cc::at<uint8_t>(*p.storage, b);
        for (size_t row = 0; row < column.states.size(); ++row) {
            if (column.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
            const auto start = column.offsets[row], end = column.offsets[row + 1];
            cc::upload(f.context, const_cast<uint8_t*>(p.view.payload) + start,
                       column.payload.data() + start, end - start);
        }
    } else upload(column.payload, p.view.payload, b);
    upload(column.states, p.view.states, s);
    upload(column.dimensions, p.view.dimensions, d);
    upload(column.families, p.view.families, g);
    upload(column.exceptions, p.view.nan_points, n);
    p.view.rows = column.states.size();
    cc::synchronize(f.context);
    return p;
}
cugeo_geometry_cuda_geometry_identity identity(int32_t srid, uint32_t assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING) {
    return {17, 19, 23, 29, assurance, srid};
}
std::unique_ptr<Geometry> create(Fixture& f, const Column& column, int32_t srid) {
    auto p = pack(f, column);
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    return Geometry::create(f.handle.get(), std::move(p.storage), p.view, identity(srid),
                            static_cast<CUstream>(f.context->stream), stats);
}
void verify(const Geometry& geometry, const Column& expected) {
    auto* owner = geometry.owner();
    auto* c = static_cast<cc::Context*>(owner->state);
    std::lock_guard<std::mutex> lock(owner->mutex);
    cc::Scope scope(c);
    const auto& native = geometry.native();
    const auto& view = native.wkb->view;
    const auto& actual = native.wkb->summary;
    const auto& wanted = expected.summary;
    check(native.storage == cc::Geometry::Storage::Wkb && native.kind == CUGEO_GEOMETRY_CUDA_WKB &&
              native.family_mask == wanted.families() && native.axes_mask == wanted.axes_mask,
          "WKB storage publishes its root authority");
    check(actual.parts == wanted.parts && actual.empty_parts == wanted.empty_parts &&
          actual.rings == wanted.rings && actual.vertices == wanted.vertices &&
          actual.payload_bytes == wanted.payload_bytes && actual.root_facts == wanted.root_facts &&
          actual.axes_mask == wanted.axes_mask && actual.fields==wanted.fields &&
          actual.max_fields==wanted.max_fields, "private meaningful inventory");
    auto compare = [&](const auto& values, const auto* pointer) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        std::vector<T> downloaded(values.size());
        cc::download(c, downloaded.data(), pointer, downloaded.size() * sizeof(T));
        cc::synchronize(c);
        check(downloaded == values, "exact private column bytes/facts/sparse offsets");
    };
    check(view.rows == expected.states.size(), "private row count");
    compare(expected.offsets, view.offsets);
    for (size_t row = 0; row < expected.states.size(); ++row) {
        if (expected.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto begin = expected.offsets[row], end = expected.offsets[row + 1];
        std::vector<uint8_t> actual_bytes(size_t(end - begin));
        cc::download(c, actual_bytes.data(), view.payload + begin, actual_bytes.size());
        cc::synchronize(c);
        check(std::equal(actual_bytes.begin(), actual_bytes.end(), expected.payload.begin() + begin),
              "exact present-row payload");
    }
    compare(expected.states, view.states);
    compare(expected.dimensions, view.dimensions);
    compare(expected.families, view.families);
    compare(expected.exceptions, view.nan_points);
}
Column column(const std::vector<Row>& rows) {
    Column result;
    for (const auto& row : rows) result.append(row);
    return result;
}
void public_closure(Fixture& f, bool states) {
    bool accepted = false, rejected = false;
    for (const auto& record : constructor_records) {
        if (!record.input_wkb) continue;
        const auto tree = wire::decode(record.input_wkb);
        if (tree->family != 3) continue;
        (record.ewkb ? accepted : rejected) = true;
        auto packed = pack(f, column({model(record.input_wkb)}));
        cc::Buffer output(f.context, 2);
        auto in = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
        in.kind = states ? CUGEO_GEOMETRY_CUDA_ANY : CUGEO_GEOMETRY_CUDA_REGION; in.flags = CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;
        in.rows = 1; in.payload = packed.view.payload; in.payload_bytes = packed.view.payload_bytes;
        in.offsets = reinterpret_cast<const int32_t*>(packed.view.offsets);
        in.offsets_bytes = packed.view.offsets_bytes; in.identity = identity(0);
        in.cuda_context = f.context->context; in.producer_stream = static_cast<CUstream>(f.context->stream);
        in.device_ordinal = f.context->options.device_ordinal;
        in.row_status = cc::at<uint8_t>(output, 0); in.row_status_bytes = 1;
        auto report = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_decode_report>(); in.report = &report;
        auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_states_desc>();
        out.row_states = cc::at<uint8_t>(output, 1); out.row_states_bytes = 1;
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry* raw = nullptr;
        const auto status = states ? cugeo_geometry_cuda_geometry_wkb_states_device(f.handle.get(), &in, &out, nullptr, &diagnostic)
                                   : cugeo_geometry_cuda_geometry_decode_wkb_device(f.handle.get(), &in, &raw, nullptr, &diagnostic);
        cugeo::geometry::cuda::geometry geometry(raw);
        bool finite = true;
        for (const auto& ring : tree->rings) for (const auto& point : ring) for (unsigned axis = 0; axis < 2; ++axis)
            finite &= (point[axis] & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
        const uint8_t expected = !record.ewkb ? CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED
            : !states && !finite ? CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE
            : packed.view.payload_bytes && bytes(record.input_wkb)[0] ? CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN : CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN;
        uint8_t actual = 255; cc::download(f.context, &actual, in.row_status, 1); cc::synchronize(f.context);
        check(status == (expected < CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) &&
              actual == expected && report.row_statuses_final == 1,
              std::string(states ? "state closure " : "decode closure ") + record.name + " typed outcome");
        check(states || bool(geometry) == (status == CUGEO_GEOMETRY_CUDA_SUCCESS), "decode closure output publication");
        if (states && record.ewkb) {
            const auto expected = column({model(record.input_wkb)});
            auto adopted = create(f, expected, 0);
            verify(*adopted, expected);
        }
    }
    check(accepted && rejected, "independent closure controls include accepted and rejected inputs");
}
void oracle(const Corpus& inputs) {
    Fixture f;
    public_closure(f, true);
    for (const auto& entry : inputs) {
        const auto data = column(entry.second);
        auto geometry = create(f, data, entry.first);
        verify(*geometry, data);
        check(geometry->native().identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
              "structural validation preserves assurance");
    }
    Row opaque = model(nullptr);
    opaque.payload = {255, 0, 17, 42, 0};
    auto data = column({opaque, model(nullptr)});
    auto geometry = create(f, data, 3857);
    verify(*geometry, data);
    geometry.reset();
    auto empty = create(f, Column{}, 0);
    verify(*empty, Column{});
    const auto finite = column({model("0101000000000000000000f03f0000000000000040")});
    for (auto assurance : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID}) {
        auto p = pack(f, finite);
        auto id = identity(0, assurance);
        id.assurance_hi = id.hi;
        id.assurance_lo = id.lo;
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        auto declared = Geometry::create(f.handle.get(), std::move(p.storage), p.view, id,
                                         static_cast<CUstream>(f.context->stream), stats);
        check(!p.storage && declared->native().identity.assurance == assurance,
              "successful adoption preserves caller assurance");
        verify(*declared, finite);
    }
    std::string deep;
    for (unsigned i = 0; i < 4096; ++i) deep += "010700000001000000";
    deep += "0101000000000000000000f03f0000000000000040";
    const auto nested = column({model(deep.c_str())});
    auto nested_geometry = create(f, nested, 0);
    verify(*nested_geometry, nested);
}
struct Selection {
    cc::Buffer storage;
    cugeo_geometry_cuda_cuda_geometry_gather_desc view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    Selection(Fixture& f, const std::vector<uint64_t>& rows, const std::vector<uint32_t>& sources, int32_t srid)
        : storage(f.context, rows.size() * 8 + sources.size() * 4) {
        cc::Scope scope(f.context);
        view.count = rows.size();
        view.rows_bytes = rows.size() * 8;
        view.rows = static_cast<const uint64_t*>(storage.address);
        view.source_of = sources.empty() ? nullptr : reinterpret_cast<const uint32_t*>(view.rows + rows.size());
        view.source_of_bytes = sources.size() * 4;
        cc::upload(f.context, const_cast<uint64_t*>(view.rows), rows.data(), view.rows_bytes);
        cc::upload(f.context, const_cast<uint32_t*>(view.source_of), sources.data(), view.source_of_bytes);
        cc::synchronize(f.context);
        view.identity = identity(srid);
        view.cuda_context = f.context->context;
        view.producer_stream = static_cast<CUstream>(f.context->stream);
        view.device_ordinal = f.context->options.device_ordinal;
    }
};
void gather(const Corpus& inputs) {
    Fixture f;
    public_closure(f, false);
    launch_probe::Scope probe;
    for (const auto& entry : inputs) {
        const auto& rows = entry.second;
        auto a = create(f, column(rows), entry.first);
        auto b = create(f, column({rows.back(), rows.front()}), entry.first);
        std::vector<uint64_t> selected;
        std::vector<uint32_t> source;
        Column expected;
        for (size_t i = rows.size(); i-- > 0;) {
            selected.push_back(i); source.push_back(0); expected.append(rows[i]);
            selected.push_back(1); source.push_back(1); expected.append(rows.front());
            selected.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW); source.push_back(0); expected.append(model(nullptr));
        }
        Selection selection(f, selected, source, entry.first);
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        auto output = Geometry::gather(f.handle.get(), {a.get(), b.get()}, selection.view, stats);
        verify(*output, expected);
        auto zero = selection.view;
        zero.count = zero.rows_bytes = zero.source_of_bytes = 0;
        zero.rows = nullptr;
        zero.source_of = nullptr;
        auto zero_output = Geometry::gather(f.handle.get(), {a.get(), b.get()}, zero, stats);
        verify(*zero_output, Column{});
        Selection nulls(f, {CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {0, 1}, entry.first);
        auto null_chunk = Geometry::gather(f.handle.get(), {a.get(), b.get()}, nulls.view, stats);
        verify(*null_chunk, column({model(nullptr), model(nullptr)}));
        check(output->native().identity.hi == 17 && output->native().identity.assurance_lo == 29 &&
              output->native().identity.srid == entry.first, "gather preserves requested identity");
        a.reset(); b.reset();
        verify(*output, expected);
        for (const std::vector<uint64_t> nulls : {std::vector<uint64_t>{},
                std::vector<uint64_t>{CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}}) {
            Selection only(f, nulls, {}, entry.first);
            auto reduced = Geometry::gather(f.handle.get(), {output.get()}, only.view, stats);
            Column wanted;
            for (auto unused : nulls) { (void)unused; wanted.append(model(nullptr)); }
            verify(*reduced, wanted);
        }
        for (bool bad_source : {false, true}) {
            Selection bad(f, {bad_source ? CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW : UINT64_MAX - 1},
                          {bad_source ? 2U : 0U}, entry.first);
            rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid gather index", [&] {
                Geometry::gather(f.handle.get(), {output.get()}, bad.view, stats);
            });
        }
        selection.view.identity.srid = entry.first + 1;
        rejects(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "gather SRID", [&] {
            Geometry::gather(f.handle.get(), {output.get()}, selection.view, stats);
        });
        selection.view.identity.srid = entry.first;
        selection.view.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        selection.view.identity.assurance_hi = selection.view.identity.hi;
        selection.view.identity.assurance_lo = selection.view.identity.lo;
        rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "gather assurance upgrade", [&] {
            Geometry::gather(f.handle.get(), {output.get()}, selection.view, stats);
        });
        Selection plain(f, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {}, entry.first);
        check(Geometry::gather(f.handle.get(), {output.get()}, plain.view, stats) != nullptr,
              "unflagged private gather control");
        using Desc = cugeo_geometry_cuda_cuda_geometry_gather_desc;
        struct Refused {
            std::string what; cugeo_geometry_cuda_status status; bool fault_result; std::function<void(Desc&)> edit;
        };
        std::vector<Refused> refused = {
            {"private gather region-layout flag", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true,
             [](Desc& d) { d.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT; }},
            {"private gather Point-layout flag", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true,
             [](Desc& d) { d.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT; }},
            {"private gather unknown flag", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true,
             [](Desc& d) { d.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT << 1; }},
            {"private gather reserved0", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true, [](Desc& d) { d.reserved0 = 1; }},
            {"private gather reserved1", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true, [](Desc& d) { d.reserved1 = 1; }},
            {"private gather short struct_size", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true,
             [](Desc& d) { d.struct_size = sizeof(Desc) - 8; }},
        };
        for (size_t word = 0; word < std::size(plain.view.reserved); ++word)
            refused.push_back({"private gather reserved[" + std::to_string(word) + "]",
                               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, true, [word](Desc& d) { d.reserved[word] = 1; }});
        const std::vector<const Geometry*> sources{output.get()};
        auto refuses = [&](cugeo_geometry_cuda_status status, const std::string& what, const Desc& desc, bool fault_result) {
            std::unique_ptr<Geometry> unpublished;
            const auto retains = order_probe::retains.load();
            rejects(status, what.c_str(), [&] {
                order_probe::Armed armed(fault_result ? sizeof(Geometry) : 0);
                unpublished = Geometry::gather(f.handle.get(), sources, desc, stats);
            });
            check(!unpublished, what + " publishes no output");
            check(order_probe::retains.load() == retains, what + " retains no context before refusing");
        };
        {
            const auto retains = order_probe::retains.load();
            check(Geometry::gather(f.handle.get(), sources, plain.view, stats) != nullptr &&
                      order_probe::retains.load() > retains,
                  "retain probe observes a private gather owner");
        }
        for (const auto& refusal : refused) {
            auto edited = plain.view;
            refusal.edit(edited);
            refuses(refusal.status, refusal.what, edited, refusal.fault_result);
        }
        struct Wide { Desc desc; uint64_t extension; } wide{plain.view, 0};
        static_assert(sizeof(Wide) == sizeof(Desc) + sizeof(uint64_t), "extension follows the descriptor");
        wide.desc.struct_size = sizeof(Wide);
        check(Geometry::gather(f.handle.get(), {output.get()}, wide.desc, stats) != nullptr,
              "zeroed-extension private gather control");
        wide.extension = 1;
        refuses(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "private gather nonzero extension byte", wide.desc, true);
        selection.view.identity = identity(entry.first);
        --selection.view.rows_bytes;
        rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "selection named extent", [&] {
            Geometry::gather(f.handle.get(), {output.get()}, selection.view, stats);
        });
    }
    const wire::Point bits{0xfff8000000000123ULL, 0x7ff0000000000001ULL,
                           0x7ff0000000000000ULL, 0x8000000000000000ULL};
    wire::Tree many{4, 3, 4326, {}, {}};
    for (unsigned i = 0; i < 2053; ++i) many.members.push_back({1, 3, 3857, {{bits}}, {}});
    const auto encoded = wire::encode(many, false, false);
    auto producer = model(encoded.c_str());
    // NONEMPTY is the producer's logical assertion; the reader only locates
    // its Point headers. The NaN payload cannot establish that assertion.
    wire::visit(*wire::decode(encoded.c_str()), [&](const Path&, const wire::Tree& node) {
        if (node.family == 1) producer.exceptions.push_back(node.header_offset);
    });
    producer.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    producer.summary.vertices = producer.exceptions.size();
    producer.summary.empty_parts = 0;
    auto source = create(f, column({producer}), 4326);
    Selection selection(f, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0}, {}, 4326);
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto copied = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
    verify(*copied, column({producer, model(nullptr), producer}));
    uint64_t sparse_lanes = 0;
    for (const auto& entry : launch_probe::kernels) {
        sparse_lanes = std::max(sparse_lanes, uint64_t(entry.second.grid) * 256);
        if (entry.second.grid) std::cout << "observed residency=" << entry.second.resident
                                        << " grid=" << entry.second.grid << '\n';
        check(!entry.second.grid || entry.second.grid <= unsigned(entry.second.resident),
              "private grid fits measured resident capacity");
    }
    check(sparse_lanes && producer.exceptions.size() > sparse_lanes, "sparse claims exceed resident lanes");
    auto bad_tail = column({producer});
    bad_tail.exceptions.push_back(bad_tail.payload.size());
    rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "malformed final sparse claim beyond resident lanes", [&] {
        create(f, bad_tail, 4326);
    });
    producer.exceptions.erase(producer.exceptions.begin());
    --producer.summary.vertices;
    ++producer.summary.empty_parts;
    auto alternative = create(f, column({producer}), 4326);
    verify(*alternative, column({producer}));
    auto opaque = model(nullptr);
    opaque.payload = {255, 0, 42, 17};
    auto null_source = create(f, column({opaque}), 3857);
    Selection null_selection(f, {0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0}, {}, 3857);
    auto null_output = Geometry::gather(f.handle.get(), {null_source.get()}, null_selection.view, stats);
    verify(*null_output, column({model(nullptr), model(nullptr), model(nullptr)}));
    auto hidden = pack(f, column({opaque, producer}), true);
    auto uninitialized_null = Geometry::create(f.handle.get(), std::move(hidden.storage), hidden.view,
        identity(4326), static_cast<CUstream>(f.context->stream), stats);
    Selection mixed(f, {0, 1, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 1, 0}, {}, 4326);
    auto defined = Geometry::gather(f.handle.get(), {uninitialized_null.get()}, mixed.view, stats);
    verify(*defined, column({model(nullptr), producer, model(nullptr), producer, model(nullptr)}));
    const auto& tail = inputs.at(0).front();
    const auto null = model(nullptr);
    auto bulk_source = create(f, column({opaque, tail}), 0);
    std::vector<uint64_t> bulk_rows((1U << 20) + 37, 0);
    bulk_rows.front() = CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW;
    bulk_rows[bulk_rows.size() - 2] = bulk_rows.back() = 1;
    Column bulk_expected;
    for (auto row : bulk_rows) bulk_expected.append(row == 1 ? tail : null);
    Selection bulk_selection(f, bulk_rows, {}, 0);
    launch_probe::reset();
    auto bulk = Geometry::gather(f.handle.get(), {bulk_source.get()}, bulk_selection.view, stats);
    verify(*bulk, bulk_expected);
    auto single_sm = launch_probe::kernels;
    for (auto it = single_sm.begin(); it != single_sm.end();)
        if (!it->second.grid) it = single_sm.erase(it); else ++it;
    check(!single_sm.empty() && launch_probe::queries, "private launches reached residency queries");
    for (const auto& entry : single_sm) {
        check(entry.second.grid == unsigned(entry.second.resident), "large work saturates one SM residency");
        check(bulk_rows.size() > uint64_t(entry.second.grid) * 256, "row tail exceeds resident lanes");
    }
    launch_probe::sms = 2;
    launch_probe::reset();
    auto wider = Geometry::gather(f.handle.get(), {bulk_source.get()}, bulk_selection.view, stats);
    verify(*wider, bulk_expected);
    for (const auto& entry : single_sm)
        check(launch_probe::kernels.at(entry.first).grid == entry.second.grid * 2,
              "private grids follow changed SM capacity");
    launch_probe::sms = -1;
    launch_probe::reset();
    auto actual_device = Geometry::gather(f.handle.get(), {bulk_source.get()}, bulk_selection.view, stats);
    verify(*actual_device, bulk_expected);
    for (const auto& entry : single_sm) {
        const auto grid = launch_probe::kernels.at(entry.first).grid;
        check(grid && bulk_rows.size() > uint64_t(grid) * 256,
              "row oracle exceeds actual device resident lanes");
        std::cout << "actual device private grid=" << grid << " lanes=" << uint64_t(grid) * 256 << '\n';
    }
    launch_probe::reset();
    auto empty_selection = bulk_selection.view;
    empty_selection.count = empty_selection.rows_bytes = 0;
    empty_selection.rows = nullptr;
    auto empty = Geometry::gather(f.handle.get(), {bulk_source.get()}, empty_selection, stats);
    verify(*empty, Column{});
    for (const auto& entry : single_sm)
        check(launch_probe::kernels.at(entry.first).grid == 1,
              "zero work and offset/count sentinels launch one block");
    auto packed = pack(f, column({tail}));
    std::unique_ptr<Geometry> unpublished;
    launch_probe::fail = true;
    const auto before_query = launch_probe::queries;
    rejects(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "adoption hardware-query error", [&] {
        unpublished = Geometry::create(f.handle.get(), std::move(packed.storage), packed.view,
            identity(0), static_cast<CUstream>(f.context->stream), stats);
    });
    check(!unpublished && packed.storage && launch_probe::queries > before_query,
          "failed hardware query preserves input owner and publishes nothing");
    rejects(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "gather hardware-query error", [&] {
        unpublished = Geometry::gather(f.handle.get(), {bulk_source.get()}, bulk_selection.view, stats);
    });
    check(!unpublished, "failed gather hardware query publishes nothing");
    launch_probe::fail = false;
    auto retry = Geometry::create(f.handle.get(), std::move(packed.storage), packed.view,
        identity(0), static_cast<CUstream>(f.context->stream), stats);
    verify(*retry, column({tail}));
    std::cout << "residency private kernels=" << single_sm.size() << " sparse-lanes=" << sparse_lanes
              << " claims=" << bad_tail.exceptions.size() << " row-tail=" << bulk_rows.size() << '\n';
    std::cout << "bulk private gather rows=" << bulk_rows.size() << " PASS\n";
}
void malformed(const Corpus& inputs) {
    Fixture f;
    const auto base = column(inputs.at(0));
    auto reject = [&](const Column& data, const char* what) {
        rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what, [&] { create(f, data, 0); });
    };
    for (const auto& record : constructor_records) {
        if (!record.input_wkb || record.ewkb) continue;
        check(!record.ewkb && std::string(record.sqlstate) == "XX000",
              "independent invalid WKB input");
        reject(column({model(record.input_wkb)}), record.name);
    }
    for (unsigned mode = 0; mode < 18; ++mode) {
        auto bad = base;
        switch (mode) {
        case 0: bad.offsets[0] = 1; break;
        case 1: --bad.offsets.back(); break;
        case 2: bad.offsets[1] = -1; break;
        case 3: bad.offsets[2] = bad.offsets[1] - 1; break;
        case 4: bad.offsets[1] = int64_t(bad.payload.size() + 1); break;
        case 5: bad.payload[0] = 2; break;
        case 6: bad.payload[1] = 8; break;
        case 7: bad.states[0] = 3; break;
        case 8: bad.states[0] = CUGEO_GEOMETRY_CUDA_EMPTY; break;
        case 9: bad.families[0] = 7; break;
        case 10: bad.dimensions[0] = CUGEO_GEOMETRY_CUDA_XYZ; break;
        case 11: bad.exceptions.insert(bad.exceptions.begin(), bad.exceptions[0]); break;
        case 12: std::swap(bad.exceptions[0], bad.exceptions[1]); break;
        case 13: ++bad.exceptions[0]; break;
        case 14: bad.exceptions.push_back(bad.payload.size()); break;
        case 15: bad.exceptions[0] = uint64_t(bad.offsets[1]); break;
        case 16: bad.states[0] = CUGEO_GEOMETRY_CUDA_NULL; bad.families[0] = 0; break;
        case 17: bad.payload.erase(bad.payload.begin() + bad.offsets[1] - 1);
                 for (size_t i = 1; i < bad.offsets.size(); ++i) --bad.offsets[i]; break;
        }
        reject(bad, ("malformed column " + std::to_string(mode)).c_str());
    }
    auto null = column({model(nullptr)});
    null.families[0] = 1; reject(null, "NULL family");
    null.families[0] = 0; null.dimensions[0] = CUGEO_GEOMETRY_CUDA_XYZ; reject(null, "NULL axes");
    for (const char* hex : {"0102000000ffffffff", "0103000000ffffffff",
                            "0107000000ffffffff"}) {
        Column bad;
        Row row;
        row.payload = bytes(hex);
        row.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        row.family = row.payload[1];
        bad.append(row);
        reject(bad, "declared count exceeds record bounds");
    }
    auto finite = model("0101000000000000000000f03f0000000000000040");
    finite.exceptions = {0};
    reject(column({finite}), "exception at finite Point");
    auto nonpoint = model("0107000000010000000101000000000000000000f03f0000000000000040");
    nonpoint.exceptions = {0};
    reject(column({nonpoint}), "exception at container header");
    auto opaque = model(nullptr);
    opaque.payload = bytes("0101000000000000000000f87f000000000000f87f");
    opaque.exceptions = {0};
    reject(column({opaque}), "exception in opaque NULL payload");
    opaque.exceptions.clear();
    auto unassigned = column({opaque});
    unassigned.offsets.back() = 0;
    reject(unassigned, "unassigned trailing payload");
    unassigned = column({opaque});
    unassigned.offsets.front() = 1;
    reject(unassigned, "unassigned leading payload");
    for (unsigned mode = 0; mode < 10; ++mode) {
        auto p = pack(f, base);
        if (mode == 0) --p.view.offsets_bytes;
        if (mode == 1) --p.view.states_bytes;
        if (mode == 2) --p.view.nan_points_bytes;
        if (mode == 3) p.view.offsets = reinterpret_cast<const int64_t*>(p.view.payload + 1);
        if (mode == 4) p.view.families = reinterpret_cast<const uint8_t*>(p.storage->address) + p.storage->logical_bytes;
        if (mode == 5) --p.view.dimensions_bytes;
        if (mode == 6) --p.view.families_bytes;
        if (mode == 7) ++p.view.payload_bytes;
        if (mode == 8) p.view.nan_points = nullptr;
        if (mode == 9) p.view.offsets = nullptr;
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        rejects(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "named extent/owned span", [&] {
            Geometry::create(f.handle.get(), std::move(p.storage), p.view, identity(0),
                             static_cast<CUstream>(f.context->stream), stats);
        });
        check(bool(p.storage), "descriptor rejection preserves SDK input owner");
    }
    const auto srid = column(inputs.at(4326));
    rejects(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "explicit root SRID", [&] { create(f, srid, 3857); });
    auto inherited = create(f, base, 3857);
    verify(*inherited, base);
    auto changed = wire::decode("0104000000010000000101000000000000000000f03f0000000000000040");
    changed->srid = 4326; changed->members[0].srid = 3857;
    const auto nested_wire = wire::encode(*changed, false, false);
    const auto nested = column({model(nested_wire.c_str())});
    auto nested_geometry = create(f, nested, 4326);
    verify(*nested_geometry, nested);
    auto absent_root = nested_wire;
    absent_root.replace(2, 8, "00000004");
    absent_root.erase(10, 8);
    const auto inherited_members = column({model(absent_root.c_str())});
    auto inherited_geometry = create(f, inherited_members, 4326);
    verify(*inherited_geometry, inherited_members);
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto p = pack(f, base);
    p.view.states_bytes = base.states.size();
    {
        cc::Scope scope(f.context);
        const uint8_t bad_state = CUGEO_GEOMETRY_CUDA_EMPTY;
        cc::upload(f.context, const_cast<uint8_t*>(p.view.states), &bad_state, 1);
        cc::synchronize(f.context);
        rejects(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "impossible internal output", [&] {
            cc::validate_wkb(f.context, *p.storage, p.view, 0, &stats, true);
        });
        --p.view.offsets_bytes;
        rejects(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "impossible internal named extent", [&] {
            cc::validate_wkb(f.context, *p.storage, p.view, 0, &stats, true);
        });
    }
}
void ownership(const Corpus& inputs) {
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    const auto data = column(inputs.at(0));
    std::unique_ptr<Geometry> retained;
    {
        Fixture f(options);
        auto source = create(f, data, 0);
        Selection selection(f, {0, 0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW}, {}, 0);
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        const auto before = allocator.live.load();
        allocator.budget = before;
        rejects(CUGEO_GEOMETRY_CUDA_CAPACITY, "allocator exhaustion", [&] {
            Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
        });
        check(allocator.live == before && allocator.refusals > 0, "capacity rollback");
        allocator.budget = UINT64_MAX;
        const auto request_start = allocator.requested().size();
        retained = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
        const auto requests = allocator.requested().size() - request_start;
        check(requests > 0, "allocator controls reached");
        for (size_t request = 0; request < requests; ++request) {
            const auto baseline = allocator.live.load();
            allocator.refuse_request = allocator.requested().size() + request;
            rejects(CUGEO_GEOMETRY_CUDA_CAPACITY, "private gather allocation failure", [&] {
                Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
            });
            allocator.refuse_request = UINT64_MAX;
            check(allocator.live == baseline, "allocation failure restores live accounting");
            auto retry = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
            verify(*retry, column({inputs.at(0)[0], inputs.at(0)[0], model(nullptr)}));
        }
        Fixture other;
        rejects(CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "source context owner", [&] {
            Geometry::gather(other.handle.get(), {source.get()}, selection.view, stats);
        });
        cudaStream_t producer = nullptr;
        {
            cc::Scope scope(f.context);
            check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking) == cudaSuccess,
                  "create producer stream");
        }
        std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
            stream_owner(producer, cudaStreamDestroy);
        cugeo::geometry::cuda::test_support::StreamGate gate(producer);
        check(gate.wait_entered(), "producer gate entered");
        std::array<uint64_t, 3> late_rows{1, 1, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW};
        cc::driver(cuMemHostRegister(late_rows.data(), sizeof(late_rows), 0));
        std::unique_ptr<void, decltype(&cuMemHostUnregister)> pinned(late_rows.data(), cuMemHostUnregister);
        cc::driver(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(selection.view.rows),
                                   late_rows.data(), sizeof(late_rows), reinterpret_cast<CUstream>(producer)));
        selection.view.producer_stream = reinterpret_cast<CUstream>(producer);
        std::atomic<bool> done{false};
        std::unique_ptr<Geometry> gated;
        std::exception_ptr error;
        std::thread worker([&] {
            try { gated = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats); }
            catch (...) { error = std::current_exception(); }
            done.store(true, std::memory_order_release);
        });
        struct Join {
            cugeo::geometry::cuda::test_support::StreamGate& gate;
            std::thread& worker;
            ~Join() { gate.open(); if (worker.joinable()) worker.join(); }
        } join{gate, worker};
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const bool blocked = !done.load(std::memory_order_acquire) && gate.held();
        gate.open(); worker.join();
        if (error) std::rethrow_exception(error);
        check(blocked && !gate.expired(), "producer completion gates private gather");
        const auto expected = column({inputs.at(0)[0], inputs.at(0)[0], model(nullptr)});
        verify(*gated, column({inputs.at(0)[1], inputs.at(0)[1], model(nullptr)}));
        cc::driver(cuMemHostUnregister(pinned.release()));
        auto input = pack(f, column({model("0101000000000000000000f03f0000000000000040")}));
        auto changed = column({model("010100000000000000000008400000000000001040")});
        cugeo::geometry::cuda::test_support::StreamGate adoption_gate(producer);
        check(adoption_gate.wait_entered(), "adoption producer gate entered");
        cc::driver(cuMemHostRegister(changed.payload.data(), changed.payload.size(), 0));
        std::unique_ptr<void, decltype(&cuMemHostUnregister)> payload_pin(changed.payload.data(), cuMemHostUnregister);
        cc::driver(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(input.view.payload), changed.payload.data(),
                                   changed.payload.size(), reinterpret_cast<CUstream>(producer)));
        done = false;
        std::unique_ptr<Geometry> adopted;
        std::thread adopter([&] {
            try {
                auto adoption_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                adopted = Geometry::create(f.handle.get(), std::move(input.storage), input.view, identity(0),
                                            reinterpret_cast<CUstream>(producer), adoption_stats);
            } catch (...) { error = std::current_exception(); }
            done.store(true, std::memory_order_release);
        });
        Join adoption_join{adoption_gate, adopter};
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const bool adoption_blocked = !done.load(std::memory_order_acquire) && adoption_gate.held();
        adoption_gate.open(); adopter.join();
        if (error) std::rethrow_exception(error);
        check(adoption_blocked && !adoption_gate.expired() && !input.storage,
              "adoption waits for actual producer bytes before transfer");
        verify(*adopted, changed);
        cc::driver(cuMemHostUnregister(payload_pin.release()));
        {
            cc::Scope scope(f.context);
            check(cudaStreamDestroy(stream_owner.release()) == cudaSuccess, "destroy producer stream");
        }
        selection.view.producer_stream = static_cast<CUstream>(f.context->stream);
        const auto before_failure = allocator.live.load();
        struct Fault {
            ~Fault() { cugeo_geometry_cuda_test_fence_release(); cugeo_geometry_cuda_test_fence_arm(0, nullptr); }
        } fault;
        cugeo_geometry_cuda_test_fence_arm(6, f.context->stream);
        done = false;
        cugeo_geometry_cuda_status failed = CUGEO_GEOMETRY_CUDA_SUCCESS;
        std::unique_ptr<Geometry> unpublished;
        std::thread failing([&] {
            try { unpublished = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats); }
            catch (const cc::Failure& failure) { failed = failure.status; }
            catch (...) { error = std::current_exception(); }
            done.store(true, std::memory_order_release);
        });
        struct FaultJoin {
            std::thread& worker;
            ~FaultJoin() { cugeo_geometry_cuda_test_fence_release(); if (worker.joinable()) worker.join(); }
        } fault_join{failing};
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((!cugeo_geometry_cuda_test_fence_info(0) || !cugeo_geometry_cuda_test_fence_info(1) ||
                !cugeo_geometry_cuda_test_fence_info(native_fence::retiring)) &&
               !done.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < until)
            std::this_thread::yield();
        const bool retiring = cugeo_geometry_cuda_test_fence_info(0) && cugeo_geometry_cuda_test_fence_info(1) &&
                              cugeo_geometry_cuda_test_fence_info(native_fence::retiring) && !done.load();
        const bool early_free = cugeo_geometry_cuda_test_fence_info(3);
        cugeo_geometry_cuda_test_fence_release(); failing.join();
        if (error) std::rethrow_exception(error);
        check(retiring && !early_free && !cugeo_geometry_cuda_test_fence_info(4), "failed private output retires pending work");
        check(!unpublished && failed == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && allocator.live == before_failure,
              "failed retirement publishes no output and restores allocation accounting");
        cugeo_geometry_cuda_test_fence_arm(0, nullptr);
        auto retry = Geometry::gather(f.handle.get(), {source.get()}, selection.view, stats);
        verify(*retry, column({inputs.at(0)[1], inputs.at(0)[1], model(nullptr)}));
        source.reset();
        f.handle.reset();
        verify(*retained, expected);
        check(allocator.releases == 0, "private output retains context allocator owner");
    }
    check(allocator.releases == 0 && allocator.live > 0, "output outlives source and public context");
    verify(*retained, column({inputs.at(0)[0], inputs.at(0)[0], model(nullptr)}));
    retained.reset();
    check(allocator.live == 0 && allocator.outstanding() == 0 && allocator.releases == 1,
          "last private output releases buffers and context exactly once");
}
struct Publication {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_export_info>();
    cugeo_geometry_cuda_stats stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    ~Publication() {
        if (schema.release) schema.release(&schema);
        if (array.array.release) array.array.release(&array.array);
    }
    cugeo_geometry_cuda_status run(const Geometry& g,uint64_t first,uint64_t count,CUstream producer=nullptr) {
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        if (!producer) producer=static_cast<CUstream>(static_cast<cc::Context*>(g.owner()->state)->stream);
        namespace support = cugeo::geometry::cuda::test_support;
        struct ImageScope {
            const void* previous=support::sdk_image_anchor.exchange(reinterpret_cast<const void*>(&cugeo_geometry_cuda_cpp_wkb_prepare));
            ~ImageScope(){support::sdk_image_anchor=previous;}
        } image;
        check(support::called_from_sdk(reinterpret_cast<const void*>(&cugeo_geometry_cuda_rt_runtime_copy)),
              "publication recorder binds the linked SDK runtime image");
        check(::dlsym(RTLD_DEFAULT,"cudaMemcpyAsync")==reinterpret_cast<void*>(static_cast<cudaError_t (*)(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t)>(&cudaMemcpyAsync)) &&
              ::dlsym(RTLD_DEFAULT,"cudaMemcpy2DAsync")==reinterpret_cast<void*>(&cudaMemcpy2DAsync) &&
              ::dlsym(RTLD_DEFAULT,"cuMemcpyDtoHAsync_v2")==reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2),
              "publication recorder entries bind before the runtime/driver");
        const auto before=support::device_to_host_copies();
        const auto status=g.export_arrow(producer,first,count,&schema,&array,&info,&stats,&d);
        const auto observed=support::device_to_host_copies()-before;
        if (!status) {
            // makevalid.md: one read per publication, the complete certificate
            // unless the storage holds Point records alone.
            const bool points=!(g.native().wkb->summary.root_facts&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT));
            check(observed.copies==1 && (points || observed.bytes==sizeof(cugeo_geometry_cuda_cpp_wkb_evidence)),
                  "publication independently observes one complete evidence D2H");
            std::cout<<"publication observed D2H="<<observed.copies<<" bytes="<<observed.bytes
                     <<" rows="<<count<<" srid="<<g.native().identity.srid<<'\n';
        }
        if (status) std::cerr<<"publication status="<<status<<": "<<d.message<<'\n';
        return status;
    }
};
// `big`: the publication was requested XDR (CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN).
void verify_publication(const Publication& p,const Column& expected,int32_t srid,bool schema_live=true,bool big=false) {
    const auto& a=p.array.array;
    check((!schema_live || (p.schema.release && std::string(p.schema.format)=="Z" &&
          p.schema.flags==ARROW_FLAG_NULLABLE)) && a.release && a.n_buffers==3 && !a.n_children &&
          a.length==int64_t(expected.states.size()) && !a.offset && !p.array.sync_event &&
          p.array.device_type==ARROW_DEVICE_CUDA,"blocking nullable large_binary envelope");
    if (schema_live) check(srid ? !p.schema.metadata : p.schema.metadata!=nullptr,"ISO extension/EWKB metadata");
    if (schema_live && !srid) {
        const char* m=p.schema.metadata;
        auto word=[&] { int32_t v=0;std::memcpy(&v,m,4);m+=4;return v; };
        auto text=[&] { const auto n=word();std::string v(m,size_t(n));m+=n;return v; };
        check(word()==2 && text()=="ARROW:extension:name" && text()=="geoarrow.wkb" &&
              text()=="ARROW:extension:metadata" && text()=="{}","existing ISO extension metadata");
    }
    const auto expected_nulls=std::count(expected.states.begin(),expected.states.end(),CUGEO_GEOMETRY_CUDA_NULL);
    check(bool(a.buffers[0])==(expected_nulls!=0),"validity bitmap presence matches expected NULL rows");
    cudaStream_t consumer=nullptr;
    check(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking)==cudaSuccess,"verification consumer stream");
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>,decltype(&cudaStreamDestroy)> stream(consumer,cudaStreamDestroy);
    auto download=[&](void* host,const void* device,size_t bytes) {
        if (!bytes) return;
        check(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,consumer)==cudaSuccess &&
              cudaStreamSynchronize(consumer)==cudaSuccess,"consumer copy completes before release");
    };
    std::vector<int64_t> offsets(expected.states.size()+1);
    download(offsets.data(),a.buffers[1],offsets.size()*8);
    check(offsets.front()==0 && offsets.back()==int64_t(p.info.payload_bytes),"exact payload extent");
    std::vector<uint8_t> payload(size_t(offsets.back()));
    download(payload.data(),a.buffers[2],payload.size());
    std::vector<uint8_t> validity((expected.states.size()+7)/8);
    if (a.buffers[0] && !validity.empty())
        download(validity.data(),a.buffers[0],validity.size());
    uint64_t nulls=0,empties=0;uint32_t mask=0;
    for (size_t row=0;row<expected.states.size();++row) {
        const bool present=expected.states[row]!=CUGEO_GEOMETRY_CUDA_NULL;
        const bool actual_present=!a.buffers[0] || bool(validity[row/8]&(1u<<(row%8)));
        check(actual_present==present,"row validity");
        check(offsets[row]>=0 && offsets[row+1]>=offsets[row],"monotone Int64 offsets");
        if (!present) { ++nulls;check(offsets[row]==offsets[row+1],"NULL has no wire payload");continue; }
        empties+=expected.states[row]==CUGEO_GEOMETRY_CUDA_EMPTY;
        mask|=1u<<((expected.families[row]-1)*4+expected.dimensions[row]);
        const auto begin=expected.offsets[row],end=expected.offsets[row+1];
        wire::Reader input;input.data.assign(expected.payload.begin()+begin,expected.payload.begin()+end);
        auto wanted=input.geometry();
        auto label=[&](auto&& self,wire::Tree& t)->void { t.srid=uint32_t(srid);for(auto& child:t.members)self(self,child); };
        label(label,wanted);
        if (!srid) wire::drop_empty_members(wanted,[&](uint64_t header) {
            return std::binary_search(expected.exceptions.begin(),expected.exceptions.end(),uint64_t(begin)+header);
        });
        wire::Reader output;output.data.assign(payload.begin()+offsets[row],payload.begin()+offsets[row+1]);
        const auto actual=output.geometry();
        check(output.pos==output.data.size() && wire::equal(actual,wanted),"full mixed record, bits, nesting and order");
        wire::visit(actual,[&](const Path& path,const wire::Tree& node) {
            const auto at=node.header_offset;
            uint32_t code=node.family+(srid ? ((node.axes&1 ? 0x80000000u:0)|(node.axes&2 ? 0x40000000u:0))
                                            : 1000*node.axes);
            if (path.empty() && srid) code|=0x20000000u;
            uint32_t encoded=0;
            for (unsigned k=0;k<4;++k) encoded|=uint32_t(output.data[at+1+k])<<(8*(big ? 3-k : k));
            check(output.data[at]==(big ? 0 : 1) && encoded==code,"requested byte order of dimensional/root-SRID headers");
        });
    }
    check(a.null_count==int64_t(nulls) && p.info.null_count==nulls && p.info.empty_count==empties &&
          p.info.type_mask==mask && p.info.rows==expected.states.size(),"complete publication facts");
}
Row giant_line() {
    Row row;const uint32_t count=(uint32_t(1)<<20)+37,type=2002;
    row.state=CUGEO_GEOMETRY_CUDA_NONEMPTY;row.family=2;row.dimensions=CUGEO_GEOMETRY_CUDA_XYM;
    row.payload.resize(9+uint64_t(count)*24);row.payload[0]=1;
    std::memcpy(row.payload.data()+1,&type,4);std::memcpy(row.payload.data()+5,&count,4);
    const uint64_t bits[]={0x7ff0000000000000ULL,0x8000000000000000ULL,0x7ff8000000000042ULL};
    for (uint64_t i=0;i<count;++i) std::memcpy(row.payload.data()+9+i*24,bits,24);
    row.summary.parts=1;row.summary.vertices=count;row.summary.payload_bytes=row.payload.size();
    row.summary.fields=row.summary.max_fields=3;row.summary.root_facts=2;row.summary.axes_mask=4;
    return row;
}
Row wire_variant(const Row& row,bool iso,bool mixed) {
    if (row.state==CUGEO_GEOMETRY_CUDA_NULL) return row;
    wire::Reader reader;reader.data=row.payload;
    auto encoded=wire::encode(reader.geometry(),false,iso);
    const auto root=wire::decode(encoded.c_str());
    if (mixed && !root->members.empty()) {
        const auto& child=root->members.front();
        const auto before=wire::encode(child,false,iso),after=wire::encode(child,true,iso);
        check(encoded.substr(child.header_offset*2,before.size())==before,"independent child byte range");
        encoded.replace(child.header_offset*2,before.size(),after);
    }
    auto variant=row;variant.payload=bytes(encoded.c_str());variant.exceptions.clear();
    const auto tree=wire::decode(encoded.c_str());
    std::vector<Path> named;
    wire::Reader original;original.data=row.payload;
    wire::visit(original.geometry(),[&](const Path& path,const wire::Tree& node) {
        if(std::find(row.exceptions.begin(),row.exceptions.end(),node.header_offset)!=row.exceptions.end()) named.push_back(path);
    });
    wire::visit(*tree,[&](const Path& path,const wire::Tree& node) {
        if(std::find(named.begin(),named.end(),path)!=named.end()) variant.exceptions.push_back(node.header_offset);
    });
    variant.summary.payload_bytes=variant.payload.size();
    return variant;
}
void publication(const Corpus& inputs) {
    Fixture f;
    size_t rows=0;
    for (const auto& entry:inputs) {
        auto data=column(entry.second);
        auto source=create(f,data,entry.first);
        Publication out;check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,"publish captured column");
        verify_publication(out,data,entry.first);verify(*source,data);
        if (!data.states.empty()) {
            Publication slice;check(slice.run(*source,1,data.states.size()-1)==CUGEO_GEOMETRY_CUDA_SUCCESS,"publish range");
            verify_publication(slice,column({entry.second.begin()+1,entry.second.end()}),entry.first);
            Selection selection(f,{data.states.size()-1,CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,0,data.states.size()-1},{},entry.first);
            auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            auto gathered=Geometry::gather(f.handle.get(),{source.get()},selection.view,stats);
            const auto wanted=column({entry.second.back(),model(nullptr),entry.second.front(),entry.second.back()});
            verify(*gathered,wanted);
            source.reset();
            Publication selected;
            check(selected.run(*gathered,0,wanted.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,
                  "publish gathered selection after source release");
            verify_publication(selected,wanted,entry.first);
        }
        rows+=data.states.size();
    }
    for (const auto& entry:inputs) for (bool iso:{false,true}) for (bool mixed:{false,true}) {
        std::vector<Row> changed;
        for (const auto& row:entry.second) changed.push_back(wire_variant(row,iso,mixed));
        const auto data=column(changed);auto source=create(f,data,entry.first);Publication out;
        check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,"whole/mixed-endian ISO/EWKB source publication");
        verify_publication(out,data,entry.first);verify(*source,data);
    }
    // Point-only columns publish through the Point row writer.
    Corpus points;
    for (const auto& entry:inputs) for (const auto& row:entry.second)
        if (!(row.summary.root_facts&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))) points[entry.first].push_back(row);
    for (const char* hex:{"0101000000000000000000f03f0000000000000040",
                          "01e9030000000000000000f03f00000000000000400000000000000840",
                          "00000007d13ff000000000000040000000000000004008000000000000",
                          "0101000000000000000000f87f000000000000f87f",static_cast<const char*>(nullptr)})
        points[0].push_back(model(hex));
    for (const auto& entry:points) for (int variant=0;variant<3;++variant) {
        std::vector<Row> changed;
        for (const auto& row:entry.second) changed.push_back(variant ? wire_variant(row,variant==2,false) : row);
        const auto data=column(changed);auto source=create(f,data,entry.first);
        check(!(source->native().wkb->summary.root_facts&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)),"Point-only source");
        for (uint64_t first:{uint64_t{0},uint64_t{1}}) {
            Publication out;
            check(out.run(*source,first,data.states.size()-first)==CUGEO_GEOMETRY_CUDA_SUCCESS,"Point-only ISO/EWKB publication");
            verify_publication(out,column({changed.begin()+first,changed.end()}),entry.first);
        }
    }
    for (const auto& data:{Column{},column({model(nullptr),model(nullptr)})}) for (bool null_payload:{false,true}) {
        auto packed=pack(f,data);
        if (null_payload) packed.view.payload=nullptr;
        auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        auto source=Geometry::create(f.handle.get(),std::move(packed.storage),packed.view,identity(0),
                                    static_cast<CUstream>(f.context->stream),stats);
        Publication out;
        check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,"zero/all-NULL publication with optional zero-extent pointer");
        verify_publication(out,data,0);
    }
    { const auto data=column({giant_line()});auto source=create(f,data,0);Publication out;
      check(out.run(*source,0,1)==CUGEO_GEOMETRY_CUDA_SUCCESS,"one giant odd-packed XYM coordinate span");
      verify_publication(out,data,0);verify(*source,data); }
    Column bulk;
    const auto n=(size_t(1)<<20)+37;
    const auto tail=inputs.at(0).front();
    bulk.states.resize(n,CUGEO_GEOMETRY_CUDA_NULL);bulk.dimensions.resize(n,CUGEO_GEOMETRY_CUDA_XY);bulk.families.resize(n,0);
    bulk.states.back()=tail.state;bulk.dimensions.back()=tail.dimensions;bulk.families.back()=tail.family;
    bulk.payload=tail.payload;bulk.exceptions=tail.exceptions;
    bulk.offsets.resize(n+1,0);bulk.offsets.back()=int64_t(bulk.payload.size());
    auto bulk_source=create(f,bulk,0);Publication bulk_output;
    check(bulk_output.run(*bulk_source,0,n)==CUGEO_GEOMETRY_CUDA_SUCCESS,"batched row/bitmap/scan tail publication");
    verify_publication(bulk_output,bulk,0);
    std::string deep;
    for(unsigned i=0;i<4096;++i) deep+="010700000001000000";
    deep+="0101000000000000000000f03f0000000000000040";
    const auto nested=column({model(deep.c_str())});auto nested_source=create(f,nested,0);Publication nested_output;
    check(nested_output.run(*nested_source,0,1)==CUGEO_GEOMETRY_CUDA_SUCCESS,"collection headers beyond leaf-inventory bound");
    verify_publication(nested_output,nested,0);
    // Collections nested past the ISO collapse's open-collection frames: an
    // all-EMPTY chain, one inside a nonempty root, a nonempty chain whose
    // innermost collection opens with an EMPTY collection, and a staircase
    // whose every level opens and closes with EMPTY members.
    auto gc=[](unsigned n) { char word[9];std::snprintf(word,sizeof(word),"%02x000000",n);return "0107000000"+std::string(word); };
    const std::string empty_point="0101000000000000000000f87f000000000000f87f";
    const std::string point="0101000000000000000000f03f0000000000000040";
    std::string chain,inside,opening,stair,stair_end;
    for(unsigned i=0;i<20;++i) chain+=gc(1);
    chain+=empty_point;
    inside=gc(3)+point+chain+point;
    for(unsigned i=0;i<20;++i) opening+=gc(1);
    opening+=gc(2)+gc(1)+empty_point+point;
    for(unsigned i=0;i<20;++i) { stair+=gc(3)+gc(1)+empty_point;stair_end+=empty_point; }
    stair+=point+stair_end;
    const auto collapsing=column({model(chain.c_str()),model(inside.c_str()),model(opening.c_str()),model(stair.c_str())});
    auto collapsing_source=create(f,collapsing,0);Publication collapsing_output;
    check(collapsing_output.run(*collapsing_source,0,4)==CUGEO_GEOMETRY_CUDA_SUCCESS,"ISO collapse past its open-collection frames");
    verify_publication(collapsing_output,collapsing,0);
    auto data=column(inputs.at(0));auto source=create(f,data,0);
    {
        Publication rejected;auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        check(source->export_arrow(nullptr,0,0,&rejected.schema,&rejected.array,&rejected.info,&rejected.stats,&d)==
              CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected.schema.release && !rejected.array.array.release,
              "private publication requires an explicit nondefault producer stream");
    }
    for (const auto range:{std::pair<uint64_t,uint64_t>{data.states.size()+1,0},{1,UINT64_MAX}}) {
        Publication out;check(out.run(*source,range.first,range.second)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                              !out.schema.release && !out.array.array.release,"invalid range publishes nothing");
    }
    auto opaque=model(nullptr);opaque.payload={255,17,42,0};
    auto packed=pack(f,column({opaque,inputs.at(0).front()}),true);
    auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto uninitialized=Geometry::create(f.handle.get(),std::move(packed.storage),packed.view,identity(0),
                                        static_cast<CUstream>(f.context->stream),stats);
    Publication out;check(out.run(*uninitialized,0,2)==CUGEO_GEOMETRY_CUDA_SUCCESS,"opaque NULL publication");
    verify_publication(out,column({opaque,inputs.at(0).front()}),0);
    std::cout<<"publication captured rows="<<rows<<'\n';
}
void publication_ownership(const Corpus& inputs) {
    cugeo::geometry::cuda::test::HostAllocator allocator;const auto callbacks=allocator.callbacks();
    auto options=sample_options();options.device_allocator=&callbacks;
    Publication retained;
    auto data=column(inputs.at(0));data.append(giant_line());
    for (const auto& row:inputs.at(0)) data.append(wire_variant(row,true,true));
    {
        Fixture f(options);auto source=create(f,data,0);
        const auto baseline=allocator.live.load(),start=allocator.requested().size();
        { Publication out;check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,"allocator publication");
          out.array.array.release(&out.array.array);
          check(out.schema.release && std::string(out.schema.format)=="Z","schema survives independent array release"); }
        const auto requests=allocator.requested();
        check(requests.size()>start && allocator.live==baseline,"publication releases output and scratch");
        for (size_t i=start;i<requests.size();++i) {
            const bool optional=i+1==requests.size();
            allocator.refuse_request=allocator.requested().size()+i-start;
            {
                Publication out;
                const auto status=out.run(*source,0,data.states.size());
                if (optional) {
                    check(status==CUGEO_GEOMETRY_CUDA_SUCCESS,"optional copy workspace capacity selects certified generic execution");
                    verify_publication(out,data,0);
                } else check(status==CUGEO_GEOMETRY_CUDA_CAPACITY && !out.schema.release && !out.array.array.release,
                             "mandatory plan/output allocation failure publishes nothing");
            }
            allocator.refuse_request=UINT64_MAX;
            check(allocator.live==baseline,"allocation outcomes restore baseline");
        }
        allocator.refusal=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        allocator.refuse_request=allocator.requested().size()+requests.size()-start-1;
        { Publication out;check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR &&
            !out.schema.release && !out.array.array.release,"noncapacity copy workspace failure never falls back"); }
        allocator.refuse_request=UINT64_MAX;allocator.refusal=CUGEO_GEOMETRY_CUDA_CAPACITY;
        const auto charged=[](uint64_t n){return (n+255)/256*256;};
        allocator.budget=baseline+charged(requests[start])-1;
        { Publication out;check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_CAPACITY &&
            !out.schema.release && !out.array.array.release,"charged mandatory certificate scratch exhaustion"); }
        check(allocator.live==baseline,"scratch budget failure cleans up");
        allocator.budget=UINT64_MAX;
        {
            launch_probe::Scope probe;launch_probe::fail=true;Publication out;
            check(out.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR &&
                  !out.schema.release && !out.array.array.release,"pre-read kernel query failure publishes nothing");
        }
        check(allocator.live==baseline,"pre-read launch failure retires certificate scratch");
        {
            launch_probe::Scope probe;
            allocator.refuse_request=allocator.requested().size()+requests.size()-start-1;
            allocator.before_refusal=[] {launch_probe::fail=true;};
            Publication out;
            const auto status=out.run(*source,0,data.states.size());
            allocator.before_refusal={};allocator.refuse_request=UINT64_MAX;
            check(status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !out.schema.release && !out.array.array.release,
                  "post-read kernel query failure publishes nothing");
        }
        check(allocator.live==baseline,"post-read launch failure retires unpublished output");
        cudaStream_t producer=nullptr;
        check(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking)==cudaSuccess,"publication producer stream");
        std::unique_ptr<std::remove_pointer_t<cudaStream_t>,decltype(&cudaStreamDestroy)> stream(producer,cudaStreamDestroy);
        cugeo::geometry::cuda::test_support::StreamGate gate(producer);
        check(gate.wait_entered(),"publication producer gate entered");
        std::atomic<bool> done{false};cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        std::thread worker([&] { status=retained.run(*source,0,data.states.size(),reinterpret_cast<CUstream>(producer));done=true; });
        struct Join { cugeo::geometry::cuda::test_support::StreamGate& gate;std::thread& worker;
            ~Join(){gate.open();if(worker.joinable())worker.join();} } join{gate,worker};
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const bool blocked=!done.load() && gate.held();gate.open();worker.join();
        check(blocked && !gate.expired() && status==CUGEO_GEOMETRY_CUDA_SUCCESS,"explicit producer completion gates publication");
        verify_publication(retained,data,0);
        // The Arrow contract permits moving an array independently of its schema.
        ArrowArray moved=retained.array.array;retained.array.array.release=nullptr;
        retained.schema.release(&retained.schema);
        source.reset();f.handle.reset();
        retained.array.array=moved;verify_publication(retained,data,0,false);retained.array.array.release=nullptr;
        check(allocator.releases==0,"moved array retains allocator after parent/context release");
        std::vector<int64_t> offsets(data.states.size()+1);
        cc::driver(cuMemHostRegister(offsets.data(),offsets.size()*8,0));
        cugeo::geometry::cuda::test_support::StreamGate consumer(producer);
        check(consumer.wait_entered(),"consumer gate entered");
        cc::driver(cuMemcpyDtoHAsync(offsets.data(),reinterpret_cast<CUdeviceptr>(moved.buffers[1]),
                                   offsets.size()*8,reinterpret_cast<CUstream>(producer)));
        consumer.open();check(cudaStreamSynchronize(producer)==cudaSuccess,"consumer completes before release");
        cc::driver(cuMemHostUnregister(offsets.data()));
        check(offsets.front()==0 && offsets.back()>0,"retained bytes readable on consumer stream");
        moved.release(&moved);
        check(allocator.live==0 && allocator.outstanding()==0 && allocator.releases==1,"last array releases storage/context once");
    }
    Fixture f(options);auto source=create(f,data,0);Publication failed;
    const auto baseline=allocator.live.load();
    struct Fault { ~Fault(){cugeo_geometry_cuda_test_fence_release();cugeo_geometry_cuda_test_fence_arm(0,nullptr);} } fault;
    // The first retirement certifies the program; the next owns output work.
    cugeo_geometry_cuda_test_fence_arm(6,f.context->stream);
    std::atomic<bool> done{false};cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::thread worker([&]{status=failed.run(*source,0,data.states.size());done=true;});
    struct JoinFault { std::thread& worker;~JoinFault(){cugeo_geometry_cuda_test_fence_release();if(worker.joinable())worker.join();} } join{worker};
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!cugeo_geometry_cuda_test_fence_info(native_fence::retiring) && !done && std::chrono::steady_clock::now()<until)
        std::this_thread::yield();
    const bool retiring=cugeo_geometry_cuda_test_fence_info(native_fence::retiring) && !done;
    const bool early=cugeo_geometry_cuda_test_fence_info(3);cugeo_geometry_cuda_test_fence_release();worker.join();
    check(retiring && !early && !cugeo_geometry_cuda_test_fence_info(4) && status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR &&
          !failed.schema.release && !failed.array.array.release && allocator.live==baseline,"failed publication retires work before freeing unpublished output");
    cugeo_geometry_cuda_test_fence_arm(0,nullptr);
    Publication retry;check(retry.run(*source,0,data.states.size())==CUGEO_GEOMETRY_CUDA_SUCCESS,"publication retry");
    verify_publication(retry,data,0);
}
cugeo_geometry_cuda_geometry_desc public_descriptor(const Column &data, int32_t srid) {
    auto s = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    s.kind = CUGEO_GEOMETRY_CUDA_WKB;
    s.rows = data.states.size();
    s.identity = identity(srid);
    s.parts = data.summary.parts;
    s.rings = data.summary.rings;
    s.vertices = data.summary.vertices;
    s.states = data.states.empty() ? nullptr : data.states.data();
    s.states_bytes = data.states.size();
    s.dimensions = data.dimensions.empty() ? nullptr : data.dimensions.data();
    s.dimensions_bytes = data.dimensions.size();
    s.families = data.families.empty() ? nullptr : data.families.data();
    s.families_bytes = data.families.size();
    s.wkb_offsets = data.offsets.data();
    s.wkb_offsets_bytes = data.offsets.size() * 8;
    s.wkb_payload = data.payload.empty() ? nullptr : data.payload.data();
    s.wkb_payload_bytes = data.payload.size();
    s.wkb_nan_points = data.exceptions.empty() ? nullptr : data.exceptions.data();
    s.wkb_nan_points_bytes = data.exceptions.size() * 8;
    return s;
}
cugeo::geometry::cuda::geometry public_create(Fixture &f, const Column &data, int32_t srid) {
    auto source = public_descriptor(data, srid);
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, {data.summary.families(), data.summary.axes_mask}, f.context->context,
        static_cast<CUstream>(f.context->stream), f.context->options.device_ordinal);
    cugeo_geometry_cuda_geometry *output = nullptr;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = cugeo_geometry_cuda_geometry_fill_device(
        f.handle.get(), &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &source, &output, nullptr, &d);
    cugeo::geometry::cuda::geometry owned(output);
    check(status == CUGEO_GEOMETRY_CUDA_SUCCESS && output, "public WKB fill: " + std::string(d.message));
    return owned;
}
void import_facts(const Corpus&) {
    Fixture f;
    cudaStream_t producer=nullptr;
    check(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking)==cudaSuccess,"import producer stream");
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>,decltype(&cudaStreamDestroy)> stream(producer,cudaStreamDestroy);
    for (const auto* hex:{"0107000000010000000101000000000000000000f03f0000000000000040",
                         "010700000000000000"}) {
        const auto data=column({model(hex)});
        auto source=create(f,data,0);
        Publication input;
        check(input.run(*source,0,1)==CUGEO_GEOMETRY_CUDA_SUCCESS,"collection GeoArrow source");
        cc::Buffer words(f.context,4*8);
        auto* failure=cc::at<uint64_t>(words,0);
        cc::synchronize(f.context);
        cugeo::geometry::cuda::geometry pending;
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
        request.kind=CUGEO_GEOMETRY_CUDA_ANY;request.schema=&input.schema;request.array=&input.array;
        request.identity=identity(0);request.stream=reinterpret_cast<CUstream>(producer);
        request.failure=failure;request.wkb_payload_bytes=input.info.payload_bytes;
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry* raw=nullptr;
        check(cugeo_geometry_cuda_geometry_import_arrow_device(f.handle.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && raw,
              "real stream-ordered collection import: "+std::string(d.message));
        pending.reset(raw);
        auto unverified=[&] {
            auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
            info.storage_facts=UINT32_MAX;
            // geometry_import.h rejects public inspection of pending imports;
            // its provider metadata is queried by the import envelope itself.
            check(cugeo_geometry_cuda_geometry_get_info(f.handle.get(),pending.get(),&info,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                  info.storage_facts==UINT32_MAX,"pending import public inspection refuses atomically");
            std::lock_guard<std::mutex> lock(f.handle.get()->mutex);
            check(f.handle.get()->provider->geometry_info(f.handle.get()->state,pending.get()->state,&info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
                  "real imported geometry provider info");
            check(info.kind==CUGEO_GEOMETRY_CUDA_WKB && info.rows==1 && info.storage_facts==0,
                  "unverified collection WKB reports zero public storage facts: "+std::string(hex));
        };
        unverified();
        check(cudaStreamSynchronize(producer)==cudaSuccess,"ordered collection import completion");
        uint64_t status=UINT64_MAX;
        check(cudaMemcpyAsync(&status,failure,8,cudaMemcpyDeviceToHost,producer)==cudaSuccess &&
              cudaStreamSynchronize(producer)==cudaSuccess && status==0,"actual collection import succeeds");
        unverified();
        Publication output;
        auto export_request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        export_request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;export_request.row_count=1;
        export_request.stream=reinterpret_cast<CUstream>(producer);export_request.outcome=failure+1;
        check(cugeo_geometry_cuda_geometry_export_arrow_device(f.handle.get(),pending.get(),&export_request,&output.schema,
              &output.array,&output.info,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"pending collection stream export");
        uint64_t outcome[3]{};
        std::vector<uint8_t> payload(data.payload.size());
        check(cudaMemcpyAsync(outcome,failure+1,sizeof(outcome),cudaMemcpyDeviceToHost,producer)==cudaSuccess &&
              cudaMemcpyAsync(payload.data(),output.array.array.buffers[2],payload.size(),cudaMemcpyDeviceToHost,producer)==cudaSuccess &&
              cudaStreamSynchronize(producer)==cudaSuccess,"pending collection export read");
        check(outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE]==0 && outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT]==0 &&
              outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES]==data.payload.size() && payload==data.payload,
              "pending EMPTY/nonempty collection root survives as exact WKB");
        auto extract=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
        extract.family=1;extract.count=1;extract.identity=identity(0);
        extract.cuda_context=f.context->context;extract.device_ordinal=f.context->options.device_ordinal;
        extract.producer_stream=reinterpret_cast<CUstream>(producer);extract.failure=failure;
        raw=nullptr;
        check(cugeo_geometry_cuda_geometry_collection_extract_device(f.handle.get(),pending.get(),&extract,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
              "pending collection extraction");
        cugeo::geometry::cuda::geometry extracted(raw);
        const auto verified=cugeo::geometry::cuda::info(f.handle,extracted);
        check(verified.storage_facts==CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY && verified.rows==1 &&
              verified.vertices==data.summary.vertices,"extraction inspection resolves verified storage facts");
        unverified();
    }
}
void verify_public_storage(Fixture &f, cugeo_geometry_cuda_geometry *geometry, const Column &expected, int32_t srid) {
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_geometry_get_info(f.handle.get(), geometry, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "public WKB info");
    check(info.kind == CUGEO_GEOMETRY_CUDA_WKB && info.rows == expected.states.size() &&
              info.parts == expected.summary.parts && info.rings == expected.summary.rings &&
              info.vertices == expected.summary.vertices &&
              info.empty_parts == expected.summary.empty_parts &&
              info.family_mask == expected.summary.families() &&
              info.axes_mask == expected.summary.axes_mask &&
              info.wkb_payload_bytes == expected.payload.size() && info.identity.srid == srid &&
              info.identity.hi == identity(srid).hi && info.identity.lo == identity(srid).lo,
          "public WKB storage kind, leaf inventory, root masks, payload bound and identity");
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    const auto stream = static_cast<CUstream>(f.context->stream);
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, stream, &view, lease.out(), &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "public WKB storage lease");
    auto wanted = public_descriptor(expected, srid);
    std::vector<std::pair<const void *, uint64_t>> spans;
    cugeo::geometry::cuda::sdk_test::each_span(
        wanted, [&](const void *&p, uint64_t n, const char *) { spans.emplace_back(p, n); });
    size_t at = 0;
    cugeo::geometry::cuda::sdk_test::each_span(view.geometry, [&](const void *&p, uint64_t n, const char *) {
        const auto source = spans[at++];
        check(n == source.second && (n != 0 || p == nullptr), "public exact named span extent/empty pointer");
        const auto actual = cugeo::geometry::cuda::sdk_test::span_bytes(static_cast<const uint8_t *>(p), n, stream);
        if (n)
            check(std::equal(actual.begin(), actual.end(), static_cast<const uint8_t *>(source.first)),
                  "public exact bytes and logical companion facts");
    });
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(view.geometry, {view.family_mask, view.axes_mask},
                                                   view.cuda_context, stream, view.device_ordinal);
    cugeo_geometry_cuda_geometry *copy = nullptr;
    check(cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                     &view.geometry, &copy, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
              copy,
          "borrow/fill storage reproduction");
    cugeo::geometry::cuda::geometry reproduced(copy);
    check(lease.release(&d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "release storage after reproduction reads complete");
    Publication publication;
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
    request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
    request.row_count = expected.states.size();
    request.flags = srid ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB : 0u;
    check(cugeo_geometry_cuda_geometry_export_arrow_device(f.handle.get(), copy, &request, &publication.schema,
                                             &publication.array, &publication.info, &publication.stats,
                                             &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "public reproduced Arrow publication");
    reproduced.reset();
    verify_publication(publication, expected, srid);
    if (publication.schema.release)
        publication.schema.release(&publication.schema);
    verify_publication(publication, expected, srid, false);
}
void public_types(Fixture &f, cugeo_geometry_cuda_geometry *geometry, const Column &data) {
    const auto rows = data.states.size();
    cc::Buffer output(f.context, rows * 2);
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
    request.measure = CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE;
    request.values = output.address;
    request.values_bytes = rows;
    request.valid = static_cast<uint8_t *>(output.address) + rows;
    request.valid_bytes = rows;
    request.cuda_context = f.context->context;
    request.device_ordinal = f.context->options.device_ordinal;
    request.producer_stream = static_cast<CUstream>(f.context->stream);
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_geometry_measure_device(f.handle.get(), geometry, &request, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "public type measure reads authoritative root facts, collections included");
    std::vector<uint8_t> values(rows), valid(rows);
    cc::download(f.context, values.data(), request.values, rows);
    cc::download(f.context, valid.data(), request.valid, rows);
    cc::synchronize(f.context);
    for (size_t row = 0; row < rows; ++row) {
        check(bool(valid[row]) == (data.states[row] != CUGEO_GEOMETRY_CUDA_NULL), "public root type NULL");
        if (valid[row])
            check(values[row] == (data.families[row] | (data.dimensions[row] << 3)),
                  "independently captured root type/axes");
    }
}
void public_ownership(const Corpus &inputs) {
    const auto &entry = *inputs.begin();
    const auto data = column(entry.second);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    Publication published;
    {
        Fixture f(options);
        auto source = public_create(f, data, entry.first);
        auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
        request.row_count = data.states.size();
        request.flags = entry.first ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB : 0u;
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_geometry_export_arrow_device(f.handle.get(), source.get(), &request, &published.schema,
                                                 &published.array, &published.info, &published.stats,
                                                 &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
              "public parent-release publication");
    }
    check(allocator.live > 0 && allocator.releases == 0,
          "Arrow array retains the public context and allocator");
    verify_publication(published, data, entry.first);
    published.array.array.release(&published.array.array);
    check(published.schema.release && std::string(published.schema.format) == "Z",
          "schema survives independent public array release");
    published.schema.release(&published.schema);
    check(allocator.live == 0 && allocator.outstanding() == 0 && allocator.releases == 1,
          "public final releases restore accounted memory and release allocator once");
    cugeo::geometry::cuda::test::HostAllocator failing;
    const auto failure_callbacks = failing.callbacks();
    options.device_allocator = &failure_callbacks;
    Fixture f(options);
    auto source = public_descriptor(data, entry.first);
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, {data.summary.families(), data.summary.axes_mask}, f.context->context,
        static_cast<CUstream>(f.context->stream), f.context->options.device_ordinal);
    const auto baseline = failing.live.load();
    failing.refuse_request = failing.requested().size();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry *output = nullptr;
    check(cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &source,
                                     &output, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY &&
              !output && failing.refusals > 0,
          "public allocator exhaustion publishes nothing");
    check(failing.live == baseline, "public allocation failure restores live accounting");
    failing.refuse_request = UINT64_MAX;
    auto restored = public_create(f, data, entry.first);
    verify_public_storage(f, restored.get(), data, entry.first);
    auto borrowed = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    const auto consumer = static_cast<CUstream>(f.context->stream);
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(restored.get(), consumer, &borrowed, lease.out(),
                                               &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "borrow public producer source");
    cudaStream_t producer = nullptr;
    check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking) == cudaSuccess,
          "create public fill producer stream");
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> producer_owner(
        producer, cudaStreamDestroy);
    cugeo::geometry::cuda::test_support::StreamGate gate;
    auto gated_shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        borrowed.geometry, {borrowed.family_mask, borrowed.axes_mask}, borrowed.cuda_context,
        reinterpret_cast<CUstream>(producer), borrowed.device_ordinal);
    struct LateFill {
        cugeo_geometry_cuda_geometry_desc *source;
        cugeo::geometry::cuda::test_support::StreamGate *gate;
        std::atomic<bool> submitted{false};
    } fill{&borrowed.geometry, &gate};
    auto enqueue = [](void *state, const cugeo_geometry_cuda_cuda_geometry_desc *storage) {
        auto &fill = *static_cast<LateFill *>(state);
        const bool copied = cugeo::geometry::cuda::sdk_test::copy_spans(*fill.source, *storage);
        const bool held =
            copied &&
            fill.gate->hold(reinterpret_cast<cudaStream_t>(storage->producer_stream)) == cudaSuccess;
        fill.submitted.store(held, std::memory_order_release);
        return held ? 0 : 1;
    };
    std::atomic<bool> done{false};
    cugeo_geometry_cuda_geometry *delayed = nullptr;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::thread worker([&] {
        status = cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &gated_shape, enqueue, &fill, &delayed, nullptr,
                                            &diagnostic);
        done.store(true, std::memory_order_release);
    });
    struct Join {
        cugeo::geometry::cuda::test_support::StreamGate &gate;
        std::thread &worker;
        std::atomic<bool> &submitted;
        ~Join() {
            if (submitted.load(std::memory_order_acquire))
                gate.open();
            if (worker.joinable())
                worker.join();
        }
    } join{gate, worker, fill.submitted};
    while (!fill.submitted.load(std::memory_order_acquire) && !done.load(std::memory_order_acquire))
        std::this_thread::yield();
    const bool entered = fill.submitted.load(std::memory_order_acquire) && gate.wait_entered();
    const bool submitted_before_open = fill.submitted.load(std::memory_order_acquire);
    const bool done_before_open = done.load(std::memory_order_acquire);
    const bool held_before_open = gate.held();
    const bool expired_before_open = gate.expired();
    const bool blocked = submitted_before_open && !done_before_open && held_before_open;
    if (submitted_before_open)
        gate.open();
    worker.join();
    cugeo::geometry::cuda::geometry completed(delayed);
    if (!(status == CUGEO_GEOMETRY_CUDA_SUCCESS && delayed && blocked && !gate.expired()))
        std::fprintf(stderr,
                     "public fill failure: status=%u diagnostic_status=%u diagnostic=%.*s "
                     "submitted_before_open=%d done_before_open=%d held_before_open=%d "
                     "expired_before_open=%d blocked=%d submitted=%d done=%d output=%d expired=%d\n",
                     status, diagnostic.status, int(sizeof(diagnostic.message)), diagnostic.message,
                     submitted_before_open, done_before_open, held_before_open, expired_before_open, blocked,
                     fill.submitted.load(std::memory_order_acquire), done.load(std::memory_order_acquire),
                     delayed != nullptr, gate.expired());
    check(entered, "public fill producer gate entered");
    check(status == CUGEO_GEOMETRY_CUDA_SUCCESS && delayed && blocked && !gate.expired(),
          "public fill waits for producer work before publication");
    check(lease.release(&diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "producer input lease retires after copies");
    verify_public_storage(f, completed.get(), data, entry.first);
}
// XDR publication of WKB storage, through the certified byte program and,
// for storage of Point records alone, the Point row writer: every word and
// ordinate of every record in big-endian order.
void public_xdr(const Corpus &inputs) {
    Fixture f;
    Corpus points;
    for (const auto &entry : inputs)
        for (const auto &row : entry.second)
            if (!(row.summary.root_facts & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))) points[entry.first].push_back(row);
    check(!points.empty(), "corpus holds Point-only rows");
    const Corpus *sets[] = {&inputs, &points};
    for (const auto *sources : sets)
        for (const auto &entry : *sources) {
            const auto data = column(entry.second);
            auto source = public_create(f, data, entry.first);
            auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
            request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
            request.row_count = data.states.size();
            request.flags = (entry.first ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB : 0u) | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN;
            Publication out;
            auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
            check(cugeo_geometry_cuda_geometry_export_arrow_device(f.handle.get(), source.get(), &request, &out.schema, &out.array,
                                                     &out.info, &out.stats, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                  "public XDR publication: " + std::string(d.message));
            verify_publication(out, data, entry.first, true, true);
        }
}
void public_effective_srids(Fixture& f,const Corpus& inputs) {
    const int32_t choices[]{0, 999999, 4326, -1, INT32_MIN, INT32_MAX, 3857};
    for (const auto& entry:inputs) for (const bool mixed:{false,true}) {
        std::vector<Row> rows;
        for (const auto& row:entry.second) rows.push_back(wire_variant(row,true,mixed));
        rows.push_back(model(nullptr)); rows.push_back(rows.front());
        const auto data=column(rows);
        auto source=public_create(f,data,entry.first);
        cc::Buffer labels(f.context,data.states.size()*4),outcome(f.context,CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS*8);
        for (const auto range:{std::pair<size_t,size_t>{0,rows.size()}, {1,rows.size()-2}, {rows.size(),0}}) {
            const auto [first,count]=range;
            std::vector<std::vector<uint8_t>> expected;
            std::vector<int32_t> host(count);
            for (size_t i=0;i<count;++i) {
                host[i]=choices[i%std::size(choices)];
                if (data.states[first+i]!=CUGEO_GEOMETRY_CUDA_NULL)
                    cc::upload(f.context,cc::at<int32_t>(labels,i*4),&host[i],4);
            }
            cc::synchronize(f.context);
            for (const bool big:{false,true}) {
                expected.clear();
                for (size_t i=0;i<count;++i) {
                    const auto& row=rows[first+i];
                    if (row.state==CUGEO_GEOMETRY_CUDA_NULL) { expected.emplace_back(); continue; }
                    wire::Reader reader;reader.data=row.payload;auto tree=reader.geometry();
                    tree.srid=uint32_t(choices[i%std::size(choices)]);
                    expected.push_back(bytes(wire::encode(tree,!big,false,tree.srid!=0,true).c_str()));
                }
                for (const bool ordered:{false,true}) {
                    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
                    request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
                    request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | (big ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN : 0);
                    request.first_row=first;request.row_count=count;
                    request.effective_srids=cc::at<int32_t>(labels,0);request.effective_srids_bytes=count*4;
                    if (ordered) {
                        request.stream=static_cast<CUstream>(f.context->stream);
                        request.outcome=cc::at<uint64_t>(outcome,0);
                    }
                    Publication out;auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
                    check(cugeo_geometry_cuda_geometry_export_arrow_device(f.handle.get(),source.get(),&request,&out.schema,&out.array,
                          &out.info,&out.stats,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"public stored effective labels: "+std::string(d.message));
                    uint64_t words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS]{};
                    if (ordered) cc::download(f.context,words,request.outcome,sizeof(words));
                    std::vector<int64_t> offsets(count+1);
                    cc::download(f.context,offsets.data(),out.array.array.buffers[1],offsets.size()*8);
                    cc::synchronize(f.context);
                    check(!words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE],"stored effective label outcome");
                    check(offsets.front()==0 && offsets.back()>=0 && uint64_t(offsets.back())==
                          (ordered ? words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES] : out.info.payload_bytes),"stored labeled payload extent");
                    std::vector<uint8_t> payload(size_t(offsets.back())),validity((count+7)/8);
                    if (!payload.empty()) cc::download(f.context,payload.data(),out.array.array.buffers[2],payload.size());
                    if (count && out.array.array.buffers[0])
                        cc::download(f.context,validity.data(),out.array.array.buffers[0],validity.size());
                    cc::synchronize(f.context);
                    for (size_t i=0;i<count;++i) {
                        check((!out.array.array.buffers[0] || bool(validity[i/8]&(1u<<(i%8))))==
                              (rows[first+i].state!=CUGEO_GEOMETRY_CUDA_NULL),"stored labeled row validity");
                        check(offsets[i]>=0 && offsets[i+1]>=offsets[i] && offsets[i+1]<=offsets.back(),"stored labeled offsets");
                        check(std::vector<uint8_t>(payload.begin()+offsets[i],payload.begin()+offsets[i+1])==expected[i],
                              "stored labels preserve independent bytes, nesting, axes and row identity");
                    }
                }
            }
        }
    }
}
void public_carrier(const Corpus &inputs) {
    Fixture f;
    public_effective_srids(f,inputs);
    for (const auto &entry : inputs) {
        const auto data = column(entry.second);
        auto source = public_create(f, data, entry.first);
        verify_public_storage(f, source.get(), data, entry.first);
        public_types(f, source.get(), data);
        const std::vector<uint64_t> rows{uint64_t(entry.second.size() - 1), 0, 0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW};
        Selection selection(f, rows, {}, entry.first);
        cugeo_geometry_cuda_geometry *out = nullptr;
        auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry *sources[] = {source.get()};
        check(cugeo_geometry_cuda_geometry_gather_device(f.handle.get(), sources, 1, &selection.view, &out, nullptr, &d) ==
                      CUGEO_GEOMETRY_CUDA_SUCCESS &&
                  out,
              "public gather reorder/duplicate/NULL");
        cugeo::geometry::cuda::geometry gathered(out);
        auto expected =
            column({entry.second.back(), entry.second.front(), entry.second.front(), model(nullptr)});
        source.reset();
        verify_public_storage(f, gathered.get(), expected, entry.first);
        for (auto flags : {CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT}) {
            selection.view.flags = flags;
            out = nullptr;
            sources[0] = gathered.get();
            check(cugeo_geometry_cuda_geometry_gather_device(f.handle.get(), sources, 1, &selection.view, &out, nullptr,
                                               &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                      !out,
                  "WKB has no normalized gather promotion");
        }
    }
    for (const auto &data : {Column{}, column({model(nullptr), model(nullptr)})}) {
        auto source = public_create(f, data, 0);
        verify_public_storage(f, source.get(), data, 0);
        cugeo_geometry_cuda_geometry *sources[] = {source.get()};
        auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        selection.identity = identity(0);
        selection.cuda_context = f.context->context;
        selection.device_ordinal = f.context->options.device_ordinal;
        selection.producer_stream = static_cast<CUstream>(f.context->stream);
        cugeo_geometry_cuda_geometry *out = nullptr;
        auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_geometry_gather_device(f.handle.get(), sources, 1, &selection, &out, nullptr, &d) ==
                      CUGEO_GEOMETRY_CUDA_SUCCESS &&
                  out,
              "public zero-row WKB gather");
        cugeo::geometry::cuda::geometry zero(out);
        verify_public_storage(f, zero.get(), Column{}, 0);
    }
    const auto data = column(inputs.begin()->second);
    auto source = public_descriptor(data, inputs.begin()->first);
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, {data.summary.families(), data.summary.axes_mask}, f.context->context,
        static_cast<CUstream>(f.context->stream), f.context->options.device_ordinal);
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry *out = nullptr;
    auto bad = shape;
    bad.geometry.wkb_offsets_bytes -= 8;
    check(cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &bad, cugeo::geometry::cuda::sdk_test::fill_from_spans, &source,
                                     &out, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
              !out,
          "public malformed WKB shape is atomic");
    struct Abandon {
        cugeo_geometry_cuda_geometry_desc *source;
        bool submitted = false;
    } abandoned{&source};
    auto abandon = [](void *state, const cugeo_geometry_cuda_cuda_geometry_desc *storage) {
        auto &fill = *static_cast<Abandon *>(state);
        fill.submitted = cugeo::geometry::cuda::sdk_test::copy_spans(*fill.source, *storage);
        return 1;
    };
    check(cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &shape, abandon, &abandoned, &out, nullptr, &d) ==
                  CUGEO_GEOMETRY_CUDA_CANCELLED &&
              !out && abandoned.submitted,
          "public abandoned WKB fill retires submitted writes");
    auto corrupt = data;
    corrupt.offsets[0] = 1;
    auto invalid = public_descriptor(corrupt, inputs.begin()->first);
    check(cugeo_geometry_cuda_geometry_fill_device(f.handle.get(), &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &invalid,
                                     &out, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
              !out,
          "public structural validation is atomic");
    public_ownership(inputs);
    public_xdr(inputs);
}
void publication_large(const Corpus&) {
    auto options=sample_options();options.owned_device_bytes=uint64_t(8)<<30;
    cugeo::geometry::cuda::test::HostAllocator allocator;const auto callbacks=allocator.callbacks();
    options.device_allocator=&callbacks;
    Fixture f(options);
    const uint32_t points=(uint32_t(1)<<27)+1;
    Column data;data.states={CUGEO_GEOMETRY_CUDA_NONEMPTY};data.dimensions={CUGEO_GEOMETRY_CUDA_XY};data.families={2};
    data.payload.resize(9+uint64_t(points)*16);data.payload[0]=1;data.payload[1]=2;
    std::memcpy(data.payload.data()+5,&points,4);
    const uint64_t bits[2]={0x3ff0000000000000ULL,0x8000000000000000ULL};
    for(uint64_t i=0;i<points;++i)std::memcpy(data.payload.data()+9+i*16,bits,16);
    data.offsets.push_back(int64_t(data.payload.size()));
    auto source=create(f,data,0);
    size_t requests=0;
    for (bool generic:{false,true}) {
        const auto first=allocator.requested().size(),refused=allocator.refusals.load();
        if (generic) allocator.refuse_request=first+requests-1;
        Publication out;
        check(out.run(*source,0,1)==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.payload_bytes==data.payload.size() &&
              out.info.payload_bytes>uint64_t(INT32_MAX),"large_binary exceeds Int32 payload domain");
        check(!out.array.array.buffers[0] && out.array.array.null_count==0 && out.info.null_count==0,
              "large all-valid record has no validity bitmap");
        int64_t offsets[2];cc::driver(cuMemcpyDtoH(offsets,reinterpret_cast<CUdeviceptr>(out.array.array.buffers[1]),16));
        check(offsets[0]==0 && offsets[1]==int64_t(data.payload.size()),"large Int64 extent");
        std::vector<uint8_t> chunk(1<<20);
        for(size_t at=0;at<data.payload.size();at+=chunk.size()) {
            const auto n=std::min(chunk.size(),data.payload.size()-at);
            cc::driver(cuMemcpyDtoH(chunk.data(),reinterpret_cast<CUdeviceptr>(out.array.array.buffers[2])+at,n));
            check(std::equal(chunk.begin(),chunk.begin()+n,data.payload.begin()+at),"full large record coordinate bits/order");
        }
        if (!generic) requests=allocator.requested().size()-first;
        check(requests>0,"large publication reached allocator");
        if (generic) check(allocator.refusals>refused,"large optional workspace capacity decline reached");
        allocator.refuse_request=UINT64_MAX;
        std::cout<<"large publication bytes="<<out.info.payload_bytes<<" coordinates="<<points
                 <<" generic="<<generic<<'\n';
    }
}

}
int wkb_private_test(const char* mode) {
    try {
        const auto inputs = corpus();
        const std::string selected(mode);
        bool ran = false;
        auto run = [&](const char* name, auto call) {
            if (selected == name || selected == "all") { call(inputs); ran = true; }
        };
        run("oracle", oracle);
        run("malformed", malformed);
        run("gather", gather);
        run("ownership", ownership);
        run("publication", publication);
        run("publication_ownership", publication_ownership);
        run("public", public_carrier);
        run("import-facts", import_facts);
        if (selected=="publication-large") { publication_large(inputs);ran=true; }
        check(ran, "unknown private WKB test mode");
        std::cout << "private WKB " << selected << " checks=" << checks << " PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL private WKB: " << error.what() << '\n';
        return 1;
    }
}
