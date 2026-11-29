// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_geometry_relabel_device: every row of a geometry under another
// identity. The oracle is the input's own storage: the output's spans equal
// the input's byte for byte except present root EWKB SRID words; its extents,
// masks and ringless parts equal the input's. The call is stream-ordered: with its
// producer stream held behind a StreamGate it returns without waiting and
// reads nothing back. Releasing the input while the copy is pending frees its
// storage after the copy: in stream order through a device allocator,
// without waiting, and, for a VMM mapping, once the context stream retires.
// A relabeled Intersects operand answers as the operand it copies did, after
// that operand is released.
#include "tests/sdk/host_allocator.hpp"
#include "tests/sdk/overlay_fixture.hpp"
#include "geometry_spans.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

// What unmaps_after_the_stream's releasing thread did while armed: its
// stream synchronizations entered and returned, its unmaps, and the unmaps it
// made before any synchronization had returned.
struct ReleaseWatch {
    std::mutex mutex;
    std::condition_variable changed;
    std::thread::id thread;
    bool armed = false, returned = false;
    int synchronizations = 0, drained = 0, unmaps = 0, early_unmaps = 0;
};
ReleaseWatch g_release;

bool watched() {
    std::lock_guard<std::mutex> lock(g_release.mutex);
    return g_release.armed && g_release.thread == std::this_thread::get_id();
}

// Starts a watch of the calling thread with every count at zero.
void arm() {
    std::lock_guard<std::mutex> lock(g_release.mutex);
    g_release.thread = std::this_thread::get_id();
    g_release.armed = true;
    g_release.returned = false;
    g_release.synchronizations = g_release.drained = g_release.unmaps = g_release.early_unmaps = 0;
}

void disarm() {
    {
        std::lock_guard<std::mutex> lock(g_release.mutex);
        g_release.armed = false;
        g_release.returned = true;
    }
    g_release.changed.notify_all();
}

}  // namespace

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    using Sync = cudaError_t (*)(cudaStream_t);
    static const auto real =
        cugeo::geometry::cuda::test_support::next_symbol<Sync>("cudaStreamSynchronize");
    if (!watched()) return real(stream);
    {
        std::lock_guard<std::mutex> lock(g_release.mutex);
        ++g_release.synchronizations;
    }
    g_release.changed.notify_all();
    const auto status = real(stream);
    std::lock_guard<std::mutex> lock(g_release.mutex);
    ++g_release.drained;
    return status;
}

extern "C" CUresult cuMemUnmap(CUdeviceptr pointer, size_t size) {
    using Unmap = CUresult (*)(CUdeviceptr, size_t);
    static const auto real = cugeo::geometry::cuda::test_support::driver_symbol<Unmap>("cuMemUnmap");
    if (watched()) {
        std::lock_guard<std::mutex> lock(g_release.mutex);
        ++g_release.unmaps;
        if (!g_release.drained) ++g_release.early_unmaps;
    }
    return real(pointer, size);
}

namespace {

using overlay_fixture::check;
using overlay_fixture::descriptor;
using overlay_fixture::Fixture;
using overlay_fixture::Handle;
using overlay_fixture::identity;
using cugeo::geometry::cuda::test_support::StreamGate;

// initcheck synchronizes inside the copy API (contracts/resource-retirement.md),
// so its ctest sets CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1: the relabel then runs with
// its producer stream open, and the no-wait proof rests on the plain and
// memcheck runs.
bool copy_synchronizes() { return std::getenv("CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES") != nullptr; }

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<std::uint8_t> bytes_of(const std::string& hex) {
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
        out.push_back(static_cast<std::uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    return out;
}

// One decoded column of WKB rows ("" is a NULL row).
Handle decode(Fixture& f, const std::vector<std::string>& rows, cugeo_geometry_cuda_geometry_kind kind,
              cugeo_geometry_cuda_geometry_identity id) {
    std::vector<std::uint8_t> payload, validity((rows.size() + 7) / 8);
    std::vector<std::int32_t> offsets{0};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].empty()) {
            validity[i / 8] |= std::uint8_t(1u << (i % 8));
            const auto row = bytes_of(rows[i]);
            payload.insert(payload.end(), row.begin(), row.end());
        }
        offsets.push_back(static_cast<std::int32_t>(payload.size()));
    }
    auto desc = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    desc.kind = kind;
    desc.rows = rows.size();
    desc.payload = payload.data();
    desc.payload_bytes = payload.size();
    desc.offsets = offsets.data();
    desc.offsets_bytes = offsets.size() * 4;
    desc.validity = validity.data();
    desc.validity_bytes = validity.size();
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    desc.identity = id;
    Handle out;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &desc, &out.value, nullptr, &f.diagnostic),
          f.diagnostic);
    return out;
}

cugeo_geometry_cuda_geometry_info info(Fixture& f, cugeo_geometry_cuda_geometry* g) {
    auto out = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, g, &out, &f.diagnostic), f.diagnostic);
    return out;
}

// A geometry's storage read back to the host: its descriptor (pointers
// cleared) and every span's bytes, in descriptor order.
struct Storage {
    cugeo_geometry_cuda_geometry_desc geometry{};
    std::vector<std::vector<std::uint8_t>> spans;
};

Storage read(Fixture& f, cugeo_geometry_cuda_geometry* g) {
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(g, reinterpret_cast<CUstream>(f.stream), &view,
                                               &lease, &f.diagnostic),
          f.diagnostic);
    Storage out;
    auto span = [&](const void*& pointer, std::uint64_t bytes) {
        std::vector<std::uint8_t> host(bytes);
        if (bytes)
            buffer_fixture::checked(cudaMemcpyAsync(host.data(), pointer, bytes,
                                                    cudaMemcpyDeviceToHost, f.stream),
                                    "relabel storage readback");
        out.spans.push_back(std::move(host));
        pointer = nullptr;
    };
    out.geometry = view.geometry;
    auto& d = out.geometry;
    span(reinterpret_cast<const void*&>(d.coordinates), d.coordinates_bytes);
    span(reinterpret_cast<const void*&>(d.states), d.states_bytes);
    span(reinterpret_cast<const void*&>(d.dimensions), d.dimensions_bytes);
    span(reinterpret_cast<const void*&>(d.families), d.families_bytes);
    span(reinterpret_cast<const void*&>(d.row_parts), d.row_parts_bytes);
    span(reinterpret_cast<const void*&>(d.part_rings), d.part_rings_bytes);
    span(reinterpret_cast<const void*&>(d.ring_coordinates), d.ring_coordinates_bytes);
    span(reinterpret_cast<const void*&>(d.wkb_offsets), d.wkb_offsets_bytes);
    span(reinterpret_cast<const void*&>(d.wkb_payload), d.wkb_payload_bytes);
    span(reinterpret_cast<const void*&>(d.wkb_nan_points), d.wkb_nan_points_bytes);
    buffer_fixture::checked(cudaStreamSynchronize(f.stream), "relabel storage ready");
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    return out;
}

cugeo_geometry_cuda_cuda_geometry_relabel_desc request(Fixture& f, cugeo_geometry_cuda_geometry_identity id) {
    auto out = descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    out.identity = id;
    out.cuda_context = f.native;
    out.producer_stream = reinterpret_cast<CUstream>(f.stream);
    out.device_ordinal = f.ordinal;
    return out;
}

// `out` holds the rows of `input` (read before the relabel) under `id`.
void expect_relabeled(Fixture& f, const Storage& input, const cugeo_geometry_cuda_geometry_info& input_info,
                      cugeo_geometry_cuda_geometry* out, cugeo_geometry_cuda_geometry_identity id, const std::string& what) {
    const auto actual = read(f, out);
    auto expected_desc = input.geometry;
    expected_desc.identity = id;
    expect(std::memcmp(&actual.geometry, &expected_desc, sizeof(expected_desc)) == 0,
           what + ": kind, extents and identity");
    auto expected_spans = input.spans;
    if (input.geometry.kind == CUGEO_GEOMETRY_CUDA_WKB) {
        auto& payload = expected_spans[8];
        for (std::size_t row = 0; row < input.geometry.rows; ++row) {
            if (expected_spans[1][row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
            std::uint64_t offset{};
            std::memcpy(&offset, expected_spans[7].data() + row * 8, 8);
            const bool little = payload[offset] != 0;
            if (!(payload[offset + (little ? 4 : 1)] & 0x20)) continue;
            for (unsigned i = 0; i < 4; ++i)
                payload[offset + 5 + i] = std::uint8_t(
                    std::uint32_t(id.srid) >> (little ? 8 * i : 8 * (3 - i)));
        }
    }
    expect(actual.spans == expected_spans, what + ": only root SRID words may differ");
    const auto got = info(f, out);
    expect(got.kind == input_info.kind && got.rows == input_info.rows &&
               got.family_mask == input_info.family_mask &&
               got.axes_mask == input_info.axes_mask &&
               got.present_family_mask == input_info.present_family_mask &&
               got.present_axes_mask == input_info.present_axes_mask &&
               got.empty_parts == input_info.empty_parts,
           what + ": kind, rows, masks and ringless parts");
    expect(std::memcmp(&got.identity, &id, sizeof(id)) == 0, what + ": identity");
}

Handle filled_wkb(Fixture& f) {
    const std::vector<std::string> rows = {
        "0101000020E6100000000000000000F03F0000000000000040",
        "0020000001000010E63FF00000000000004000000000000000",
        "0101000000000000000000F03F0000000000000040",
        "0101000020E6100000000000000000F87F000000000000F87F",
        "", "010700000000000000",
        "0107000020E6100000010000000101000020110F0000000000000000F03F0000000000000040",
    };
    std::vector<std::uint8_t> payload;
    std::vector<std::int64_t> offsets{0};
    for (const auto& row : rows) {
        const auto bytes = bytes_of(row);
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        offsets.push_back(static_cast<std::int64_t>(payload.size()));
    }
    const std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                          CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const std::vector<std::uint8_t> dimensions(rows.size(), CUGEO_GEOMETRY_CUDA_XY);
    const std::vector<std::uint8_t> families{1, 1, 1, 1, 0, 7, 7};
    auto source = descriptor<cugeo_geometry_cuda_geometry_desc>();
    source.kind = CUGEO_GEOMETRY_CUDA_WKB;
    source.rows = rows.size();
    source.parts = 5;
    source.vertices = 4;
    source.identity = identity(600, 4326);
    source.states = states.data(); source.states_bytes = states.size();
    source.dimensions = dimensions.data(); source.dimensions_bytes = dimensions.size();
    source.families = families.data(); source.families_bytes = families.size();
    source.wkb_offsets = offsets.data(); source.wkb_offsets_bytes = offsets.size() * 8;
    source.wkb_payload = payload.data(); source.wkb_payload_bytes = payload.size();
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(source,
        {CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY},
        f.native, reinterpret_cast<CUstream>(f.stream), f.ordinal);
    Handle out;
    check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                      &source, &out.value, nullptr, &f.diagnostic), f.diagnostic);
    return out;
}

void relabels_gathered_wkb(bool shared = false) {
    Fixture f;
    auto input = filled_wkb(f);
    if (shared) {
        auto label = request(f, identity(799, 3857));
        label.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE;
        Handle labeled;
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &label, &labeled.value,
                                            nullptr, &f.diagnostic), f.diagnostic);
        cugeo_geometry_cuda_geometry_release(input.value);
        input.value = labeled.value;
        labeled.value = nullptr;
    }
    auto expected = f.wkb(input.value, info(f, input.value).rows);
    std::reverse(expected.rows.begin(), expected.rows.end());
    std::reverse(expected.nulls.begin(), expected.nulls.end());
    std::vector<std::uint64_t> rows(info(f, input.value).rows);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = rows.size() - 1 - i;
    cugeo::geometry::cuda::test_support::Device selected(rows.size() * sizeof(rows[0]));
    buffer_fixture::checked(cudaMemcpyAsync(selected.pointer, rows.data(),
        rows.size() * sizeof(rows[0]), cudaMemcpyHostToDevice, f.stream), "gather rows");
    auto gather = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    gather.identity = identity(800, shared ? 3857 : 4326);
    gather.count = rows.size();
    gather.rows = static_cast<const std::uint64_t*>(selected.pointer);
    gather.rows_bytes = rows.size() * sizeof(rows[0]);
    gather.cuda_context = f.native;
    gather.device_ordinal = f.ordinal;
    gather.producer_stream = reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* sources[]{input.value};
    Handle gathered;
    check(cugeo_geometry_cuda_geometry_gather_device(f.context, sources, 1, &gather, &gathered.value,
                                       nullptr, &f.diagnostic), f.diagnostic);
    cugeo_geometry_cuda_geometry_release(input.value);
    input.value = nullptr;
    const auto exported = f.wkb(gathered.value, rows.size());
    expect(exported.nulls == expected.nulls && exported.rows == expected.rows,
           "gather retains the source binding SRID and row values");
    const auto before = read(f, gathered.value);
    const auto before_info = info(f, gathered.value);
    expect(before.spans[9].empty(), "gathered WKB has no sparse Point claims");
    const auto id = identity(801, 999000);
    auto desc = request(f, id);
    Handle out;
    check(cugeo_geometry_cuda_geometry_relabel_device(f.context, gathered.value, &desc, &out.value,
                                        nullptr, &f.diagnostic), f.diagnostic);
    cugeo_geometry_cuda_geometry_release(gathered.value);
    gathered.value = nullptr;
    expect_relabeled(f, before, before_info, out.value, id, "gathered WKB input released");
}

Handle constructed_point(Fixture& f) {
    const double values[] = {1, 2, std::numeric_limits<double>::quiet_NaN()};
    const std::uint8_t valid[] = {1, 0, 1};
    cugeo::geometry::cuda::test_support::Device ordinates(sizeof(values)), validity(sizeof(valid));
    buffer_fixture::checked(cudaMemcpyAsync(ordinates.pointer, values, sizeof(values),
                                            cudaMemcpyHostToDevice, f.stream), "constructor ordinates");
    buffer_fixture::checked(cudaMemcpyAsync(validity.pointer, valid, sizeof(valid),
                                            cudaMemcpyHostToDevice, f.stream), "constructor validity");
    auto desc = descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
    desc.identity = identity(700, 0);
    desc.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
    desc.rows = 3;
    desc.cuda_context = f.native;
    desc.producer_stream = reinterpret_cast<CUstream>(f.stream);
    desc.device_ordinal = f.ordinal;
    for (int i = 0; i < 2; ++i) {
        auto& column = desc.ordinates[i];
        column = descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
        column.values = static_cast<double*>(ordinates.pointer);
        column.length = 3; column.values_bytes = sizeof(values);
        column.validity = static_cast<std::uint8_t*>(validity.pointer);
        column.validity_bytes = sizeof(valid);
        column.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    }
    Handle out;
    check(cugeo_geometry_cuda_geometry_construct_device(f.context, &desc, &out.value, nullptr, &f.diagnostic),
          f.diagnostic);
    return out;
}

const std::vector<std::string> kRegionRows = {
    "0101000000000000000000F03F0000000000000040",  // POINT(1 2)
    "0101000000000000000000F87F000000000000F87F",  // POINT EMPTY
    "01020000000200000000000000000000000000000000000000000000000000F03F000000000000F03F",
    "010200000000000000",  // LINESTRING EMPTY
    // LINESTRING ZM(1 2 3 4,5 6 7 8)
    "01BA0B000002000000000000000000F03F000000000000004000000000000008400000000000001040000000"
    "000000144000000000000018400000000000001C400000000000002040",
    "",  // NULL
    // POLYGON((0 0,3 0,3 2,0 0))
    "010300000001000000040000000000000000000000000000000000000000000000000008400000000000000000"
    "0000000000000840000000000000004000000000000000000000000000000000",
    "010300000000000000",  // POLYGON EMPTY
    // MULTIPOINT((1 2),(3 4))
    "0104000000020000000101000000000000000000F03F00000000000000400101000000000000000000084000"
    "00000000001040",
    "010400000000000000",  // MULTIPOINT EMPTY
    // MULTILINESTRING((0 0,1 1),(2 2,3 3))
    "01050000000200000001020000000200000000000000000000000000000000000000000000000000F03F0000"
    "00000000F03F01020000000200000000000000000000400000000000000040000000000000084000000000"
    "00000840",
    "010500000000000000",  // MULTILINESTRING EMPTY
    // MULTIPOLYGON(((0 0,1 0,1 1,0 0)),((5 5,6 5,6 6,5 5)))
    "0106000000020000000103000000010000000400000000000000000000000000000000000000000000000000"
    "F03F0000000000000000000000000000F03F000000000000F03F00000000000000000000000000000000010300"
    "0000010000000400000000000000000014400000000000001440000000000000184000000000000014400000"
    "000000001840000000000000184000000000000014400000000000001440",
    "010600000000000000",  // MULTIPOLYGON EMPTY
};

const std::vector<std::string> kPointRows = {
    "0101000000000000000000F03F0000000000000040",            // POINT(1 2)
    "0101000000000000000000F87F000000000000F87F",            // POINT EMPTY
    "",                                                      // NULL
    "01E9030000000000000000F03F00000000000000400000000000000840",  // POINT Z(1 2 3)
};

// Normalized and WKB storage, including nested records and either byte order,
// under ordinary, clamped and absent SRIDs; outside the copy-synchronizing mode the
// producer stream is held behind a gate for the whole call, so a host
// synchronization would expire the gate.
void relabels_every_row_without_waiting() {
    Fixture f;
    auto relabel = [&](Handle& input, cugeo_geometry_cuda_geometry_kind kind, const std::string& what) {
        const auto before = read(f, input.value);
        const auto before_info = info(f, input.value);
        expect(before_info.kind == kind, what + ": decoded kind");
        for (const std::int32_t srid : {4326, 999000, 0}) {
            const auto id = identity(200 + static_cast<std::uint64_t>(srid), srid);
            auto desc = request(f, id);
            auto stats = descriptor<cugeo_geometry_cuda_stats>();
            Handle out;
            {
                StreamGate gate(std::chrono::seconds(20));
                if (!copy_synchronizes()) {
                    buffer_fixture::checked(gate.hold(f.stream), "hold the producer stream");
                    expect(gate.wait_entered(), what + ": gate reached");
                }
                check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &desc, &out.value,
                                                    &stats, &f.diagnostic),
                      f.diagnostic);
                expect(copy_synchronizes() || (gate.held() && !gate.expired()),
                       what + ": the relabel returned while its producer stream was held");
                expect(stats.d2h_bytes == 0 && stats.scalar_reads == 0,
                       what + ": the relabel read nothing back");
                expect(stats.output_count == before_info.rows, what + ": output count");
            }
            buffer_fixture::checked(cudaStreamSynchronize(f.stream), "gate passed");
            expect_relabeled(f, before, before_info, out.value, id,
                             what + " to SRID " + std::to_string(srid));
            expect_relabeled(f, before, before_info, input.value, before_info.identity,
                             what + ": input unchanged");
        }
    };
    for (const auto kind : {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_WKB}) {
        const auto& rows = kind == CUGEO_GEOMETRY_CUDA_REGION ? kRegionRows : kPointRows;
        const auto what = std::string(kind == CUGEO_GEOMETRY_CUDA_WKB ? "WKB" : kind == CUGEO_GEOMETRY_CUDA_REGION ? "region" : "point");
        auto input = kind == CUGEO_GEOMETRY_CUDA_WKB ? filled_wkb(f) :
            decode(f, rows, kind == CUGEO_GEOMETRY_CUDA_REGION ? CUGEO_GEOMETRY_CUDA_ANY : kind, identity(100, 0));
        relabel(input, kind, what);
    }
    auto constructed = constructed_point(f);
    expect(read(f, constructed.value).spans[9].size() == 8,
           "constructor retains one NONEMPTY NaN Point claim");
    relabel(constructed, CUGEO_GEOMETRY_CUDA_WKB, "constructed Point");
}

// Relabel preserves the infinite XY bits accepted by Point WKB intake.
void relabels_non_finite_rows() {
    Fixture f;
    auto point = decode(f, {"0101000000000000000000F07F000000000000E03F"}, CUGEO_GEOMETRY_CUDA_POINT,
                        identity(300, 0));
    const auto before = read(f, point.value);
    const auto before_info = info(f, point.value);
    double xy[2]{};
    expect(before.spans[0].size() == 32, "one Point");
    std::memcpy(xy, before.spans[0].data(), sizeof(xy));
    expect(std::isinf(xy[0]) && xy[0] > 0 && xy[1] == 0.5, "POINT(Infinity 0.5)");

    struct Source {
        const Storage* storage;
    } source{&before};
    auto shape = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    shape.geometry = before.geometry;
    shape.family_mask = before_info.family_mask;
    shape.axes_mask = before_info.axes_mask;
    shape.cuda_context = f.native;
    shape.producer_stream = reinterpret_cast<CUstream>(f.stream);
    shape.device_ordinal = f.ordinal;
    shape.geometry.identity = identity(302, 4326);
    auto fill = [](void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) -> int {
        const auto& spans = static_cast<Source*>(state)->storage->spans;
        auto target = storage->geometry;
        const void* pointers[] = {target.coordinates, target.states, target.dimensions};
        for (int i = 0; i < 3; ++i)
            if (!spans[i].empty() &&
                cudaMemcpyAsync(const_cast<void*>(pointers[i]), spans[i].data(), spans[i].size(),
                                cudaMemcpyHostToDevice,
                                reinterpret_cast<cudaStream_t>(storage->producer_stream)) !=
                    cudaSuccess)
                return 1;
        return cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(storage->producer_stream)) ==
                       cudaSuccess
                   ? 0
                   : 1;
    };
    Handle filled;
    check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, fill, &source, &filled.value,
                                     nullptr, &f.diagnostic),
          f.diagnostic);
    expect_relabeled(f, before, before_info, filled.value, shape.geometry.identity,
                     "non-finite fill");

    const auto id = identity(303, 4326);
    auto desc = request(f, id);
    Handle out;
    check(cugeo_geometry_cuda_geometry_relabel_device(f.context, point.value, &desc, &out.value, nullptr,
                                        &f.diagnostic),
          f.diagnostic);
    buffer_fixture::checked(cudaStreamSynchronize(f.stream), "relabel ready");
    expect_relabeled(f, before, before_info, out.value, id, "non-finite Point");
}

std::uint64_t owned(Fixture& f) {
    auto memory = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context, &memory, &f.diagnostic), f.diagnostic);
    return memory.owned_device_bytes;
}

void source_labels_share_storage() {
    Fixture f;
    const auto baseline = owned(f);
    for (const auto kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_WKB}) {
        for (const bool original_first : {false, true}) {
            auto input = kind == CUGEO_GEOMETRY_CUDA_WKB ? filled_wkb(f) :
                decode(f, kind == CUGEO_GEOMETRY_CUDA_POINT ? kPointRows : kRegionRows,
                       kind == CUGEO_GEOMETRY_CUDA_POINT ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_ANY, identity(900, 0));
            const auto before = read(f, input.value);
            const auto input_info = info(f, input.value);
            const auto bytes = owned(f);
            const auto id = identity(901, 3857);
            auto desc = request(f, id);
            desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE;
            auto stats = descriptor<cugeo_geometry_cuda_stats>();
            Handle labeled;
            check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &desc, &labeled.value,
                                                &stats, &f.diagnostic), f.diagnostic);
            // geometry_operations.h: shared labels allocate no device storage.
            expect(owned(f) == bytes && stats.d2d_bytes == 0,
                   "source label shares its coordinate allocation");
            const auto labeled_storage = read(f, labeled.value);
            expect(labeled_storage.spans == before.spans, "source label keeps every storage byte");
            expect(info(f, labeled.value).identity.srid == 3857, "label has its own SRID");
            expect_relabeled(f, before, input_info, input.value, input_info.identity,
                             "concurrent original keeps its SRID and values");
            Handle copied;
            auto copying = desc;
            copying.flags = 0;
            check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &copying, &copied.value,
                                                nullptr, &f.diagnostic), f.diagnostic);
            const auto expected = f.wkb(copied.value, input_info.rows);
            const auto exported = f.wkb(labeled.value, input_info.rows);
            expect(exported.nulls == expected.nulls && exported.rows == expected.rows,
                   "shared label exports the same geometry and SRID as a copied label");
            if (kind == CUGEO_GEOMETRY_CUDA_WKB) {
                auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
                cugeo_geometry_cuda_device_lease* lease{};
                check(cugeo_geometry_cuda_geometry_borrow_storage_device(labeled.value,
                    reinterpret_cast<CUstream>(f.stream), &view, &lease, &f.diagnostic), f.diagnostic);
                auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(view.geometry,
                    {view.family_mask, view.axes_mask}, f.native,
                    reinterpret_cast<CUstream>(f.stream), f.ordinal);
                Handle filled;
                const auto status = cugeo_geometry_cuda_geometry_fill_device(f.context, &shape,
                    cugeo::geometry::cuda::sdk_test::fill_from_spans, &view.geometry, &filled.value,
                    nullptr, &f.diagnostic);
                check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
                check(status, f.diagnostic);
                const auto roundtrip = f.wkb(filled.value, input_info.rows);
                expect(roundtrip.nulls == expected.nulls && roundtrip.rows == expected.rows,
                       "borrow/fill retains the source binding SRID");
            }
            auto* released = original_first ? &input.value : &labeled.value;
            cugeo_geometry_cuda_geometry_release(*released);
            *released = nullptr;
            auto* survivor = original_first ? labeled.value : input.value;
            expect(read(f, survivor).spans == before.spans, "either-first release keeps values readable");
            expect(info(f, survivor).identity.srid == (original_first ? 3857 : input_info.identity.srid),
                   "either-first release keeps the surviving SRID");
            if (original_first) {
                const auto after = f.wkb(survivor, input_info.rows);
                expect(after.nulls == expected.nulls && after.rows == expected.rows,
                       "label exports after releasing the original");
            }
        }
    }
    expect(owned(f) == baseline, "last source-label release returns accounted memory");
}

// A uniform relabel of a PER_VALUE WKB source, shared or copied, binds every
// present row to the requested SRID: no per-value label of the source
// survives into the output's storage view or its EWKB export.
void per_value_source_takes_one_label() {
    Fixture f;
    const std::vector<std::string> rows = {
        "0101000020E6100000000000000000F03F0000000000000040",
        "0101000020110F000000000000000008400000000000001040",
        "0101000000000000000000F03F0000000000000040",
        "",
    };
    std::vector<std::uint8_t> payload;
    std::vector<std::int64_t> offsets{0};
    for (const auto& row : rows) {
        const auto bytes = bytes_of(row);
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        offsets.push_back(static_cast<std::int64_t>(payload.size()));
    }
    const std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL};
    const std::vector<std::uint8_t> dimensions(rows.size(), CUGEO_GEOMETRY_CUDA_XY);
    const std::vector<std::uint8_t> families{1, 1, 1, 0};
    const std::vector<std::int32_t> labels{4326, 3857, 0, 0};
    auto source = descriptor<cugeo_geometry_cuda_geometry_desc>();
    source.kind = CUGEO_GEOMETRY_CUDA_WKB;
    source.rows = rows.size();
    source.parts = 3;
    source.vertices = 3;
    source.identity = identity(950, 0);
    source.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    source.states = states.data(); source.states_bytes = states.size();
    source.dimensions = dimensions.data(); source.dimensions_bytes = dimensions.size();
    source.families = families.data(); source.families_bytes = families.size();
    source.wkb_offsets = offsets.data(); source.wkb_offsets_bytes = offsets.size() * 8;
    source.wkb_payload = payload.data(); source.wkb_payload_bytes = payload.size();
    source.row_srid = labels.data(); source.row_srid_bytes = labels.size() * 4;
    auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(source, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY},
        f.native, reinterpret_cast<CUstream>(f.stream), f.ordinal);
    Handle input;
    check(cugeo_geometry_cuda_geometry_fill_device(f.context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                      &source, &input.value, nullptr, &f.diagnostic), f.diagnostic);
    std::vector<overlay_fixture::WkbRows> exports;
    for (const auto flags : {cugeo_geometry_cuda_geometry_relabel_flags{CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE},
                             cugeo_geometry_cuda_geometry_relabel_flags{0}}) {
        auto desc = request(f, identity(951, 2154));
        desc.flags = flags;
        Handle labeled;
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &desc, &labeled.value,
                                            nullptr, &f.diagnostic), f.diagnostic);
        const auto storage = read(f, labeled.value);
        expect(storage.geometry.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
                   storage.geometry.identity.srid == 2154 && !storage.geometry.row_srid &&
                   !storage.geometry.row_srid_bytes,
               "uniform relabel of per-value labels publishes no label span");
        exports.push_back(f.wkb(labeled.value, rows.size()));
        const auto& exported = exports.back();
        for (std::size_t row = 0; row < rows.size(); ++row) {
            if (rows[row].empty()) {
                expect(exported.nulls[row], "NULL row stays NULL");
                continue;
            }
            const auto& bytes = exported.rows[row];
            std::int32_t srid{};
            expect(bytes.size() >= 9 && bytes[0] == 1 && (bytes[4] & 0x20), "EWKB root carries an SRID");
            std::memcpy(&srid, bytes.data() + 5, 4);
            expect(srid == 2154, "every present row exports the relabeled SRID");
        }
    }
    expect(exports[0].nulls == exports[1].nulls && exports[0].rows == exports[1].rows,
           "shared and copied relabels of per-value labels export the same rows");
}

// With a stream-ordered device allocator, the input and a second output
// released while the copy waits behind the held producer stream: each
// release returns with the gate still held (outside the copy-synchronizing
// mode), passes its storage to the allocator's deallocate on the context
// stream and leaves owned_device_bytes, and the copy, queued before that
// deallocate, reads the input intact.
void releases_in_stream_order(bool wkb = false) {
    cugeo::geometry::cuda::test::HostAllocator host;
    const auto callbacks = host.callbacks();
    Fixture f(UINT64_C(512) << 20, UINT64_C(64) << 20, &callbacks);
    auto input = wkb ? filled_wkb(f) : decode(f, kRegionRows, CUGEO_GEOMETRY_CUDA_ANY, identity(400, 0));
    const auto before = read(f, input.value);
    const auto before_info = info(f, input.value);
    const auto id = identity(401, 4326);
    auto desc = request(f, id);
    Handle out, dropped;
    {
        StreamGate gate(std::chrono::seconds(20));
        if (!copy_synchronizes()) {
            buffer_fixture::checked(gate.hold(f.stream), "hold the producer stream");
            expect(gate.wait_entered(), "gate reached");
        }
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &desc, &out.value, nullptr,
                                            &f.diagnostic),
              f.diagnostic);
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, out.value, &desc, &dropped.value, nullptr,
                                            &f.diagnostic),
              f.diagnostic);
        const auto owned_before = owned(f);
        const auto live_before = host.live.load();
        cugeo_geometry_cuda_geometry_release(input.value);
        input.value = nullptr;
        cugeo_geometry_cuda_geometry_release(dropped.value);
        dropped.value = nullptr;
        expect(copy_synchronizes() || (gate.held() && !gate.expired()),
               "a release waited for the pending copy");
        expect(host.live.load() < live_before, "the releases deallocated nothing");
        expect(owned(f) < owned_before, "the releases left owned_device_bytes unchanged");
    }
    buffer_fixture::checked(cudaStreamSynchronize(f.stream), "gate passed");
    expect_relabeled(f, before, before_info, out.value, id, "input released while pending");
}

std::string linestring_hex(std::uint32_t vertices) {
    static const char* digits = "0123456789ABCDEF";
    std::vector<std::uint8_t> bytes{1, 2, 0, 0, 0};
    for (int i = 0; i < 4; ++i) bytes.push_back(std::uint8_t(vertices >> (8 * i)));
    for (std::uint32_t v = 0; v < vertices; ++v)
        for (const double ordinate : {double(v), double(v) * 0.5}) {
            std::uint8_t raw[8];
            std::memcpy(raw, &ordinate, 8);
            bytes.insert(bytes.end(), raw, raw + 8);
        }
    std::string hex;
    for (const auto byte : bytes) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    return hex;
}

// Without a device allocator the storage is a VMM mapping, which cannot be
// unmapped in stream order. A batch of inputs, each in a mapping of its own,
// is released while their copies wait behind the held producer stream: no
// input is unmapped before the releasing thread has retired the context
// stream, and it waits once for the whole batch, since the stream is idle
// after that wait. The interposers watch the releasing thread, and the gate
// opens once that thread has entered a stream synchronization, whatever the
// threads' scheduling. The outputs, released once all work has retired, are
// unmapped with no wait.
void unmaps_after_the_stream() {
    constexpr int kBatch = 16;
    Fixture f;
    std::vector<Handle> inputs(kBatch), outs(kBatch);
    std::vector<Storage> before;
    std::vector<cugeo_geometry_cuda_geometry_info> before_info;
    const auto id = identity(601, 4326);
    for (int i = 0; i < kBatch; ++i) {
        auto decoded = decode(f, {linestring_hex((1u << 17) + i)}, CUGEO_GEOMETRY_CUDA_ANY, identity(600, 0));
        std::swap(inputs[i].value, decoded.value);
        before.push_back(read(f, inputs[i].value));
        before_info.push_back(info(f, inputs[i].value));
    }
    auto desc = request(f, id);
    StreamGate gate(std::chrono::seconds(20));
    if (!copy_synchronizes()) {
        buffer_fixture::checked(gate.hold(f.stream), "hold the producer stream");
        expect(gate.wait_entered(), "gate reached");
    }
    for (int i = 0; i < kBatch; ++i)
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, inputs[i].value, &desc, &outs[i].value,
                                            nullptr, &f.diagnostic),
              f.diagnostic);
    arm();
    std::thread opener([&] {
        std::unique_lock<std::mutex> lock(g_release.mutex);
        g_release.changed.wait(lock,
                               [] { return g_release.synchronizations > 0 || g_release.returned; });
        lock.unlock();
        gate.open();
    });
    for (auto& input : inputs) {
        cugeo_geometry_cuda_geometry_release(input.value);
        input.value = nullptr;
    }
    disarm();
    opener.join();
    std::cout << "pending batch of " << kBatch << ": " << g_release.synchronizations
              << " waits, " << g_release.unmaps << " unmaps\n";
    expect(!gate.expired(), "the gate opened before its limit");
    expect(g_release.unmaps >= kBatch, "the releases unmapped too little");
    expect(copy_synchronizes() || g_release.early_unmaps == 0,
           "the release unmapped before retiring the context stream");
    expect(copy_synchronizes() || g_release.synchronizations == 1,
           "the batch waited " + std::to_string(g_release.synchronizations) + " times, not once");
    buffer_fixture::checked(cudaStreamSynchronize(f.stream), "gate passed");
    for (int i = 0; i < kBatch; ++i)
        expect_relabeled(f, before[i], before_info[i], outs[i].value, id,
                         "input unmapped after its copy");

    arm();
    for (auto& out : outs) {
        cugeo_geometry_cuda_geometry_release(out.value);
        out.value = nullptr;
    }
    disarm();
    std::cout << "retired batch of " << kBatch << ": " << g_release.synchronizations
              << " waits, " << g_release.unmaps << " unmaps\n";
    expect(g_release.unmaps >= kBatch, "the retired releases unmapped too little");
    expect(g_release.synchronizations == 0, "releases of retired storage waited " +
                                                std::to_string(g_release.synchronizations) +
                                                " times");
}

// CUGEO_GEOMETRY_CUDA_INTERSECTS of a Point column and a relabeled Intersects operand, row 0
// of each: 't', 'f' or 'n' (NULL).
char intersects(Fixture& f, cugeo_geometry_cuda_geometry* point, cugeo_geometry_cuda_geometry* regions) {
    const std::uint64_t target = 0;
    auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.targets = &target;
    request.target_count = 1;
    cugeo_geometry_cuda_result* result{};
    check(cugeo_geometry_cuda_evaluate_point_region(f.context, point, regions, &request, &result, nullptr,
                                      &f.diagnostic),
          f.diagnostic);
    std::uint8_t value = 0, valid = 0;
    const auto status = cugeo_geometry_cuda_result_copy_booleans_host(result, &value, &valid, 1, &f.diagnostic);
    cugeo_geometry_cuda_result_release(result);
    check(status, f.diagnostic);
    return valid ? (value ? 't' : 'f') : 'n';
}

Handle intersects_operand(Fixture& f, cugeo_geometry_cuda_geometry* input, cugeo_geometry_cuda_geometry_identity id) {
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND;
    request.identity = id;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    Handle out;
    check(cugeo_geometry_cuda_geometry_derive_device(f.context, input, &request, &out.value, nullptr,
                                       &f.diagnostic),
          f.diagnostic);
    return out;
}

// A relabeled Intersects operand keeps its rows' input families
// (contracts/intersects-operand.md) after its input is released: through a
// device allocator, later derives reuse the input's freed blocks, and the
// relabeled operand's answer stays the input operand's. Its first row is a
// self-crossing pentagram MultiPolygon, kept as stored beside an imaged
// collection row: its input family selects the ring rule, which holds the
// centre POINT(2 3) the region rule of any other input family leaves
// outside.
void relabeled_operand_keeps_input_families() {
    cugeo::geometry::cuda::test::HostAllocator host;
    const auto callbacks = host.callbacks();
    Fixture f(UINT64_C(512) << 20, UINT64_C(64) << 20, &callbacks);
    const std::string pentagram =
        "0300000001000000060000000000000000000040000000000000"
        "00c00000000000001440000000000000204000000000000008c0000000000000"
        "00400000000000001c400000000000000040000000000000f0bf000000000000"
        "2040000000000000004000000000000000c0";
    const std::string collection = "01070000000100000001" + pentagram;
    const std::string multipolygon = "01060000000100000001" + pentagram;
    const std::string far_point =
        "010700000001000000010100000000000000000034400000000000003440";
    const auto id = identity(410, 0);
    auto derived = identity(411, 0), relabel = identity(412, 0);
    derived.assurance = relabel.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    auto point = decode(f, {"010100000000000000000000400000000000000840"}, CUGEO_GEOMETRY_CUDA_ANY, id);
    Handle relabeled;
    char before = 0;
    {
        auto input = decode(f, {multipolygon, far_point}, CUGEO_GEOMETRY_CUDA_ANY, id);
        auto operand = intersects_operand(f, input.value, derived);
        before = intersects(f, point.value, operand.value);
        auto desc = request(f, relabel);
        check(cugeo_geometry_cuda_geometry_relabel_device(f.context, operand.value, &desc, &relabeled.value,
                                            nullptr, &f.diagnostic),
              f.diagnostic);
    }
    std::vector<Handle> later;
    for (int i = 0; i < 8; ++i) {
        auto input = decode(f, {collection, far_point}, CUGEO_GEOMETRY_CUDA_ANY, id);
        later.push_back(intersects_operand(f, input.value, derived));
    }
    const auto after = intersects(f, point.value, relabeled.value);
    expect(before != 'n' && after == before,
           std::string("relabeled operand answer ") + after + ", input operand's " + before);
}

void refuses_malformed_requests() {
    Fixture f;
    auto input = decode(f, kPointRows, CUGEO_GEOMETRY_CUDA_POINT, identity(500, 0));
    auto refused = [&](cugeo_geometry_cuda_cuda_geometry_relabel_desc desc, cugeo_geometry_cuda_status status,
                       const std::string& what) {
        cugeo_geometry_cuda_geometry* out = reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        const auto got = cugeo_geometry_cuda_geometry_relabel_device(f.context, input.value, &desc, &out,
                                                       nullptr, &f.diagnostic);
        expect(got == status && out == nullptr, what + ": status " + std::to_string(got));
    };
    auto desc = request(f, identity(501, 4326));
    desc.flags = 2;
    refused(desc, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown flags");
    desc = request(f, identity(501, 4326));
    desc.reserved[1] = 1;
    refused(desc, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero reserved field");
    desc = request(f, identity(501, 4326));
    desc.device_ordinal = f.ordinal + 1;
    refused(desc, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "another device");

    auto unchecked = identity(502, 0);
    unchecked.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    unchecked.assurance_hi = unchecked.assurance_lo = 0;
    auto missing = decode(f, kPointRows, CUGEO_GEOMETRY_CUDA_POINT, unchecked);
    cugeo_geometry_cuda_geometry* out = reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
    desc = request(f, identity(503, 4326));
    expect(cugeo_geometry_cuda_geometry_relabel_device(f.context, missing.value, &desc, &out, nullptr,
                                         &f.diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               out == nullptr,
           "a VALID output needs a VALID input");
    auto downgraded = identity(503, 4326);
    downgraded.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    downgraded.assurance_hi = downgraded.assurance_lo = 0;
    desc = request(f, downgraded);
    Handle kept;
    check(cugeo_geometry_cuda_geometry_relabel_device(f.context, missing.value, &desc, &kept.value, nullptr,
                                        &f.diagnostic),
          f.diagnostic);
    expect(info(f, kept.value).identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
           "an unchecked input relabels as unchecked");
}

}  // namespace

int main() {
    try {
        source_labels_share_storage();
        per_value_source_takes_one_label();
        relabels_every_row_without_waiting();
        relabels_gathered_wkb();
        relabels_gathered_wkb(true);
        relabels_non_finite_rows();
        releases_in_stream_order();
        releases_in_stream_order(true);
        unmaps_after_the_stream();
        relabeled_operand_keeps_input_families();
        refuses_malformed_requests();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS geometry_relabel\n";
    return 0;
}
