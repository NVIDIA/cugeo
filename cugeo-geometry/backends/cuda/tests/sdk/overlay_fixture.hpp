// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the test-side harness of cugeo_geometry_cuda_geometry_overlay_device shared by the
// overlay tests: a context and stream, region uploads of WKB rows, the
// overlay call with row selections and a contact span, the output rows read
// back as polygons or as the SDK's EWKB export, a reader of that EWKB into
// a result's members, SDK measures of the rows, and the region-pair areas
// of selected pairs.
// Does not own: fixtures, expected answers or comparisons beyond exact
// sequence equality (each test owns its oracle).

#include "cugeo/geometry/cuda/cuda_interop.h"
#include "tests/geometry/buffer_fixture.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace overlay_fixture {

using namespace buffer_fixture;

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

// A failed SDK call: its status, and the diagnostic in what().
struct Failure : std::runtime_error {
    cugeo_geometry_cuda_status status;
    Failure(cugeo_geometry_cuda_status s, const cugeo_geometry_cuda_diagnostic& diagnostic)
        : std::runtime_error(std::to_string(s) + ": " + diagnostic.message), status(s) {}
};

inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw Failure(status, diagnostic);
}

inline cugeo_geometry_cuda_geometry_identity identity(uint64_t value, int32_t srid = 4326) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = value + 1;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = srid;
    return result;
}

struct Handle {
    cugeo_geometry_cuda_geometry* value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle(Handle&& o) noexcept : value(o.value) { o.value = nullptr; }
    ~Handle() { cugeo_geometry_cuda_geometry_release(value); }
};

inline const std::vector<std::string> kOperations = {"intersection", "difference", "union",
                                              "symdifference"};

// Rows of the SDK's region storage, read back.
struct Rows {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, families;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    std::vector<Polygon> polygons(uint64_t row) const {
        std::vector<Polygon> out;
        for (uint64_t p = row_parts[row]; p < row_parts[row + 1]; ++p) {
            Polygon polygon;
            for (uint64_t r = part_rings[p]; r < part_rings[p + 1]; ++r) {
                Ring ring;
                for (uint64_t v = ring_coordinates[r]; v < ring_coordinates[r + 1]; ++v)
                    ring.push_back({coordinates[4 * v], coordinates[4 * v + 1]});
                polygon.push_back(ring);
            }
            out.push_back(polygon);
        }
        return out;
    }
};

// A result as its members in order: a Polygon, LineString or Point root
// is its own one member, a Multi or GeometryCollection root its members (a
// collection holding a collection is refused). A Polygon member's rings, a
// LineString's one ring of its points, a Point's one ring of one point; an
// EMPTY member has no ring.
struct Member {
    uint8_t family = 0;
    std::vector<Ring> rings;
};
struct Result {
    uint8_t family = 0;
    std::vector<Member> members;
    bool empty() const {
        return std::all_of(members.begin(), members.end(),
                           [](const Member& m) { return m.rings.empty(); });
    }
};

// Little-endian XY EWKB or ISO WKB (an EWKB root SRID is skipped).
class ResultReader {
  public:
    explicit ResultReader(const std::vector<uint8_t>& bytes) : bytes_(bytes) {}
    Result read() {
        Result r;
        const uint32_t family = header(true);
        r.family = uint8_t(family);
        if (family <= 3) {
            r.members.push_back(member(family));
        } else {
            const uint32_t count = value<uint32_t>();
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t inner = header(false);
                expect(inner <= 3 && (family == 7 || inner == family - 3),
                       "result WKB member of another type");
                r.members.push_back(member(inner));
            }
        }
        expect(at_ == bytes_.size(), "trailing result WKB bytes");
        return r;
    }

  private:
    template <class T>
    T value() {
        expect(at_ + sizeof(T) <= bytes_.size(), "truncated result WKB");
        T v;
        std::memcpy(&v, bytes_.data() + at_, sizeof(T));
        at_ += sizeof(T);
        return v;
    }
    uint32_t header(bool root) {
        expect(value<uint8_t>() == 1, "result WKB must be little-endian");
        uint32_t type = value<uint32_t>();
        if (root && (type & 0x20000000u)) {
            (void)value<uint32_t>();
            type &= ~0x20000000u;
        }
        expect(type >= 1 && type <= 7, "result WKB must be XY Point..GeometryCollection");
        return type;
    }
    Ring points(uint32_t count) {
        Ring ring(count);
        for (auto& p : ring) {
            p.x = value<double>();
            p.y = value<double>();
        }
        return ring;
    }
    Member member(uint32_t family) {
        Member m;
        m.family = uint8_t(family);
        if (family == 1) {
            const Ring p = points(1);
            if (!(std::isnan(p[0].x) && std::isnan(p[0].y))) m.rings.push_back(p);
        } else if (family == 2) {
            const Ring line = points(value<uint32_t>());
            if (!line.empty()) m.rings.push_back(line);
        } else {
            m.rings.resize(value<uint32_t>());
            for (auto& ring : m.rings) ring = points(value<uint32_t>());
        }
        return m;
    }
    const std::vector<uint8_t>& bytes_;
    size_t at_ = 0;
};

// Each exported row's bytes, and whether it is NULL.
struct WkbRows {
    std::vector<std::vector<uint8_t>> rows;
    std::vector<bool> nulls;
};

inline bool same_sequence(const std::vector<Polygon>& a, const std::vector<Polygon>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        for (size_t r = 0; r < a[i].size(); ++r)
            if (a[i][r].size() != b[i][r].size() ||
                !std::equal(a[i][r].begin(), a[i][r].end(), b[i][r].begin()))
                return false;
    }
    return true;
}

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    int32_t ordinal{};
    // The assurance upload() declares for its rows.
    cugeo_geometry_cuda_assurance upload_assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    // Per-row SRID labels upload() declares PER_VALUE when not empty.
    std::vector<int32_t> upload_labels;
    cudaStream_t stream{};
    // device_bytes: the context's owned device memory; host_bytes: its host
    // output budget; allocator: its device allocator (null: VMM).
    explicit Fixture(uint64_t device_bytes = UINT64_C(512) << 20,
                     uint64_t host_bytes = UINT64_C(64) << 20,
                     const cugeo_geometry_cuda_device_allocator* allocator = nullptr) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = device_bytes;
        options.device_allocator = allocator;

        options.host_output_bytes = host_bytes;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }
    ~Fixture() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    // Rows of WKB hex ("" for a NULL row).
    Handle upload(const std::vector<std::string>& wkb, int32_t srid = 4326) {
        HostColumn h;
        for (const auto& hex : wkb) {
            if (hex.empty()) h.add_null();
            else h.add(parse_wkb_hex(hex));
        }
        return upload(h, srid);
    }
    Handle upload(const HostColumn& h, int32_t srid = 4326) {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = CUGEO_GEOMETRY_CUDA_REGION;
        d.rows = h.states.size();
        d.parts = h.part_rings.size() - 1;
        d.rings = h.ring_coordinates.size() - 1;
        d.vertices = h.coordinates.size() / 4;
        d.coordinate_stride_bytes = 32;
        d.coordinates_bytes = h.coordinates.size() * 8;
        d.states_bytes = d.dimensions_bytes = d.families_bytes = d.rows;
        d.row_parts_bytes = h.row_parts.size() * 8;
        d.part_rings_bytes = h.part_rings.size() * 8;
        d.ring_coordinates_bytes = h.ring_coordinates.size() * 8;
        d.coordinates = h.coordinates.data();
        d.states = h.states.data();
        d.dimensions = h.dimensions.data();
        d.families = h.families.data();
        d.row_parts = h.row_parts.data();
        d.part_rings = h.part_rings.data();
        d.ring_coordinates = h.ring_coordinates.data();
        d.identity = identity(100, srid);
        d.identity.assurance = upload_assurance;
        if (upload_assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID) d.identity.assurance_hi = d.identity.assurance_lo = 0;
        if (!upload_labels.empty()) {
            d.identity.srid = 0;
            d.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
            d.row_srid = upload_labels.data();
            d.row_srid_bytes = upload_labels.size() * sizeof(int32_t);
        }
        Handle out;
        check(cugeo_geometry_cuda_geometry_upload(context, &d, &out.value, &diagnostic), diagnostic);
        return out;
    }
    // Overlays left/right at the selected rows; contacts receives the
    // contact bytes and stats the call's statistics when not null.
    cugeo_geometry_cuda_status overlay(cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, uint32_t operation,
                         const std::vector<uint64_t>* left_rows,
                         const std::vector<uint64_t>* right_rows, uint64_t count,
                         std::vector<uint8_t>* contacts, Handle& out, int32_t srid = 4326,
                         cugeo_geometry_cuda_stats* stats = nullptr) {
        DeviceArray<uint64_t> l(left_rows ? *left_rows : std::vector<uint64_t>{}, stream);
        DeviceArray<uint64_t> r(right_rows ? *right_rows : std::vector<uint64_t>{}, stream);
        DeviceArray<uint8_t> c(count);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
        request.operation = operation;
        request.count = count;
        if (left_rows) {
            request.left_rows = l.data;
            request.left_rows_bytes = 8 * count;
        }
        if (right_rows) {
            request.right_rows = r.data;
            request.right_rows_bytes = 8 * count;
        }
        if (contacts) {
            request.contacts = c.data;
            request.contacts_bytes = count;
        }
        request.identity = identity(200, srid);
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        const auto status = cugeo_geometry_cuda_geometry_overlay_device(context, left, right, &request,
                                                          &out.value, stats, &diagnostic);
        if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && contacts) *contacts = c.host(count);
        return status;
    }
    Rows rows(cugeo_geometry_cuda_geometry* geometry) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, reinterpret_cast<CUstream>(stream),
                                                   &view, &lease, &diagnostic),
              diagnostic);
        checked(cudaStreamSynchronize(stream), "sync");
        const auto& g = view.geometry;
        auto get = [](const auto* p, uint64_t bytes, auto zero) {
            using T = decltype(zero);
            std::vector<T> out(bytes / sizeof(T));
            if (bytes) checked(cudaMemcpy(out.data(), p, bytes, cudaMemcpyDeviceToHost), "down");
            return out;
        };
        Rows out;
        out.coordinates = get(g.coordinates, g.coordinates_bytes, 0.0);
        out.states = get(g.states, g.states_bytes, uint8_t{});
        out.families = get(g.families, g.families_bytes, uint8_t{});
        out.row_parts = get(g.row_parts, g.row_parts_bytes, uint64_t{});
        out.part_rings = get(g.part_rings, g.part_rings_bytes, uint64_t{});
        out.ring_coordinates = get(g.ring_coordinates, g.ring_coordinates_bytes, uint64_t{});
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
        return out;
    }
    cugeo_geometry_cuda_geometry_kind kind(cugeo_geometry_cuda_geometry* geometry) {
        auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
        check(cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, &diagnostic), diagnostic);
        return info.kind;
    }
    template <class T>
    static std::vector<T> download(const T* data, uint64_t count) {
        std::vector<T> out(count);
        if (count)
            checked(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost),
                    "download");
        return out;
    }
    template <class Read>
    auto storage(cugeo_geometry_cuda_geometry* geometry, Read read) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, reinterpret_cast<CUstream>(stream),
                                                   &view, &lease, &diagnostic),
              diagnostic);
        checked(cudaStreamSynchronize(stream), "sync");
        auto out = read(view.geometry);
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
        return out;
    }
    // A WKB column's NaN-Point claims and row states, from its storage.
    std::vector<uint64_t> claims(cugeo_geometry_cuda_geometry* geometry) {
        return storage(geometry, [](const cugeo_geometry_cuda_geometry_desc& g) {
            return download(g.wkb_nan_points, g.wkb_nan_points_bytes / 8);
        });
    }
    std::vector<uint8_t> states(cugeo_geometry_cuda_geometry* geometry) {
        return storage(geometry, [](const cugeo_geometry_cuda_geometry_desc& g) {
            return download(g.states, g.states_bytes);
        });
    }
    // The rows as the SDK's blocking EWKB export writes them.
    WkbRows wkb(cugeo_geometry_cuda_geometry* geometry, uint64_t count) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
        request.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
        request.row_count = count;
        ArrowSchema schema{};
        ArrowDeviceArray array{};
        check(cugeo_geometry_cuda_geometry_export_arrow_device(context, geometry, &request, &schema, &array,
                                                 nullptr, nullptr, &diagnostic),
              diagnostic);
        struct Release {
            ArrowSchema& schema;
            ArrowDeviceArray& array;
            ~Release() {
                if (schema.release) schema.release(&schema);
                if (array.array.release) array.array.release(&array.array);
            }
        } release{schema, array};
        const auto& a = array.array;
        std::vector<int64_t> offsets(count + 1);
        checked(cudaMemcpy(offsets.data(), a.buffers[1], offsets.size() * 8,
                           cudaMemcpyDeviceToHost),
                "export offsets");
        std::vector<uint8_t> payload(size_t(offsets[count]));
        if (!payload.empty())
            checked(cudaMemcpy(payload.data(), a.buffers[2], payload.size(),
                               cudaMemcpyDeviceToHost),
                    "export payload");
        std::vector<uint8_t> validity((count + 7) / 8, 0xff);
        if (a.null_count != 0 && a.buffers[0])
            checked(cudaMemcpy(validity.data(), a.buffers[0], validity.size(),
                               cudaMemcpyDeviceToHost),
                    "export validity");
        WkbRows out;
        for (uint64_t i = 0; i < count; ++i) {
            out.nulls.push_back(!(validity[i / 8] >> (i % 8) & 1));
            out.rows.emplace_back(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]);
        }
        return out;
    }
    // cugeo_geometry_cuda_measure_region_pair_areas_device over the selected pairs: its
    // status, and on success each pair's overlap and its validity.
    struct PairAreas {
        cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
        std::string message;
        std::vector<double> area1, area2, overlap;
        std::vector<uint8_t> overlap_valid;
    };
    PairAreas pair_areas(cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
                         const std::vector<uint64_t>& left_rows,
                         const std::vector<uint64_t>& right_rows) {
        const uint64_t n = left_rows.size();
        DeviceArray<uint64_t> l(left_rows, stream), r(right_rows, stream);
        auto request = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
        request.count = n;
        request.left_rows = l.data;
        request.right_rows = r.data;
        request.left_rows_bytes = request.right_rows_bytes = 8 * n;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        cugeo_geometry_cuda_result* result{};
        PairAreas out;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        out.status = cugeo_geometry_cuda_measure_region_pair_areas_device(context, left, right, &request,
                                                            &result, nullptr, &diagnostic);
        if (out.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            out.message = diagnostic.message;
            return out;
        }
        std::vector<uint64_t> a(n), b(n);
        std::vector<uint8_t> valid1(n), valid2(n);
        out.area1.resize(n);
        out.area2.resize(n);
        out.overlap.resize(n);
        out.overlap_valid.resize(n);
        const auto copied = cugeo_geometry_cuda_result_copy_region_pair_areas_host(
            result, a.data(), b.data(), out.area1.data(), out.area2.data(), out.overlap.data(),
            valid1.data(), valid2.data(), out.overlap_valid.data(), n, &diagnostic);
        cugeo_geometry_cuda_result_release(result);
        check(copied, diagnostic);
        return out;
    }
    template <class T>
    std::vector<T> measure(cugeo_geometry_cuda_geometry* geometry, uint32_t kind, uint64_t rows) {
        DeviceArray<T> values(rows);
        DeviceArray<uint8_t> valid(rows);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        request.measure = kind;
        request.values = values.data;
        request.values_bytes = rows * sizeof(T);
        request.valid = valid.data;
        request.valid_bytes = rows;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        check(cugeo_geometry_cuda_geometry_measure_device(context, geometry, &request, nullptr, &diagnostic),
              diagnostic);
        return values.host(rows);
    }
};

}  // namespace overlay_fixture
