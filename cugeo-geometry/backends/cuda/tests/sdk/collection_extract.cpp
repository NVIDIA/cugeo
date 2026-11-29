// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Expected EWKB and Point-rule predicates are retained SQL spatial extension
// 3.6.4 captures in tests/geometry/fixtures/collection-extract. A computed
// NONEMPTY Point with NaN XY must be composed: WKB alone reads it as EMPTY.
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime_api.h>

#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Record {
    const char *name, *input, *ndr, *xdr, *point, *linestring, *polygon;
    int srid, empty, point_vertices, linestring_vertices, polygon_vertices;  // -1 for the NULL case
    double area;
};
#include "collection_extract_records.hpp"

// One row of the Point rule fixture: its name, its NDR EWKB (nullptr for
// NULL) and pinned ST_Intersects against every row, in order: t, f or n.
struct PointRuleRow {
    const char *name, *ndr, *intersects;
};
#include "collection_point_rule.hpp"

int failures = 0;
uint64_t checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL " << what << "\n";
    }
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);
    return value;
}

void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

cugeo_geometry_cuda_geometry_identity identity(uint64_t value, int32_t srid) {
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
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& o) noexcept : value(o.value) { o.value = nullptr; }
    Handle& operator=(Handle&& o) noexcept {
        std::swap(value, o.value);
        return *this;
    }
    ~Handle() { cugeo_geometry_cuda_geometry_release(value); }
};

template <class T>
struct DeviceArray {
    T* data = nullptr;
    DeviceArray(const std::vector<T>& host, cudaStream_t stream) {
        if (host.empty()) return;
        checked(cudaMalloc(reinterpret_cast<void**>(&data), host.size() * sizeof(T)), "cudaMalloc");
        checked(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream),
                "upload");
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }
};

std::vector<uint8_t> bytes_of(const char* hex) {
    std::vector<uint8_t> out;
    for (size_t i = 0; hex[i]; i += 2) out.push_back(uint8_t(std::stoul(std::string(hex + i, 2), nullptr, 16)));
    return out;
}

std::string hex_of(const uint8_t* data, size_t size) {
    std::string out;
    for (size_t i = 0; i < size; ++i) {
        out += "0123456789abcdef"[data[i] >> 4];
        out += "0123456789abcdef"[data[i] & 15];
    }
    return out;
}

// One column's rows as EWKB NDR hex; nullopt is NULL.
using Rows = std::vector<std::optional<std::string>>;

std::string show(const std::optional<std::string>& row) { return row ? *row : "NULL"; }

// The first differing row of got and want, or "" when they are equal.
std::string differ(const Rows& got, const Rows& want) {
    if (got.size() != want.size())
        return "row count " + std::to_string(got.size()) + " != " + std::to_string(want.size());
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i]) return "row " + std::to_string(i) + ": " + show(got[i]) + " != " + show(want[i]);
    return "";
}

uint32_t u32_at(const std::string& hex, size_t byte) {
    uint32_t value = 0;
    for (int i = 3; i >= 0; --i) value = value << 8 | uint32_t(std::stoul(hex.substr(2 * (byte + i), 2), nullptr, 16));
    return value;
}
uint32_t members(const std::string& multi) { return u32_at(multi, 5); }
// An XY little-endian MultiPolygon without its last member.
std::string drop_last_polygon(const std::string& multi) {
    size_t at = 9, last = 9;
    for (uint32_t m = 0; m < members(multi); ++m) {
        last = at;
        const uint32_t rings = u32_at(multi, at + 5);
        at += 9;
        for (uint32_t r = 0; r < rings; ++r) at += 4 + 16 * size_t(u32_at(multi, at));
    }
    std::string out = multi.substr(0, 2 * last);
    const uint32_t count = members(multi) - 1;
    char word[9];
    std::snprintf(word, sizeof(word), "%02x%02x%02x%02x", count & 255, count >> 8 & 255, count >> 16 & 255, count >> 24);
    return out.replace(10, 8, word);
}

const char* extracted(const Record& r, uint32_t family) {
    return family == 1 ? r.point : family == 2 ? r.linestring : r.polygon;
}
int vertices_of(const Record& r, uint32_t family) {
    return family == 1 ? r.point_vertices : family == 2 ? r.linestring_vertices : r.polygon_vertices;
}
// Whether the record's input is computed by an operation rather than spelled in EWKT.
bool composed(const Record& r) {
    return std::strcmp(r.input, "NULL") != 0 && std::strncmp(r.input, "ST_GeomFromEWKT(", 16) != 0;
}

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    int32_t ordinal{};
    cudaStream_t stream{};
    Fixture() {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(1) << 30;
        options.host_output_bytes = UINT64_C(64) << 20;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        must(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &diagnostic));
        must(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic));
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    void must(cugeo_geometry_cuda_status status) {
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
    }
    uint64_t owned_bytes() {
        auto info = descriptor<cugeo_geometry_cuda_memory_info>();
        must(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic));
        return info.owned_device_bytes;
    }
    cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_geometry* g) {
        auto out = descriptor<cugeo_geometry_cuda_geometry_info>();
        must(cugeo_geometry_cuda_geometry_get_info(context, g, &out, &diagnostic));
        return out;
    }
    // The CUGEO_GEOMETRY_CUDA_ANY decode of the records (hex, nullptr for NULL).
    Handle decode(const std::vector<const char*>& hex, int32_t srid,
                  uint32_t assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                  cugeo_geometry_cuda_srid_mode mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
        std::vector<uint8_t> payload, validity((hex.size() + 7) / 8, 0);
        std::vector<int32_t> offsets{0};
        for (size_t i = 0; i < hex.size(); ++i) {
            if (hex[i]) {
                const auto row = bytes_of(hex[i]);
                payload.insert(payload.end(), row.begin(), row.end());
                validity[i / 8] |= uint8_t(1u << (i % 8));
            }
            offsets.push_back(int32_t(payload.size()));
        }
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_ANY;
        in.rows = hex.size();
        in.payload = payload.empty() ? nullptr : payload.data();
        in.payload_bytes = payload.size();
        in.offsets = offsets.data();
        in.offsets_bytes = offsets.size() * 4;
        in.validity = validity.data();
        in.validity_bytes = validity.size();
        in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        in.identity = identity(100, srid);
        in.identity.assurance = assurance;
        in.identity.srid_mode = mode;
        if (mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) in.flags |= CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID;
        Handle out;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        must(cugeo_geometry_cuda_geometry_decode_wkb_host(context, &in, &out.value, nullptr, &diagnostic));
        return out;
    }
    // g's rows as EWKB NDR (the root carries g's SRID when nonzero).
    Rows exported(cugeo_geometry_cuda_geometry* g) {
        const uint64_t rows = info(g).rows;
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
        request.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
        request.row_count = rows;
        ArrowSchema schema{};
        ArrowDeviceArray array{};
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        must(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &request, &schema, &array, nullptr, nullptr,
                                                &diagnostic));
        auto out=read_array(array,rows);
        if (schema.release) schema.release(&schema);
        if (array.array.release) array.array.release(&array.array);
        return out;
    }
    Rows read_array(const ArrowDeviceArray& array,uint64_t rows) {
        const ArrowArray& a = array.array;
        std::vector<int64_t> offsets(rows + 1);
        std::vector<uint8_t> validity((rows + 7) / 8, 0xff);
        checked(cudaMemcpy(offsets.data(), a.buffers[1], offsets.size() * 8, cudaMemcpyDeviceToHost), "offsets");
        if (a.buffers[0] && !validity.empty())
            checked(cudaMemcpy(validity.data(), a.buffers[0], validity.size(), cudaMemcpyDeviceToHost), "validity");
        std::vector<uint8_t> payload(size_t(offsets.back()));
        if (!payload.empty())
            checked(cudaMemcpy(payload.data(), a.buffers[2], payload.size(), cudaMemcpyDeviceToHost), "payload");
        Rows out;
        for (uint64_t i = 0; i < rows; ++i) {
            if ((validity[i / 8] >> (i % 8)) & 1)
                out.emplace_back(hex_of(payload.data() + offsets[i], size_t(offsets[i + 1] - offsets[i])));
            else
                out.emplace_back();
        }
        return out;
    }
    struct Call {
        cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
        Handle out;
    };
    template <class T>
    cugeo_geometry_cuda_status measure(cugeo_geometry_cuda_geometry* g, uint32_t kind, uint64_t rows, const std::vector<uint8_t>* selected,
                         std::vector<T>& values, std::vector<uint8_t>& valid) {
        DeviceArray<T> d_values(std::vector<T>(rows), stream);
        DeviceArray<uint8_t> d_valid(std::vector<uint8_t>(rows), stream);
        DeviceArray<uint8_t> d_selected(selected ? *selected : std::vector<uint8_t>{}, stream);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        request.measure = kind;
        request.values = d_values.data;
        request.values_bytes = rows * sizeof(T);
        request.valid = d_valid.data;
        request.valid_bytes = rows;
        if (selected) {
            request.selected = d_selected.data;
            request.selected_bytes = selected->size();
        }
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto status = cugeo_geometry_cuda_geometry_measure_device(context, g, &request, nullptr, &diagnostic);
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
        values.resize(rows);
        valid.resize(rows);
        checked(cudaMemcpy(values.data(), d_values.data, rows * sizeof(T), cudaMemcpyDeviceToHost), "values");
        checked(cudaMemcpy(valid.data(), d_valid.data, rows, cudaMemcpyDeviceToHost), "valid");
        return status;
    }
    Call extract(cugeo_geometry_cuda_geometry* input, uint32_t family, int32_t srid, const std::vector<uint64_t>* rows,
                 const std::vector<uint8_t>* selected, uint64_t count,
                 const std::function<void(cugeo_geometry_cuda_cuda_geometry_collection_extract_desc&)>& edit = {}) {
        DeviceArray<uint64_t> d_rows(rows ? *rows : std::vector<uint64_t>{}, stream);
        DeviceArray<uint8_t> d_selected(selected ? *selected : std::vector<uint8_t>{}, stream);
        DeviceArray<uint64_t> failure(std::vector<uint64_t>{0},stream);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
        request.failure=failure.data;
        request.family = family;
        request.count = count;
        if (rows) {
            request.rows = d_rows.data;
            request.rows_bytes = 8 * rows->size();
        }
        if (selected) {
            request.selected = d_selected.data;
            request.selected_bytes = selected->size();
        }
        request.identity = identity(900, srid);
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        if (edit) edit(request);
        Call call;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call.status = cugeo_geometry_cuda_geometry_collection_extract_device(context, input, &request, &call.out.value, &stats,
                                                               &diagnostic);
        if (call.status==CUGEO_GEOMETRY_CUDA_SUCCESS) {
            auto facts=descriptor<cugeo_geometry_cuda_geometry_info>();
            call.status=cugeo_geometry_cuda_geometry_get_info(context,call.out.value,&facts,&diagnostic);
            if (call.status) call.out=Handle();
        }
        return call;
    }
};

// The records of one SRID that WKB spells, NULL included in the SRID 0 group.
std::map<int, std::vector<const Record*>> by_srid() {
    std::map<int, std::vector<const Record*>> out;
    for (const auto& r : records)
        if (!composed(r)) out[r.srid < 0 ? 0 : r.srid].push_back(&r);
    return out;
}

// The family of a non-NULL record: the low byte of its NDR EWKB type word.
uint32_t family_of(const Record& r) { return bytes_of(r.ndr)[1]; }
bool collection(const Record& r) { return r.ndr && family_of(r) == 7; }

Rows want(const std::vector<const Record*>& group, const char* Record::*field) {
    Rows out;
    for (const auto* r : group) out.push_back(r->*field ? std::optional<std::string>(r->*field) : std::nullopt);
    return out;
}

Rows want_extracted(const std::vector<const Record*>& group, uint32_t family) {
    Rows out;
    for (const auto* r : group) {
        const char* row = r ? extracted(*r, family) : nullptr;
        out.push_back(row ? std::optional<std::string>(row) : std::nullopt);
    }
    return out;
}

void per_value_rows(Fixture& f) {
    std::vector<const Record*> source;
    for (const auto& record : records) if (!composed(record)) source.push_back(&record);
    expect(source.size() > 4, "nonempty stored extraction corpus");
    const auto count = source.size();
    std::vector<uint64_t> rows(count + 3);
    std::vector<uint8_t> selected(rows.size());
    std::vector<const Record*> mapped;
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = i == 2 ? UINT64_MAX : count - 1 - i % count;
        selected[i] = i % 5 != 0;
        mapped.push_back(selected[i] && rows[i] != UINT64_MAX ? source[rows[i]] : nullptr);
    }
    const std::vector<uint64_t> again{count, 1, 1, UINT64_MAX, 0};
    std::vector<const Record*> remapped;
    for (auto row : again) remapped.push_back(row == UINT64_MAX ? nullptr : mapped[row]);
    const auto per_value = [](auto& request) { request.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE; };
    for (const char* Record::*order : {&Record::ndr, &Record::xdr}) {
        std::vector<const char*> hex;
        for (auto* record : source) hex.push_back(record->*order);
        auto input = f.decode(hex, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
        expect(differ(f.exported(input.value), want(source, &Record::ndr)).empty(),
               "per-value stored source labels");
        for (uint32_t family : {1u, 2u, 3u}) {
            for (size_t prefix : {size_t{0}, count - 1, count}) {
                auto call = f.extract(input.value, family, 0, nullptr, nullptr, prefix, per_value);
                f.must(call.status);
                std::vector<const Record*> chosen(source.begin(), source.begin() + prefix);
                expect(differ(f.exported(call.out.value), want_extracted(chosen, family)).empty(),
                       "per-value extraction prefix");
            }
            auto call = f.extract(input.value, family, 0, &rows, &selected, rows.size(), per_value);
            f.must(call.status);
            expect(differ(f.exported(call.out.value), want_extracted(mapped, family)).empty(),
                   "per-value extraction selection/NULL/duplicates");
            auto chained = f.extract(call.out.value, family, 0, &again, nullptr, again.size(), per_value);
            f.must(chained.status);
            expect(differ(f.exported(chained.out.value), want_extracted(remapped, family)).empty(),
                   "per-value extraction of mapped storage");
            if (family != 3) continue;
            // Valid XY polygon rows are unchanged by MakeValid.
            std::vector<uint64_t> valid_rows{UINT64_MAX};
            std::vector<const Record*> valid_expected{nullptr};
            for (size_t row = 0; row < mapped.size(); ++row) {
                const auto* record = mapped[row];
                if (record && (std::strcmp(record->name, "polygon") == 0 ||
                               std::strcmp(record->name, "polygon_srid") == 0 ||
                               std::strcmp(record->name, "multipolygon") == 0 ||
                               std::strcmp(record->name, "polygon_empty") == 0)) {
                    valid_rows.push_back(row); valid_expected.push_back(record);
                    valid_rows.push_back(row); valid_expected.push_back(record);
                }
            }
            expect(valid_rows.size() > 1, "stored valid polygon selection");
            DeviceArray<uint64_t> selection(valid_rows, f.stream);
            auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_make_valid_desc>();
            request.count = valid_rows.size(); request.rows = selection.data;
            request.rows_bytes = valid_rows.size() * sizeof(uint64_t);
            request.identity = identity(901, 0); per_value(request);
            request.cuda_context = f.native; request.device_ordinal = f.ordinal;
            request.producer_stream = reinterpret_cast<CUstream>(f.stream);
            Handle valid;
            f.must(cugeo_geometry_cuda_geometry_make_valid_device(f.context, call.out.value, &request,
                                                     &valid.value, nullptr, &f.diagnostic));
            expect(differ(f.exported(valid.value), want_extracted(valid_expected, family)).empty(),
                   "per-value MakeValid of mapped polygon rows");
        }
    }
}

// Decode of each group, NDR and XDR, then the column without its
// GeometryCollection rows; extraction of every row for each family.
void reference(Fixture& f) {
    for (const auto& [srid, all] : by_srid()) {
        std::vector<const Record*> plain;
        for (const auto* r : all)
            if (!collection(*r)) plain.push_back(r);
        for (const auto* group : std::vector<const std::vector<const Record*>*>{&all, &plain}) {
            const bool collections = group->size() != plain.size();
            if (group->empty() || (group == &plain && !collections && plain.size() == all.size())) continue;
            for (const char* Record::*order : {&Record::ndr, &Record::xdr}) {
                std::vector<const char*> hex;
                for (const auto* r : *group) hex.push_back(r->*order);
                const std::string what = "SRID " + std::to_string(srid) + (collections ? " collections " : " plain ") +
                                         (order == &Record::ndr ? "NDR" : "XDR");
                Handle input = f.decode(hex, srid);
                const auto in = f.info(input.value);
                expect((in.kind == CUGEO_GEOMETRY_CUDA_WKB) == collections &&
                           bool(in.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION) == collections,
                       what + ": decoded kind " + std::to_string(in.kind));
                const auto decoded = differ(f.exported(input.value), want(*group, &Record::ndr));
                expect(decoded.empty(), what + ": decoded EWKB " + decoded);
                for (uint32_t family = 1; family <= 3; ++family) {
                    auto call = f.extract(input.value, family, srid, nullptr, nullptr, group->size());
                    expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                           what + " family " + std::to_string(family) + ": " + f.diagnostic.message);
                    if (call.status) continue;
                    const auto out = f.info(call.out.value);
                    uint32_t mask = 0;
                    uint64_t vertices = 0;
                    for (const auto* r : *group)
                        if (r->ndr) {
                            mask |= 1u << (family_of(*r) > 3 ? family + 2 : family - 1);
                            vertices += uint64_t(vertices_of(*r, family));
                        }
                    expect(out.kind == CUGEO_GEOMETRY_CUDA_WKB && out.rows == group->size() && out.family_mask == mask &&
                               out.vertices == vertices,
                           what + " family " + std::to_string(family) + ": output facts");
                    const auto got = differ(f.exported(call.out.value), want_extracted(*group, family));
                    expect(got.empty(), what + " family " + std::to_string(family) + ": " + got);
                }
            }
        }
    }
}

// Row ids that gather, reorder and repeat, with NULL row ids and unselected
// rows, from the SRID 0 group; the output outlives its input.
void gathered(Fixture& f) {
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    for (const auto* r : group) hex.push_back(r->ndr);
    const uint64_t n = group.size();
    std::vector<uint64_t> rows;
    for (uint64_t i = n; i-- > 0;) rows.push_back(i);
    for (uint64_t i = 0; i < n; i += 3) rows.push_back(i);
    rows.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
    rows.push_back(rows[0]);
    std::vector<uint8_t> selected(rows.size(), 1);
    selected[1] = 0;
    for (uint32_t family = 1; family <= 3; ++family) {
        Handle input = f.decode(hex, 0);
        auto call = f.extract(input.value, family, 0, &rows, &selected, rows.size());
        expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "gathered family " + std::to_string(family) + ": " + f.diagnostic.message);
        if (call.status) continue;
        input = Handle();
        Rows expected;
        for (size_t i = 0; i < rows.size(); ++i) {
            const char* row = rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW || !selected[i] ? nullptr : extracted(*group[rows[i]], family);
            expected.push_back(row ? std::optional<std::string>(row) : std::nullopt);
        }
        const Rows got = f.exported(call.out.value);
        const auto difference = differ(got, expected);
        expect(difference.empty(), "gathered family " + std::to_string(family) + ": " + difference);
        if (family != 3) continue;
        // The comparison fails closed on the corruptions it must catch.
        size_t multi = SIZE_MAX, empty_row = SIZE_MAX, null_row = SIZE_MAX, other = SIZE_MAX;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] && expected[i]->compare(0, 10, "0106000000") == 0 && members(*expected[i]) >= 2)
                multi = i;
            if (!expected[i]) null_row = i;
            if (expected[i] && expected[i]->size() == 18) empty_row = i;
            if (i && expected[i] != expected[0]) other = i;
        }
        expect(multi != SIZE_MAX && empty_row != SIZE_MAX && null_row != SIZE_MAX && other != SIZE_MAX,
               "rows to corrupt");
        if (multi == SIZE_MAX || empty_row == SIZE_MAX || null_row == SIZE_MAX || other == SIZE_MAX) continue;
        Rows lost = expected;
        lost[multi] = drop_last_polygon(*expected[multi]);
        expect(!differ(got, lost).empty(), "a lost component is detected");
        Rows reordered = expected;
        std::swap(reordered[0], reordered[other]);
        expect(!differ(got, reordered).empty(), "reordered rows are detected");
        Rows emptied = expected;
        emptied[null_row] = std::string("010600000000000000");
        expect(!differ(got, emptied).empty(), "a NULL row read as EMPTY is detected");
        Rows nulled = expected;
        nulled[empty_row].reset();
        expect(!differ(got, nulled).empty(), "an EMPTY row read as NULL is detected");
    }
}

// More gathered rows than the device holds resident threads at any block
// size, so each pass's grid-stride loop runs past its first stride.
void beyond_one_grid(Fixture& f) {
    int multiprocessors = 0, threads = 0;
    checked(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, f.ordinal), "SM count");
    checked(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, f.ordinal), "threads per SM");
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    for (const auto* r : group) hex.push_back(r->ndr);
    const uint64_t count = uint64_t(multiprocessors) * uint64_t(threads) + group.size() + 1;
    std::vector<uint64_t> rows(count);
    for (uint64_t i = 0; i < count; ++i) rows[i] = i % group.size();
    Handle input = f.decode(hex, 0);
    auto call = f.extract(input.value, 3, 0, &rows, nullptr, count);
    expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("beyond one grid: ") + f.diagnostic.message);
    if (call.status) return;
    Rows expected;
    for (const auto row : rows) {
        const char* value = extracted(*group[row], 3);
        expected.push_back(value ? std::optional<std::string>(value) : std::nullopt);
    }
    const auto difference = differ(f.exported(call.out.value), expected);
    expect(difference.empty(), "beyond one grid: " + difference);
}

// ST_CollectionExtract(ST_Centroid(ST_MakePoint('NaN','NaN')), family):
// the constructor's NONEMPTY NaN Point, its centroid (a normalized Point),
// then each extraction, against the captured row and its ST_NPoints.
void centroid_of_nan_point(Fixture& f) {
    const Record* r = nullptr;
    for (const auto& record : records)
        if (std::strcmp(record.input, "ST_Centroid(ST_MakePoint('NaN','NaN'))") == 0) r = &record;
    expect(r != nullptr, "composed record");
    if (!r) return;
    DeviceArray<double> nan(std::vector<double>{std::nan("")}, f.stream);
    auto construct = descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
    construct.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
    construct.rows = 1;
    for (int k = 0; k < 2; ++k) {
        construct.ordinates[k] = descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
        construct.ordinates[k].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        construct.ordinates[k].length = 1;
        construct.ordinates[k].values_bytes = 8;
        construct.ordinates[k].values = nan.data;
    }
    construct.identity = identity(700, 0);
    construct.cuda_context = f.native;
    construct.producer_stream = reinterpret_cast<CUstream>(f.stream);
    construct.device_ordinal = f.ordinal;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    Handle point;
    f.must(cugeo_geometry_cuda_geometry_construct_device(f.context, &construct, &point.value, &stats, &f.diagnostic));
    auto derive = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    derive.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID;
    derive.identity = identity(710, 0);
    derive.cuda_context = f.native;
    derive.producer_stream = reinterpret_cast<CUstream>(f.stream);
    derive.device_ordinal = f.ordinal;
    Handle centroid;
    f.must(cugeo_geometry_cuda_geometry_derive_device(f.context, point.value, &derive, &centroid.value, &stats, &f.diagnostic));
    expect(f.info(centroid.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "centroid of a NaN Point is a normalized Point");
    for (uint32_t family = 1; family <= 3; ++family) {
        const std::string what = std::string(r->name) + " family " + std::to_string(family);
        auto call = f.extract(centroid.value, family, 0, nullptr, nullptr, 1);
        expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": " + f.diagnostic.message);
        if (call.status) continue;
        expect(f.info(call.out.value).vertices == uint64_t(vertices_of(*r, family)), what + ": vertices");
        const auto got = differ(f.exported(call.out.value), want_extracted({r}, family));
        expect(got.empty(), what + ": " + got);
    }
}

// The type code of a non-NULL record from its NDR EWKB type word.
uint32_t type_code(const Record& r) {
    const uint32_t word = u32_at(r.ndr, 1);
    const bool z = word & 0x80000000u, m = word & 0x40000000u;
    const uint32_t dimension = z ? (m ? CUGEO_GEOMETRY_CUDA_XYZM : CUGEO_GEOMETRY_CUDA_XYZ) : (m ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
    return (word & 0xff) | dimension << 3;
}

// Measures of a column holding GeometryCollection rows (CUGEO_GEOMETRY_CUDA_WKB storage):
// TYPE reads every row; AREA reads only the selected rows, so with the
// collection rows unselected it is the captured ST_Area and NULL at those
// rows, and with them selected it is refused.
void measures(Fixture& f) {
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    std::vector<uint8_t> plain;
    for (const auto* r : group) {
        hex.push_back(r->ndr);
        plain.push_back(!collection(*r));
    }
    const uint64_t n = group.size();
    Handle input = f.decode(hex, 0);
    std::vector<uint8_t> types, valid;
    expect(f.measure(input.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE, n, nullptr, types, valid) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           std::string("type of collection rows: ") + f.diagnostic.message);
    for (uint64_t i = 0; i < types.size(); ++i)
        expect(valid[i] == (group[i]->ndr != nullptr) && (!group[i]->ndr || types[i] == type_code(*group[i])),
               std::string("type of ") + group[i]->name);
    std::vector<double> areas;
    expect(f.measure(input.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n, &plain, areas, valid) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           std::string("area of the rows without a collection: ") + f.diagnostic.message);
    for (uint64_t i = 0; i < areas.size(); ++i) {
        const bool defined = plain[i] && group[i]->ndr;
        expect(valid[i] == defined && (!defined || areas[i] == group[i]->area),
               std::string("area of ") + group[i]->name);
    }
    const auto refused = f.measure(input.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, n, nullptr, areas, valid);
    expect(refused == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message, "GeometryCollection"),
           "area of a selected collection row: " + std::to_string(refused) + " " + f.diagnostic.message);
    std::vector<uint8_t> points;
    for (auto const* record : group)
        points.push_back(record->ndr != nullptr && (type_code(*record) & 7u) == 1);
    expect(std::find(points.begin(), points.end(), uint8_t{1}) != points.end(), "Point rows reached");
    std::vector<double> perimeters;
    expect(f.measure(input.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, n, &points, perimeters, valid) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           std::string("perimeter with collection rows unselected: ") + f.diagnostic.message);
    for (uint64_t i = 0; i < perimeters.size(); ++i)
        expect(valid[i] == points[i] && perimeters[i] == 0, std::string("Point perimeter/selection of ") + group[i]->name);
    expect(f.measure(input.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER, n, nullptr, perimeters, valid) ==
               CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "perimeter of a selected collection row");
}

void refusals(Fixture& f) {
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    for (const auto* r : group) hex.push_back(r->ndr);
    Handle input = f.decode(hex, 0);
    const uint64_t n = group.size();
    const uint64_t before = f.owned_bytes();
    const auto refused = [&](const char* what, cugeo_geometry_cuda_status status, const char* message, const Fixture::Call& call) {
        expect(call.status == status && !call.out.value &&
                   (!message || std::strstr(f.diagnostic.message, message)),
               std::string(what) + ": " + std::to_string(call.status) + " " + f.diagnostic.message);
        expect(f.owned_bytes() == before, std::string(what) + ": retained memory");
    };
    const std::vector<uint64_t> beyond{0, n + 5, 1, n};
    const std::vector<uint8_t> none(beyond.size(), 0);
    refused("row id beyond the input", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row 1:",
            f.extract(input.value, 3, 0, &beyond, &none, beyond.size()));
    refused("count beyond the input", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, nullptr, f.extract(input.value, 3, 0, nullptr, nullptr, n + 1));
    for (uint32_t family : {0u, 4u, 7u})
        refused("family", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "family", f.extract(input.value, family, 0, nullptr, nullptr, n));
    refused("foreign SRID", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, nullptr, f.extract(input.value, 3, 4326, nullptr, nullptr, n));
    refused("reserved0", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, nullptr,
            f.extract(input.value, 3, 0, nullptr, nullptr, n, [](auto& d) { d.reserved0 = 1; }));
    refused("reserved", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, nullptr,
            f.extract(input.value, 3, 0, nullptr, nullptr, n, [](auto& d) { d.reserved[3] = 1; }));
    const std::vector<uint64_t> rows{0, 1};
    refused("row span", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, nullptr,
            f.extract(input.value, 3, 0, &rows, nullptr, 2, [](auto& d) { d.rows_bytes = 8; }));
    refused("selection span", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, nullptr,
            f.extract(input.value, 3, 0, nullptr, nullptr, 2, [](auto& d) { d.selected_bytes = 2; }));
    auto empty = f.extract(input.value, 3, 0, nullptr, nullptr, 0);
    expect(empty.status == CUGEO_GEOMETRY_CUDA_SUCCESS && f.info(empty.out.value).rows == 0, "zero rows");
}

// initcheck may make asynchronous D2D copies wait on the host. Probe CUDA
// directly so ordering assertions cover only behavior it exposes here.
bool copy_waits(Fixture& f) {
    DeviceArray<uint64_t> a(std::vector<uint64_t>{0},f.stream),b(std::vector<uint64_t>{0},f.stream);
    checked(cudaStreamSynchronize(f.stream),"probe setup");
    cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
    cugeo::geometry::cuda::test_support::GateOpener opener(gate,std::chrono::milliseconds(100));
    checked(cudaMemcpyAsync(b.data,a.data,8,cudaMemcpyDeviceToDevice,f.stream),"probe D2D");
    return opener.opened();
}

void pending_inputs(Fixture& f) {
    const bool host_waits=copy_waits(f);
    for (bool gated:{false,true}) for (bool wkb:{false,true}) {
        std::vector<const Record*> chosen;
        const auto group=by_srid().at(0);
        for (const auto* row:group)
            if (wkb || std::strcmp(row->name,"polygon")==0 || !row->ndr) chosen.push_back(row);
        std::vector<const char*> hex;for (const auto* row:chosen) hex.push_back(row->ndr);
        auto source=f.decode(hex,0);
        auto export_request=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        export_request.encoding=wkb ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB : CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW;
        export_request.row_count=chosen.size();
        ArrowSchema schema{};ArrowDeviceArray array{};auto export_info=descriptor<cugeo_geometry_cuda_geometry_export_info>();
        f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,source.value,&export_request,&schema,&array,&export_info,nullptr,&f.diagnostic));
        DeviceArray<uint64_t> failures(std::vector<uint64_t>(7),f.stream);
        cugeo::geometry::cuda::test_support::StreamGate gate;
        if (gated) checked(gate.hold(f.stream),"hold pending producer");
        cugeo::geometry::cuda::test_support::GateOpener opener(gate,host_waits ? std::chrono::milliseconds(100) : std::chrono::hours(1));
        const auto prior_waits=cugeo::geometry::cuda::test_support::blocking_host_waits();
        const auto prior_reads=cugeo::geometry::cuda::test_support::device_to_host_copies();
        auto import=descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
        import.kind=CUGEO_GEOMETRY_CUDA_ANY;import.schema=&schema;import.array=&array;import.identity=identity(970,0);
        import.stream=reinterpret_cast<CUstream>(f.stream);import.failure=failures.data;
        import.wkb_payload_bytes=wkb ? export_info.payload_bytes : 0;
        Handle input;
        f.must(cugeo_geometry_cuda_geometry_import_arrow_device(f.context,&import,&input.value,nullptr,&f.diagnostic));
        std::vector<Handle> nested(3);
        for (uint32_t family=1;family<=3;++family) {
            auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
            request.family=family;request.count=chosen.size();request.identity=identity(980,0);
            request.cuda_context=f.native;request.device_ordinal=f.ordinal;
            request.producer_stream=reinterpret_cast<CUstream>(f.stream);request.failure=failures.data+family;
            Handle first;
            f.must(cugeo_geometry_cuda_geometry_collection_extract_device(f.context,input.value,&request,&first.value,nullptr,&f.diagnostic));
            request.failure=failures.data+family+3;
            f.must(cugeo_geometry_cuda_geometry_collection_extract_device(f.context,first.value,&request,&nested[family-1].value,nullptr,&f.diagnostic));
        }
        input=Handle();
        expect(!gate.expired(),"pending producer gate completed");
        if (gated && !host_waits) expect(!opener.opened(),std::string(wkb ? "WKB" : "native")+" pending consumers return before producer completion");
        expect(cugeo::geometry::cuda::test_support::blocking_host_waits()==prior_waits,"pending consumer host waits");
        expect((cugeo::geometry::cuda::test_support::device_to_host_copies()-prior_reads).copies==0,"pending consumer host reads");
        gate.open();
        for (uint32_t family=1;family<=3;++family) {
            const auto difference=differ(f.exported(nested[family-1].value),want_extracted(chosen,family));
            expect(difference.empty(),"pending input family "+std::to_string(family)+": "+difference);
        }
        schema.release(&schema);array.array.release(&array.array);
    }
}

void pending_failure(Fixture& f) {
    const auto group=by_srid().at(0);
    const Record* polygon=nullptr;
    for (const auto* row:group) if (std::strcmp(row->name,"polygon")==0) polygon=row;
    expect(polygon!=nullptr,"stored polygon for pending failure");if (!polygon) return;
    auto source=f.decode({polygon->ndr},0);
    auto e=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();e.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;e.row_count=1;
    ArrowSchema schema{};ArrowDeviceArray array{};auto info=descriptor<cugeo_geometry_cuda_geometry_export_info>();
    f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,source.value,&e,&schema,&array,&info,nullptr,&f.diagnostic));
    DeviceArray<uint64_t> words(std::vector<uint64_t>(5),f.stream);
    auto import=descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();import.kind=CUGEO_GEOMETRY_CUDA_ANY;
    import.schema=&schema;import.array=&array;import.identity=identity(990,0);
    import.stream=reinterpret_cast<CUstream>(f.stream);import.failure=words.data;
    import.wkb_payload_bytes=info.payload_bytes-1;
    const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
    Handle input,output;
    f.must(cugeo_geometry_cuda_geometry_import_arrow_device(f.context,&import,&input.value,nullptr,&f.diagnostic));
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();request.family=3;request.count=1;
    request.identity=identity(991,0);request.cuda_context=f.native;request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);request.failure=words.data+1;
    f.must(cugeo_geometry_cuda_geometry_collection_extract_device(f.context,input.value,&request,&output.value,nullptr,&f.diagnostic));
    e.stream=reinterpret_cast<CUstream>(f.stream);e.outcome=words.data+2;
    ArrowSchema result_schema{};ArrowDeviceArray result_array{};
    f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,output.value,&e,&result_schema,&result_array,nullptr,nullptr,&f.diagnostic));
    expect((cugeo::geometry::cuda::test_support::device_to_host_copies()-before).copies==0,"pending failure remains on device");
    uint64_t facts[5];checked(cudaMemcpyAsync(facts,words.data,sizeof(facts),cudaMemcpyDeviceToHost,f.stream),"pending failure packet");
    checked(cudaStreamSynchronize(f.stream),"pending failure decision");
    for (auto i:{0,1,2}) expect(cugeo_geometry_cuda_stream_failure_status(facts[i],&f.diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                              "pending WKB failure reaches its consumers");
    result_schema.release(&result_schema);result_array.array.release(&result_array.array);
    schema.release(&schema);array.array.release(&array.array);
}


Handle extract_pending(Fixture& f,cugeo_geometry_cuda_geometry* input,uint32_t family,uint64_t count,
                       const uint64_t* rows,uint64_t* failure) {
    auto r=descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
    r.family=family;r.count=count;r.rows=rows;r.rows_bytes=rows ? count*8 : 0;
    r.identity=identity(990,0);r.cuda_context=f.native;r.device_ordinal=f.ordinal;
    r.producer_stream=reinterpret_cast<CUstream>(f.stream);r.failure=failure;
    Handle output;
    f.must(cugeo_geometry_cuda_geometry_collection_extract_device(f.context,input,&r,&output.value,nullptr,&f.diagnostic));
    return output;
}

void unresolved_mapped(Fixture& f) {
    for (unsigned source_kind:{0u,1u,2u}) {
        const bool nan_points=source_kind==1;
        std::vector<const Record*> chosen;
        Handle input;
        if (nan_points) {
            for (const char* name:{"point","point_nan_centroid"})
                for (const auto& r:records) if (!std::strcmp(r.name,name)) chosen.push_back(&r);
            DeviceArray<double> x(std::vector<double>{1,std::nan("")},f.stream),
                                y(std::vector<double>{2,std::nan("")},f.stream);
            auto r=descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
            r.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;r.rows=chosen.size();
            for (unsigned k=0;k<2;++k) {
                r.ordinates[k]=descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
                r.ordinates[k].validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
                r.ordinates[k].length=chosen.size();r.ordinates[k].values_bytes=chosen.size()*8;
                r.ordinates[k].values=k ? y.data : x.data;
            }
            r.identity=identity(991,0);r.cuda_context=f.native;r.device_ordinal=f.ordinal;
            r.producer_stream=reinterpret_cast<CUstream>(f.stream);
            f.must(cugeo_geometry_cuda_geometry_construct_device(f.context,&r,&input.value,nullptr,&f.diagnostic));
        } else {
            const auto group=by_srid().at(0);
            for (const auto* r:group)
                if (source_kind!=2 || !r->ndr || !std::strcmp(r->name,"polygon")) chosen.push_back(r);
            std::vector<const char*> hex;
            for (const auto* r:chosen) hex.push_back(r->ndr);
            input=f.decode(hex,0);
        }
        for (uint32_t family=1;family<=3;++family) {
            if (source_kind==2 && family!=3) continue;
            // Inspection of the completed source also identifies the SDK stream for
            // holding its work while the caller queues release of the borrowed map.
            f.info(input.value);
            const auto sdk_stream=cugeo::geometry::cuda::test_support::last_sdk_stream;
            expect(sdk_stream!=nullptr,"SDK stream available for borrowed-map gate");
            std::vector<uint64_t> rows;
            for (size_t i=chosen.size();i--;) rows.push_back(i);
            rows.insert(rows.end(),{0,CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,rows[0]});
            std::vector<const Record*> mapped;
            for (const auto row:rows) mapped.push_back(row==CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW ? nullptr : chosen[row]);
            const auto expected=want_extracted(mapped,family);
            uint64_t* device_rows=nullptr;
            checked(cudaMalloc(reinterpret_cast<void**>(&device_rows),rows.size()*8),"map allocation");
            checked(cudaMemcpyAsync(device_rows,rows.data(),rows.size()*8,cudaMemcpyHostToDevice,f.stream),"map upload");
            checked(cudaStreamSynchronize(f.stream),"map ready");
            DeviceArray<uint64_t> words(std::vector<uint64_t>(9),f.stream);
            cugeo::geometry::cuda::test_support::StreamGate gate(sdk_stream);
            expect(gate.wait_entered(),"SDK work held before borrowed-map extraction");
            cugeo::geometry::cuda::test_support::GateOpener opener(gate,std::chrono::seconds(1));
            auto first=extract_pending(f,input.value,family,rows.size(),device_rows,words.data);
            // geometry_operations.h: the producer stream orders the end of this borrow.
            checked(cudaFreeAsync(device_rows,f.stream),"release borrowed map on producer");
            checked(cudaStreamSynchronize(f.stream),"borrowed map retired");
            expect(!gate.held(),"borrowed map cannot retire before SDK work");
            gate.open();
            auto plain=extract_pending(f,first.value,family,rows.size(),nullptr,words.data+1);
            std::vector<uint64_t> again{rows.size()-1,0,CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,1,0};
            DeviceArray<uint64_t> second_rows(again,f.stream);
            auto nested=extract_pending(f,first.value,family,again.size(),second_rows.data,words.data+2);
            auto r=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
            r.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;r.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
            r.row_count=rows.size();r.stream=reinterpret_cast<CUstream>(f.stream);r.outcome=words.data+3;
            ArrowSchema schema{};ArrowDeviceArray array{};
            const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
            const auto waits=cugeo::geometry::cuda::test_support::blocking_host_waits();
            f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,first.value,&r,&schema,&array,nullptr,nullptr,&f.diagnostic));
            const uint64_t first_reads=source_kind==2 ? 1 : 0;
            expect((cugeo::geometry::cuda::test_support::device_to_host_copies()-before).copies==first_reads,
                   "mapped export reads a total only without a host row bound");
            ArrowSchema nested_schema{};ArrowDeviceArray nested_array{};
            r.row_count=again.size();r.outcome=words.data+6;
            f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,nested.value,&r,&nested_schema,&nested_array,nullptr,nullptr,&f.diagnostic));
            // geometry_export.h: a pending source's mapped export reads its exact size once.
            const auto reads=cugeo::geometry::cuda::test_support::device_to_host_copies()-before;
            expect(reads.copies==1+first_reads && reads.bytes==8*(1+first_reads),"pending-source mapped export reads one exact total");
            expect(cugeo::geometry::cuda::test_support::blocking_host_waits()-waits==1+first_reads,"pending-source mapped export waits once");
            uint64_t facts[9];
            checked(cudaMemcpyAsync(facts,words.data,sizeof(facts),cudaMemcpyDeviceToHost,f.stream),"mapped outcomes");
            checked(cudaStreamSynchronize(f.stream),"mapped batch decision");
            for (unsigned i:{0,1,2,3,6}) expect(facts[i]==0,"mapped consumer failure word");
            expect(differ(f.read_array(array,rows.size()),expected).empty(),"pending mapped export oracle");
            schema.release(&schema);array.array.release(&array.array);
            expect(differ(f.exported(plain.value),expected).empty(),"unmapped extraction of pending mapped oracle");
            std::vector<const Record*> remapped;
            for (const auto row:again) remapped.push_back(row==CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW ? nullptr : mapped[row]);
            expect(differ(f.read_array(nested_array,again.size()),want_extracted(remapped,family)).empty(),"pending mapped-of-mapped export oracle");
            nested_schema.release(&nested_schema);nested_array.array.release(&nested_array.array);
            expect(differ(f.exported(nested.value),want_extracted(remapped,family)).empty(),"mapped extraction of pending mapped oracle");
            // Inspection compacts records and rebases their sparse NaN-Point claims.
            f.info(first.value);
            auto compacted=extract_pending(f,first.value,family,rows.size(),nullptr,words.data);
            expect(differ(f.exported(compacted.value),expected).empty(),"extraction after mapped compaction oracle");
            uint64_t vertices=0;
            for (const auto* row:mapped) if (row && row->ndr) vertices+=uint64_t(vertices_of(*row,family));
            expect(f.info(compacted.value).vertices==vertices,"compacted NaN-Point claims preserve NONEMPTY vertices");
        }
    }
}

void mapped_reservation(Fixture& f,bool gathered_input) {
    constexpr uint64_t count=4096;
    const auto group=by_srid().at(0);
    std::vector<const Record*> chosen;std::vector<const char*> hex;std::vector<uint64_t> rows;
    uint64_t largest=37;
    for (uint64_t i=0;i<count;++i) {
        const auto* r=group[i%group.size()];chosen.push_back(r);hex.push_back(r->ndr);
        if (r->ndr) largest=std::max(largest,uint64_t(bytes_of(r->ndr).size()));
        rows.push_back(count-1-i);
    }
    auto input=f.decode(hex,0);
    if (gathered_input) {
        const auto point=std::find_if(group.begin(),group.end(),[](const Record* r) {return std::strcmp(r->name,"point")==0;});
        const auto polygon=std::find_if(group.begin(),group.end(),[](const Record* r) {return std::strcmp(r->name,"polygon_hole_m")==0;});
        expect(point!=group.end() && polygon!=group.end(),"stored mixed gather source rows");
        if (point==group.end() || polygon==group.end()) return;
        auto normalized=f.decode({(*polygon)->ndr},0);
        expect(f.info(normalized.value).kind==CUGEO_GEOMETRY_CUDA_REGION,"wkb.h: Polygon CUGEO_GEOMETRY_CUDA_ANY decode has Region layout");
        std::vector<uint64_t> selected(count);
        std::vector<uint32_t> sources(count);
        for (uint64_t i=0;i<count;++i) {
            sources[i]=uint32_t(i%2);
            selected[i]=sources[i] ? 0 : uint64_t(point-group.begin());
            chosen[i]=sources[i] ? *polygon : *point;
        }
        DeviceArray<uint64_t> selection(selected,f.stream);
        DeviceArray<uint32_t> source_of(sources,f.stream);
        auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        request.count=count;request.rows=selection.data;request.rows_bytes=count*8;
        request.source_of=source_of.data;request.source_of_bytes=count*4;
        request.identity=identity(975,0);request.cuda_context=f.native;
        request.device_ordinal=f.ordinal;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
        cugeo_geometry_cuda_geometry* inputs[]{input.value,normalized.value};Handle combined;
        f.must(cugeo_geometry_cuda_geometry_gather_device(f.context,inputs,2,&request,&combined.value,nullptr,&f.diagnostic));
        input=std::move(combined);largest=std::max<uint64_t>(37,bytes_of((*polygon)->ndr).size());
    }
    DeviceArray<uint64_t> map(rows,f.stream),words(std::vector<uint64_t>(4),f.stream);
    const auto reads=cugeo::geometry::cuda::test_support::device_to_host_copies();
    const auto waits=cugeo::geometry::cuda::test_support::blocking_host_waits();
    auto output=extract_pending(f,input.value,3,count,map.data,words.data);
    auto r=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
    r.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;r.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;r.row_count=count;
    r.stream=reinterpret_cast<CUstream>(f.stream);r.outcome=words.data+1;
    ArrowSchema schema{};ArrowDeviceArray array{};auto stats=descriptor<cugeo_geometry_cuda_stats>();
    const auto status=cugeo_geometry_cuda_geometry_export_arrow_device(f.context,output.value,&r,&schema,&array,nullptr,&stats,&f.diagnostic);
    expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS,"4096 mapped rows fit the context budget: "+std::string(f.diagnostic.message));
    if (status) return;
    expect((cugeo::geometry::cuda::test_support::device_to_host_copies()-reads).copies==0 &&
           cugeo::geometry::cuda::test_support::blocking_host_waits()==waits,
           "collection-extract.md: a completed WKB row bound permits stream-ordered extraction/export");
    // collection-extract.md: output and item-program reservation scale with
    // logical rows times the completed source's largest row, not its column.
    const uint64_t bound=count*largest;
    CUmemAllocationProp allocation{};
    allocation.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    allocation.location.type=CU_MEM_LOCATION_TYPE_DEVICE;allocation.location.id=f.ordinal;
    size_t granularity=0;
    expect(cuMemGetAllocationGranularity(&granularity,&allocation,CU_MEM_ALLOC_GRANULARITY_MINIMUM)==CUDA_SUCCESS,
           "mapped export allocation granularity");
    expect(stats.retained_bytes<=16*bound+128*count+2*granularity,"mapped export reservation follows row bound");
    uint64_t facts[4];checked(cudaMemcpyAsync(facts,words.data,sizeof(facts),cudaMemcpyDeviceToHost,f.stream),"large mapped outcomes");
    checked(cudaStreamSynchronize(f.stream),"large mapped decision");
    expect(facts[0]==0 && facts[1]==0,"large mapped extraction/export outcome");
    if (facts[0] || facts[1]) {schema.release(&schema);array.array.release(&array.array);return;}
    std::printf("MAPPED rows=%llu logical_bound=%llu payload_bytes=%llu retained_bytes=%llu\n",
                (unsigned long long)count,(unsigned long long)bound,(unsigned long long)facts[3],
                (unsigned long long)stats.retained_bytes);
    std::vector<const Record*> mapped;for (auto row:rows) mapped.push_back(chosen[row]);
    const auto got=f.read_array(array,count);
    expect(differ(got,want_extracted(mapped,3)).empty(),"large pending mapped oracle");
    schema.release(&schema);array.array.release(&array.array);
    expect(differ(got,f.exported(output.value)).empty(),"large mapped export matches inspected path");
}

void many_pages(Fixture& f,uint64_t page_rows) {
    constexpr uint64_t pages=64;
    const auto group=by_srid().at(0);
    std::vector<const Record*> chosen;std::vector<const char*> hex;
    for (uint64_t i=0;i<page_rows;++i) {
        const auto* row=group[i%group.size()];chosen.push_back(row);hex.push_back(row->ndr);
    }
    Handle input=f.decode(hex,0);
    std::vector<Handle> outputs(pages);
    std::vector<ArrowSchema> schemas(pages);
    std::vector<ArrowDeviceArray> arrays(pages);
    DeviceArray<uint64_t> failures(std::vector<uint64_t>(pages),f.stream);
    DeviceArray<uint64_t> outcomes(std::vector<uint64_t>(pages*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS),f.stream);
    std::vector<uint64_t> facts(pages*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS);
    const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
    const auto waits_before=cugeo::geometry::cuda::test_support::blocking_host_waits();
    const auto begun=std::chrono::steady_clock::now();
    for (uint64_t page=0;page<pages;++page) {
        auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
        request.family=3;request.count=page_rows;request.identity=identity(950,0);
        request.cuda_context=f.native;request.device_ordinal=f.ordinal;
        request.producer_stream=reinterpret_cast<CUstream>(f.stream);request.failure=failures.data+page;
        f.must(cugeo_geometry_cuda_geometry_collection_extract_device(f.context,input.value,&request,&outputs[page].value,nullptr,&f.diagnostic));
        auto export_request=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        export_request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;export_request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
        export_request.row_count=page_rows;export_request.stream=reinterpret_cast<CUstream>(f.stream);
        export_request.outcome=outcomes.data+page*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS;
        f.must(cugeo_geometry_cuda_geometry_export_arrow_device(f.context,outputs[page].value,&export_request,
                  &schemas[page],&arrays[page],nullptr,nullptr,&f.diagnostic));
    }
    const auto downloads=cugeo::geometry::cuda::test_support::device_to_host_copies()-before;
    // contracts/collection-extract.md: extraction and stream-ordered consumers perform
    // no per-page readback; the batch boundary reads their outcomes together.
    expect(downloads.copies<=1,"one extraction host read per batch");
    const auto waits=cugeo::geometry::cuda::test_support::blocking_host_waits()-waits_before;
    expect(waits<=1,"one extraction host wait per batch");
    checked(cudaMemcpyAsync(facts.data(),outcomes.data,facts.size()*8,cudaMemcpyDeviceToHost,f.stream),"batch outcomes");
    checked(cudaStreamSynchronize(f.stream),"batch decision");
    const auto expected=want_extracted(chosen,3);
    for (uint64_t page=0;page<pages;++page) {
        expect(facts[page*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS]==0,"page extraction/export outcome");
        if (!facts[page*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS]) {
            const auto difference=differ(f.read_array(arrays[page],page_rows),expected);
            expect(difference.empty(),"page rows: "+difference);
        }
        arrays[page].array.release(&arrays[page].array);schemas[page].release(&schemas[page]);
    }
    const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begun).count();
    std::printf("PAGES pages=%llu rows_per_page=%llu host_reads=%llu host_waits=%llu elapsed_ms=%.6f\n",
        static_cast<unsigned long long>(pages),static_cast<unsigned long long>(page_rows),
        static_cast<unsigned long long>(downloads.copies),static_cast<unsigned long long>(waits),elapsed);
}

// `operation` (INTERSECTS_OPERAND unless named) with `flags` of input with an
// identity of `assurance` and SRID srid; selected is one byte per row or null.
Fixture::Call operand_of(Fixture& f, cugeo_geometry_cuda_geometry* input, int32_t srid, uint32_t assurance,
                         const std::vector<uint8_t>* selected, uint32_t flags = 0,
                         cugeo_geometry_cuda_geometry_derive operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND) {
    DeviceArray<uint8_t> d_selected(selected ? *selected : std::vector<uint8_t>{}, f.stream);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = operation;
    request.flags = flags;
    request.identity = identity(970, srid);
    request.identity.assurance = assurance;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    if (selected) {
        request.selected = d_selected.data;
        request.selected_bytes = selected->size();
    }
    Fixture::Call call;
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call.status = cugeo_geometry_cuda_geometry_derive_device(f.context, input, &request, &call.out.value, nullptr, &f.diagnostic);
    return call;
}

// The nonempty leaves of little-endian EWKB or ISO WKB, each as its vertex
// bytes: Points, LineStrings and Polygons (rings in order).
struct Leaves {
    std::vector<std::string> points, lines;
    std::vector<std::vector<std::string>> polygons;
    uint32_t root = 0, flags = 0;
};
struct WkbReader {
    std::vector<uint8_t> b;
    size_t at = 0;
    uint32_t u32() {
        if (at + 4 > b.size() || b[0] != 1) throw std::runtime_error("short or big-endian WKB");
        uint32_t v = 0;
        for (int i = 3; i >= 0; --i) v = v << 8 | b[at + i];
        at += 4;
        return v;
    }
    std::string take(size_t n) {
        if (at + n > b.size()) throw std::runtime_error("short WKB");
        at += n;
        return std::string(b.begin() + long(at - n), b.begin() + long(at));
    }
    // One record; returns its family and sets flags to its Z/M EWKB bits.
    uint32_t record(Leaves& out, uint32_t& flags) {
        ++at;
        const uint32_t type = u32();
        if (type & 0x20000000u) u32();
        const uint32_t base = type & 0x0fffffffu;
        const bool z = (type & 0x80000000u) || base / 1000 == 1 || base / 1000 == 3;
        const bool m = (type & 0x40000000u) || base / 1000 >= 2;
        flags = (z ? 0x80000000u : 0) | (m ? 0x40000000u : 0);
        const uint32_t family = base % 1000;
        const size_t stride = 8 * (2 + z + m);
        if (family == 1) {
            const auto p = take(stride);
            double x, y;
            std::memcpy(&x, p.data(), 8);
            std::memcpy(&y, p.data() + 8, 8);
            if (!(std::isnan(x) && std::isnan(y))) out.points.push_back(p);
        } else if (family == 2) {
            const uint32_t n = u32();
            const auto line = take(n * stride);
            if (n) out.lines.push_back(line);
        } else if (family == 3) {
            std::vector<std::string> rings;
            for (uint32_t r = u32(); r > 0; --r) rings.push_back(take(u32() * stride));
            if (!rings.empty()) out.polygons.push_back(rings);
        } else {
            uint32_t inner = 0;
            for (uint32_t n = u32(); n > 0; --n) record(out, inner);
        }
        return family;
    }
};
Leaves leaves_of(const std::string& hex) {
    WkbReader r{bytes_of(hex.c_str())};
    Leaves out;
    out.root = r.record(out, out.flags);
    if (r.at != r.b.size()) throw std::runtime_error("trailing WKB bytes");
    return out;
}

std::vector<std::vector<std::string>> imaged_members(const Record& r, size_t stride) {
    std::vector<std::vector<std::string>> out;
    for (uint32_t family = 3; family >= 1; --family) {
        const char* hex = extracted(r, family);
        if (!hex) continue;
        const auto leaves = leaves_of(hex);
        for (const auto& polygon : leaves.polygons) out.push_back(polygon);
        for (const auto& line : leaves.lines) {
            std::string ring = line;
            for (size_t v = line.size() / stride; v-- > 0;) ring += line.substr(v * stride, stride);
            out.push_back({ring});
        }
        for (const auto& point : leaves.points) out.push_back({point + point + point + point});
    }
    std::sort(out.begin(), out.end());
    return out;
}

// INTERSECTS_OPERAND over every SRID group (collections and NDR and XDR
// storage): a Point, LineString, Polygon or MultiPolygon row is exported as
// stored and a MultiPoint row of one nonempty Point is that Point. Any other
// row, a MultiPoint of two Points included, is a MultiPolygon of its leaves'
// images (members compared as a bag) with the row's axes and SRID; NULL
// stays NULL. The output is a region-layout geometry; an unselected row is
// NULL. A VALID identity and a nonzero reserved word are
// CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
// The Intersects operand of stored WKB that mixes a Point XYZ row with a
// Polygon XY row records its Point rows' dimensions: a zero-row Point-layout
// gather of it reports Point XYZ without a device read.
void operand_point_axes(Fixture& f) {
    Handle input = f.decode({"01e9030000000000000000f03f00000000000000400000000000000840",
                             "010300000001000000040000000000000000000000000000000000000000000000000010400000000000"
                             "0000000000000000001040000000000000104000000000000000000000000000000000",
                             "010700000001000000010100000000000000000014400000000000001440"},
                            0);
    expect(f.info(input.value).kind == CUGEO_GEOMETRY_CUDA_WKB, "operand Point axes: a GeometryCollection row keeps WKB storage");
    auto call = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
    f.must(call.status);
    const auto operand = f.info(call.out.value);
    expect(operand.kind == CUGEO_GEOMETRY_CUDA_REGION && (operand.present_family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
           "operand Point axes: a region operand holding a Point row");
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    request.flags = CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
    request.identity = identity(976, 0);
    request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* sources[]{call.out.value};
    Handle none;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    f.must(cugeo_geometry_cuda_geometry_gather_device(f.context, sources, 1, &request, &none.value, &stats, &f.diagnostic));
    const auto points = f.info(none.value);
    expect(points.kind == CUGEO_GEOMETRY_CUDA_POINT && points.present_family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
               points.present_axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ && stats.scalar_reads == 0,
           "operand Point axes: a zero-row Point gather reports the Point row's XYZ, reading nothing");
}

void intersects_operand(Fixture& f) {
    size_t multipoints = 0;
    for (const auto& [srid, group] : by_srid()) {
        for (const char* Record::*order : {&Record::ndr, &Record::xdr}) {
            std::vector<const char*> hex;
            for (const auto* r : group) hex.push_back(r->*order);
            const std::string what = "operand SRID " + std::to_string(srid) +
                                     (order == &Record::ndr ? " NDR" : " XDR");
            Handle input = f.decode(hex, srid);
            auto call = operand_of(f, input.value, srid, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
            expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": " + f.diagnostic.message);
            if (call.status) continue;
            const auto out = f.info(call.out.value);
            expect(out.kind == CUGEO_GEOMETRY_CUDA_REGION && out.rows == group.size(), what + ": output kind and rows");
            const auto got = f.exported(call.out.value);
            for (size_t i = 0; i < group.size() && i < got.size(); ++i) {
                const Record& r = *group[i];
                const std::string row = what + " " + r.name;
                if (!r.ndr) {
                    expect(!got[i], row + ": NULL");
                    continue;
                }
                if (!got[i]) {
                    expect(false, row + ": NULL output");
                    continue;
                }
                const uint32_t family = family_of(r);
                if (family <= 3 || family == 6) {
                    expect(*got[i] == r.ndr, row + ": copied " + *got[i]);
                    continue;
                }
                const auto input_leaves = leaves_of(r.ndr);
                if (family == 4 && order == &Record::ndr && input_leaves.points.size() > 1) ++multipoints;
                const size_t stride =
                    8 * (2 + bool(input_leaves.flags & 0x80000000u) + bool(input_leaves.flags & 0x40000000u));
                WkbReader reader{bytes_of(got[i]->c_str())};
                ++reader.at;
                const uint32_t type = reader.u32();
                const uint32_t want_type = 6 | input_leaves.flags | (srid ? 0x20000000u : 0);
                expect(type == want_type && (!srid || reader.u32() == uint32_t(srid)), row + ": root " + *got[i]);
                std::vector<std::vector<std::string>> members;
                bool polygons = true;
                for (uint32_t n = reader.u32(); n > 0; --n) {
                    Leaves member;
                    uint32_t flags = 0;
                    polygons &= reader.record(member, flags) == 3 && flags == input_leaves.flags &&
                                member.polygons.size() == 1;
                    if (member.polygons.size() == 1) members.push_back(member.polygons[0]);
                }
                std::sort(members.begin(), members.end());
                expect(polygons && reader.at == reader.b.size() && members == imaged_members(r, stride),
                       row + ": members of " + *got[i]);
            }
            std::vector<uint8_t> selected(group.size(), 1);
            selected[0] = 0;
            auto partial = operand_of(f, input.value, srid, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, &selected);
            expect(partial.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + " selected: " + f.diagnostic.message);
            if (!partial.status) {
                auto rows = f.exported(partial.out.value);
                auto want_rows = got;
                want_rows[0] = std::nullopt;
                const auto difference = differ(rows, want_rows);
                expect(difference.empty(), what + " selected: " + difference);
            }
        }
    }
    expect(multipoints > 0, "operand corpus holds a MultiPoint of two Points");
    // MULTIPOINT(2 3) little- and big-endian and MULTIPOINT(EMPTY,2 3): each
    // the Point POINT(2 3), in the region layout.
    const char* point = "01010000000000000000000040" "0000000000000840";
    std::vector<const char*> singles{
        "0104000000010000000101000000000000000000004000000000000008" "40",
        "00000000040000000100000000014000000000000000" "4008000000000000",
        "01040000000200000001010000000000000000" "00f87f000000000000f87f"
        "0101000000000000000000004000000000000008" "40"};
    Handle one = f.decode(singles, 0);
    auto single = operand_of(f, one.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
    expect(single.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("one-Point MultiPoint: ") + f.diagnostic.message);
    if (!single.status) {
        expect(f.info(single.out.value).kind == CUGEO_GEOMETRY_CUDA_REGION, "one-Point MultiPoints: region layout");
        const auto rows = f.exported(single.out.value);
        for (size_t i = 0; i < singles.size(); ++i)
            expect(i < rows.size() && rows[i] && *rows[i] == point,
                   "one-Point MultiPoint " + std::to_string(i) + ": " + (i < rows.size() && rows[i] ? *rows[i] : "NULL"));
    }
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    for (const auto* r : group) hex.push_back(r->ndr);
    Handle input = f.decode(hex, 0);
    const auto before = f.owned_bytes();
    auto valid = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, nullptr);
    expect(valid.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !valid.out.value && f.owned_bytes() == before,
           "operand VALID identity: " + std::to_string(valid.status));
    auto unknown = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr,
                              CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS << 1);
    expect(unknown.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !unknown.out.value,
           "unknown derivation flag: " + std::to_string(unknown.status));
}

// INTERSECTS_OPERAND of CUGEO_GEOMETRY_CUDA_WKB storage whose selected rows need no image:
// the corpus's LineString, Polygon, MultiPolygon and NULL rows, repeated to
// 64, then one unselected GeometryCollection row (which keeps the WKB
// storage), through a selection of two rows, with flags 0 and
// CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS: every input row is kept, a selected row
// as stored and every other NULL, under the requested identity rather than
// the input's VALID one. Under CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS, selecting
// the GeometryCollection row is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming row 64, and the flag
// under ENVELOPE is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
void operand_whole_rows(Fixture& f) {
    const auto group = by_srid().at(0);
    std::vector<const char*> hex;
    for (const auto* r : group) {
        const auto family = r->ndr ? family_of(*r) : 0;
        if (!r->ndr || family == 2 || family == 3 || family == 6) hex.push_back(r->ndr);
    }
    const size_t base = hex.size();
    while (hex.size() < 64) hex.push_back(hex[hex.size() % base]);
    for (const auto* r : group) {
        if (r->ndr && family_of(*r) == 7) {
            hex.push_back(r->ndr);
            break;
        }
    }
    std::vector<uint8_t> selected(hex.size(), 0);
    for (size_t i = 0, chosen = 0; i < hex.size() && chosen < 2; ++i) {
        if (hex[i]) {
            selected[i] = 1;
            ++chosen;
        }
    }
    Handle input = f.decode(hex, 0);
    expect(f.info(input.value).kind == CUGEO_GEOMETRY_CUDA_WKB && hex.size() == 65, "whole rows: WKB storage input");
    for (const uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS)}) {
        const std::string what = flags ? "stored rows" : "whole rows";
        auto call = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, &selected, flags);
        expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": " + f.diagnostic.message);
        if (call.status) continue;
        const auto info = f.info(call.out.value);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION && info.rows == hex.size(), what + ": every row kept");
        expect(info.identity.hi == 970 && info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
               what + ": the requested identity");
        const auto got = f.exported(call.out.value);
        for (size_t i = 0; i < hex.size() && i < got.size(); ++i) {
            const bool want = selected[i];
            expect(want ? got[i] && *got[i] == hex[i] : !got[i],
                   what + " " + std::to_string(i) + ": " + (got[i] ? *got[i] : "NULL"));
        }
    }
    selected.back() = 1;
    auto collection = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, &selected,
                                 CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS);
    expect(collection.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !collection.out.value &&
               std::string(f.diagnostic.message).find("row 64:") != std::string::npos,
           "stored rows: GeometryCollection refusal " + std::to_string(collection.status) + " " +
               f.diagnostic.message);
    auto envelope = operand_of(f, input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr,
                               CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE);
    expect(envelope.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !envelope.out.value,
           "stored rows under ENVELOPE: " + std::to_string(envelope.status));
}

// The Boolean result's rows as 't', 'f' and 'n' (invalid), released.
std::string answers(Fixture& f, cugeo_geometry_cuda_result* result, size_t n) {
    std::vector<uint8_t> values(n), validity(n);
    const auto status = cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), n, &f.diagnostic);
    cugeo_geometry_cuda_result_release(result);
    f.must(status);
    std::string out;
    for (size_t i = 0; i < n; ++i) out += validity[i] ? (values[i] ? 't' : 'f') : 'n';
    return out;
}

// Point/MultiPoint against Polygon/MultiPolygon uses nonzero winding; other
// pairs use even-odd. Thus a pentagram centre is inside the polygon but
// outside a collection holding it (captured point-rule.json).
void point_rule_pairs(Fixture& f) {
    const size_t n = sizeof(point_rule_rows) / sizeof(point_rule_rows[0]);
    const auto want = [](size_t row, size_t column) { return point_rule_rows[row].intersects[column]; };
    std::vector<const char*> hex;
    for (const auto& r : point_rule_rows) hex.push_back(r.ndr);
    size_t first_region = 0;
    while (first_region < n && point_rule_rows[first_region].ndr &&
           std::strncmp(point_rule_rows[first_region].ndr, "0101", 4) == 0)
        ++first_region;
    expect(first_region == 2 && n == 9, "Point rule rows: two Points, then seven others");
    if (first_region != 2 || n != 9) return;
    Handle all = f.decode(hex, 0);
    Handle region_input = f.decode({hex.begin() + first_region, hex.end()}, 0);
    auto rows = operand_of(f, all.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
    expect(rows.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule operand: ") + f.diagnostic.message);
    auto regions = operand_of(f, region_input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
    expect(regions.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule regions: ") + f.diagnostic.message);
    if (rows.status || regions.status) return;
    const size_t m = n - first_region;

    std::vector<uint64_t> left_rows, right_rows;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            left_rows.push_back(i);
            right_rows.push_back(j);
        }
    DeviceArray<uint64_t> left(left_rows, f.stream), right(right_rows, f.stream);
    auto q = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    q.count = left_rows.size();
    q.left_rows = left.data;
    q.right_rows = right.data;
    q.left_rows_bytes = q.right_rows_bytes = q.count * 8;
    q.cuda_context = f.native;
    q.producer_stream = reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_result* result{};
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto status = cugeo_geometry_cuda_evaluate_selected_region_pairs_device(f.context, rows.out.value, rows.out.value,
                                                              CUGEO_GEOMETRY_CUDA_INTERSECTS, &q, &result, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule pairs: ") + f.diagnostic.message);
    if (!status) {
        const auto got = answers(f, result, q.count);
        for (size_t k = 0; k < q.count; ++k)
            expect(got[k] == want(left_rows[k], right_rows[k]),
                   std::string("selected pair ") + point_rule_rows[left_rows[k]].name + " / " +
                       point_rule_rows[right_rows[k]].name + ": " + got[k]);
    }

    const size_t polygon = 4;
    auto literal = descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    literal.literal_row = polygon - first_region;
    literal.row_count = m;
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_filter_literal_region_intersects(f.context, regions.out.value, regions.out.value, &literal,
                                                    &result, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule literal: ") + f.diagnostic.message);
    if (!status) {
        const auto got = answers(f, result, m);
        for (size_t j = 0; j < m; ++j)
            expect(got[j] == (want(polygon, first_region + j) == 't' ? 't' : 'f'),
                   std::string("literal Polygon / ") + point_rule_rows[first_region + j].name + ": " + got[j]);
    }

    std::vector<const char*> repeated;
    std::vector<uint64_t> targets;
    for (size_t p = 0; p < first_region; ++p)
        for (size_t j = 0; j < m; ++j) {
            repeated.push_back(hex[p]);
            targets.push_back(j);
        }
    Handle repeated_points = f.decode(repeated, 0);
    Handle points = f.decode({hex.begin(), hex.begin() + first_region}, 0);
    for (const auto order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
        const std::string side = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? ", Point first" : ", Point second";
        const auto expected = [&](size_t p, size_t j) {
            return order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? want(p, first_region + j) : want(first_region + j, p);
        };
        auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.operand_order = order;
        request.targets = targets.data();
        request.target_count = targets.size();
        f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        status = cugeo_geometry_cuda_evaluate_point_region(f.context, repeated_points.value, regions.out.value, &request, &result,
                                             nullptr, &f.diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "point_region" + side + ": " + f.diagnostic.message);
        if (!status) {
            const auto got = answers(f, result, targets.size());
            for (size_t k = 0; k < targets.size(); ++k)
                expect(got[k] == expected(k / m, k % m),
                       std::string("point_region ") + point_rule_rows[k / m].name + " / " +
                           point_rule_rows[first_region + k % m].name + side + ": " + got[k]);
        }
        for (size_t j = 0; j < m; ++j) {
            auto scalar = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
            scalar.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            scalar.operand_order = order;
            scalar.region_row = j;
            scalar.point_count = first_region;
            f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            status = cugeo_geometry_cuda_evaluate_scalar_region_points(f.context, points.value, regions.out.value, &scalar,
                                                         &result, nullptr, &f.diagnostic);
            expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "scalar region points" + side + ": " + f.diagnostic.message);
            if (status) continue;
            const auto got = answers(f, result, first_region);
            for (size_t p = 0; p < first_region; ++p)
                expect(got[p] == expected(p, j), std::string("scalar region ") + point_rule_rows[p].name + " / " +
                                                     point_rule_rows[first_region + j].name + side + ": " + got[p]);
        }
    }

    auto pairs = descriptor<cugeo_geometry_cuda_pairs_request>();
    pairs.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    pairs.targets = targets.data();
    pairs.target_count = targets.size();
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_evaluate_pairs(f.context, repeated_points.value, regions.out.value, &pairs, &result, nullptr,
                                  &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("evaluate_pairs: ") + f.diagnostic.message);
    if (!status) {
        const auto got = answers(f, result, targets.size());
        for (size_t k = 0; k < targets.size(); ++k)
            expect(got[k] == want(k / m, first_region + k % m),
                   std::string("evaluate_pairs ") + point_rule_rows[k / m].name + " / " +
                       point_rule_rows[first_region + k % m].name + ": " + got[k]);
    }

    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    keys.rows = m;
    cugeo_geometry_cuda_index* index{};
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_index_prepare(f.context, regions.out.value, &keys, &index, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule index: ") + f.diagnostic.message);
    if (status) return;
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    f.must(cugeo_geometry_cuda_index_get_info(index, &metadata, &f.diagnostic));
    const auto prepared = [&](uint32_t order, uint32_t consumer, uint64_t left_count) {
        auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.operand_order = order;
        request.consumer = consumer;
        request.left_count = left_count;
        request.expected_region_identity = metadata.region_identity;
        request.expected_key_version_hi = metadata.key_version_hi;
        request.expected_key_version_lo = metadata.key_version_lo;
        return request;
    };
    // Every TRUE (Point, region) pair through the pair cursor.
    std::vector<std::pair<uint64_t, uint64_t>> emitted, wanted_pairs;
    for (size_t p = 0; p < first_region; ++p)
        for (size_t j = 0; j < m; ++j)
            if (want(p, first_region + j) == 't') wanted_pairs.emplace_back(p, j);
    auto emit = prepared(CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_EMIT_PAIRS, first_region);
    cugeo_geometry_cuda_pair_cursor* cursor{};
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_pair_cursor_create(f.context, points.value, index, &emit, &cursor, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule cursor: ") + f.diagnostic.message);
    for (int batch = 0; !status && batch < 100; ++batch) {
        status = cugeo_geometry_cuda_pair_cursor_next(cursor, 64, &result, nullptr, &f.diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule cursor batch: ") + f.diagnostic.message);
        if (status) break;
        auto facts = descriptor<cugeo_geometry_cuda_result_info>();
        f.must(cugeo_geometry_cuda_result_get_info(result, &facts, &f.diagnostic));
        std::vector<uint64_t> left(facts.length), right(facts.length);
        status = cugeo_geometry_cuda_result_copy_pairs_host(result, left.data(), right.data(), facts.length, &f.diagnostic);
        cugeo_geometry_cuda_result_release(result);
        f.must(status);
        for (size_t k = 0; k < left.size(); ++k) emitted.emplace_back(left[k], right[k]);
        auto state = descriptor<cugeo_geometry_cuda_pair_cursor_info>();
        f.must(cugeo_geometry_cuda_pair_cursor_get_info(cursor, &state, &f.diagnostic));
        if (state.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
    }
    cugeo_geometry_cuda_pair_cursor_release(cursor);
    std::sort(emitted.begin(), emitted.end());
    std::string listed;
    for (const auto& [p, j] : emitted) listed += " " + std::to_string(p) + "/" + std::to_string(j);
    expect(emitted == wanted_pairs, "cursor pairs:" + listed);
    // The region rows a POINT(2 3) column intersects, as an EXISTS selection.
    Handle centre = f.decode({hex[0]}, 0);
    auto exists = prepared(CUGEO_GEOMETRY_CUDA_REGION_POINT, CUGEO_GEOMETRY_CUDA_EXISTS, m);
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_execute_prepared(f.context, centre.value, index, &exists, &result, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule EXISTS: ") + f.diagnostic.message);
    if (!status) {
        auto facts = descriptor<cugeo_geometry_cuda_result_info>();
        f.must(cugeo_geometry_cuda_result_get_info(result, &facts, &f.diagnostic));
        std::vector<uint64_t> selected(facts.length), wanted_rows;
        status = cugeo_geometry_cuda_result_copy_selection_host(result, selected.data(), facts.length, &f.diagnostic);
        cugeo_geometry_cuda_result_release(result);
        f.must(status);
        for (size_t j = 0; j < m; ++j)
            if (want(first_region + j, 0) == 't') wanted_rows.push_back(j);
        std::string rows_listed;
        for (auto j : selected) rows_listed += " " + std::to_string(j);
        expect(selected == wanted_rows, "EXISTS region rows:" + rows_listed);
    }
    auto classify = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
    classify.spatial = prepared(CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_COUNT_ROWS, first_region);
    classify.expected_point_identity = f.info(points.value).identity;
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_classify_prepared_point_regions_device(f.context, points.value, index, &classify, &result,
                                                          &telemetry, nullptr, &f.diagnostic);
    cugeo_geometry_cuda_index_release(index);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point rule classification: ") + f.diagnostic.message);
    if (status) return;
    auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
    cugeo_geometry_cuda_device_lease* lease{};
    status = cugeo_geometry_cuda_result_borrow_point_region_classifications_device(result, reinterpret_cast<CUstream>(f.stream),
                                                                     &view, &lease, &f.diagnostic);
    if (status) cugeo_geometry_cuda_result_release(result);
    f.must(status);
    std::vector<uint32_t> counts(view.point_count);
    std::vector<uint64_t> first(view.point_count), multi_points(view.multi_point_count),
        multi_offsets(view.multi_point_count ? view.multi_point_count + 1 : 0), multi_regions(view.multi_match_count);
    const auto copy = [&](void* host, const void* device, size_t bytes) {
        if (bytes) checked(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, f.stream), "classification");
    };
    copy(counts.data(), view.match_counts, counts.size() * 4);
    copy(first.data(), view.first_regions, first.size() * 8);
    copy(multi_points.data(), view.multi_points, multi_points.size() * 8);
    copy(multi_offsets.data(), view.multi_offsets, multi_offsets.size() * 8);
    copy(multi_regions.data(), view.multi_regions, multi_regions.size() * 8);
    checked(cudaStreamSynchronize(f.stream), "classification");
    f.must(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic));
    cugeo_geometry_cuda_result_release(result);
    expect(counts.size() == first_region, "classification: one entry per Point");
    for (size_t p = 0; p < counts.size() && p < first_region; ++p) {
        std::vector<uint64_t> got;
        const auto entry = std::lower_bound(multi_points.begin(), multi_points.end(), p);
        if (counts[p] > 1 && entry != multi_points.end() && *entry == p) {
            const auto k = size_t(entry - multi_points.begin());
            got.assign(multi_regions.begin() + multi_offsets[k], multi_regions.begin() + multi_offsets[k + 1]);
        } else if (counts[p] == 1) {
            got.push_back(first[p]);
        }
        std::sort(got.begin(), got.end());
        std::vector<uint64_t> wanted;
        for (size_t j = 0; j < m; ++j)
            if (want(p, first_region + j) == 't') wanted.push_back(j);
        std::string listed;
        for (auto j : got) listed += " " + std::to_string(j);
        expect(got == wanted && counts[p] == wanted.size(),
               std::string("classification of ") + point_rule_rows[p].name + ":" + listed);
    }
}

void stored_predicates(Fixture& f) {
    const size_t first_region = 2, n = sizeof(point_rule_rows) / sizeof(point_rule_rows[0]);
    const size_t stored = 5 - first_region, imaged = 6 - first_region, m = n - first_region;
    expect(n == 9 && std::string(point_rule_rows[5].name) == "multipolygon" &&
               std::string(point_rule_rows[6].name) == "collection_polygon",
           "stored predicates: Point rule rows differ");
    if (n != 9) return;
    std::vector<const char*> hex;
    for (const auto& r : point_rule_rows) hex.push_back(r.ndr);
    Handle region_input = f.decode({hex.begin() + first_region, hex.end()}, 0);
    auto regions = operand_of(f, region_input.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
    expect(regions.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored predicate regions: ") + f.diagnostic.message);
    if (regions.status) return;
    Handle points = f.decode({hex.begin(), hex.begin() + first_region}, 0);
    std::vector<const char*> repeated;
    std::vector<uint64_t> targets;
    for (size_t p = 0; p < first_region; ++p)
        for (const auto j : {stored, imaged}) {
            repeated.push_back(hex[p]);
            targets.push_back(j);
        }
    Handle repeated_points = f.decode(repeated, 0);
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    keys.rows = m;
    cugeo_geometry_cuda_index* index{};
    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto status = cugeo_geometry_cuda_index_prepare(f.context, regions.out.value, &keys, &index, nullptr, &f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored predicate index: ") + f.diagnostic.message);
    if (status) return;
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    f.must(cugeo_geometry_cuda_index_get_info(index, &metadata, &f.diagnostic));
    cugeo_geometry_cuda_result* result{};
    for (uint32_t operation = CUGEO_GEOMETRY_CUDA_CONTAINS; operation <= CUGEO_GEOMETRY_CUDA_COVERED_BY; ++operation)
        for (const auto order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
            const auto want = [&](size_t p) {
                return point_rule_stored[operation - CUGEO_GEOMETRY_CUDA_CONTAINS][2 * p + (order == CUGEO_GEOMETRY_CUDA_REGION_POINT)];
            };
            const auto label = [&](const char* path, size_t p, size_t j) {
                return std::string(path) + " operation " + std::to_string(operation) +
                       (order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? " Point first " : " Point second ") +
                       point_rule_rows[p].name + " / " + point_rule_rows[first_region + j].name;
            };
            auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
            request.operation = operation;
            request.operand_order = order;
            request.targets = targets.data();
            request.target_count = targets.size();
            f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            status = cugeo_geometry_cuda_evaluate_point_region(f.context, repeated_points.value, regions.out.value, &request,
                                                 &result, nullptr, &f.diagnostic);
            expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored point_region: ") + f.diagnostic.message);
            if (!status) {
                const auto got = answers(f, result, targets.size());
                for (size_t k = 0; k < targets.size(); ++k)
                    expect(got[k] == want(k / 2), label("point_region", k / 2, targets[k]) + ": " + got[k]);
            }
            for (const auto j : {stored, imaged}) {
                auto scalar = descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
                scalar.operation = operation;
                scalar.operand_order = order;
                scalar.region_row = j;
                scalar.point_count = first_region;
                f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                status = cugeo_geometry_cuda_evaluate_scalar_region_points(f.context, points.value, regions.out.value, &scalar,
                                                             &result, nullptr, &f.diagnostic);
                expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored scalar: ") + f.diagnostic.message);
                if (status) continue;
                const auto got = answers(f, result, first_region);
                for (size_t p = 0; p < first_region; ++p)
                    expect(got[p] == want(p), label("scalar", p, j) + ": " + got[p]);
            }
            // Prepared: the region rows each Point column of one row selects.
            for (size_t p = 0; p < first_region; ++p) {
                Handle point = f.decode({hex[p]}, 0);
                auto exists = descriptor<cugeo_geometry_cuda_prepared_request>();
                exists.operation = operation;
                exists.operand_order = order;
                exists.consumer = order == CUGEO_GEOMETRY_CUDA_REGION_POINT ? CUGEO_GEOMETRY_CUDA_EXISTS : CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
                exists.left_count = order == CUGEO_GEOMETRY_CUDA_REGION_POINT ? m : 1;
                exists.expected_region_identity = metadata.region_identity;
                exists.expected_key_version_hi = metadata.key_version_hi;
                exists.expected_key_version_lo = metadata.key_version_lo;
                std::vector<uint64_t> selected;
                if (order == CUGEO_GEOMETRY_CUDA_REGION_POINT) {
                    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                    status = cugeo_geometry_cuda_execute_prepared(f.context, point.value, index, &exists, &result, nullptr,
                                                    &f.diagnostic);
                    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored EXISTS: ") + f.diagnostic.message);
                    if (status) continue;
                    auto facts = descriptor<cugeo_geometry_cuda_result_info>();
                    f.must(cugeo_geometry_cuda_result_get_info(result, &facts, &f.diagnostic));
                    selected.resize(facts.length);
                    status = cugeo_geometry_cuda_result_copy_selection_host(result, selected.data(), facts.length,
                                                              &f.diagnostic);
                    cugeo_geometry_cuda_result_release(result);
                    f.must(status);
                } else {
                    auto classify = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
                    classify.spatial = exists;
                    classify.expected_point_identity = f.info(point.value).identity;
                    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
                    f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                    status = cugeo_geometry_cuda_classify_prepared_point_regions_device(f.context, point.value, index, &classify,
                                                                          &result, &telemetry, nullptr,
                                                                          &f.diagnostic);
                    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("stored classification: ") + f.diagnostic.message);
                    if (status) continue;
                    auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
                    cugeo_geometry_cuda_device_lease* lease{};
                    status = cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
                        result, reinterpret_cast<CUstream>(f.stream), &view, &lease, &f.diagnostic);
                    if (status) cugeo_geometry_cuda_result_release(result);
                    f.must(status);
                    uint32_t count = 0;
                    uint64_t first = 0;
                    std::vector<uint64_t> offsets(view.multi_point_count ? view.multi_point_count + 1 : 0),
                        regions_of(view.multi_match_count);
                    const auto copy = [&](void* host, const void* device, size_t bytes) {
                        if (bytes)
                            checked(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, f.stream),
                                    "classification");
                    };
                    copy(&count, view.match_counts, 4);
                    copy(&first, view.first_regions, 8);
                    copy(offsets.data(), view.multi_offsets, offsets.size() * 8);
                    copy(regions_of.data(), view.multi_regions, regions_of.size() * 8);
                    checked(cudaStreamSynchronize(f.stream), "classification");
                    f.must(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic));
                    cugeo_geometry_cuda_result_release(result);
                    if (count == 1) selected.push_back(first);
                    else if (count > 1 && offsets.size() == 2)
                        selected.assign(regions_of.begin() + offsets[0], regions_of.begin() + offsets[1]);
                }
                for (const auto j : {stored, imaged}) {
                    const bool got = std::find(selected.begin(), selected.end(), j) != selected.end();
                    expect(got == (want(p) == 't'), label("prepared", p, j) + ": " + (got ? "t" : "f"));
                }
            }
        }
    cugeo_geometry_cuda_index_release(index);
}

// Transports must retain original family: collection predicates use even-odd
// where Point/Polygon uses nonzero winding (captured point-rule.json).
void collection_point_pairs(Fixture& f, bool reduced) {
    const std::string ring = "06000000000000000000004000000000000000c00000000000001440000000000000204000000000000008c000000000000000400000000000001c400000000000000040000000000000f0bf0000000000002040000000000000004000000000000000c0";
    const std::string polygon = "0103000000" "01000000" + ring;
    const std::string multipolygon = "0106000000" "01000000" + polygon;
    const std::string collection = "0107000000" "01000000" + polygon;
    const std::string point = "010100000000000000000000400000000000000840";
    const std::string retained_point = "010700000001000000" + point;
    const std::string collapsed = "01030000000100000004000000" +
        point.substr(10) + point.substr(10) + point.substr(10) + point.substr(10);
    Handle points = f.decode({"010100000000000000000000400000000000000840"}, 0);
    struct Case {
        std::vector<const char*> regions;
        std::vector<bool> want;
        std::vector<const char*> names;
        std::vector<bool> valid;
    };
    const Case cases[] = {
        {{polygon.c_str(), multipolygon.c_str()}, {true, true}, {"Polygon", "MultiPolygon"}},
        {{collection.c_str()}, {false}, {"GeometryCollection"}},
        // Exact Point-set model: the collection contains (2,3); the raw
        // collapsed Polygon has no nonzero edge or winding interior.
        {{retained_point.c_str(), collapsed.c_str()}, {true, false},
         {"retained Point", "collapsed Polygon"}},
        {{retained_point.c_str(), nullptr, "010700000000000000"}, {true, false, false},
         {"retained Point", "NULL", "EMPTY collection"}, {true, false, true}}};
    for (const auto& c : cases) {
        Handle regions = f.decode(c.regions, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
        auto a = operand_of(f, points.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
        expect(a.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point operand: ") + f.diagnostic.message);
        auto b = operand_of(f, regions.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
        expect(b.status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("pentagram operands: ") + f.diagnostic.message);
        if (a.status || b.status) continue;
        const size_t n = c.regions.size();
        std::vector<uint64_t> point_rows(n, 0), region_rows(n);
        for (size_t i = 0; i < n; ++i) region_rows[i] = i;
        const std::vector<unsigned> transports = reduced ? std::vector<unsigned>{5u}
                                                         : std::vector<unsigned>{0u, 1u, 2u, 3u, 5u, 4u};
        for (unsigned transport : transports) {
            Handle moved;
            auto* region_handle = b.out.value;
            if ((transport & 1) || transport >= 4) {
                std::vector<uint64_t> rows(n);
                for (size_t i = 0; i < n; ++i) rows[i] = n - 1 - i;
                DeviceArray<uint64_t> selected(rows, f.stream);
                auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
                request.count = n; request.rows = selected.data; request.rows_bytes = n * 8;
                request.identity = f.info(region_handle).identity;
                request.cuda_context = f.native; request.device_ordinal = f.ordinal;
                request.producer_stream = reinterpret_cast<CUstream>(f.stream);
                cugeo_geometry_cuda_geometry* sources[]{region_handle, regions.value};
                DeviceArray<uint32_t> owners(std::vector<uint32_t>(n, 0), f.stream);
                if (transport >= 4) {
                    request.source_of = owners.data; request.source_of_bytes = n * 4;
                }
                f.must(cugeo_geometry_cuda_geometry_gather_device(f.context, sources, transport >= 4 ? 2 : 1, &request,
                                                   &moved.value, nullptr, &f.diagnostic));
                region_handle = moved.value;
            }
            if ((transport & 2) || transport == 5) {
                Handle relabeled;
                auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
                request.identity = f.info(region_handle).identity;
                request.cuda_context = f.native; request.device_ordinal = f.ordinal;
                request.producer_stream = reinterpret_cast<CUstream>(f.stream);
                f.must(cugeo_geometry_cuda_geometry_relabel_device(f.context, region_handle, &request,
                                                     &relabeled.value, nullptr, &f.diagnostic));
                moved = std::move(relabeled);
                region_handle = moved.value;
            }
            if (transport >= 4) {
                auto normalized = operand_of(f, moved.value, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, nullptr);
                f.must(normalized.status);
                moved = std::move(normalized.out);
                region_handle = moved.value;
            }

            const auto original = [&](size_t row) {
                return ((transport & 1) || transport >= 4) ? n - 1 - row : row;
            };
            for (unsigned mapping = 0; mapping < (reduced ? 1u : 3u); ++mapping) {
              for (size_t i = 0; i < n; ++i)
                  region_rows[i] = mapping ? std::min(size_t(mapping - 1), n - 1) : i;
              for (bool point_first : {true, false}) {
                DeviceArray<uint64_t> left(point_first ? point_rows : region_rows, f.stream),
                    right(point_first ? region_rows : point_rows, f.stream);
                auto q = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
                q.count = n;
                q.left_rows = left.data;
                q.right_rows = right.data;
                q.left_rows_bytes = q.right_rows_bytes = n * 8;
                q.cuda_context = f.native;
                q.producer_stream = reinterpret_cast<CUstream>(f.stream);
                cugeo_geometry_cuda_result* result{};
                f.diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                const auto status = cugeo_geometry_cuda_evaluate_selected_region_pairs_device(
                    f.context, point_first ? a.out.value : region_handle, point_first ? region_handle : a.out.value,
                    CUGEO_GEOMETRY_CUDA_INTERSECTS, &q, &result, nullptr, &f.diagnostic);
                expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string("Point/region pairs: ") + f.diagnostic.message);
                if (status) continue;
                std::vector<uint8_t> values(n), validity(n);
                f.must(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), n, &f.diagnostic));
                cugeo_geometry_cuda_result_release(result);
                for (size_t i = 0; i < n; ++i)
                    expect(bool(validity[i]) == (c.valid.empty() || c.valid[original(region_rows[i])]) &&
                               (!validity[i] || bool(values[i]) == c.want[original(region_rows[i])]),
                           std::string("POINT(2 3) against ") + c.names[original(region_rows[i])] +
                               (point_first ? ", Point first" : ", Point second") +
                               ", transport " + std::to_string(transport));
              }
            }
            std::vector<int64_t> keys(n), counts(n);
            std::vector<uint8_t> key_valid(n, 1), validity(n);
            for (size_t i = 0; i < n; ++i) keys[i] = int64_t(i);
            auto groups = descriptor<cugeo_geometry_cuda_group_keys>();
            groups.rows = n; groups.values = keys.data(); groups.validity = key_valid.data();
            cugeo_geometry_cuda_index* raw_index{};
            f.must(cugeo_geometry_cuda_index_prepare(f.context, region_handle, &groups, &raw_index, nullptr,
                                      &f.diagnostic));
            std::unique_ptr<cugeo_geometry_cuda_index, decltype(&cugeo_geometry_cuda_index_release)> index(raw_index, cugeo_geometry_cuda_index_release);
            if (transport == 4) { b.out = Handle{}; moved = Handle{}; }
            auto info = descriptor<cugeo_geometry_cuda_index_info>();
            f.must(cugeo_geometry_cuda_index_get_info(index.get(), &info, &f.diagnostic));
            std::map<int64_t, int64_t> wanted;
            for (size_t i = 0; i < n; ++i) if (c.want[original(i)]) wanted[int64_t(i)] = 1;
            for (auto order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
                auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
                request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS; request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
                request.operand_order = order; request.left_count = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 1 : n;
                request.expected_region_identity = info.region_identity;
                request.expected_key_version_hi = info.key_version_hi;
                request.expected_key_version_lo = info.key_version_lo;
                cugeo_geometry_cuda_result* result{};
                f.must(cugeo_geometry_cuda_execute_prepared(f.context, points.value, index.get(), &request,
                                              &result, nullptr, &f.diagnostic));
                auto result_info = descriptor<cugeo_geometry_cuda_result_info>();
                f.must(cugeo_geometry_cuda_result_get_info(result, &result_info, &f.diagnostic));
                f.must(cugeo_geometry_cuda_result_copy_counts_host(result, keys.data(), validity.data(),
                                                     counts.data(), n, &f.diagnostic));
                cugeo_geometry_cuda_result_release(result);
                std::map<int64_t, int64_t> actual;
                for (uint64_t i = 0; i < result_info.length; ++i) {
                    expect(validity[i] == 1, "image prepared count key validity");
                    actual[keys[i]] = counts[i];
                }
                expect(actual == wanted && result_info.length == wanted.size(),
                       "image prepared counts full keyed rows/multiplicity, transport " +
                           std::to_string(transport));
            }
        }
    }
}

// The case groups, by name; a racecheck entry runs a few of them, as the
// program's arguments name them.
const std::vector<std::pair<std::string,std::function<void(Fixture&)>>> groups{
    {"pages",[](Fixture& f) { many_pages(f,8); }},
    {"pending",[](Fixture& f) { pending_inputs(f); pending_failure(f); }},
    {"unresolved",unresolved_mapped},
    {"mapped",[](Fixture& f) {
        for (bool gathered_input:{false,true}) mapped_reservation(f,gathered_input);
    }},
    {"reference",reference},
    {"per_value",per_value_rows},
    {"operand",[](Fixture& f) { intersects_operand(f); operand_whole_rows(f); operand_point_axes(f); }},
    {"point_pairs",[](Fixture& f) { collection_point_pairs(f,false); }},
    {"point_rule",[](Fixture& f) { point_rule_pairs(f); stored_predicates(f); }},
    {"rows",[](Fixture& f) { gathered(f); centroid_of_nan_point(f); }},
    {"grid",beyond_one_grid},
    {"measures",[](Fixture& f) { measures(f); refusals(f); }},
};

// Reduced forms of a group, run only when an argument names them: a racecheck
// entry that keeps every kernel of the group inside a smaller deadline.
const std::vector<std::pair<std::string,std::function<void(Fixture&)>>> reduced_groups{
    {"point_pairs_reduced",[](Fixture& f) { collection_point_pairs(f,true); }},
};

}  // namespace

// Without arguments every group runs; `--pages [rows [repeats]]` runs only
// many_pages; otherwise each argument names a group or a reduced group.
int main(int argc,char** argv) try {
    {
        Fixture f;
        if (argc>1 && std::string(argv[1])=="--pages") {
            for (uint64_t i=0;i<(argc>3 ? std::stoull(argv[3]) : 1);++i)
                many_pages(f,argc>2 ? std::stoull(argv[2]) : 8);
            return failures ? 1 : 0;
        }
        if (argc==1) {
            for (const auto& [name,run]:groups) run(f);
        }
        for (int i=1;i<argc;++i) {
            const auto named=[&](const auto& g) { return g.first==argv[i]; };
            const auto group=std::find_if(groups.begin(),groups.end(),named);
            const auto reduced=std::find_if(reduced_groups.begin(),reduced_groups.end(),named);
            if (group!=groups.end()) group->second(f);
            else if (reduced!=reduced_groups.end()) reduced->second(f);
            else throw std::runtime_error(std::string("unknown group ")+argv[i]);
        }
    }
    if (failures) {
        std::printf("FAIL failures=%d checks=%llu\n", failures, static_cast<unsigned long long>(checks));
        return 1;
    }
    std::printf("PASS checks=%llu records=%zu\n", static_cast<unsigned long long>(checks),
                sizeof(records) / sizeof(records[0]));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
