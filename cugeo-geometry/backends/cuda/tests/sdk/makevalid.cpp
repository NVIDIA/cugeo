// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ST_MakeValid answers are SQL spatial extension 3.6.4 / linked geometry
// library 3.14.1 captures (tools/geometry_makevalid_oracle.py).
// --measure ROWS VERTICES REPEATS times generated valid/invalid mixtures.
// --measure-rings RINGS REPEATS times nesting workloads and prints host reads.
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "tests/sdk/geometry_spans.hpp"
#include "tests/sdk/wkb_result_fixture.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace wkb_result_fixture;
#include "wkb_result_records.hpp"

namespace {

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

cugeo_geometry_cuda_geometry_identity identity(uint64_t value, int32_t srid = 4326) {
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
    ~Handle() { cugeo_geometry_cuda_geometry_release(value); }
};

// A copy of `host` written on `stream`, the producer stream of the calls
// that read it.
template <class T>
struct DeviceArray {
    T* data = nullptr;
    DeviceArray(const std::vector<T>& host, cudaStream_t stream) {
        if (host.empty()) return;
        checked(cudaMalloc(reinterpret_cast<void**>(&data), host.size() * sizeof(T)), "cudaMalloc");
        checked(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice,
                                stream),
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

bool nan_bits(uint64_t bits) {
    return (bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000) &&
           (bits & UINT64_C(0x000fffffffffffff)) != 0;
}

// A column of WKB records (nullptr for NULL) with the leaf inventory and
// root facts cugeo_geometry_cuda_geometry_desc states for CUGEO_GEOMETRY_CUDA_WKB storage.
struct Column {
    std::vector<uint8_t> payload, states, dimensions, families;
    std::vector<int64_t> offsets{0};
    std::vector<int32_t> offsets32{0};
    std::vector<uint8_t> validity;
    uint64_t parts = 0, rings = 0, vertices = 0;
    uint32_t family_mask = 0, axes_mask = 0;
    bool nulls = false;

    explicit Column(const std::vector<const char*>& rows) {
        validity.assign((rows.size() + 7) / 8, 0);
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i]) {
                const auto row = bytes_of(rows[i]);
                payload.insert(payload.end(), row.begin(), row.end());
                const Tree tree = *decode(rows[i]);
                uint64_t row_vertices = 0;
                tally(tree, row_vertices);
                states.push_back(row_vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
                dimensions.push_back(uint8_t(tree.axes));
                families.push_back(uint8_t(tree.family));
                family_mask |= 1U << (tree.family - 1);
                axes_mask |= 1U << tree.axes;
                validity[i / 8] |= uint8_t(1U << (i % 8));
            } else {
                nulls = true;
                states.push_back(CUGEO_GEOMETRY_CUDA_NULL);
                dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
                families.push_back(0);
                axes_mask |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
            }
            offsets.push_back(int64_t(payload.size()));
            offsets32.push_back(int32_t(payload.size()));
        }
    }
    void tally(const Tree& t, uint64_t& row_vertices) {
        if (t.family >= 4) {
            for (const auto& member : t.members) tally(member, row_vertices);
            return;
        }
        ++parts;
        uint64_t v = 0;
        if (t.family == 1) v = !(nan_bits(t.rings[0][0][0]) && nan_bits(t.rings[0][0][1]));
        else for (const auto& ring : t.rings) v += ring.size();
        if (t.family == 3) rings += t.rings.size();
        vertices += v;
        row_vertices += v;
    }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    int32_t ordinal{};
    cudaStream_t stream{};
    explicit Fixture(uint64_t device_bytes = UINT64_C(2) << 30) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = device_bytes;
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
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
            throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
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
    // Region (or, for a Point-only column, Point) layout decoded from the
    // records; status only, so a budget too small for the input is visible.
    cugeo_geometry_cuda_status region(const Column& c, Handle& out, int32_t srid = 4326) {
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_ANY;
        in.rows = c.states.size();
        in.payload = c.payload.empty() ? nullptr : c.payload.data();
        in.payload_bytes = c.payload.size();
        in.offsets = c.offsets32.data();
        in.offsets_bytes = c.offsets32.size() * 4;
        if (c.nulls) {
            in.validity = c.validity.data();
            in.validity_bytes = c.validity.size();
            in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        }
        in.identity = identity(100, srid);
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        return cugeo_geometry_cuda_geometry_decode_wkb_host(context, &in, &out.value, nullptr, &diagnostic);
    }
    Handle region(const Column& c) {
        Handle out;
        must(region(c, out));
        return out;
    }
    // CUGEO_GEOMETRY_CUDA_WKB storage holding the records as they are.
    Handle storage(const Column& c, int32_t srid = 4326) {
        auto s = descriptor<cugeo_geometry_cuda_geometry_desc>();
        s.kind = CUGEO_GEOMETRY_CUDA_WKB;
        s.rows = c.states.size();
        s.parts = c.parts;
        s.rings = c.rings;
        s.vertices = c.vertices;
        s.states = c.states.empty() ? nullptr : c.states.data();
        s.dimensions = c.dimensions.empty() ? nullptr : c.dimensions.data();
        s.families = c.families.empty() ? nullptr : c.families.data();
        s.states_bytes = s.dimensions_bytes = s.families_bytes = c.states.size();
        s.wkb_offsets = c.offsets.data();
        s.wkb_offsets_bytes = c.offsets.size() * 8;
        s.wkb_payload = c.payload.empty() ? nullptr : c.payload.data();
        s.wkb_payload_bytes = c.payload.size();
        s.identity = identity(300, srid);
        auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(s, {c.family_mask, c.axes_mask}, native,
                                                       reinterpret_cast<CUstream>(stream), ordinal);
        Handle out;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        must(cugeo_geometry_cuda_geometry_fill_device(context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &s,
                                        &out.value, nullptr, &diagnostic));
        return out;
    }
    struct Call {
        cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
        Handle out;
        cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
    };
    Call make_valid(cugeo_geometry_cuda_geometry* input, const std::vector<uint64_t>* rows,
                    const std::vector<uint8_t>* selected, uint64_t count,
                    const std::function<void(cugeo_geometry_cuda_cuda_geometry_make_valid_desc&)>& edit = {}) {
        DeviceArray<uint64_t> d_rows(rows ? *rows : std::vector<uint64_t>{}, stream);
        DeviceArray<uint8_t> d_selected(selected ? *selected : std::vector<uint8_t>{}, stream);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_make_valid_desc>();
        request.count = count;
        if (rows) {
            request.rows = d_rows.data;
            request.rows_bytes = 8 * rows->size();
        }
        if (selected) {
            request.selected = d_selected.data;
            request.selected_bytes = selected->size();
        }
        request.identity = identity(900);
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        if (edit) edit(request);
        Call call;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call.status = cugeo_geometry_cuda_geometry_make_valid_device(context, input, &request, &call.out.value,
                                                       &call.stats, &diagnostic);
        return call;
    }
    // The status of a blocking Arrow export of g's first `rows` rows; with
    // `published`, a geoarrow.wkb export's rows (NULL where the validity bit
    // is clear), stamped with `srid` as read() stamps them.
    cugeo_geometry_cuda_status exported(cugeo_geometry_cuda_geometry* g, uint32_t encoding, uint64_t rows,
                          std::vector<Row>* published = nullptr, int32_t srid = 0) {
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        request.encoding = encoding;
        request.row_count = rows;
        ArrowSchema schema{};
        ArrowDeviceArray array{};
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto status = cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &request, &schema, &array,
                                                               nullptr, &stats, &diagnostic);
        if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && published) {
            const ArrowArray& a = array.array;
            expect(a.length == int64_t(rows) && a.n_buffers == 3 && a.offset == 0, "published WKB shape");
            std::vector<int64_t> offsets(rows + 1);
            std::vector<uint8_t> validity((rows + 7) / 8, 0xff);
            checked(cudaMemcpy(offsets.data(), a.buffers[1], offsets.size() * 8, cudaMemcpyDeviceToHost),
                    "published offsets");
            if (a.buffers[0] && !validity.empty())
                checked(cudaMemcpy(validity.data(), a.buffers[0], validity.size(), cudaMemcpyDeviceToHost),
                        "published validity");
            std::vector<uint8_t> payload(size_t(offsets.back()));
            if (!payload.empty())
                checked(cudaMemcpy(payload.data(), a.buffers[2], payload.size(), cudaMemcpyDeviceToHost),
                        "published payload");
            for (uint64_t i = 0; i < rows; ++i) {
                if (!((validity[i / 8] >> (i % 8)) & 1)) {
                    published->emplace_back();
                    continue;
                }
                const auto text = hex_of(payload.data() + offsets[i], size_t(offsets[i + 1] - offsets[i]));
                Tree tree = *decode(text.c_str());
                std::function<void(Tree&)> stamp = [&](Tree& t) {
                    t.srid = uint32_t(srid);
                    for (auto& member : t.members) stamp(member);
                };
                stamp(tree);
                published->emplace_back(std::move(tree));
            }
        }
        if (schema.release) schema.release(&schema);
        if (array.array.release) array.array.release(&array.array);
        return status;
    }
    struct Output {
        std::vector<Row> rows;
        std::vector<uint8_t> states, dimensions, families;
        cugeo_geometry_cuda_geometry_info info{};
    };
    // The output's rows decoded; every record must carry no SRID word, and
    // the identity's SRID is then applied to compare with the captures.
    Output read(cugeo_geometry_cuda_geometry* g) {
        Output out;
        out.info = info(g);
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        must(cugeo_geometry_cuda_geometry_borrow_storage_device(g, reinterpret_cast<CUstream>(stream), &view, &lease,
                                                  &diagnostic));
        checked(cudaStreamSynchronize(stream), "sync");
        const auto& s = view.geometry;
        auto get = [](const void* p, uint64_t bytes) {
            std::vector<uint8_t> host(bytes);
            if (bytes) checked(cudaMemcpy(host.data(), p, bytes, cudaMemcpyDeviceToHost), "download");
            return host;
        };
        const auto offsets_bytes = get(s.wkb_offsets, s.wkb_offsets_bytes);
        const auto payload = get(s.wkb_payload, s.wkb_payload_bytes);
        out.states = get(s.states, s.states_bytes);
        out.dimensions = get(s.dimensions, s.dimensions_bytes);
        out.families = get(s.families, s.families_bytes);
        must(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic));
        std::vector<int64_t> offsets(offsets_bytes.size() / 8);
        std::memcpy(offsets.data(), offsets_bytes.data(), offsets_bytes.size());
        expect(s.kind == CUGEO_GEOMETRY_CUDA_WKB && offsets.size() == out.info.rows + 1 && !offsets.empty() &&
                   offsets.front() == 0 && uint64_t(offsets.back()) == payload.size(),
               "output WKB spans");
        for (uint64_t i = 0; i + 1 < offsets.size(); ++i) {
            if (out.states[i] == CUGEO_GEOMETRY_CUDA_NULL) {
                expect(offsets[i] == offsets[i + 1], "NULL row holds no bytes");
                out.rows.emplace_back();
                continue;
            }
            const auto text = hex_of(payload.data() + offsets[i], size_t(offsets[i + 1] - offsets[i]));
            Tree tree = *decode(text.c_str());
            expect(text.compare(0, 2, "01") == 0, "row " + std::to_string(i) + " little-endian");
            std::function<void(Tree&)> stamp = [&](Tree& t) {
                expect(t.srid == 0, "row " + std::to_string(i) + " carries no SRID word");
                t.srid = uint32_t(out.info.identity.srid);
                for (auto& member : t.members) stamp(member);
            };
            stamp(tree);
            out.rows.emplace_back(std::move(tree));
        }
        return out;
    }
};

std::vector<const Record*> scoped(const char* scope) {
    std::vector<const Record*> out;
    for (const auto& r : records)
        if (std::string(r.scope) == scope) out.push_back(&r);
    return out;
}

const Record& named(const char* name) {
    for (const auto& r : records)
        if (std::string(r.name) == name) return r;
    throw std::runtime_error(std::string("no record ") + name);
}

bool vertices_of(const Tree& t) {
    if (t.family == 1) return !(nan_bits(t.rings[0][0][0]) && nan_bits(t.rings[0][0][1]));
    for (const auto& ring : t.rings)
        if (!ring.empty()) return true;
    for (const auto& member : t.members)
        if (vertices_of(member)) return true;
    return false;
}

// The output row against the record's captured result: byte for byte when
// the SQL oracle returns the input unchanged (the row is valid), otherwise up
// to directed ring starts and sibling order; NULL where the SQL oracle returns NULL.
void compare(const Fixture::Output& out, uint64_t i, const Record* r, const std::string& label) {
    const std::string name = label + " row " + std::to_string(i) + (r ? std::string(" ") + r->name : " NULL");
    const Row expected = r && r->output ? decode(r->output) : Row{};
    const Row input = r && r->input ? decode(r->input) : Row{};
    const Row& got = out.rows[i];
    const bool verbatim = input && expected && key(*input, false) == key(*expected, false);
    expect(equal(got, expected, !verbatim), name + (verbatim ? " verbatim" : " repaired"));
    expect(out.dimensions[i] == CUGEO_GEOMETRY_CUDA_XY, name + " dimension");
    if (!expected) {
        expect(out.states[i] == CUGEO_GEOMETRY_CUDA_NULL && out.families[i] == 0, name + " NULL facts");
        return;
    }
    expect(out.families[i] == expected->family, name + " family");
    expect(out.states[i] == (vertices_of(*expected) ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY), name + " state");
}

uint32_t family_mask_of(const std::vector<const Record*>& expected) {
    uint32_t mask = 0;
    for (const auto* r : expected)
        if (r && r->output) mask |= 1U << (decode(r->output)->family - 1);
    return mask;
}

void expect_info(const Fixture::Output& out, uint64_t rows, uint32_t family_mask, const std::string& label) {
    expect(out.info.kind == CUGEO_GEOMETRY_CUDA_WKB && out.info.rows == rows, label + " kind and rows");
    expect(out.info.family_mask == family_mask, label + " family mask " + std::to_string(out.info.family_mask));
    expect(out.info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY, label + " axes mask");
    expect(out.info.identity.srid == 4326 && out.info.identity.hi == identity(900).hi &&
               out.info.identity.lo == identity(900).lo,
           label + " identity");
}

std::vector<const char*> inputs(const std::vector<const Record*>& rows) {
    std::vector<const char*> out;
    for (const auto* r : rows) out.push_back(r ? r->input : nullptr);
    return out;
}

// Every selected record in fixture order, row i repairing row i.
void reference(Fixture& f) {
    const auto selected = scoped("selected");
    expect(selected.size() >= 50, "selected records present");
    const Column column(inputs(selected));
    for (const bool wkb : {false, true}) {
        const std::string label = wkb ? "storage" : "region";
        Handle input = wkb ? f.storage(column) : f.region(column);
        auto call = f.make_valid(input.value, nullptr, nullptr, selected.size());
        expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS && call.out.value,
               label + " reference status " + std::to_string(call.status) + " " + f.diagnostic.message);
        if (call.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
        const auto out = f.read(call.out.value);
        expect_info(out, selected.size(), family_mask_of(selected), label);
        for (uint64_t i = 0; i < selected.size(); ++i) compare(out, i, selected[i], label);
        std::vector<Row> published;
        expect(f.exported(call.out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, selected.size(), &published,
                          out.info.identity.srid) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   published.size() == out.rows.size(),
               label + " Arrow WKB publication " + f.diagnostic.message);
        for (uint64_t i = 0; i < published.size() && i < out.rows.size(); ++i)
            expect(equal(published[i], out.rows[i]),
                   label + " row " + std::to_string(i) + " " + selected[i]->name + " published");
        expect(f.exported(call.out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, selected.size()) ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               label + " native mixed-family export refused");
        expect(call.stats.output_count == selected.size() && call.stats.retained_bytes > 0,
               label + " stats");
    }
    {
        Handle input = f.region(column);
        auto none = f.make_valid(input.value, nullptr, nullptr, 0);
        expect(none.status == CUGEO_GEOMETRY_CUDA_SUCCESS && none.out.value && f.info(none.out.value).rows == 0,
               "zero rows");
    }
}

// Gathered rows: reversed, duplicated, NULL row ids and unselected rows,
// with refusable rows present but never demanded.
void gathered(Fixture& f) {
    const auto selected = scoped("selected");
    for (const bool wkb : {false, true}) {
        const std::string label = wkb ? "gathered storage" : "gathered region";
        auto column_records = selected;
        std::vector<const char*> refusable{"xyz", "xym", "xyzm", "point_input"};
        if (wkb) refusable.push_back("nested_transport");
        const uint64_t first_refusable = column_records.size();
        for (const auto* name : refusable) column_records.push_back(&named(name));
        const Column column(inputs(column_records));
        Handle input = wkb ? f.storage(column) : f.region(column);
        std::vector<uint64_t> rows;
        std::vector<uint8_t> demand;
        for (uint64_t i = column_records.size(); i-- > 0;) {
            rows.push_back(i);
            demand.push_back(i < first_refusable && i % 7 != 3);
        }
        rows.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
        demand.push_back(1);
        for (uint64_t i = 0; i < first_refusable; i += 5) {
            rows.push_back(i);
            demand.push_back(1);
        }
        rows.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
        demand.push_back(0);
        rows.push_back(0);
        demand.push_back(1);
        for (const bool masked : {true, false}) {
            std::vector<uint64_t> call_rows = rows;
            if (!masked) {
                call_rows.erase(std::remove_if(call_rows.begin(), call_rows.end(),
                                               [&](uint64_t r) { return r != CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW && r >= first_refusable; }),
                                call_rows.end());
            }
            std::vector<const Record*> expected;
            for (uint64_t i = 0; i < call_rows.size(); ++i) {
                const bool demanded = !masked || demand[i];
                expected.push_back(call_rows[i] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW || !demanded ? nullptr
                                                                                      : column_records[call_rows[i]]);
            }
            auto call = f.make_valid(input.value, &call_rows, masked ? &demand : nullptr, call_rows.size());
            const std::string name = label + (masked ? " selected" : " unmasked");
            expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   name + " status " + std::to_string(call.status) + " " + f.diagnostic.message);
            if (call.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
            const auto out = f.read(call.out.value);
            expect_info(out, call_rows.size(), family_mask_of(expected), name);
            for (uint64_t i = 0; i < call_rows.size(); ++i) compare(out, i, expected[i], name);
        }
    }
}

void refused(Fixture::Call& call, cugeo_geometry_cuda_status status, const std::string& what, Fixture& f) {
    expect(call.status == status && call.out.value == nullptr,
           what + ": status " + std::to_string(call.status) + " (want " + std::to_string(status) + ") " +
               f.diagnostic.message);
}

// The refusal and the output row its diagnostic names (makevalid.md: the
// lowest refused output row, not the input row).
void refused(Fixture::Call& call, cugeo_geometry_cuda_status status, uint64_t row, const std::string& what,
             Fixture& f) {
    refused(call, status, what, f);
    const std::string named = "make valid of row " + std::to_string(row) + ":";
    expect(std::strncmp(f.diagnostic.message, named.c_str(), named.size()) == 0,
           what + ": names output row " + std::to_string(row) + ": " + f.diagnostic.message);
}

void all_null(Fixture& f, Fixture::Call& call, uint64_t rows, const std::string& what) {
    expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
           what + ": status " + std::to_string(call.status) + " " + f.diagnostic.message);
    if (call.status != CUGEO_GEOMETRY_CUDA_SUCCESS) return;
    const auto out = f.read(call.out.value);
    expect_info(out, rows, 0, what);
    for (uint64_t i = 0; i < rows; ++i) compare(out, i, nullptr, what);
}

// Admission reads the input's own row facts before any row is read: refused
// rows are named by output row whatever the layout (a GeometryCollection
// gathered from WKB storage included), the lowest refused row wins across
// row ids, families and dimensions, and calls whose demanded rows are all
// NULL or undemanded succeed on every layout: an all-NULL column decoded
// with CUGEO_GEOMETRY_CUDA_ANY, and a Point-only column in Point layout or WKB storage
// with every Point row unselected or read through CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW.
void admission(Fixture& f) {
    const auto& valid = named("valid");
    {
        const Column collection({valid.input, named("nested_transport").input});
        Handle storage = f.storage(collection);
        std::vector<uint64_t> rows{1, 0};
        auto call = f.make_valid(storage.value, &rows, nullptr, 2);
        refused(call, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 0, "gathered storage GeometryCollection", f);
        std::vector<uint8_t> demand{0, 1};
        auto unselected = f.make_valid(storage.value, &rows, &demand, 2);
        expect(unselected.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "unselected storage GeometryCollection: " + std::string(f.diagnostic.message));
        if (unselected.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
            const auto out = f.read(unselected.out.value);
            compare(out, 0, nullptr, "unselected storage GeometryCollection");
            compare(out, 1, &valid, "unselected storage GeometryCollection");
        }
    }
    const Column mixed({valid.input, named("bowtie").input, named("xyz").input,
                        named("point_input").input});
    for (const bool wkb : {false, true}) {
        Handle input = wkb ? f.storage(mixed) : f.region(mixed);
        const std::string label = wkb ? "storage" : "region";
        std::vector<uint64_t> point_first{0, 3, 2};
        auto point = f.make_valid(input.value, &point_first, nullptr, 3);
        refused(point, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 1, label + " Point before Z", f);
        std::vector<uint64_t> z_first{2, 9, 3};
        auto z = f.make_valid(input.value, &z_first, nullptr, 3);
        refused(z, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 0, label + " Z before a row id", f);
        std::vector<uint64_t> id_first{9, 2};
        auto id = f.make_valid(input.value, &id_first, nullptr, 2);
        refused(id, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, 0, label + " row id before Z", f);
    }
    {
        const Column nulls({nullptr, nullptr});
        Handle decoded = f.region(nulls);
        auto call = f.make_valid(decoded.value, nullptr, nullptr, 2);
        all_null(f, call, 2,
                 "all-NULL decoded column (kind " + std::to_string(f.info(decoded.value).kind) + ")");
    }
    const auto& point = named("point_input");
    const Column points({point.input, point.input, nullptr});
    for (const bool wkb : {false, true}) {
        Handle input = wkb ? f.storage(points) : f.region(points);
        const std::string label = wkb ? "Point storage" : "Point layout";
        if (!wkb) expect(f.info(input.value).kind == CUGEO_GEOMETRY_CUDA_POINT, "Point-only column decodes to Point layout");
        std::vector<uint8_t> none{0, 0, 1};
        auto unselected = f.make_valid(input.value, nullptr, &none, 3);
        all_null(f, unselected, 3, label + " unselected");
        std::vector<uint64_t> null_ids{CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 2, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW};
        auto ids = f.make_valid(input.value, &null_ids, nullptr, 3);
        all_null(f, ids, 3, label + " NULL ids");
        std::vector<uint64_t> demanded{2, 1};
        auto row = f.make_valid(input.value, &demanded, nullptr, 2);
        refused(row, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 1, label + " demanded Point", f);
    }
}

void refusals(Fixture& f) {
    const auto& valid = named("valid");
    const auto& bowtie = named("bowtie");
    // Z/M and Point rows, and the rows the geometry library 3.14.1 nodes only after its
    // floating-point noding fails validation (tools/geometry_makevalid_oracle.py
    // SNAPPED): capability gaps, refused naming their row with no output.
    for (const char* name : {"xyz", "xym", "xyzm", "point_input", "snapped_sliver", "snapped_star"}) {
        const Column column({valid.input, bowtie.input, named(name).input});
        Handle region = f.region(column);
        auto call = f.make_valid(region.value, nullptr, nullptr, 3);
        refused(call, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 2, std::string("region ") + name, f);
        std::vector<uint64_t> rows{2, 0};
        auto gathered = f.make_valid(region.value, &rows, nullptr, 2);
        refused(gathered, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 0, std::string("gathered region ") + name, f);
        Handle storage = f.storage(column);
        auto stored = f.make_valid(storage.value, nullptr, nullptr, 3);
        refused(stored, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 2, std::string("storage ") + name, f);
        auto gathered_storage = f.make_valid(storage.value, &rows, nullptr, 2);
        refused(gathered_storage, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, 0, std::string("gathered storage ") + name, f);
    }
    const Column column({valid.input, bowtie.input, nullptr});
    Handle region = f.region(column);
    for (const uint64_t beyond : {UINT64_C(3), UINT64_C(1) << 40, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW - 1}) {
        std::vector<uint64_t> rows{0, beyond, 1};
        auto call = f.make_valid(region.value, &rows, nullptr, 3);
        refused(call, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, 1, "row id " + std::to_string(beyond), f);
        std::vector<uint8_t> demand{1, 0, 1};
        auto unselected = f.make_valid(region.value, &rows, &demand, 3);
        refused(unselected, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, 1, "unselected row id " + std::to_string(beyond), f);
    }
    {
        auto call = f.make_valid(region.value, nullptr, nullptr, 4);
        refused(call, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "count beyond the input's rows", f);
    }
    using Edit = std::function<void(cugeo_geometry_cuda_cuda_geometry_make_valid_desc&)>;
    std::vector<uint64_t> rows{1, 0};
    std::vector<uint8_t> demand{1, 1};
    const std::vector<std::pair<std::string, Edit>> descriptors{
        {"flags", [](auto& d) { d.flags = 1; }},
        {"reserved0", [](auto& d) { d.reserved0 = 1; }},
        {"reserved[0]", [](auto& d) { d.reserved[0] = 1; }},
        {"reserved[3]", [](auto& d) { d.reserved[3] = 1; }},
        {"struct_size", [](auto& d) { d.struct_size = 8; }},
        {"short row span", [](auto& d) { d.rows_bytes -= 8; }},
        {"row bytes without rows", [](auto& d) { d.rows = nullptr; }},
        {"short selection", [](auto& d) { d.selected_bytes -= 1; }},
        {"selection bytes without selection", [](auto& d) { d.selected = nullptr; }},
        {"host row span", [&](auto& d) { d.rows = rows.data(); }},
    };
    for (const auto& [name, edit] : descriptors) {
        auto call = f.make_valid(region.value, &rows, &demand, 2, edit);
        refused(call, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, name, f);
    }
    {
        auto call = f.make_valid(region.value, &rows, &demand, 2, [](auto& d) { d.identity.srid = 3857; });
        refused(call, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "foreign SRID", f);
        auto ordinal = f.make_valid(region.value, &rows, &demand, 2, [](auto& d) { d.device_ordinal += 1; });
        refused(ordinal, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "other device ordinal", f);
    }
    auto none = f.make_valid(nullptr, &rows, &demand, 2);
    refused(none, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "no input", f);
    auto accepted = f.make_valid(region.value, &rows, &demand, 2);
    expect(accepted.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "control call after refusals");
}

void budgets() {
    const auto selected = scoped("selected");
    std::vector<const Record*> rows;
    for (size_t i = 0; rows.size() < 4096; ++i) rows.push_back(selected[i % selected.size()]);
    const Column column(inputs(rows));
    uint64_t input_bytes = 0;
    {
        Fixture probe;
        const auto before = probe.owned_bytes();
        Handle input = probe.region(column);
        input_bytes = probe.owned_bytes() - before;
    }
    int capacity = 0, success = 0, input_refused = 0;
    for (const double factor : {1.05, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0, 64.0}) {
        const uint64_t budget = uint64_t(double(input_bytes) * factor) + (UINT64_C(1) << 20);
        Fixture f(budget);
        Handle input;
        const auto decoded = f.region(column, input);
        if (decoded != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            expect(decoded == CUGEO_GEOMETRY_CUDA_CAPACITY, "budget input status " + std::to_string(decoded));
            ++input_refused;
            continue;
        }
        const auto baseline = f.owned_bytes();
        auto call = f.make_valid(input.value, nullptr, nullptr, rows.size());
        const std::string label = "budget " + std::to_string(budget);
        if (call.status == CUGEO_GEOMETRY_CUDA_CAPACITY) {
            ++capacity;
            expect(call.out.value == nullptr && f.owned_bytes() == baseline, label + " retains nothing");
            continue;
        }
        expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS, label + " status " + std::to_string(call.status) + " " +
                                                 f.diagnostic.message);
        if (call.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
        ++success;
        const auto out = f.read(call.out.value);
        for (uint64_t i = 0; i < rows.size(); ++i) compare(out, i, rows[i], label);
    }
    std::printf("budgets: input %llu bytes, input refused %d, capacity %d, success %d\n",
                static_cast<unsigned long long>(input_bytes), input_refused, capacity, success);
    expect(capacity > 0 && success > 0, "budgets reach both CUGEO_GEOMETRY_CUDA_CAPACITY and success");
}

// Little-endian WKB Polygon of a regular n-gon shell around (cx, cy) with a
// hole; `twist` swaps two shell vertices so the shell crosses itself once.
void polygon(std::vector<uint8_t>& out, double cx, double cy, uint32_t n, bool twist) {
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    auto f64 = [&](double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i) out.push_back(uint8_t(bits >> (8 * i)));
    };
    out.push_back(1);
    u32(3);
    u32(2);
    for (const double radius : {40.0, 10.0}) {
        std::vector<std::pair<double, double>> ring;
        for (uint32_t k = 0; k < n; ++k) {
            const double a = 2 * M_PI * k / n;
            ring.push_back({cx + radius * std::cos(a), cy + radius * std::sin(a)});
        }
        if (twist && radius > 20) std::swap(ring[1], ring[2]);
        ring.push_back(ring.front());
        u32(uint32_t(ring.size()));
        for (const auto& [x, y] : ring) {
            f64(x);
            f64(y);
        }
    }
}

int measure(uint64_t rows, uint32_t vertices, int repeats) {
    cudaDeviceProp prop{};
    checked(cudaGetDeviceProperties(&prop, 0), "device properties");
    std::printf("device %s cc %d.%d SMs %d, rows %llu, ring vertices %u, repeats %d\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount, static_cast<unsigned long long>(rows), vertices, repeats);
    // runtime_baseline and the peaks are device-wide: the call's own peak is
    // a peak less the baseline.
    std::printf("invalid_fraction,median_ms,min_ms,rows_per_s,input_bytes,retained_bytes,scratch_bytes,"
                "runtime_baseline,planned_peak,observed_peak,kernel_launches,primitive_calls,d2h_bytes,"
                "scalar_reads\n");
    for (const double fraction : {0.0, 0.01, 0.1, 0.5, 1.0}) {
        std::vector<uint8_t> payload;
        std::vector<int64_t> offsets{0};
        const uint64_t period = fraction > 0 ? uint64_t(std::llround(1.0 / fraction)) : 0;
        for (uint64_t i = 0; i < rows; ++i) {
            polygon(payload, double(i % 1024) * 100.0, double(i / 1024) * 100.0, vertices,
                    period && i % period == 0);
            offsets.push_back(int64_t(payload.size()));
        }
        Fixture f(UINT64_C(64) << 30);
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_REGION;
        in.flags = CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;
        in.rows = rows;
        in.payload = payload.data();
        in.payload_bytes = payload.size();
        in.offsets = reinterpret_cast<const int32_t*>(offsets.data());
        in.offsets_bytes = offsets.size() * 8;
        in.identity = identity(100);
        Handle input;
        f.must(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &in, &input.value, nullptr, &f.diagnostic));
        const auto input_bytes = f.info(input.value).owned_device_bytes;
        std::vector<double> ms;
        cugeo_geometry_cuda_stats last = descriptor<cugeo_geometry_cuda_stats>();
        for (int r = 0; r <= repeats; ++r) {
            const auto start = std::chrono::steady_clock::now();
            auto call = f.make_valid(input.value, nullptr, nullptr, rows);
            const auto stop = std::chrono::steady_clock::now();
            f.must(call.status);
            if (r == 0) continue;
            ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
            last = call.stats;
        }
        std::sort(ms.begin(), ms.end());
        const double median = ms[ms.size() / 2];
        std::printf("%.2f,%.3f,%.3f,%.0f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", fraction, median,
                    ms.front(),
                    double(rows) / (median / 1000.0), static_cast<unsigned long long>(input_bytes),
                    static_cast<unsigned long long>(last.retained_bytes),
                    static_cast<unsigned long long>(last.scratch_bytes),
                    static_cast<unsigned long long>(last.runtime_baseline),
                    static_cast<unsigned long long>(last.planned_peak),
                    static_cast<unsigned long long>(last.observed_peak),
                    static_cast<unsigned long long>(last.kernel_launches),
                    static_cast<unsigned long long>(last.primitive_calls),
                    static_cast<unsigned long long>(last.d2h_bytes),
                    static_cast<unsigned long long>(last.scalar_reads));
    }
    return 0;
}

std::vector<uint8_t> many_rings(const std::string& shape, uint64_t rings);

// The captured repairs require clockwise shells and counterclockwise holes.
void many_ring_rows(Fixture& f) {
    constexpr uint64_t kRings = 4096;
    for (const char* shape : {"squares", "holes", "stray"}) {
        const auto wkb = many_rings(shape, kRings);
        const std::string text = hex_of(wkb.data(), wkb.size());
        const Column column({text.c_str()});
        const bool stray = std::string(shape) == "stray";
        Row expected = decode(text.c_str());
        if (stray) {
            auto rings = std::move(expected->rings);
            const auto clockwise = [](Line ring) {
                std::reverse(ring.begin(), ring.end());
                return ring;
            };
            Tree shell{3, expected->axes, 0, {clockwise(rings.front())}, {}};
            shell.rings.insert(shell.rings.end(), rings.begin() + 1, rings.end() - 1);
            Tree square{3, expected->axes, 0, {clockwise(rings.back())}, {}};
            expected->family = 6;
            expected->members = {std::move(shell), std::move(square)};
        }
        for (const bool storage : {false, true}) {
            const std::string label = std::string(shape) + (storage ? " storage" : " region");
            Handle in = storage ? f.storage(column) : f.region(column);
            auto call = f.make_valid(in.value, nullptr, nullptr, 1);
            expect(call.status == CUGEO_GEOMETRY_CUDA_SUCCESS && call.out.value,
                   label + " status " + std::to_string(call.status) + " " + f.diagnostic.message);
            if (call.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
            auto out = f.read(call.out.value);
            expected->srid = uint32_t(out.info.identity.srid);
            for (auto& member : expected->members) member.srid = expected->srid;
            expect(equal(out.rows[0], expected, stray),
                   label + (stray ? " repaired into the shell and the stray" : " valid row unchanged"));
        }
    }
}

// Little-endian WKB of unit squares. "squares" is a MultiPolygon,
// "holes" encloses its grid, and "stray" puts the last hole outside its shell.
std::vector<uint8_t> many_rings(const std::string& shape, uint64_t rings) {
    std::vector<uint8_t> out;
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    auto f64 = [&](double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i) out.push_back(uint8_t(bits >> (8 * i)));
    };
    auto ring = [&](double x0, double y0, double x1, double y1) {
        u32(5);
        for (const auto& [x, y] : {std::pair{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}) {
            f64(x);
            f64(y);
        }
    };
    const uint64_t side = uint64_t(std::ceil(std::sqrt(double(rings))));
    out.push_back(1);
    if (shape == "squares") {
        u32(6);
        u32(uint32_t(rings));
        for (uint64_t i = 0; i < rings; ++i) {
            out.push_back(1);
            u32(3);
            u32(1);
            ring(2.0 * double(i % side), 2.0 * double(i / side), 2.0 * double(i % side) + 1,
                 2.0 * double(i / side) + 1);
        }
        return out;
    }
    u32(3);
    u32(uint32_t(rings));
    ring(-1, -1, 2.0 * double(side) + 1, 2.0 * double(side) + 1);
    for (uint64_t i = 1; i < rings; ++i) {
        const bool stray = shape == "stray" && i + 1 == rings;
        const double x = stray ? -4.0 : 2.0 * double(i % side), y = stray ? -4.0 : 2.0 * double(i / side);
        ring(x, y, x + 1, y + 1);
    }
    return out;
}

// One row per call of each many_rings shape, from region input and from
// CUGEO_GEOMETRY_CUDA_WKB storage.
int measure_rings(uint64_t rings, int repeats) {
    cudaDeviceProp prop{};
    checked(cudaGetDeviceProperties(&prop, 0), "device properties");
    std::printf("device %s cc %d.%d SMs %d, rings %llu, repeats %d\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, static_cast<unsigned long long>(rings), repeats);
    std::printf("shape,input,median_ms,min_ms,max_ms,kernel_launches,primitive_calls,scalar_reads,d2h_bytes\n");
    for (const char* shape : {"squares", "holes", "stray"}) {
        const auto wkb = many_rings(shape, rings);
        const std::string text = hex_of(wkb.data(), wkb.size());
        const Column column({text.c_str()});
        Fixture f(UINT64_C(64) << 30);
        for (const char* input : {"region", "wkb"}) {
            Handle in = std::string(input) == "region" ? f.region(column) : f.storage(column);
            std::vector<double> ms;
            cugeo_geometry_cuda_stats last = descriptor<cugeo_geometry_cuda_stats>();
            for (int r = 0; r <= repeats; ++r) {
                const auto start = std::chrono::steady_clock::now();
                auto call = f.make_valid(in.value, nullptr, nullptr, 1);
                const auto stop = std::chrono::steady_clock::now();
                f.must(call.status);
                if (r == 0) continue;
                ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
                last = call.stats;
            }
            std::sort(ms.begin(), ms.end());
            std::printf("%s,%s,%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu\n", shape, input, ms[ms.size() / 2],
                        ms.front(), ms.back(), static_cast<unsigned long long>(last.kernel_launches),
                        static_cast<unsigned long long>(last.primitive_calls),
                        static_cast<unsigned long long>(last.scalar_reads),
                        static_cast<unsigned long long>(last.d2h_bytes));
        }
    }
    return 0;
}

}  // namespace

// --only NAME...: only the named checks (reference, gathered, refusals,
// admission, rings, budgets).
int main(int argc, char** argv) try {
    if (argc == 5 && std::string(argv[1]) == "--measure")
        return measure(std::stoull(argv[2]), uint32_t(std::stoul(argv[3])), std::stoi(argv[4]));
    if (argc == 4 && std::string(argv[1]) == "--measure-rings")
        return measure_rings(std::stoull(argv[2]), std::stoi(argv[3]));
    const bool only = argc > 2 && std::string(argv[1]) == "--only";
    if (argc != 1 && !only)
        throw std::runtime_error(
            "usage: makevalid [--measure ROWS VERTICES REPEATS | --measure-rings RINGS REPEATS | --only NAME...]");
    std::vector<std::string> names(argv + (only ? 2 : argc), argv + argc);
    const auto run = [&](const char* name) {
        const auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) return !only;
        names.erase(found);
        return true;
    };
    const bool fixture_checks[] = {run("reference"), run("gathered"), run("refusals"), run("admission"),
                                   run("rings")};
    const bool budget_checks = run("budgets");
    if (!names.empty()) throw std::runtime_error("unknown check " + names.front());
    if (std::find(std::begin(fixture_checks), std::end(fixture_checks), true) != std::end(fixture_checks)) {
        Fixture f;
        if (fixture_checks[0]) reference(f);
        if (fixture_checks[1]) gathered(f);
        if (fixture_checks[2]) refusals(f);
        if (fixture_checks[3]) admission(f);
        if (fixture_checks[4]) many_ring_rows(f);
    }
    if (budget_checks) budgets();
    if (failures) {
        std::printf("FAIL failures=%d checks=%llu\n", failures, static_cast<unsigned long long>(checks));
        return 1;
    }
    std::printf("PASS checks=%llu selected=%zu\n", static_cast<unsigned long long>(checks), scoped("selected").size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
