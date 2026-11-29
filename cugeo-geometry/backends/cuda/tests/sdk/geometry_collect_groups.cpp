// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tests/sdk/overlay_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "src/api/api_internal.hpp"
#include "src/providers/cuda_cpp_internal.hpp"

#include <future>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
using namespace overlay_fixture;
using overlay_fixture::descriptor;
using Bytes = std::vector<uint8_t>;

template<class T> void append(Bytes& out, T value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(value));
}
Bytes header(uint32_t type) {
    Bytes out{1};
    append(out, type);
    return out;
}
Bytes point(double x, double y) {
    auto out = header(1);
    append(out, x);
    append(out, y);
    return out;
}
Bytes multi(uint32_t family, std::vector<Bytes> const& rows) {
    auto out = header(family);
    append(out, uint32_t(rows.size()));
    for (auto const& row : rows) out.insert(out.end(), row.begin(), row.end());
    return out;
}
Handle decode(Fixture& f, std::vector<Bytes> const& rows) {
    Bytes payload, validity((rows.size() + 7) / 8);
    std::vector<int32_t> offsets{0};
    for (size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].empty()) validity[i / 8] |= uint8_t(1u << (i % 8));
        payload.insert(payload.end(), rows[i].begin(), rows[i].end());
        offsets.push_back(static_cast<int32_t>(payload.size()));
    }
    auto request = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    request.kind = CUGEO_GEOMETRY_CUDA_ANY;
    request.rows = rows.size();
    request.payload = payload.data();
    request.payload_bytes = payload.size();
    request.offsets = offsets.data();
    request.offsets_bytes = offsets.size() * sizeof(int32_t);
    request.validity = validity.data();
    request.validity_bytes = validity.size();
    request.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    request.identity = identity(100);
    request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    request.identity.assurance_hi = request.identity.assurance_lo = 0;
    Handle result;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f.context, &request, &result.value, nullptr, &f.diagnostic),
          f.diagnostic);
    return result;
}

struct Member {
    Bytes wkb;
    uint32_t family;
    uint8_t state;
};

// Independent host model of the collection contract: retain occurrences,
// choose the common simple family's Multi type, otherwise retain nesting.
Bytes model(std::vector<Member> const& input, uint64_t first, uint64_t last) {
    std::vector<Bytes> kept;
    uint32_t common = 0;
    for (auto i = first; i < last; ++i) {
        if (input[i].state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        kept.push_back(input[i].wkb);
        if (!common) common = input[i].family;
        else if (common != input[i].family) common = 7;
    }
    if (kept.empty()) return {};
    auto out = header((common <= 3 ? common + 3 : 7) | 0x20000000u);
    append(out, uint32_t{4326});
    append(out, uint32_t(kept.size()));
    for (auto const& row : kept) out.insert(out.end(), row.begin(), row.end());
    return out;
}

cugeo_geometry_cuda_status collect(Fixture& f, cugeo_geometry_cuda_geometry* members, std::vector<uint64_t> const& offsets,
                      Handle& result, bool late = false, cugeo_geometry_cuda_stats* stats = nullptr,
                      int32_t srid = 4326, cugeo_geometry_cuda_srid_mode mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    DeviceArray<uint64_t> device(offsets, f.stream);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_collect_groups_desc>();
    request.group_count = offsets.size() - 1;
    request.group_offsets = device.data;
    request.group_offsets_bytes = offsets.size() * 8;
    request.identity = identity(300, srid);
    request.identity.srid_mode = mode;
    request.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    request.identity.assurance_hi = request.identity.assurance_lo = 0;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    checked(cudaStreamSynchronize(f.stream), "retire member offset upload");
    if (!late)
        return cugeo_geometry_cuda_geometry_collect_groups_device(f.context, members, &request, &result.value,
                                                     stats, &f.diagnostic);
    DeviceArray<uint64_t> fresh(offsets, f.stream);
    checked(cudaMemsetAsync(device.data, 0, offsets.size() * 8, f.stream), "clear group offsets");
    checked(cudaStreamSynchronize(f.stream), "retire offset staging");
    cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
    checked(cudaMemcpyAsync(device.data, fresh.data, offsets.size() * 8,
                             cudaMemcpyDeviceToDevice, f.stream), "late group offsets");
    expect(gate.wait_entered(), "offset producer entered");
    auto pending = std::async(std::launch::async, [&] {
        return cugeo_geometry_cuda_geometry_collect_groups_device(f.context, members, &request, &result.value,
                                                     stats, &f.diagnostic);
    });
    const auto state = pending.wait_for(std::chrono::milliseconds(50));
    gate.open();
    const auto status = pending.get();
    expect(state == std::future_status::timeout && !gate.expired(), "wait for member offsets");
    return status;
}

Handle point_members(Fixture& f, std::vector<double> const& xy,
                      std::vector<uint8_t> const& states, uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY,
                      std::vector<int32_t> const* labels = nullptr) {
    std::vector<uint8_t> dims(states.size(), dimension);
    auto upload = descriptor<cugeo_geometry_cuda_geometry_desc>();
    upload.kind = CUGEO_GEOMETRY_CUDA_POINT;
    upload.rows = states.size();
    upload.vertices = states.size();
    upload.coordinates = xy.data();
    upload.coordinates_bytes = xy.size() * 8;
    upload.coordinate_stride_bytes = 32;
    upload.states = states.data();
    upload.dimensions = dims.data();
    upload.states_bytes = upload.dimensions_bytes = states.size();
    upload.identity = identity(100);
    upload.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    upload.identity.assurance_hi = upload.identity.assurance_lo = 0;
    if (labels) {
        upload.identity.srid = 0;
        upload.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        upload.row_srid = labels->data();
        upload.row_srid_bytes = labels->size() * sizeof(int32_t);
    }
    Handle result;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &upload, &result.value, &f.diagnostic), f.diagnostic);
    return result;
}

void summary_extent(Handle const& geometry, uint64_t bytes, uint64_t largest) {
    std::lock_guard<std::mutex> lock(geometry.value->owner->mutex);
    auto const* native=static_cast<cugeo_geometry_cuda::cuda_cpp::Geometry const*>(geometry.value->state);
    expect(native && native->wkb,"collection owns private WKB");
    // src/io/wkb_states.cu: validation records the complete physical view;
    // src/io/wkb_states.h: NULL rows contribute no max_row_bytes.
    expect(native->wkb->summary.payload_bytes==bytes && native->wkb->summary.max_row_bytes==largest,
           "collection summary payload/max " + std::to_string(native->wkb->summary.payload_bytes) + "/" +
           std::to_string(native->wkb->summary.max_row_bytes) + " expected " +
           std::to_string(bytes) + "/" + std::to_string(largest));
}

void contract(Fixture& f) {
    const auto p = point(-0.0, 2);
    const auto empty_point = point(std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::quiet_NaN());
    auto line = header(2);
    append(line, uint32_t{2});
    for (double v : {0., 0., 3., 4.}) append(line, v);
    auto polygon = header(3);
    append(polygon, uint32_t{1});
    append(polygon, uint32_t{4});
    for (double v : {0., 0., 4., 0., 0., 3., 0., 0.}) append(polygon, v);
    auto empty_line = header(2);
    append(empty_line, uint32_t{0});
    std::vector<Member> input{
        {{}, 0, CUGEO_GEOMETRY_CUDA_NULL}, {p, 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {empty_point, 1, CUGEO_GEOMETRY_CUDA_EMPTY},
        {p, 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {{}, 0, CUGEO_GEOMETRY_CUDA_NULL}, {empty_point, 1, CUGEO_GEOMETRY_CUDA_EMPTY},
        {line, 2, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {empty_line, 2, CUGEO_GEOMETRY_CUDA_EMPTY},
        {polygon, 3, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {polygon, 3, CUGEO_GEOMETRY_CUDA_NONEMPTY},
        {p, 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {line, 2, CUGEO_GEOMETRY_CUDA_NONEMPTY},
        {multi(4, {p, empty_point}), 4, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {p, 1, CUGEO_GEOMETRY_CUDA_NONEMPTY},
    };
    const std::vector<uint64_t> offsets{0, 1, 4, 4, 6, 8, 10, 12, 14};
    std::vector<Bytes> records;
    for (auto const& row : input) records.push_back(row.wkb);
    auto members = decode(f, records);
    Handle result;
    // initcheck synchronizes CUDA copies; the plain and memcheck runs test
    // the gated producer (contracts/resource-retirement.md).
    check(collect(f, members.value, offsets, result,
                  std::getenv("CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES") == nullptr), f.diagnostic);
    cugeo_geometry_cuda_geometry_release(members.value);
    members.value = nullptr;
    const auto actual = f.wkb(result.value, offsets.size() - 1);
    const auto states = f.states(result.value);
    uint64_t physical=9*(offsets.size()-1), largest=0;
    for (auto const& row:input) physical+=row.wkb.size();
    for (size_t g = 0; g + 1 < offsets.size(); ++g) {
        const auto expected = model(input, offsets[g], offsets[g + 1]);
        if (!expected.empty()) largest=std::max(largest,uint64_t(expected.size()-4));
        expect(actual.nulls[g] == expected.empty(), "collection NULL group " + std::to_string(g));
        if (!expected.empty()) expect(actual.rows[g] == expected, "collection members " + std::to_string(g));
        unsigned state = CUGEO_GEOMETRY_CUDA_NULL;
        for (auto i = offsets[g]; i < offsets[g + 1]; ++i) state = std::max(state, unsigned(input[i].state));
        expect(states[g] == state, "collection state " + std::to_string(g));
    }
    summary_extent(result,physical,largest);
    auto nulls = decode(f, {{}, {}});
    {
        Handle all_null;
        check(collect(f,nulls.value,{0,1,2},all_null),f.diagnostic);
        summary_extent(all_null,18,0);
        expect(f.wkb(all_null.value,2).nulls==std::vector<bool>{true,true},"all-NULL groups stay NULL");
    }
    for (auto const& invalid : std::vector<std::vector<uint64_t>>{{1, 2}, {0, 3}, {0, 2, 1, 2}}) {
        Handle refused;
        expect(collect(f, nulls.value, invalid, refused) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !refused.value,
               "invalid membership leaves no output");
    }
    auto zero = decode(f, {});
    for (auto const& shape : std::vector<std::vector<uint64_t>>{{0}, {0, 0}}) {
        Handle empty;
        check(collect(f, zero.value, shape, empty), f.diagnostic);
        summary_extent(empty,9*(shape.size()-1),0);
        const auto rows = f.wkb(empty.value, shape.size() - 1);
        expect(rows.rows.size() == shape.size() - 1, "zero-member output extent");
        for (auto null : rows.nulls) expect(null, "zero-member group is NULL");
    }
    auto points = decode(f, {p, empty_point, p});
    Handle inner, outer;
    check(collect(f, points.value, {0, 3}, inner), f.diagnostic);
    check(collect(f, inner.value, {0, 1}, outer), f.diagnostic);
    const std::vector<Member> nested{{multi(4, {p, empty_point, p}), 4, CUGEO_GEOMETRY_CUDA_NONEMPTY}};
    expect(f.wkb(outer.value, 1).rows[0] == model(nested, 0, 1), "Multi members stay nested");
    Handle refused;
    expect(collect(f, outer.value, {0, 1}, refused) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !refused.value,
           "GeometryCollection members are a classified missing capability");

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    auto special = point_members(f, {nan, nan, 0, 0, nan, nan, 0, 0, inf, -0., 0, 0},
                                  {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY});
    Handle kept;
    check(collect(f, special.value, {0, 1, 2, 3}, kept), f.diagnostic);
    expect(f.states(kept.value) == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY},
           "NONEMPTY NaN Points remain distinct from EMPTY Points");
    expect(f.claims(kept.value).size() == 1, "the NONEMPTY NaN member retains its public WKB claim");
    const auto special_rows = f.wkb(kept.value, 3);
    const std::vector<Member> infinity{{point(inf, -0.), 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}};
    expect(special_rows.rows[2] == model(infinity, 0, 1), "nonfinite and signed-zero coordinates copy exactly");
    auto z = point_members(f, {1, 2, 3, 0}, {CUGEO_GEOMETRY_CUDA_NONEMPTY}, CUGEO_GEOMETRY_CUDA_XYZ);
    expect(collect(f, z.value, {0, 1}, refused) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !refused.value,
           "Z members are a classified missing capability");
}

// contracts/grouped-collect.md: a contiguous batch reads its complete
// size/failure evidence once; api.h's stats match actual CUDA D2H copies.
void batch_evidence(Fixture& f) {
    const auto nan=std::numeric_limits<double>::quiet_NaN();
    auto source=point_members(f,{1,2,0,0,0,0,0,0,nan,nan,0,0},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY});
    auto baseline=descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context,&baseline,&f.diagnostic),f.diagnostic);
    for (auto const& offsets:std::vector<std::vector<uint64_t>>{{0,1,3},{1,3},{0,4},{0,UINT64_MAX},{0,2,1,3}}) {
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        Handle result;
        const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
        const auto status=collect(f,source.value,offsets,result,false,&stats);
        const auto copied=cugeo::geometry::cuda::test_support::device_to_host_copies()-before;
        expect(stats.scalar_reads==1 && copied.copies==1 && copied.bytes==stats.d2h_bytes,
               "one combined evidence read, reported without omissions");
        if (offsets==std::vector<uint64_t>{0,1,3}) {
            check(status,f.diagnostic);
            const auto rows=f.wkb(result.value,2);
            expect(rows.rows[0]==model({{point(1,2),1,CUGEO_GEOMETRY_CUDA_NONEMPTY}},0,1) &&
                   rows.rows[1]==model({{point(nan,nan),1,CUGEO_GEOMETRY_CUDA_EMPTY}},0,1),
                   "native batch preserves member bytes, NULL omission and EMPTY");
        } else {
            expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !result.value,"bad offsets publish nothing");
            const auto position=offsets.front()!=0 ? 0 : offsets[1]>3 ? 1 : 2;
            expect(std::string(f.diagnostic.message).find("position "+std::to_string(position))!=std::string::npos,
                   "diagnostic identifies the first bad offset");
        }
    }
    auto memory=descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context,&memory,&f.diagnostic),f.diagnostic);
    expect(memory.owned_device_bytes==baseline.owned_device_bytes,"successful and refused batches release scratch");
    auto xyz=point_members(f,{1,2,3,0},{CUGEO_GEOMETRY_CUDA_NONEMPTY},CUGEO_GEOMETRY_CUDA_XYZ);
    auto stats=descriptor<cugeo_geometry_cuda_stats>();
    Handle refused;
    const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
    expect(collect(f,xyz.value,{0,1},refused,false,&stats)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !refused.value,
           "unsupported member fails before publication");
    expect(stats.scalar_reads==1 && (cugeo::geometry::cuda::test_support::device_to_host_copies()-before).copies==1,
           "unsupported membership shares the size readback");
}

// contracts/grouped-collect.md: members and output carry one UNIFORM SRID.
// A PER_VALUE output would have no label span, and PER_VALUE members' srid 0
// is a placeholder, not a label.
void srid_modes(Fixture& f) {
    const std::vector<double> xy{1, 2, 0, 0, 3, 4, 0, 0};
    const std::vector<uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const std::vector<int32_t> labels{4326, 4326};
    auto uniform = point_members(f, xy, states);
    auto per_value = point_members(f, xy, states, CUGEO_GEOMETRY_CUDA_XY, &labels);
    struct Case {
        cugeo_geometry_cuda_geometry* members;
        int32_t srid;
        cugeo_geometry_cuda_srid_mode mode;
        cugeo_geometry_cuda_status status;
        const char* name;
    };
    for (auto const& c : std::vector<Case>{
             {uniform.value, 0, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "PER_VALUE output"},
             {per_value.value, 0, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
              "PER_VALUE output of PER_VALUE members"},
             {per_value.value, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
              "PER_VALUE members under a UNIFORM output"},
             {uniform.value, 3857, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "another output SRID"}}) {
        Handle refused;
        expect(collect(f, c.members, {0, 2}, refused, false, nullptr, c.srid, c.mode) == c.status &&
                   !refused.value,
               std::string(c.name) + " is refused without output");
    }
    Handle kept;
    check(collect(f, uniform.value, {0, 2}, kept), f.diagnostic);
    expect(f.wkb(kept.value, 1).rows[0] ==
               model({{point(1, 2), 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}, {point(3, 4), 1, CUGEO_GEOMETRY_CUDA_NONEMPTY}}, 0, 2),
           "UNIFORM members collect under their SRID");
}

void capacity_retry() {
    Fixture f(8ull<<20);
    auto source=point_members(f,{1,2,0,0},{CUGEO_GEOMETRY_CUDA_NONEMPTY});
    auto before=descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context,&before,&f.diagnostic),f.diagnostic);
    std::vector<uint64_t> offsets((1u<<20)+1,0);
    offsets.back()=1;
    Handle refused;
    expect(collect(f,source.value,offsets,refused)==CUGEO_GEOMETRY_CUDA_CAPACITY && !refused.value,
           "group scratch cannot exceed the context budget and publishes nothing");
    {
        Handle retry;
        check(collect(f,source.value,{0,1},retry),f.diagnostic);
        expect(f.wkb(retry.value,1).rows[0]==model({{point(1,2),1,CUGEO_GEOMETRY_CUDA_NONEMPTY}},0,1),
               "capacity refusal leaves the input usable for a fitting retry");
    }
    auto after=descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context,&after,&f.diagnostic),f.diagnostic);
    expect(after.owned_device_bytes==before.owned_device_bytes,"capacity failure and retry release all scratch");
}

void stride(Fixture& f) {
    constexpr size_t count = (1u << 20) + 3;
    std::vector<double> xy(count * 4);
    std::vector<uint8_t> states(count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    for (size_t i = 0; i < count; ++i) {
        xy[4 * i] = double(i % 997);
        xy[4 * i + 1] = -double(i % 991);
    }
    auto members = point_members(f, xy, states);
    Handle result;
    check(collect(f, members.value, {0, count}, result), f.diagnostic);
    const auto rows = f.wkb(result.value, 1);
    auto expected = header(4 | 0x20000000u);
    append(expected, uint32_t{4326});
    append(expected, uint32_t(count));
    for (size_t i = 0; i < count; ++i) {
        auto p = point(xy[4 * i], xy[4 * i + 1]);
        expected.insert(expected.end(), p.begin(), p.end());
    }
    expect(!rows.nulls[0] && rows.rows[0] == expected, "every occurrence survives grid-stride copies");
}
}

int main(int argc, char** argv) {
    try {
        Fixture fixture;
        if (argc > 1 && std::string(argv[1]) == "stride") stride(fixture);
        else { contract(fixture); batch_evidence(fixture); srid_modes(fixture); capacity_retry(); }
        std::cout << "grouped collection: PASS\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
