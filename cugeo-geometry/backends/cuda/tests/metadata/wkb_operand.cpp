// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/providers/point_windows.hpp"
#include "../../src/providers/wkb_operand.hpp"
#include "../../examples/sample_data.h"
#include "../../src/api/wkb_private.hpp"
#include "../../src/device/point_metric_filter.h"
#include "../../src/device/point_pair_metric.h"
#include "../geometry/buffer_fixture.hpp"
#include "../geometry/exact_area.hpp"
#include "../geometry/overlay_tolerance.hpp"
#include "../sdk/geometry_spans.hpp"
#include "../sdk/host_allocator.hpp"
#include "../sdk/wkb_result_fixture.hpp"
#include "native_fence.hpp"
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

namespace operand_hardware { bool one_sm=false; }
extern "C" cudaError_t __real_cudaDeviceGetAttribute(int*,cudaDeviceAttr,int);
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int* value,cudaDeviceAttr attribute,int device) {
    const auto status=__real_cudaDeviceGetAttribute(value,attribute,device);
    if (!status && operand_hardware::one_sm && attribute==cudaDevAttrMultiProcessorCount) *value=1;
    return status;
}
namespace {
namespace cc=cugeo_geometry_cuda::cuda_cpp;
namespace wire=wkb_result_fixture;
using Path=std::vector<unsigned>;
struct Fact { Path path; int state; int64_t npoints; int family,zm,srid;
    const char* ewkb; std::array<const char*,4> bits; };
struct Header { Path path; uint64_t offset; };
struct ConstructorRecord { const char *name,*sqlstate,*ewkb;
    std::vector<Fact> nodes,components;std::vector<Header> headers;const char* input_wkb=nullptr; };
#include "wkb_constructor_records.hpp"
size_t assertions=0,oracle_rows=0;
void expect(bool ok,const std::string& why) { ++assertions;wire::require(ok,why); }
uint64_t bits(double x) { uint64_t b;std::memcpy(&b,&x,8);return b; }

// A decoded Polygon or MultiPolygon's polygons.
std::vector<buffer_fixture::Polygon> polygons(const wire::Tree& tree) {
    auto rings = [](const std::vector<wire::Line>& lines) {
        buffer_fixture::Polygon out;
        for (const auto& line : lines) {
            buffer_fixture::Ring ring;
            for (const auto& p : line) {
                buffer_fixture::P q;
                std::memcpy(&q.x, &p[0], 8);
                std::memcpy(&q.y, &p[1], 8);
                ring.push_back(q);
            }
            out.push_back(ring);
        }
        return out;
    };
    std::vector<buffer_fixture::Polygon> out;
    if (tree.family == 3) out.push_back(rings(tree.rings));
    for (const auto& member : tree.members) out.push_back(rings(member.rings));
    return out;
}

// Whether `area` is the reference's `expected` area of `tree` within 2B
// (exact_area::bound), or +0 when `expected` is.
bool reference_area(double area, double expected, const wire::Tree& tree) {
    if (expected == 0) return bits(area) == bits(0.0);
    return std::fabs((long double)area - expected) <= 2 * exact_area::bound(polygons(tree));
}
double number(uint64_t b) { double x;std::memcpy(&x,&b,8);return x; }
bool nan(uint64_t b) { return std::isnan(number(b)); }
std::vector<uint8_t> bytes(const std::string& hex) {
    std::vector<uint8_t> out;
    for (size_t i=0;i<hex.size();i+=2) out.push_back(uint8_t(std::stoul(hex.substr(i,2),nullptr,16)));
    return out;
}
struct Row {
    std::vector<uint8_t> payload;
    wire::Tree tree;
    uint8_t state=CUGEO_GEOMETRY_CUDA_NULL;
    int64_t npoints=0;
    std::vector<uint64_t> claims;
    std::map<Path,uint8_t> leaf_states;
};
Row row(const wire::Tree& input,uint8_t state,int64_t npoints,
        const std::map<Path,uint8_t>& facts={},bool little=true,bool iso=false,bool with_srid=true) {
    Row out;
    const auto hex=wire::encode(input,little,iso,with_srid);
    out.payload=bytes(hex);wire::Reader reader{out.payload};
    out.tree=reader.geometry(input.srid);out.state=state;out.npoints=npoints;
    wire::visit(out.tree,[&](const Path& path,const wire::Tree& t) {
        if (!with_srid) {
            wire::Reader header{out.payload};header.pos=t.header_offset+1;
            expect(!(header.read(4,out.payload[t.header_offset])&0x20000000u),"plain WKB/ISO has no SRID word");
        }
        if (t.family>3) return;
        bool empty=t.rings.empty() || t.rings[0].empty();
        if (t.family==1) {
            const bool ambiguous=nan(t.rings[0][0][0]) && nan(t.rings[0][0][1]);
            const auto f=facts.find(path);
            expect(!ambiguous || f!=facts.end(),"independent logical Point fact required");
            empty=ambiguous && f->second==CUGEO_GEOMETRY_CUDA_EMPTY;
            if (ambiguous && !empty) out.claims.push_back(t.header_offset);
        }
        out.leaf_states[path]=empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
    });
    return out;
}
struct Fixture {
    cugeo::geometry::cuda::context handle;
    cc::Context* c;
    cc::Scope scope;
    explicit Fixture(cugeo_geometry_cuda_context_options options=sample_options())
      :handle(cugeo::geometry::cuda::create_context(options)),c(static_cast<cc::Context*>(handle.get()->state)),scope(c) {}
};
template<class T> std::vector<T> read(Fixture& f,const T* pointer,size_t n) {
    cc::Scope scope(f.c);
    std::vector<T> out(n);cc::download(f.c,out.data(),pointer,n*sizeof(T));cc::synchronize(f.c);return out;
}
int32_t srid_of(const std::vector<Row>& rows) {
    for (const auto& r:rows) if (r.state) return r.tree.srid;
    return 0;
}
cugeo_geometry_cuda_geometry_identity identity(int32_t srid=0) {
    cugeo_geometry_cuda_geometry_identity out{};out.hi=17;out.lo=29;out.srid=srid;
    out.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;return out;
}
std::unique_ptr<cugeo_geometry_cuda::private_wkb::Geometry> pack(Fixture& f,const std::vector<Row>& rows) {
    cc::Scope scope(f.c);
    std::vector<int64_t> offsets{0};std::vector<uint8_t> payload,states,dims,families;
    std::vector<uint64_t> claims;
    for (const auto& r:rows) {
        for (auto p:r.claims) claims.push_back(payload.size()+p);
        payload.insert(payload.end(),r.payload.begin(),r.payload.end());offsets.push_back(payload.size());
        states.push_back(r.state);dims.push_back(r.state ? r.tree.axes : unsigned(CUGEO_GEOMETRY_CUDA_XY));
        families.push_back(r.state ? r.tree.family : 0);
    }
    cc::Layout l;
    const auto o=l.slot(offsets.size()*8),p=l.slot(payload.size()),s=l.slot(states.size());
    const auto d=l.slot(dims.size()),g=l.slot(families.size()),n=l.slot(claims.size()*8);
    auto storage=std::make_unique<cc::Buffer>(f.c,l.bytes);
    cc::Drain drain{f.c};
    cugeo_geometry_cuda_cpp_wkb_view view{};view.rows=rows.size();
    auto put=[&](const auto& values,auto& pointer,uint64_t& extent,uint64_t at) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        pointer=cc::at<T>(*storage,at);extent=values.size()*sizeof(T);
        cc::upload(f.c,const_cast<T*>(pointer),values.data(),extent);
    };
    put(offsets,view.offsets,view.offsets_bytes,o);put(payload,view.payload,view.payload_bytes,p);
    put(states,view.states,view.states_bytes,s);put(dims,view.dimensions,view.dimensions_bytes,d);
    put(families,view.families,view.families_bytes,g);put(claims,view.nan_points,view.nan_points_bytes,n);
    drain.retire();cugeo_geometry_cuda_stats stats{};
    return cugeo_geometry_cuda::private_wkb::Geometry::create(f.handle.get(),std::move(storage),view,identity(srid_of(rows)),
        static_cast<CUstream>(f.c->stream),stats);
}
// Independent input-tree model of normalized rows: every Multi member keeps a
// part, including ringless EMPTY members; Point coordinates use XYZM slots.
std::unique_ptr<cc::Geometry> normalized(Fixture& f,const std::vector<Row>& rows,bool region,
                                      const std::vector<uint8_t>& demand) {
    cc::Scope scope(f.c);
    std::vector<double> coordinates;std::vector<uint8_t> states,dims,families;
    std::vector<uint64_t> rp{0},pr{0},rc{0};
    auto point=[&](const wire::Point& p,unsigned axes) {
        coordinates.push_back(number(p[0]));coordinates.push_back(number(p[1]));
        coordinates.push_back(axes&1 ? number(p[2]) : 0);
        coordinates.push_back(axes&2 ? number(p[2+(axes&1)]) : 0);
    };
    for (size_t i=0;i<rows.size();++i) {
        const auto& r=rows[i];const bool present=r.state && (demand.empty() || demand[i]);
        states.push_back(present ? r.state : unsigned(CUGEO_GEOMETRY_CUDA_NULL));
        dims.push_back(present ? r.tree.axes : unsigned(CUGEO_GEOMETRY_CUDA_XY));families.push_back(present ? r.tree.family : 1);
        if (!region) {
            if (present) point(r.tree.rings[0][0],r.tree.axes);
            else coordinates.insert(coordinates.end(),4,0);
            continue;
        }
        if (present) wire::visit(r.tree,[&](const Path& path,const wire::Tree& t) {
            if (t.family>3) return;
            const bool empty=r.leaf_states.at(path)==CUGEO_GEOMETRY_CUDA_EMPTY;
            if (path.empty() && empty) return;
            if (!empty) for (const auto& ring:t.rings) {
                for (const auto& p:ring) point(p,t.axes);
                rc.push_back(coordinates.size()/4);
            }
            pr.push_back(rc.size()-1);
        });
        rp.push_back(pr.size()-1);
    }
    auto g=std::make_unique<cc::Geometry>();g->kind=region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    g->rows=rows.size();g->identity=identity(srid_of(rows));g->parts=pr.size()-1;g->rings=rc.size()-1;
    g->vertices=coordinates.size()/4;
    if (region) for (size_t p=0;p+1<pr.size();++p) g->empty_parts+=pr[p]==pr[p+1];
    cc::Layout l;const auto co=l.slot(coordinates.size()*8),st=l.slot(states.size()),di=l.slot(dims.size());
    const auto fa=l.slot(families.size()),ro=l.slot(rp.size()*8),pa=l.slot(pr.size()*8),ri=l.slot(rc.size()*8);
    g->buffer=std::make_unique<cc::Buffer>(f.c,l.bytes);auto& b=*g->buffer;
    cc::Drain drain{f.c};
    auto put=[&](const auto& values,uint64_t offset) { cc::upload(f.c,cc::at<uint8_t>(b,offset),values.data(),
        values.size()*sizeof(typename std::decay_t<decltype(values)>::value_type)); };
    put(coordinates,co);put(states,st);put(dims,di);put(families,fa);put(rp,ro);put(pr,pa);put(rc,ri);drain.retire();
    g->points={cc::at<double>(b,co),cc::at<uint8_t>(b,st),cc::at<uint8_t>(b,di),g->rows,cc::identity(g->identity)};
    g->zones={cc::at<double>(b,co),cc::at<uint64_t>(b,ro),cc::at<uint64_t>(b,pa),cc::at<uint64_t>(b,ri),
        cc::at<uint8_t>(b,st),cc::at<uint8_t>(b,fa),cc::at<uint8_t>(b,di),nullptr,nullptr,g->rows,g->parts,
        g->rings,g->vertices,cc::identity(g->identity)};
    return g;
}
template <class T>
std::vector<T> measure(Fixture &f, cc::Geometry &g, uint32_t operation, std::vector<uint8_t> &valid,
                       cugeo_geometry_cuda_geometry *public_geometry = nullptr) {
    cc::Scope scope(f.c);
    cc::Buffer values(f.c,g.rows*sizeof(T)),validity(f.c,g.rows);
    auto in=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
    in.measure=operation;in.values=values.address;in.values_bytes=g.rows*sizeof(T);
    in.valid=static_cast<uint8_t*>(validity.address);in.valid_bytes=g.rows;
    in.cuda_context=f.c->context;in.device_ordinal=f.c->options.device_ordinal;
    in.producer_stream=static_cast<CUstream>(f.c->stream);
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = public_geometry ? cugeo_geometry_cuda_geometry_measure_device(f.handle.get(), public_geometry, &in,
                                                                        &stats, &diagnostic)
                                        : cc::geometry_measure_device(f.c, &g, &in, &stats, &diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, diagnostic.message);
    valid=read(f,static_cast<uint8_t*>(validity.address),g.rows);
    return read(f,static_cast<T*>(values.address),g.rows);
}
cugeo::geometry::cuda::geometry public_fill(Fixture &f, const cugeo_geometry_cuda::private_wkb::Geometry &source) {
    const auto &native = source.native();
    const auto &view = native.wkb->view;
    auto s = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    s.kind = CUGEO_GEOMETRY_CUDA_WKB;
    s.rows = view.rows;
    s.identity = native.identity;
    s.parts = native.parts;
    s.rings = native.rings;
    s.vertices = native.vertices;
    s.states = view.states;
    s.states_bytes = view.states_bytes;
    s.dimensions = view.dimensions;
    s.dimensions_bytes = view.dimensions_bytes;
    s.families = view.families;
    s.families_bytes = view.families_bytes;
    s.wkb_offsets = view.offsets;
    s.wkb_offsets_bytes = view.offsets_bytes;
    s.wkb_payload = view.payload_bytes ? view.payload : nullptr;
    s.wkb_payload_bytes = view.payload_bytes;
    s.wkb_nan_points = view.nan_points_bytes ? view.nan_points : nullptr;
    s.wkb_nan_points_bytes = view.nan_points_bytes;
    auto shape =
        cugeo::geometry::cuda::sdk_test::fill_shape(s, {native.family_mask, native.axes_mask}, f.c->context,
                                          static_cast<CUstream>(f.c->stream), f.c->options.device_ordinal);
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry *output = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_fill_device(
        f.handle.get(), &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans, &s, &output, nullptr, &diagnostic);
    cugeo::geometry::cuda::geometry result(output);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && output, "public operand fill: " + std::string(diagnostic.message));
    return result;
}
void public_access(Fixture &f, const std::vector<Row> &rows) {
    cc::Scope scope(f.c);
    auto input = pack(f, rows);
    auto geometry = public_fill(f, *input);
    std::vector<uint8_t> nv, tv;
    auto counts = measure<int32_t>(f, const_cast<cc::Geometry &>(input->native()),
                                   CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, nv, geometry.get());
    auto types = measure<uint8_t>(f, const_cast<cc::Geometry &>(input->native()), CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE,
                                  tv, geometry.get());
    for (size_t i = 0; i < rows.size(); ++i) {
        expect(bool(nv[i]) == bool(rows[i].state) && bool(tv[i]) == bool(rows[i].state),
               "public operand NULL");
        if (!rows[i].state)
            continue;
        expect(counts[i] == rows[i].npoints, "public NPoints matches captured independent logical fact");
        expect(types[i] == (rows[i].tree.family | (rows[i].tree.axes << 3)),
               "public type/axes matches capture");
    }
    if (!rows.empty() &&
        std::all_of(rows.begin(), rows.end(), [](const Row &r) { return !r.state || r.tree.family == 1; })) {
        std::vector<uint64_t> ids;
        for (size_t i = rows.size(); i--;) {
            ids.push_back(i);
            ids.push_back(i);
        }
        cc::Buffer map(f.c, ids.size() * 8);
        cc::upload(f.c, map.address, ids.data(), ids.size() * 8);
        auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        selection.count = ids.size();
        selection.rows = static_cast<const uint64_t *>(map.address);
        selection.rows_bytes = ids.size() * 8;
        selection.cuda_context = f.c->context;
        selection.device_ordinal = f.c->options.device_ordinal;
        selection.producer_stream = static_cast<CUstream>(f.c->stream);
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result *output = nullptr;
        const auto status = cugeo_geometry_cuda_gather_point_coordinates_device(f.handle.get(), geometry.get(), &selection,
                                                                  &output, nullptr, &diagnostic);
        cugeo::geometry::cuda::result result(output);
        if (!(status == CUGEO_GEOMETRY_CUDA_SUCCESS && output))
            std::fprintf(stderr,
                         "public coordinate failure: status=%u diagnostic_status=%u diagnostic=%.*s "
                         "srid=%d rows=%zu selections=%zu root_families=%u axes=%u "
                         "first=%llu last=%llu one_sm=%d output=%d\n",
                         status, diagnostic.status, int(sizeof(diagnostic.message)), diagnostic.message,
                         input->native().identity.srid, rows.size(), ids.size(), input->native().family_mask,
                         input->native().axes_mask, static_cast<unsigned long long>(ids.front()),
                         static_cast<unsigned long long>(ids.back()), operand_hardware::one_sm,
                         output != nullptr);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && output, "public Point-only WKB selected coordinate access");
        std::vector<double> x(ids.size()), y(ids.size());
        std::vector<uint8_t> valid(ids.size());
        expect(cugeo_geometry_cuda_result_copy_point_coordinates_host(output, x.data(), y.data(), valid.data(), ids.size(),
                                                        &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "copy public coordinate result");
        for (size_t i = 0; i < ids.size(); ++i) {
            const bool present = rows[ids[i]].state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
            expect(bool(valid[i]) == present, "selected Point NULL/EMPTY validity");
            if (present) {
                const auto &point = rows[ids[i]].tree.rings[0][0];
                expect(bits(x[i]) == point[0] && bits(y[i]) == point[1],
                       "captured Point bits and duplicate/reorder occurrences");
            }
        }
        for (const auto invalid_id : {uint64_t(rows.size()), UINT64_MAX}) {
            ids.front() = invalid_id;
            cc::upload(f.c, map.address, ids.data(), ids.size() * 8);
            cugeo_geometry_cuda_result *rejected = result.get();
            expect(cugeo_geometry_cuda_gather_point_coordinates_device(f.handle.get(), geometry.get(), &selection,
                                                         &rejected, nullptr,
                                                         &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                       !rejected,
                   "coordinate selection rejects every row outside the extent and publishes nothing");
        }
    }
    oracle_rows += rows.size();
}
void public_guarded_derive(Fixture &f, const Row &reference,size_t extent=2) {
    cc::Scope scope(f.c);
    const auto hidden =
        row({7, 0, reference.tree.srid, {}, {reference.tree}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, reference.npoints);
    std::vector<Row> source(extent);
    source[0]=reference; source[1]=hidden;
    auto input = pack(f,source);
    auto geometry = public_fill(f, *input);
    std::vector<uint8_t> selected(extent,0);
    selected[0]=1;
    cc::Buffer mask(f.c, selected.size());
    cc::upload(f.c, mask.address, selected.data(), selected.size());
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE;
    request.identity = identity(reference.tree.srid);
    request.selected = static_cast<const uint8_t *>(mask.address);
    request.selected_bytes = selected.size();
    request.cuda_context = f.c->context;
    request.device_ordinal = f.c->options.device_ordinal;
    request.producer_stream = static_cast<CUstream>(f.c->stream);
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry *output = nullptr;
    expect(cugeo_geometry_cuda_geometry_derive_device(f.handle.get(), geometry.get(), &request, &output, nullptr,
                                        &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               output,
           "guarded compatible Point beside an undemanded collection");
    cugeo::geometry::cuda::geometry result(output);
    auto storage = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    expect(cugeo_geometry_cuda_geometry_borrow_storage_device(output, request.producer_stream, &storage, lease.out(),
                                                &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "borrow guarded envelope result");
    auto expected_states=std::vector<uint8_t>(extent,CUGEO_GEOMETRY_CUDA_NULL);
    expected_states[0]=CUGEO_GEOMETRY_CUDA_NONEMPTY;
    expect(read(f, storage.geometry.states, extent) == expected_states,
           "guarded derive preserves row domain and NULL demand");
    const auto xy = read(f, reinterpret_cast<const uint64_t *>(storage.geometry.coordinates), 4);
    expect(xy[0] == reference.tree.rings[0][0][0] && xy[1] == reference.tree.rings[0][0][1],
           "Point envelope retains independently captured XY bits");
    expect(lease.release(&diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "guarded envelope consumer completion");
    std::vector<uint8_t> demand_collection(extent,0);
    demand_collection[1]=1;
    cc::upload(f.c, mask.address, demand_collection.data(), demand_collection.size());
    output = nullptr;
    expect(cugeo_geometry_cuda_geometry_derive_device(f.handle.get(), geometry.get(), &request, &output, nullptr,
                                        &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !output,
           "demanded collection keeps its algorithm capability boundary");
    auto point_input = pack(f,std::vector<Row>(extent==2 ? 1 : extent,reference));
    auto points = public_fill(f, *point_input);
    auto metric = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_request>();
    metric.row_count = 1;
    cugeo_geometry_cuda_point_pair_metric_cursor *cursor = nullptr;
    expect(cugeo_geometry_cuda_point_pair_metric_cursor_create(f.handle.get(), points.get(), points.get(), &metric, &cursor,
                                                 nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               cursor,
           "public WKB Point metric cursor creation");
    std::unique_ptr<cugeo_geometry_cuda_point_pair_metric_cursor, decltype(&cugeo_geometry_cuda_point_pair_metric_cursor_release)>
        retained(cursor, cugeo_geometry_cuda_point_pair_metric_cursor_release);
    points.reset();
    point_input.reset();
    cugeo_geometry_cuda_result *page = nullptr;
    expect(cugeo_geometry_cuda_point_pair_metric_cursor_next(cursor, 1, &page, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               page,
           "cursor retains batched operands after source release");
    cugeo::geometry::cuda::result values(page);
    retained.reset();
    uint64_t source_row = UINT64_MAX;
    double distance = -1;
    uint8_t valid = 0;
    expect(cugeo_geometry_cuda_result_copy_point_pair_metrics_host(page, &source_row, &distance, &valid, 1, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS &&
               source_row == 0 && valid && distance == 0,
           "finite captured Point self-distance and row identity survive cursor release");
}
template <class Call> cugeo::geometry::cuda::result public_result(Call call) {
    cugeo_geometry_cuda_result *out = nullptr;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    expect(call(&out, &stats, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && out, d.message);
    return cugeo::geometry::cuda::result(out);
}
cugeo::geometry::cuda::geometry public_rows(Fixture &f, const std::vector<Row> &rows) {
    auto storage = pack(f, rows);
    return public_fill(f, *storage);
}
template <class T> std::unique_ptr<cc::Buffer> device_values(Fixture &f, const std::vector<T> &values) {
    cc::Scope scope(f.c);
    auto buffer = std::make_unique<cc::Buffer>(f.c, values.size() * sizeof(T));
    cc::upload(f.c, buffer->address, values.data(), values.size() * sizeof(T));
    cc::synchronize(f.c);
    return buffer;
}
template <class Desc> void device_owner(Fixture &f, Desc &d) {
    d.cuda_context = f.c->context;
    d.device_ordinal = f.c->options.device_ordinal;
    d.producer_stream = static_cast<CUstream>(f.c->stream);
}
void boolean_rows(cugeo_geometry_cuda_result *out, const std::vector<uint8_t> &values, const std::vector<uint8_t> &valid) {
    std::vector<uint8_t> actual(values.size()), validity(values.size());
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_result_copy_booleans_host(out, actual.data(), validity.data(), actual.size(), &d) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS &&
               validity == valid,
           "public Boolean occurrence/NULL rows");
    for (size_t i = 0; i < valid.size(); ++i)
        if (valid[i])
            expect(actual[i] == values[i], "independent boundary/EMPTY predicate model");
}
void public_pair_shapes(Fixture &f, const Row &polygon, const Row &point, bool sparse=false) {
    cc::Scope scope(f.c);
    auto uploads=[&](auto call,std::initializer_list<cugeo::geometry::cuda::test_support::HostCopySpan> spans,
                     uint64_t count) {
        cugeo::geometry::cuda::test_support::observe_host_uploads(spans);
        const auto before=cugeo::geometry::cuda::test_support::host_to_device_copies();
        auto output=public_result(call);
        const auto observed=cugeo::geometry::cuda::test_support::host_to_device_copies()-before;
        cugeo::geometry::cuda::test_support::observe_host_uploads({});
        std::cout<<"host upload spans="<<spans.size()<<" occurrences="<<count<<" tile="<<f.c->options.point_tile
                 <<" bytes="<<observed.bytes<<" copies="<<observed.copies<<'\n';
        expect(observed.bytes!=0,"host-map/validity upload path reached");
        expect(observed.copies>0,"host transfer observer reaches the real SDK copy owner");
        return output;
    };
    auto empty_point =
        row({1, 0, point.tree.srid, {{{bits(NAN), bits(NAN)}}}, {}}, CUGEO_GEOMETRY_CUDA_EMPTY, 0, {{Path{}, CUGEO_GEOMETRY_CUDA_EMPTY}});
    auto points = public_rows(f, {point, Row{}, empty_point});
    std::vector<Row> region_rows(sparse ? 65537 : 1);
    region_rows.front()=polygon;
    auto regions = public_rows(f, region_rows);
    const std::vector<uint64_t> targets{0, 0, UINT64_MAX};
    auto legacy = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>();
    legacy.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    legacy.targets = targets.data();
    legacy.target_count = targets.size();
    auto result = uploads([&](auto out, auto stats, auto d) {
        return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(), points.get(), regions.get(), &legacy, out, stats, d);
    },{{targets.data(),targets.size()*8}},targets.size());
    boolean_rows(result.get(), {1, 0, 0}, {1, 0, 0});
    auto ordered = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_request>();
    ordered.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    ordered.targets = targets.data();
    ordered.target_count = targets.size();
    result = uploads([&](auto out, auto stats, auto d) {
        return cugeo_geometry_cuda_evaluate_point_region(f.handle.get(), points.get(), regions.get(), &ordered, out, stats,
                                           d);
    },{{targets.data(),targets.size()*8}},targets.size());
    boolean_rows(result.get(), {1, 0, 0}, {1, 0, 0});
    std::vector<uint64_t> pr{0, 1, 0, 2}, zr{0, 0, UINT64_MAX, 0};
    auto pairs = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairing_request>();
    pairs.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    pairs.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    pairs.pair_count = pr.size();
    pairs.point_indices = pr.data();
    pairs.region_indices = zr.data();
    pairs.point_indices_bytes = pairs.region_indices_bytes = pr.size() * 8;
    result = uploads([&](auto out, auto stats, auto d) {
        return cugeo_geometry_cuda_evaluate_pairing(f.handle.get(), points.get(), regions.get(), &pairs, out, stats, d);
    },{{pr.data(),pr.size()*8},{zr.data(),zr.size()*8}},pr.size());
    boolean_rows(result.get(), {1, 0, 0, 0}, {1, 0, 0, 1});
    auto pm = device_values(f, pr), zm = device_values(f, zr);
    auto device = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_pairing_desc>();
    device_owner(f, device);
    device.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    device.pair_count = pr.size();
    device.point_rows = static_cast<uint64_t *>(pm->address);
    device.region_rows = static_cast<uint64_t *>(zm->address);
    device.point_rows_bytes = device.region_rows_bytes = pr.size() * 8;
    const auto range_reads=cugeo::geometry::cuda::test_support::device_to_host_copies();
    result = public_result([&](auto out, auto stats, auto d) {
        return cugeo_geometry_cuda_evaluate_pairing_device(f.handle.get(), points.get(), regions.get(), &device, out, stats,
                                             d);
    });
    expect((cugeo::geometry::cuda::test_support::device_to_host_copies()-range_reads).word_copies!=0,
           "device-map failure-word read path reached");
    boolean_rows(result.get(), {1, 0, 0, 0}, {1, 0, 0, 1});
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result *failed = nullptr;
    pr[0] = 3;
    expect(cugeo_geometry_cuda_evaluate_pairing(f.handle.get(), points.get(), regions.get(), &pairs, &failed, nullptr,
                                  &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !failed,
           "host map bounds before geometry");
    cc::upload(f.c, pm->address, pr.data(), pr.size() * 8);
    cc::synchronize(f.c);
    expect(cugeo_geometry_cuda_evaluate_pairing_device(f.handle.get(), points.get(), regions.get(), &device, &failed,
                                         nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !failed,
           "device map bounds before geometry");
    for (bool left_first:{false,true}) {
        pr={1,3,0,2}; zr={region_rows.size(),region_rows.size(),UINT64_MAX,0};
        if (left_first) pr[0]=3;
        cc::upload(f.c,pm->address,pr.data(),pr.size()*8);
        cc::upload(f.c,zm->address,zr.data(),zr.size()*8);
        expect(cugeo_geometry_cuda_evaluate_pairing_device(f.handle.get(),points.get(),regions.get(),&device,&failed,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
               "fused range demand rejects both original maps before geometry admission");
        expect(std::string(d.message)==(left_first ? "pair 0 names a Point row outside the geometry extent" :
            "pair 0 names a region row outside the geometry extent"),"earliest occurrence and left-first exact diagnostic");
    }
    pr={0,1,0,2}; zr={0,0,UINT64_MAX,0};
    device.pair_count = device.point_rows_bytes = device.region_rows_bytes = 0;
    device.point_rows = device.region_rows = nullptr;
    for (auto stream : {CUstream{}, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD}) {
        device.producer_stream = stream;
        expect(cugeo_geometry_cuda_evaluate_pairing_device(f.handle.get(), points.get(), regions.get(), &device, &failed,
                                             nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !failed,
               "zero-demand explicit nondefault producer contract");
    }
    device_owner(f, device);
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_evaluate_pairing_device(f.handle.get(), points.get(), regions.get(), &device, out, stats,
                                             diagnostic);
    });
    boolean_rows(result.get(), {}, {});
    auto singleton = public_rows(f, {point});
    auto dw = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    dw.mode = CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT;
    dw.pair_count = 3;
    dw.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
    dw.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    dw.radius.count = 1;
    dw.radius.scalar_validity = 1;
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(), singleton.get(), points.get(), &dw, out, stats,
                                            diagnostic);
    });
    boolean_rows(result.get(), {1, 0, 0}, {1, 0, 1});
    const std::vector<double> radii{0, -1, -1};
    const std::vector<uint8_t> rv{1, 0, 0};
    dw.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
    dw.radius.scalar_validity = 0;
    dw.radius.scalar_value = 0;
    dw.radius.count = 3;
    dw.radius.host_values = radii.data();
    dw.radius.host_values_bytes = 24;
    dw.radius.host_validity = rv.data();
    dw.radius.host_validity_bytes = 3;
    auto invalid_dw = dw;
    invalid_dw.radius.scalar_validity = 1;
    failed = result.get();
    expect(cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(), singleton.get(), points.get(), &invalid_dw, &failed,
                                        nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "per-pair radius rejects active scalar validity without publication");
    invalid_dw = dw;
    invalid_dw.radius.scalar_value = 1;
    failed = result.get();
    expect(cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(), singleton.get(), points.get(), &invalid_dw, &failed,
                                        nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "per-pair radius rejects active scalar value without publication");
    invalid_dw = dw;
    --invalid_dw.radius.count;
    failed = result.get();
    expect(cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(), singleton.get(), points.get(), &invalid_dw, &failed,
                                        nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "per-pair radius rejects mismatched occurrence count without publication");
    result = uploads([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(), singleton.get(), points.get(), &dw, out, stats,
                                            diagnostic);
    },{{rv.data(),rv.size()}},rv.size());
    boolean_rows(result.get(), {1, 0, 0}, {1, 0, 0});
    auto indexed=dw;
    indexed.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; indexed.pair_count=pr.size();
    indexed.left_indices=pr.data(); indexed.right_indices=zr.data();
    indexed.left_indices_bytes=indexed.right_indices_bytes=pr.size()*8;
    const std::vector<double> indexed_radius(pr.size(),0);
    const std::vector<uint8_t> indexed_validity(pr.size(),1);
    indexed.radius.count=pr.size(); indexed.radius.host_values=indexed_radius.data();
    indexed.radius.host_values_bytes=indexed_radius.size()*8;
    indexed.radius.host_validity=indexed_validity.data(); indexed.radius.host_validity_bytes=indexed_validity.size();
    result=uploads([&](auto out,auto stats,auto diagnostic) {
        return cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(),points.get(),regions.get(),&indexed,out,stats,diagnostic);
    },{{pr.data(),pr.size()*8},{zr.data(),zr.size()*8},{indexed_validity.data(),indexed_validity.size()}},pr.size());
    boolean_rows(result.get(),{1,0,0,0},{1,0,0,1});
    auto distance = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    distance.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    device_owner(f, distance);
    distance.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    distance.count = 3;
    auto rows = device_values<uint64_t>(f, {0, 1, 2});
    distance.right_rows = static_cast<uint64_t *>(rows->address);
    distance.right_rows_bytes = 24;
    cc::Buffer values(f.c, 24), validity(f.c, 3);
    distance.values = values.address;
    distance.values_bytes = 24;
    distance.valid = static_cast<uint8_t *>(validity.address);
    distance.valid_bytes = 3;
    expect(cugeo_geometry_cuda_measure_distance_pairs_device(f.handle.get(), singleton.get(), points.get(), &distance,
                                               nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "device distance broadcast/NULL/EMPTY");
    expect(read(f, distance.valid, 3) == std::vector<uint8_t>({1, 0, 0}) &&
               read(f, static_cast<double *>(values.address), 3)[0] == 0,
           "captured finite self-distance");
    distance.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    distance.values_bytes = 3;
    auto radii_device = device_values(f, radii), rv_device = device_values(f, rv);
    distance.radii = static_cast<double *>(radii_device->address);
    distance.radii_bytes = 24;
    distance.radii_valid = static_cast<uint8_t *>(rv_device->address);
    distance.radii_valid_bytes = 3;
    expect(cugeo_geometry_cuda_measure_distance_pairs_device(f.handle.get(), singleton.get(), points.get(), &distance,
                                               nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               read(f, distance.valid, 3) == rv,
           "distance radius validity guards");
    auto literal = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    literal.row_count = 1;
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_filter_literal_region_intersects(f.handle.get(), regions.get(), regions.get(), &literal,
                                                      out, stats, diagnostic);
    });
    boolean_rows(result.get(), {1}, {1});
    auto scalar = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    scalar.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    scalar.point_count = 3;
    uint64_t count = UINT64_MAX;
    expect(cugeo_geometry_cuda_count_scalar_region_points(f.handle.get(), points.get(), regions.get(), &scalar, &count,
                                            nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               count == 1,
           "scalar region count includes only boundary Point");
    auto metric = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_filter_request>();
    metric.row_count = 3;
    cugeo_geometry_cuda_point_metric_cursor *cursor = nullptr;
    expect(cugeo_geometry_cuda_point_metric_cursor_create(f.handle.get(), points.get(), singleton.get(), &metric, &cursor,
                                            nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "WKB metric cursor context producer");
    std::unique_ptr<cugeo_geometry_cuda_point_metric_cursor, decltype(&cugeo_geometry_cuda_point_metric_cursor_release)> owned(
        cursor, cugeo_geometry_cuda_point_metric_cursor_release);
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_point_metric_cursor_next(cursor, 3, out, stats, diagnostic);
    });
    uint64_t id = UINT64_MAX;
    double value = -1;
    expect(cugeo_geometry_cuda_result_copy_point_metrics_host(result.get(), &id, &value, 1, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               id == 0 && value == 0,
           "metric original row and independent zero distance");
}
void public_sparse_identity(Fixture& f,const Row& polygon,const Row& point) {
    cc::Scope scope(f.c);
    constexpr uint64_t extent=4097;
    std::vector<Row> point_rows(extent),region_rows(extent);
    point_rows[0]=point_rows[1]=point_rows.back()=point;
    region_rows[1]=region_rows.back()=polygon;
    auto points=public_rows(f,point_rows),regions=public_rows(f,region_rows);
    std::vector<uint64_t> targets(extent,UINT64_MAX);
    targets[1]=1;
    targets.back()=extent-1;
    auto legacy=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>();
    legacy.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    legacy.targets=targets.data();
    legacy.target_count=extent;
    auto result=public_result([&](auto out,auto stats,auto d) {
        return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(),points.get(),regions.get(),&legacy,out,stats,d);
    });
    std::vector<uint8_t> expected(extent);
    expected[1]=expected.back()=1;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    expect(cugeo_geometry_cuda_result_get_info(result.get(),&info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && info.length==extent,
           "legacy sparse pairing preserves the complete source extent");
    boolean_rows(result.get(),expected,expected);
    double xmax = -INFINITY;
    wire::visit(polygon.tree, [&](const Path&, const wire::Tree& tree) {
        for (const auto& ring : tree.rings)
            for (const auto& vertex : ring) xmax = std::max(xmax, number(vertex[0]));
    });
    auto outside = point.tree;
    outside.rings[0][0][0] = bits(xmax + 1);
    std::vector<Row> differing_rows(extent);
    differing_rows[1] = row(outside, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
    differing_rows[2] = point;
    auto differing = public_rows(f, differing_rows);
    targets.assign(extent, UINT64_MAX);
    targets[1] = targets[2] = 1;
    legacy.targets = targets.data();
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(), differing.get(), regions.get(), &legacy,
                                    out, stats, diagnostic);
    });
    std::vector<uint8_t> selected(extent), selected_valid(extent);
    selected[2] = 1;
    selected_valid[1] = selected_valid[2] = 1;
    boolean_rows(result.get(), selected, selected_valid);
    {
        auto validation_options = sample_options();
        validation_options.output_rows = extent;
        validation_options.point_tile = 128;
        Fixture validation(validation_options);
        constexpr uint64_t first = 2048, count = 130;
        std::vector<Row> rows(extent);
        std::vector<uint64_t> map(extent, UINT64_MAX);
        std::vector<uint8_t> mask(extent);
        for (uint64_t i = first; i < first + count; ++i) {
            rows[i] = point;
            map[i] = 0;
            mask[i] = 1;
        }
        auto finite = public_rows(validation, rows), target = public_rows(validation, {polygon});
        auto pairing = legacy;
        pairing.targets = map.data();
        auto complete = public_result([&](auto out, auto stats, auto diagnostic) {
            return cugeo_geometry_cuda_evaluate_pairs(validation.handle.get(), finite.get(), target.get(),
                                        &pairing, out, stats, diagnostic);
        });
        boolean_rows(complete.get(), mask, mask);
    }
    std::vector<Row> other_rows(extent);
    other_rows[1]=point;
    auto other_points=public_rows(f,other_rows);
    const std::vector<uint64_t> left{1,0,1,2},right{1,1,1,1};
    auto proximity=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    proximity.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    proximity.pair_count=left.size();
    proximity.left_indices=left.data();
    proximity.right_indices=right.data();
    proximity.left_indices_bytes=proximity.right_indices_bytes=left.size()*8;
    proximity.radius=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
    proximity.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    proximity.radius.count=1;
    proximity.radius.scalar_validity=1;
    for (auto* right_geometry:{other_points.get(),regions.get()}) {
        result=public_result([&](auto out,auto stats,auto diagnostic) {
            return cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(),points.get(),right_geometry,
                                                &proximity,out,stats,diagnostic);
        });
        boolean_rows(result.get(),{1,1,1,0},{1,1,1,0});
    }
    auto literal=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    literal.literal_row=extent-1;
    literal.first_row=1;
    literal.row_count=2;
    result=public_result([&](auto out,auto stats,auto diagnostic) {
        return cugeo_geometry_cuda_filter_literal_region_intersects(f.handle.get(),regions.get(),regions.get(),
                                                      &literal,out,stats,diagnostic);
    });
    boolean_rows(result.get(),{1,0},{1,1});
}
void public_null_regions(Fixture& f,const Row& polygon,const Row& point) {
    cc::Scope scope(f.c);
    auto points=public_rows(f,{Row{},Row{}});
    auto empty_points=public_rows(f,{});
    auto null_regions=public_rows(f,{Row{},Row{}});
    auto empty_regions=public_rows(f,{});
    const int32_t literal_offsets[]{0, static_cast<int32_t>(polygon.payload.size())};
    auto column = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    column.kind = CUGEO_GEOMETRY_CUDA_REGION;
    column.rows = 1;
    column.payload = polygon.payload.data();
    column.payload_bytes = polygon.payload.size();
    column.offsets = literal_offsets;
    column.offsets_bytes = sizeof(literal_offsets);
    column.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    column.identity = identity(polygon.tree.srid);
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* decoded = nullptr;
    expect(cugeo_geometry_cuda_geometry_decode_wkb_host(f.handle.get(), &column, &decoded, nullptr,
                                         &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && decoded,
           "captured literal decodes to normalized Region storage");
    cugeo::geometry::cuda::geometry normalized_literal(decoded);
    auto filter = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    filter.row_count = 2;
    auto filtered = public_result([&](auto out, auto stats, auto d) {
        return cugeo_geometry_cuda_filter_literal_region_intersects(f.handle.get(), normalized_literal.get(),
                                                      null_regions.get(), &filter, out, stats, d);
    });
    boolean_rows(filtered.get(), {0, 0}, {1, 1});
    auto wkb_literal = public_rows(f, {polygon});
    auto nullable_rows = public_rows(f, {Row{}, polygon, Row{}});
    for (auto window : {std::pair<uint64_t, uint64_t>{0, 1}, {2, 1}, {1, 0}}) {
        filter.first_row = window.first;
        filter.row_count = window.second;
        for (auto* literal : {normalized_literal.get(), wkb_literal.get()}) {
            filtered = public_result([&](auto out, auto stats, auto d) {
                return cugeo_geometry_cuda_filter_literal_region_intersects(f.handle.get(), literal,
                                                              nullable_rows.get(), &filter,
                                                              out, stats, d);
            });
            boolean_rows(filtered.get(), std::vector<uint8_t>(window.second, 0),
                         std::vector<uint8_t>(window.second, 1));
        }
    }
    const std::vector<uint64_t> targets{0,1};
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>();
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.targets=targets.data();
    request.target_count=targets.size();
    auto check_null=[&](cugeo_geometry_cuda_geometry* regions) {
        auto result=public_result([&](auto out,auto stats,auto d) {
            return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(),points.get(),regions,&request,out,stats,d);
        });
        boolean_rows(result.get(),{0,0},{0,0});
        auto scalar=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
        scalar.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        scalar.point_count=2;
        uint64_t count=UINT64_MAX;
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_count_scalar_region_points(f.handle.get(),points.get(),regions,&scalar,&count,
                                                 nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && count==0,
               "all-NULL region has a defined zero TRUE count");
    };
    check_null(null_regions.get());
    auto same=public_result([&](auto out,auto stats,auto d) {
        return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(),null_regions.get(),null_regions.get(),&request,
                                     out,stats,d);
    });
    boolean_rows(same.get(),{0,0},{0,0});
    request.targets=nullptr;
    request.target_count=0;
    auto empty=public_result([&](auto out,auto stats,auto d) {
        return cugeo_geometry_cuda_evaluate_pairs(f.handle.get(),empty_points.get(),empty_regions.get(),&request,
                                     out,stats,d);
    });
    boolean_rows(empty.get(),{},{});
    auto scalar=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    scalar.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    uint64_t count=UINT64_MAX;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_count_scalar_region_points(f.handle.get(),empty_points.get(),null_regions.get(),
                                             &scalar,&count,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && count==0,
           "zero Point domain with a valid NULL region has zero TRUE count");
    expect(cugeo_geometry_cuda_count_scalar_region_points(f.handle.get(),empty_points.get(),empty_regions.get(),
                                             &scalar,&count,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && count==0,
           "zero-row region still rejects a scalar row outside its extent");
    auto source=public_rows(f,{polygon,Row{}});
    auto map=device_values<uint64_t>(f,{1,1});
    auto selection=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    device_owner(f,selection);
    selection.count=2;
    selection.rows=static_cast<uint64_t*>(map->address);
    selection.rows_bytes=16;
    selection.identity=identity(polygon.tree.srid);
    cugeo_geometry_cuda_geometry* gathered=nullptr;
    auto* source_handle=source.get();
    expect(cugeo_geometry_cuda_geometry_gather_device(f.handle.get(),&source_handle,1,&selection,&gathered,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && gathered,
           "NULL-only Polygon WKB gather");
    cugeo::geometry::cuda::geometry owned(gathered);
    points=public_rows(f,{point,point});
    request.targets=targets.data();
    request.target_count=targets.size();
    check_null(gathered);
}
void public_compact_strict_null(Fixture& f,const Row& polygon,const Row& point) {
    cc::Scope scope(f.c);
    constexpr uint64_t extent=65537;
    std::vector<Row> a(extent),b(extent);
    a[17]=row({7,0,point.tree.srid,{}, {point.tree}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    auto left=public_rows(f,a),right=public_rows(f,b);
    auto lm=device_values<uint64_t>(f,{17}),rm=device_values<uint64_t>(f,{extent-1});
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    const uint64_t li=17,ri=extent-1;
    request.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
    request.pair_count=1;
    request.left_indices=&li;
    request.right_indices=&ri;
    request.left_indices_bytes=request.right_indices_bytes=8;
    request.radius=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
    request.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.radius.count=1;
    request.radius.scalar_validity=1;
    auto result=public_result([&](auto out,auto observed,auto d) {
        return cugeo_geometry_cuda_evaluate_dwithin_pairs(f.handle.get(),left.get(),right.get(),&request,out,observed,d);
    });
    boolean_rows(result.get(),{0},{0});
    auto* x=static_cast<cc::Geometry*>(left.get()->state);
    auto* y=static_cast<cc::Geometry*>(right.get()->state);
    cugeo_geometry_cuda_stats stats{};
    cc::Operands operands(f.c,&stats);
    operands.pairs(x,y,1,static_cast<uint64_t*>(lm->address),static_cast<uint64_t*>(rm->address),
                   0,1,0,1,nullptr,static_cast<CUstream>(f.c->stream));
    expect(operands.mapping(x).keys && operands.mapping(y).keys && x->rows<extent && y->rows<extent,
           "strict NULL fixture reaches compact source-domain mappings");
    b[1]=polygon;
    auto independent_right=public_rows(f,b);
    auto independent=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    device_owner(f,independent);
    independent.flags=CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
    independent.count=1;
    independent.left_rows=static_cast<uint64_t*>(lm->address);
    independent.right_rows=static_cast<uint64_t*>(rm->address);
    independent.left_rows_bytes=independent.right_rows_bytes=8;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* failed=nullptr;
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(f.handle.get(),left.get(),independent_right.get(),&independent,
                                                  &failed,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !failed,
           "independent demand still refuses the demanded collection opposite NULL");
}
Row public_area_shapes(Fixture &f,bool sparse=false) {
    cc::Scope scope(f.c);
    auto fields = [](std::string line) {
        std::vector<std::string> out;
        std::istringstream input(line);
        std::string field;
        while (std::getline(input, field, '\t'))
            out.push_back(field);
        return out;
    };
    std::ifstream shapes(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                         "/tests/geometry/fixtures/spatialbench-q9-sf1.tsv");
    std::ifstream answers(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                          "/../../crates/execution/tests/fixtures/spatialbench-q9/sf1-expected.tsv");
    std::string line, answer;
    expect(bool(std::getline(shapes, line)) && bool(std::getline(answers, answer)) &&
               bool(std::getline(shapes, line)) && bool(std::getline(answers, answer)),
           "independent Q9 inputs/areas");
    auto input = fields(line), expected = fields(answer);
    expect(input.size() == 5 && expected.size() == 6 && input[0] == expected[0] && input[1] == expected[1],
           "captured Q9 row association");
    auto left_tree = *wire::decode(input[3].c_str()), right_tree = *wire::decode(input[4].c_str());
    auto left_row = row(left_tree, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0), right_row = row(right_tree, CUGEO_GEOMETRY_CUDA_NONEMPTY, 0);
    auto empty = row({3, 0, 0, {}, {}}, CUGEO_GEOMETRY_CUDA_EMPTY, 0);
    std::vector<Row> left_rows(sparse ? 65537 : 3),right_rows(left_rows.size());
    left_rows[0]=left_row;
    right_rows[0]=right_row;
    left_rows[2]=right_rows[2]=empty;
    auto left=public_rows(f,left_rows),right=public_rows(f,right_rows);
    std::vector<uint64_t> li{0, 1, 2, 1, 0}, ri{1, 0, 0, 0, 1};
    auto lm = device_values(f, li), rm = device_values(f, ri);
    auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    device_owner(f, selection);
    selection.count = li.size();
    selection.left_rows = static_cast<uint64_t *>(lm->address);
    selection.right_rows = static_cast<uint64_t *>(rm->address);
    selection.left_rows_bytes = selection.right_rows_bytes = li.size() * 8;
    for (auto flags : {0u, CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY}) {
        selection.flags = flags;
        auto result = public_result([&](auto out, auto stats, auto d) {
            return cugeo_geometry_cuda_measure_region_pair_areas_device(f.handle.get(), left.get(), right.get(), &selection,
                                                          out, stats, d);
        });
        std::vector<uint64_t> al(li.size()), ar(li.size());
        std::vector<double> a(li.size()), b(li.size()), overlap(li.size());
        std::vector<uint8_t> av(li.size()), bv(li.size()), ov(li.size());
        auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_result_copy_region_pair_areas_host(result.get(), al.data(), ar.data(), a.data(),
                                                        b.data(), overlap.data(), av.data(), bv.data(),
                                                        ov.data(), li.size(), &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   al == li && ar == ri,
               "pair-area original NULL/duplicate identities");
        expect(av == std::vector<uint8_t>({1, 0, 1, 0, 1}) && bv == std::vector<uint8_t>({0, 1, 1, 1, 0}),
               "independently strict source areas");
        for (size_t i = 0; i < li.size(); ++i) {
            expect(reference_area(a[i], av[i] && li[i] != 2 ? std::stod(expected[2]) : 0, left_tree) &&
                       reference_area(b[i], bv[i] ? std::stod(expected[3]) : 0, right_tree),
                   "captured source areas within 2B, including opposite NULL");
            expect(overlap[i] == 0 && ov[i] == uint8_t(!flags && av[i] && bv[i]),
                   "EMPTY intersection or unmeasured overlap");
        }
    }
    auto map = device_values<uint64_t>(f, {0, 1, 0});
    auto overlay = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
    device_owner(f, overlay);
    overlay.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION;
    overlay.count = 3;
    overlay.left_rows = overlay.right_rows = static_cast<uint64_t *>(map->address);
    overlay.left_rows_bytes = overlay.right_rows_bytes = 24;
    overlay.identity = identity();
    cugeo_geometry_cuda_geometry *output = nullptr;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_geometry_overlay_device(f.handle.get(), left.get(), right.get(), &overlay, &output, nullptr,
                                         &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "mapped WKB overlay");
    cugeo::geometry::cuda::geometry geometry(output);
    auto measure = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
    device_owner(f, measure);
    cc::Buffer areas(f.c, 24), valid(f.c, 3);
    measure.measure = CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA;
    measure.values = areas.address;
    measure.values_bytes = 24;
    measure.valid = static_cast<uint8_t *>(valid.address);
    measure.valid_bytes = 3;
    expect(cugeo_geometry_cuda_geometry_measure_device(f.handle.get(), output, &measure, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "measure captured overlap");
    auto result = read(f, static_cast<double *>(areas.address), 3);
    auto captured_bits = bytes(input[2]);
    uint64_t overlap_bits = 0;
    for (unsigned i = 0; i < 8; ++i)
        overlap_bits |= uint64_t(captured_bits[i]) << (8 * i);
    double captured;
    std::memcpy(&captured, &overlap_bits, 8);
    overlay_tolerance::Operands operands;
    operands.add_scale(polygons(left_tree));
    operands.add_scale(polygons(right_tree));
    expect(read(f, measure.valid, 3) == std::vector<uint8_t>({1, 0, 1}) &&
               overlay_tolerance::area_within(result[0], captured, operands, nullptr) &&
               bits(result[2]) == bits(result[0]),
           "independent Q9 captured overlap and duplicate order");
    li[0] = left_rows.size();
    cc::upload(f.c, lm->address, li.data(), li.size() * 8);
    cc::synchronize(f.c);
    cugeo_geometry_cuda_result *failed = nullptr;
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(f.handle.get(), left.get(), right.get(), &selection,
                                                  &failed, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !failed,
           "both area maps validated independently of NULL");
    li[0] = 0;
    for (auto flags : {0u, CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY}) {
        selection.flags = flags;
        for (bool left_side : {true, false}) {
            auto invalid_left = li, invalid_right = ri;
            (left_side ? invalid_left : invalid_right)[0] = UINT64_MAX;
            cc::upload(f.c, lm->address, invalid_left.data(), invalid_left.size() * 8);
            cc::upload(f.c, rm->address, invalid_right.data(), invalid_right.size() * 8);
            cc::synchronize(f.c);
            failed = nullptr;
            expect(cugeo_geometry_cuda_measure_region_pair_areas_device(f.handle.get(), left.get(), right.get(),
                                                          &selection, &failed, nullptr,
                                                          &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                       !failed,
                   left_side ? "left UINT64_MAX area row rejects without publication"
                             : "right UINT64_MAX area row rejects without publication");
        }
    }
    return left_row;
}
void public_nearest_admission(Fixture &f, const Row &polygon, const Row &point) {
    auto regions = public_rows(f, {polygon, polygon, polygon});
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
    const int64_t values[] = {7, 8, 9};
    const uint8_t validity[] = {1, 1, 1};
    keys.rows = 3;
    keys.values = values;
    keys.validity = validity;
    cugeo_geometry_cuda_index *raw_index = nullptr;
    expect(cugeo_geometry_cuda_index_prepare(f.handle.get(), regions.get(), &keys, &raw_index, nullptr, &d) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "nearest admission index");
    cugeo::geometry::cuda::index index(raw_index);
    auto index_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    expect(cugeo_geometry_cuda_index_get_info(raw_index, &index_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "nearest admission identity");
    auto multipoint = row({4, 0, point.tree.srid, {}, {point.tree}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
    auto collection = row({7, 0, point.tree.srid, {}, {point.tree}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
    auto mixed = public_rows(f, {collection, multipoint, collection, Row{}});
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    request.query_count = 3;
    request.k = 1;
    request.expected_query_identity = identity(point.tree.srid);
    request.expected_region_identity = index_info.region_identity;
    cugeo_geometry_cuda_point_region_nearest_cursor *rejected = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.handle.get(), mixed.get(), raw_index, &request,
                                                    &rejected, nullptr, &d) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !rejected,
           "demanded Collection remains a creation-time refusal without publication");
    request.first_query = 1;
    request.query_count = 1;
    cugeo_geometry_cuda_point_region_nearest_cursor *admitted = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.handle.get(), mixed.get(), raw_index, &request,
                                                    &admitted, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "undemanded Collections do not change nearest demand");
    std::unique_ptr<cugeo_geometry_cuda_point_region_nearest_cursor, decltype(&cugeo_geometry_cuda_point_region_nearest_cursor_release)>
        mixed_cursor(admitted, cugeo_geometry_cuda_point_region_nearest_cursor_release);
    auto result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_point_region_nearest_cursor_next(admitted, 1, out, stats, diagnostic);
    });
    uint64_t query = UINT64_MAX, target = UINT64_MAX;
    double value = NAN;
    expect(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(result.get(), &query, &target, &value, 1, &d) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS &&
               query == 1 && target == 0 && bits(value) == bits(0.),
           "Region window preserves whole-handle layout with undemanded Collections");
    auto empty = public_rows(f, {});
    auto empty_keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
    cugeo_geometry_cuda_index *empty_raw = nullptr;
    expect(cugeo_geometry_cuda_index_prepare(f.handle.get(), empty.get(), &empty_keys, &empty_raw, nullptr, &d) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "empty nearest target index");
    cugeo::geometry::cuda::index empty_index(empty_raw);
    auto empty_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    expect(cugeo_geometry_cuda_index_get_info(empty_raw, &empty_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && empty_info.rows == 0,
           "nearest target index has no rows");
    auto undemanded = public_rows(f, {collection, point});
    request.first_query = 0;
    request.query_count = 2;
    request.expected_region_identity = empty_info.region_identity;
    cugeo_geometry_cuda_point_region_nearest_cursor *empty_cursor = nullptr;
    const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_create(f.handle.get(), undemanded.get(), empty_raw,
                                                                 &request, &empty_cursor, nullptr, &d);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        std::fprintf(stderr, "empty-index nearest status=%u diagnostic_status=%u diagnostic=%.*s\n", status,
                     d.status, int(sizeof(d.message)), d.message);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && empty_cursor,
           "empty index leaves Collection and Point queries undemanded");
    std::unique_ptr<cugeo_geometry_cuda_point_region_nearest_cursor, decltype(&cugeo_geometry_cuda_point_region_nearest_cursor_release)>
        empty_owner(empty_cursor, cugeo_geometry_cuda_point_region_nearest_cursor_release);
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_point_region_nearest_cursor_next(empty_cursor, 1, out, stats, diagnostic);
    });
    auto no_pairs = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    expect(cugeo_geometry_cuda_result_get_info(result.get(), &no_pairs, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && no_pairs.length == 0 &&
               no_pairs.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,
           "independent empty Cartesian product emits no nearest rows");
}
void public_cursor_transfers(const Row &point, const std::string &only = {}) {
    namespace support = cugeo::geometry::cuda::test_support;
    static_assert(sizeof(cugeo_geometry_cuda_point_metric_control) == sizeof(cugeo_geometry_cuda_point_pair_metric_control));
    static_assert(sizeof(cugeo_geometry_cuda_point_metric_control) != sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata));
    if (only != "join")
        for (auto shape : {std::pair<uint64_t, uint64_t>{65536, 256}, {2053, 64}}) {
            const auto [count, tile] = shape;
            auto options = sample_options();
            options.point_tile = tile;
            options.output_rows = count + 3;
            Fixture f(options);
            auto empty = row({1, 0, point.tree.srid, {{{bits(NAN), bits(NAN)}}}, {}}, CUGEO_GEOMETRY_CUDA_EMPTY, 0,
                             {{Path{}, CUGEO_GEOMETRY_CUDA_EMPTY}});
            std::vector<Row> rows(count + 3, point);
            for (uint64_t i = 0; i < rows.size(); ++i) {
                if (i % 11 == 0)
                    rows[i] = Row{};
                else if (i % 17 == 0)
                    rows[i] = empty;
            }
            auto source = public_rows(f, rows);
            auto scalar = public_rows(f, {point});
            auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
            for (bool paired : {false, true}) {
                if (!only.empty() && only != (paired ? "pair" : "metric"))
                    continue;
                cugeo_geometry_cuda_point_metric_cursor *metric_raw = nullptr;
                cugeo_geometry_cuda_point_pair_metric_cursor *pair_raw = nullptr;
                if (paired) {
                    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_request>();
                    request.first_row = 3;
                    request.row_count = count;
                    expect(cugeo_geometry_cuda_point_pair_metric_cursor_create(f.handle.get(), source.get(), source.get(),
                                                                 &request, &pair_raw, nullptr,
                                                                 &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "counter batch aligned cursor");
                } else {
                    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_filter_request>();
                    request.first_row = 3;
                    request.row_count = count;
                    expect(cugeo_geometry_cuda_point_metric_cursor_create(f.handle.get(), source.get(), scalar.get(),
                                                            &request, &metric_raw, nullptr,
                                                            &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "counter batch metric cursor");
                }
                std::unique_ptr<cugeo_geometry_cuda_point_metric_cursor, decltype(&cugeo_geometry_cuda_point_metric_cursor_release)>
                    metric(metric_raw, cugeo_geometry_cuda_point_metric_cursor_release);
                std::unique_ptr<cugeo_geometry_cuda_point_pair_metric_cursor,
                                decltype(&cugeo_geometry_cuda_point_pair_metric_cursor_release)>
                    pair(pair_raw, cugeo_geometry_cuda_point_pair_metric_cursor_release);
                support::observe_device_downloads(sizeof(cugeo_geometry_cuda_point_metric_control));
                const auto before = support::device_to_host_copies();
                cugeo_geometry_cuda_result *raw = nullptr;
                auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                const auto status =
                    paired ? cugeo_geometry_cuda_point_pair_metric_cursor_next(pair_raw, count, &raw, &stats, &d)
                           : cugeo_geometry_cuda_point_metric_cursor_next(metric_raw, count, &raw, &stats, &d);
                const auto control = support::observed_device_downloads();
                const auto copied = support::device_to_host_copies() - before;
                support::observe_device_downloads(0);
                cugeo::geometry::cuda::result result(raw);
                expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "counter batch publishes its complete page");
                auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                expect(cugeo_geometry_cuda_result_get_info(raw, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "counter batch page metadata");
                std::vector<uint64_t> ids(info.length);
                std::vector<double> distances(info.length);
                std::vector<uint8_t> valid(info.length);
                std::vector<uint64_t> expected;
                for (uint64_t i = 3; i < rows.size(); ++i)
                    if (paired || rows[i].state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                        expected.push_back(i);
                if (paired) {
                    expect(cugeo_geometry_cuda_result_copy_point_pair_metrics_host(raw, ids.data(), distances.data(),
                                                                     valid.data(), ids.size(),
                                                                     &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "counter batch aligned payload");
                    for (size_t i = 0; i < ids.size(); ++i)
                        expect(bool(valid[i]) == (rows[3 + i].state != CUGEO_GEOMETRY_CUDA_NULL),
                               "counter batch preserves strict NULL validity");
                } else {
                    expect(cugeo_geometry_cuda_result_copy_point_metrics_host(raw, ids.data(), distances.data(), ids.size(),
                                                                &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "counter batch filtered payload");
                    std::sort(ids.begin(), ids.end());
                }
                expect(ids == expected, "counter batch preserves all original row occurrences");
                for (auto value : distances)
                    expect(bits(value) == bits(0.),
                           "independent identical-Point distance and NULL/EMPTY payload");
                std::cout << "cursor-transfers " << (paired ? "pair" : "metric") << " rows=" << count
                          << " tile=" << tile << " control-reads=" << control.copies
                          << " all-reads=" << copied.copies << " bytes=" << copied.bytes << '\n';
                // contracts/point-metric-filter.md and contracts/point-pair-metric.md
                // require one metric control read per nonempty page.
                expect(control.copies == 1,
                       "metric page reads device totals once across normalization windows");
            }
        }
    if (!only.empty() && only != "join")
        return;
    for (auto shape : {std::pair<uint64_t, uint64_t>{37, 3}, {259, 17}}) {
        const auto [matches, capacity] = shape;
        for (auto side : {CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT, CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT}) {
            auto options = sample_options();
            options.point_tile = 2;
            Fixture f(options);
            // An undemanded XYZ row keeps the source off the certified XY Point
            // decode, which reads no packet for this check to observe.
            auto xyz = point.tree.rings[0][0];
            xyz.push_back(bits(1.));
            auto lifted = row({1, CUGEO_GEOMETRY_CUDA_XYZ, point.tree.srid, {{xyz}}, {}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
            auto source = public_rows(f, {lifted, Row{}, point});
            auto targets = public_rows(f, std::vector<Row>(matches, point));
            auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_grid_request>();
            request.row_count = matches;
            request.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
            request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.radius.count = 1;
            request.radius.scalar_validity = 1;
            auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_point_grid *grid_raw = nullptr;
            expect(cugeo_geometry_cuda_point_grid_prepare(f.handle.get(), targets.get(), &request, &grid_raw, nullptr,
                                            &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "partial probe grid");
            std::unique_ptr<cugeo_geometry_cuda_point_grid, decltype(&cugeo_geometry_cuda_point_grid_release)> grid(
                grid_raw, cugeo_geometry_cuda_point_grid_release);
            auto join_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_request>();
            join_request.first_row = 2;
            join_request.row_count = 1;
            join_request.grid_side = side;
            cugeo_geometry_cuda_point_dwithin_join_cursor *cursor_raw = nullptr;
            expect(cugeo_geometry_cuda_point_dwithin_join_cursor_create(f.handle.get(), grid_raw, source.get(),
                                                          &join_request, &cursor_raw, nullptr,
                                                          &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "partial probe cursor");
            std::unique_ptr<cugeo_geometry_cuda_point_dwithin_join_cursor,
                            decltype(&cugeo_geometry_cuda_point_dwithin_join_cursor_release)>
                cursor(cursor_raw, cugeo_geometry_cuda_point_dwithin_join_cursor_release);
            std::set<uint64_t> seen;
            uint64_t pages = 0, repeated_reads = 0, first_reads = 0;
            while (seen.size() < matches) {
                support::observe_device_downloads(sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata));
                cugeo_geometry_cuda_result *raw = nullptr;
                auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                const auto status =
                    cugeo_geometry_cuda_point_dwithin_join_cursor_next(cursor_raw, capacity, &raw, &stats, &d);
                const auto normalization = support::observed_device_downloads();
                support::observe_device_downloads(0);
                cugeo::geometry::cuda::result result(raw);
                expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "partial probe page");
                auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                expect(cugeo_geometry_cuda_result_get_info(raw, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && info.length,
                       "partial probe makes bounded progress");
                std::vector<uint64_t> left(info.length), right(info.length);
                expect(cugeo_geometry_cuda_result_copy_pairs_host(raw, left.data(), right.data(), left.size(), &d) ==
                           CUGEO_GEOMETRY_CUDA_SUCCESS,
                       "partial probe full pair payload");
                for (size_t i = 0; i < left.size(); ++i) {
                    const auto target = side == CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT ? left[i] : right[i];
                    const auto probe = side == CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT ? right[i] : left[i];
                    expect(probe == 2 && target < matches && seen.insert(target).second,
                           "partial probe preserves every original pair exactly once");
                }
                if (!pages) {
                    first_reads = normalization.copies;
                    expect(first_reads != 0, "partial probe normalization recorder path reached");
                }
                if (pages++)
                    repeated_reads += normalization.copies;
            }
            std::cout << "cursor-transfers join matches=" << matches << " capacity=" << capacity
                      << " side=" << side << " pages=" << pages
                      << " repeated-normalization-reads=" << repeated_reads
                      << " first-normalization-reads=" << first_reads << '\n';
            // contracts/point-dwithin-join.md retains a window until all its probes complete.
            expect(repeated_reads == 0, "unfinished probe reuses its normalized window across pages");
        }
    }
}
// Original input storage, copied selections and immutable output pages have
// separate ownership from the point_tile-bounded cursor normalization.
void public_cursor_windows(const Row& polygon,const Row& point,const std::string& only="") {
    constexpr uint64_t allowance=1u<<20;
    std::map<std::pair<std::string, uint64_t>, uint64_t> peaks;
    for (uint64_t extent:{65537u,131073u}) for (uint64_t window:{64u,256u}) {
        cugeo::geometry::cuda::test::HostAllocator allocator;
        auto callbacks=allocator.callbacks();
        auto options=sample_options();
        options.point_tile=window;
        options.output_rows=4*window+17;
        options.device_allocator=&callbacks;
        Fixture f(options);
        std::vector<Row> rows(extent,point);
        rows[1]=Row{};
        rows[window]=row({1,0,point.tree.srid,{{{bits(NAN),bits(NAN)}}},{}},
                         CUGEO_GEOMETRY_CUDA_EMPTY,0,{{Path{},CUGEO_GEOMETRY_CUDA_EMPTY}});
        rows[extent-window-2]=rows[window];
        rows.back()=Row{};
        auto source=public_rows(f,rows);
        auto other=public_rows(f,rows);
        auto scalar=public_rows(f,{point});
        auto regions=public_rows(f,{polygon,polygon,polygon});
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto key=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
        const int64_t keys[]={7,8,9};
        const uint8_t key_validity[]={1,1,1};
        key.values=keys;
        key.validity=key_validity;
        key.rows=3;
        cugeo_geometry_cuda_index* raw_index=nullptr;
        const auto index_status=cugeo_geometry_cuda_index_prepare(f.handle.get(),regions.get(),&key,&raw_index,nullptr,&d);
        if (index_status!=CUGEO_GEOMETRY_CUDA_SUCCESS)
            std::fprintf(stderr,"window index status=%u diagnostic_status=%u diagnostic=%.*s rows=%llu window=%llu\n",
                index_status,d.status,int(sizeof(d.message)),d.message,
                static_cast<unsigned long long>(extent),static_cast<unsigned long long>(window));
        expect(index_status==CUGEO_GEOMETRY_CUDA_SUCCESS,"window memory index");
        cugeo::geometry::cuda::index index(raw_index);
        auto index_info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
        expect(cugeo_geometry_cuda_index_get_info(raw_index,&index_info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"window memory index identity");
        cugeo::geometry::cuda::geometry region_queries;
        std::vector<Row> query_regions;
        if (only.empty() || only == "nearest") {
            auto multipoint = row({4, 0, point.tree.srid, {}, {point.tree}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
            auto empty = row({4, 0, point.tree.srid, {}, {}}, CUGEO_GEOMETRY_CUDA_EMPTY, 0);
            query_regions = std::vector<Row>(extent, multipoint);
            for (uint64_t i = 0; i < extent; ++i) {
                if (rows[i].state == CUGEO_GEOMETRY_CUDA_NULL)
                    query_regions[i] = Row{};
                if (rows[i].state == CUGEO_GEOMETRY_CUDA_EMPTY)
                    query_regions[i] = empty;
            }
            region_queries = public_rows(f, query_regions);
        }
        std::unique_ptr<cugeo_geometry_cuda_point_grid, decltype(&cugeo_geometry_cuda_point_grid_release)> grid(nullptr,
                                                                                    cugeo_geometry_cuda_point_grid_release);
        if (only.empty() || only == "join") {
            auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_grid_request>();
            request.row_count = 1;
            request.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
            request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.radius.count = 1;
            request.radius.scalar_validity = 1;
            cugeo_geometry_cuda_point_grid *raw = nullptr;
            expect(cugeo_geometry_cuda_point_grid_prepare(f.handle.get(), scalar.get(), &request, &raw, nullptr, &d) ==
                       CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "window memory grid");
            grid.reset(raw);
        }
        std::vector<uint64_t> chosen;
        std::unique_ptr<cc::Buffer> chosen_storage;
        auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        if (only.empty() || only == "nearest" || only == "bound") {
            for (uint64_t i = 0; i <= window; ++i)
                chosen.push_back(i);
            chosen.push_back(extent - 2);
            chosen.push_back(extent - 1);
            chosen_storage = device_values<uint64_t>(f, chosen);
            device_owner(f, selection);
            selection.rows = static_cast<uint64_t *>(chosen_storage->address);
            selection.count = chosen.size();
            selection.rows_bytes = 8 * chosen.size();
        }
        const auto baseline=allocator.live.load();
        allocator.budget=baseline+allowance;
        uint64_t previous_waits=cugeo::geometry::cuda::test_support::stream_waits;
        auto observe=[&](cugeo_geometry_cuda_status status,const cugeo_geometry_cuda_stats& stats,const char* operation) {
            const auto waits=cugeo::geometry::cuda::test_support::stream_waits;
            std::cout<<"cursor-sync "<<operation<<" source="<<extent<<" window="<<window
                     <<" waits="<<waits-previous_waits<<" reads="<<stats.scalar_reads<<'\n';
            if (stats.scalar_reads)
                expect(waits>previous_waits,"stream recorder reaches demand/control read retirement");
            previous_waits=waits;
            if (status!=CUGEO_GEOMETRY_CUDA_SUCCESS)
                std::fprintf(stderr,"cursor window %s status=%u diagnostic_status=%u diagnostic=%.*s rows=%llu window=%llu\n",
                    operation,status,d.status,int(sizeof(d.message)),d.message,
                    static_cast<unsigned long long>(extent),static_cast<unsigned long long>(window));
            expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS,std::string("bounded cursor ")+operation);
            expect(stats.planned_peak>=stats.runtime_baseline,"cursor planned peak has an entry baseline");
            const auto peak=stats.planned_peak-stats.runtime_baseline;
            expect(peak<=allowance && allocator.live<=baseline+allowance,"cursor admitted bounded normalization workspace");
            const auto key = std::make_pair(std::string(operation), window);
            if (extent == 65537)
                peaks[key] = std::max(peaks[key], peak);
            else
                expect(peaks.count(key) && peak <= peaks.at(key),
                       std::string("cursor peak does not grow with source extent: ") + operation);
            std::cout<<"cursor-window "<<operation<<" source="<<extent<<" window="<<window
                     <<" peak-added="<<peak<<" retained="<<stats.retained_bytes<<'\n';
        };
        // contracts/point-dwithin-join.md, contracts/point-region-nearest.md and
        // contracts/point-region-knn-bound.md keep pre-work window CAPACITY retryable.
        auto retry_window = [&](auto next, auto active, const char *operation) {
            const auto entry_live = allocator.live.load();
            allocator.budget = entry_live + 64 * window;
            cugeo_geometry_cuda_result *refused = nullptr;
            auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            const auto status = next(&refused, &stats, &d);
            cugeo::geometry::cuda::result rejected(refused);
            allocator.budget = baseline + allowance;
            if (status != CUGEO_GEOMETRY_CUDA_CAPACITY || refused)
                std::fprintf(
                    stderr, "cursor retry %s status=%u diagnostic_status=%u diagnostic=%.*s result=%d\n",
                    operation, status, d.status, int(sizeof(d.message)), d.message, refused != nullptr);
            expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY && !refused,
                   std::string(operation) + " first window refuses without publication");
            expect(active(), std::string(operation) + " window CAPACITY remains active without progress");
            std::cout << "cursor-retry " << operation << " source=" << extent << " window=" << window
                      << " status=" << status << " budget-extra=" << 64 * window << '\n';
        };
        const auto capacity=2*window+3;
        if (only.empty() || only=="pair") for (auto* right:{source.get(),other.get()}) {
            for (uint64_t first:{uint64_t{0},extent-4*window-7,extent-3}) {
                auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_request>();
                request.first_row=first;
                request.row_count=extent-first;
                auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                cugeo_geometry_cuda_point_pair_metric_cursor* raw=nullptr;
                observe(cugeo_geometry_cuda_point_pair_metric_cursor_create(f.handle.get(),source.get(),right,
                    &request,&raw,&stats,&d),stats,"aligned-create");
                std::unique_ptr<cugeo_geometry_cuda_point_pair_metric_cursor,decltype(&cugeo_geometry_cuda_point_pair_metric_cursor_release)>
                    cursor(raw,cugeo_geometry_cuda_point_pair_metric_cursor_release);
                uint64_t next=first;
                for (unsigned page=0;page<3 && next<extent;++page) {
                    cugeo_geometry_cuda_result* output=nullptr;
                    stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    observe(cugeo_geometry_cuda_point_pair_metric_cursor_next(raw,capacity,&output,&stats,&d),stats,"aligned-next");
                    cugeo::geometry::cuda::result result(output);
                    auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                    expect(cugeo_geometry_cuda_result_get_info(output,&info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"aligned window page metadata");
                    const auto count=std::min(capacity,extent-next);
                    expect(info.length==count,"aligned page keeps requested occurrence count across windows");
                    std::vector<uint64_t> ids(count);
                    std::vector<double> values(count);
                    std::vector<uint8_t> valid(count);
                    expect(cugeo_geometry_cuda_result_copy_point_pair_metrics_host(output,ids.data(),values.data(),valid.data(),count,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "aligned window full payload");
                    for (uint64_t i=0;i<count;++i) {
                        expect(ids[i]==next+i && bool(valid[i])==(rows[next+i].state!=CUGEO_GEOMETRY_CUDA_NULL),
                               "aligned original row order and strict NULL validity");
                        expect(bits(values[i])==bits(0.),"independent exact self distance and NULL/EMPTY payload");
                    }
                    next+=count;
                }
            }
        }
        if (only.empty() || only=="metric") for (auto* literal:{source.get(),scalar.get()}) {
            for (uint64_t first:{uint64_t{0},extent-4*window-7,extent-3}) {
                auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_filter_request>();
                request.first_row=first;
                request.row_count=extent-first;
                request.literal_row=literal==source.get() ? 2 : 0;
                auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                cugeo_geometry_cuda_point_metric_cursor* raw=nullptr;
                observe(cugeo_geometry_cuda_point_metric_cursor_create(f.handle.get(),source.get(),literal,
                    &request,&raw,&stats,&d),stats,"metric-create");
                std::unique_ptr<cugeo_geometry_cuda_point_metric_cursor,decltype(&cugeo_geometry_cuda_point_metric_cursor_release)>
                    cursor(raw,cugeo_geometry_cuda_point_metric_cursor_release);
                uint64_t next=first;
                for (unsigned page=0;page<3 && next<extent;++page) {
                    cugeo_geometry_cuda_result* output=nullptr;
                    stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    observe(cugeo_geometry_cuda_point_metric_cursor_next(raw,capacity,&output,&stats,&d),stats,"metric-next");
                    cugeo::geometry::cuda::result result(output);
                    auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                    expect(cugeo_geometry_cuda_result_get_info(output,&info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"metric window page metadata");
                    std::vector<uint64_t> ids(info.length);
                    std::vector<double> values(info.length);
                    expect(cugeo_geometry_cuda_result_copy_point_metrics_host(output,ids.data(),values.data(),ids.size(),&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
                           "metric window full payload");
                    auto sorted=ids;std::sort(sorted.begin(),sorted.end());
                    std::vector<uint64_t> expected;
                    const auto end=next+std::min(capacity,extent-next);
                    for (auto i=next;i<end;++i) if (rows[i].state==CUGEO_GEOMETRY_CUDA_NONEMPTY) expected.push_back(i);
                    expect(sorted==expected,"metric source IDs across windows keep exact NULL/EMPTY demand");
                    for (auto value:values) expect(bits(value)==bits(0.),"independent finite identical-Point distance");
                    next=end;
                }
            }
        }
        if (only.empty() || only=="prepared") {
            for (auto operation:{CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_DWITHIN}) {
                for (uint64_t first:{uint64_t{0},extent-4*window-7,extent-3}) {
                    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
                    request.operation=operation;
                    request.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
                    request.left_offset=first;
                    request.left_count=extent-first;
                    request.expected_region_identity=index_info.region_identity;
                    if (operation==CUGEO_GEOMETRY_CUDA_DWITHIN) {
                        request.radius=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
                        request.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
                        request.radius.count=1;
                        request.radius.scalar_validity=1;
                    }
                    auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    cugeo_geometry_cuda_pair_cursor* raw=nullptr;
                    observe(cugeo_geometry_cuda_pair_cursor_create(f.handle.get(),source.get(),raw_index,&request,&raw,&stats,&d),
                            stats,"prepared-create");
                    std::unique_ptr<cugeo_geometry_cuda_pair_cursor,decltype(&cugeo_geometry_cuda_pair_cursor_release)> cursor(raw,cugeo_geometry_cuda_pair_cursor_release);
                    std::set<std::pair<uint64_t,uint64_t>> seen;
                    const auto pages=first ? (3*request.left_count+capacity-1)/capacity+1 : uint64_t{4};
                    bool done=false;
                    for (uint64_t page=0;page<pages;++page) {
                        cugeo_geometry_cuda_result* output=nullptr;
                        stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                        observe(cugeo_geometry_cuda_pair_cursor_next(raw,capacity,&output,&stats,&d),stats,"prepared-next");
                        cugeo::geometry::cuda::result result(output);
                        auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                        expect(cugeo_geometry_cuda_result_get_info(output,&info,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"prepared window page metadata");
                        std::vector<uint64_t> left(info.length),right(info.length);
                        expect(cugeo_geometry_cuda_result_copy_pairs_host(output,left.data(),right.data(),left.size(),&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "prepared window full row pairs");
                        for (size_t i=0;i<left.size();++i) {
                            expect(left[i]>=first && left[i]<extent && rows[left[i]].state==CUGEO_GEOMETRY_CUDA_NONEMPTY && right[i]<3,
                                   "captured boundary Point matches every identical Polygon");
                            expect(seen.emplace(left[i],right[i]).second,"window transition never duplicates a pair");
                        }
                        auto phase=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>();
                        expect(cugeo_geometry_cuda_pair_cursor_get_info(raw,&phase,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"prepared window continuation");
                        if (phase.state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
                            done=true;
                            uint64_t present=0;
                            for (auto i=first;i<extent;++i) present+=rows[i].state==CUGEO_GEOMETRY_CUDA_NONEMPTY;
                            expect(seen.size()==3*present,"complete tail pair bag has every original occurrence");
                            break;
                        }
                    }
                    if (first) expect(done,"bounded multi-window suffix reaches complete pair bag");
                    expect(!seen.empty(),"prepared window output path reached");
                }
            }
        }
        if (only.empty() || only == "join") {
            for (auto side : {CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT, CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT}) {
                for (uint64_t first : {uint64_t{0}, extent - 4 * window - 7, extent - 3}) {
                    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_request>();
                    request.grid_side = side;
                    request.first_row = first;
                    request.row_count = extent - first;
                    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    cugeo_geometry_cuda_point_dwithin_join_cursor *raw = nullptr;
                    observe(cugeo_geometry_cuda_point_dwithin_join_cursor_create(f.handle.get(), grid.get(), source.get(),
                                                                   &request, &raw, &stats, &d),
                            stats, "join-create");
                    std::unique_ptr<cugeo_geometry_cuda_point_dwithin_join_cursor,
                                    decltype(&cugeo_geometry_cuda_point_dwithin_join_cursor_release)>
                        cursor(raw, cugeo_geometry_cuda_point_dwithin_join_cursor_release);
                    if (!first)
                        retry_window(
                            [&](auto out, auto stats, auto diagnostic) {
                                return cugeo_geometry_cuda_point_dwithin_join_cursor_next(raw, capacity, out, stats,
                                                                            diagnostic);
                            },
                            [&] {
                                auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_cursor_info>();
                                const auto status = cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(raw, &info, &d);
                                std::cout << "cursor-retry-state join status=" << status
                                          << " state=" << info.state
                                          << " completed=" << info.completed_probe_rows
                                          << " emitted=" << info.emitted_rows << '\n';
                                return status == CUGEO_GEOMETRY_CUDA_SUCCESS && info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
                                       !info.completed_probe_rows && !info.emitted_rows;
                            },
                            "join");
                    uint64_t next = first;
                    const auto pages = first ? (extent - first + capacity - 1) / capacity + 1 : uint64_t{3};
                    bool done = false;
                    for (uint64_t page = 0; page < pages; ++page) {
                        cugeo_geometry_cuda_result *output = nullptr;
                        stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                        observe(cugeo_geometry_cuda_point_dwithin_join_cursor_next(raw, capacity, &output, &stats, &d),
                                stats, "join-next");
                        cugeo::geometry::cuda::result result(output);
                        auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                        expect(cugeo_geometry_cuda_result_get_info(output, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "join window page metadata");
                        std::vector<uint64_t> left(info.length), right(info.length);
                        expect(cugeo_geometry_cuda_result_copy_pairs_host(output, left.data(), right.data(), info.length,
                                                            &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "join window full payload");
                        for (uint64_t i = 0; i < info.length; ++i) {
                            while (next < extent && rows[next].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                                ++next;
                            expect(next < extent &&
                                       (side == CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT ? left[i] == 0 && right[i] == next
                                                                      : right[i] == 0 && left[i] == next),
                                   "zero-radius identical Point grid preserves original "
                                   "probes and demand");
                            ++next;
                        }
                        auto phase = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_cursor_info>();
                        expect(cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(raw, &phase, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "join window continuation");
                        if (phase.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
                            while (next < extent && rows[next].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                                ++next;
                            expect(next == extent, "join tail completes every eligible original probe");
                            done = true;
                            break;
                        }
                    }
                    if (first)
                        expect(done, "join suffix drains across windows");
                }
            }
        }
        if (only.empty() || only == "nearest") {
            for (auto *queries : {source.get(), region_queries.get()}) {
                auto query_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
                expect(cugeo_geometry_cuda_geometry_get_info(f.handle.get(), queries, &query_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                       "nearest query identity");
                for (uint64_t first : {uint64_t{0}, extent - 4 * window - 7, extent - 3}) {
                    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
                    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
                    request.first_query = first;
                    request.query_count = extent - first;
                    request.k = 2;
                    request.expected_query_identity = query_info.identity;
                    request.expected_region_identity = index_info.region_identity;
                    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    cugeo_geometry_cuda_point_region_nearest_cursor *raw = nullptr;
                    observe(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.handle.get(), queries, raw_index,
                                                                     &request, &raw, &stats, &d),
                            stats,
                            queries == source.get() ? "nearest-point-create" : "nearest-region-create");
                    std::unique_ptr<cugeo_geometry_cuda_point_region_nearest_cursor,
                                    decltype(&cugeo_geometry_cuda_point_region_nearest_cursor_release)>
                        cursor(raw, cugeo_geometry_cuda_point_region_nearest_cursor_release);
                    if (!first)
                        retry_window(
                            [&](auto out, auto stats, auto diagnostic) {
                                return cugeo_geometry_cuda_point_region_nearest_cursor_next(raw, capacity, out, stats,
                                                                              diagnostic);
                            },
                            [&] {
                                auto info =
                                    cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
                                const auto status =
                                    cugeo_geometry_cuda_point_region_nearest_cursor_get_info(raw, &info, &d);
                                std::cout << "cursor-retry-state nearest status=" << status
                                          << " state=" << info.state
                                          << " completed=" << info.completed_query_rows
                                          << " emitted=" << info.emitted_rows << '\n';
                                return status == CUGEO_GEOMETRY_CUDA_SUCCESS && info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
                                       !info.completed_query_rows && !info.emitted_rows;
                            },
                            queries == source.get() ? "nearest-point" : "nearest-region");
                    uint64_t next = first, target = 0;
                    const auto pages =
                        first ? (2 * (extent - first) + capacity - 1) / capacity + 1 : uint64_t{3};
                    bool done = false;
                    for (uint64_t page = 0; page < pages; ++page) {
                        cugeo_geometry_cuda_result *output = nullptr;
                        stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                        observe(cugeo_geometry_cuda_point_region_nearest_cursor_next(raw, capacity, &output, &stats, &d),
                                stats,
                                queries == source.get() ? "nearest-point-next" : "nearest-region-next");
                        cugeo::geometry::cuda::result result(output);
                        auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                        expect(cugeo_geometry_cuda_result_get_info(output, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "nearest window page metadata");
                        std::vector<uint64_t> ids(info.length), targets(info.length);
                        std::vector<double> values(info.length);
                        expect(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
                                   output, ids.data(), targets.data(), values.data(), info.length, &d) ==
                                   CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "nearest window full payload");
                        for (uint64_t i = 0; i < info.length; ++i) {
                            while (next < extent && rows[next].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                                ++next;
                            expect(next < extent && ids[i] == next && targets[i] == target &&
                                       bits(values[i]) == bits(0.),
                                   "captured boundary nearest preserves query identity, "
                                   "target ties and exact distance");
                            if (++target == 2) {
                                target = 0;
                                ++next;
                            }
                        }
                        auto phase = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
                        expect(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(raw, &phase, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "nearest window continuation");
                        if (phase.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
                            while (next < extent && rows[next].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                                ++next;
                            expect(next == extent && !target, "nearest tail completes every active query");
                            done = true;
                            break;
                        }
                    }
                    if (first)
                        expect(done, "nearest suffix drains across windows");
                }
            }
        }
        if (only.empty() || only == "bound") {
            for (auto direction : {CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER}) {
                for (uint64_t first : {uint64_t{0}, extent - 4 * window - 7, extent - 3}) {
                    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
                    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
                    request.first_query = first;
                    request.query_count = extent - first;
                    request.k = 1;
                    request.aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN;
                    request.direction = direction;
                    request.expected_query_identity = identity(point.tree.srid);
                    request.expected_region_identity = index_info.region_identity;
                    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                    cugeo_geometry_cuda_point_region_knn_bound_cursor *raw = nullptr;
                    observe(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(f.handle.get(), source.get(),
                                                                       raw_index, &request, &raw, &stats, &d),
                            stats, "bound-create");
                    std::unique_ptr<cugeo_geometry_cuda_point_region_knn_bound_cursor,
                                    decltype(&cugeo_geometry_cuda_point_region_knn_bound_cursor_release)>
                        cursor(raw, cugeo_geometry_cuda_point_region_knn_bound_cursor_release);
                    if (!first)
                        retry_window(
                            [&](auto out, auto stats, auto diagnostic) {
                                return cugeo_geometry_cuda_point_region_knn_bound_cursor_next(raw, capacity, out, stats,
                                                                                diagnostic);
                            },
                            [&] {
                                auto info =
                                    cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
                                const auto status =
                                    cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(raw, &info, &d);
                                std::cout << "cursor-retry-state bound status=" << status
                                          << " state=" << info.state
                                          << " completed=" << info.completed_query_rows
                                          << " emitted=" << info.emitted_rows << '\n';
                                return status == CUGEO_GEOMETRY_CUDA_SUCCESS && info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
                                       !info.completed_query_rows && !info.emitted_rows;
                            },
                            "bound");
                    uint64_t next = first;
                    for (unsigned page = 0; page < 3 && next < extent; ++page) {
                        cugeo_geometry_cuda_result *output = nullptr;
                        stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                        observe(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
                                    raw, std::min(capacity, request.query_count), &output, &stats, &d),
                                stats, "bound-next");
                        cugeo::geometry::cuda::result result(output);
                        auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                        expect(cugeo_geometry_cuda_result_get_info(output, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "bound window page metadata");
                        const auto count = std::min(capacity, extent - next);
                        expect(info.length == count, "certificate page keeps requested "
                                                     "query count across windows");
                        std::vector<uint64_t> ids(count);
                        std::vector<double> values(count);
                        expect(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
                                   output, ids.data(), values.data(), count, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                               "bound window full payload");
                        for (uint64_t i = 0; i < count; ++i) {
                            const bool lower = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER;
                            expect(ids[i] == next + i && !std::isnan(values[i]) &&
                                       (lower ? values[i] <= 0 : values[i] >= 0),
                                   "directional certificate against independent exact "
                                   "boundary distance");
                            if (rows[next + i].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                                expect(values[i] == (lower ? -INFINITY : INFINITY),
                                       "inactive query uses unproved certificate");
                        }
                        next += count;
                    }
                }
            }
        }
        if (only.empty() || only == "nearest")
            for (auto *queries : {source.get(), region_queries.get()}) {
                auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
                request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
                request.query_count = chosen.size();
                request.k = 1;
                request.expected_query_identity = identity(point.tree.srid);
                request.expected_region_identity = index_info.region_identity;
                auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                cugeo_geometry_cuda_point_region_nearest_cursor *raw = nullptr;
                observe(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
                            f.handle.get(), queries, raw_index, &request, &selection, &raw, &stats, &d),
                        stats, "nearest-selected-create");
                std::unique_ptr<cugeo_geometry_cuda_point_region_nearest_cursor,
                                decltype(&cugeo_geometry_cuda_point_region_nearest_cursor_release)>
                    cursor(raw, cugeo_geometry_cuda_point_region_nearest_cursor_release);
                cugeo_geometry_cuda_result *output = nullptr;
                stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
                observe(cugeo_geometry_cuda_point_region_nearest_cursor_next(raw, capacity, &output, &stats, &d), stats,
                        "nearest-selected-next");
                cugeo::geometry::cuda::result result(output);
                auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
                expect(cugeo_geometry_cuda_result_get_info(output, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                       "selected nearest page metadata");
                std::vector<uint64_t> ids(info.length), targets(info.length), expected;
                std::vector<double> values(info.length);
                for (auto id : chosen)
                    if (rows[id].state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                        expected.push_back(id);
                expect(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(output, ids.data(), targets.data(),
                                                                         values.data(), info.length,
                                                                         &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                           ids == expected,
                       "selected nearest windows keep original IDs and demand");
                for (size_t i = 0; i < ids.size(); ++i)
                    expect(targets[i] == 0 && bits(values[i]) == bits(0.),
                           "selected nearest independent exact boundary and tie");
            }
        if (only.empty() || only == "bound") {
            auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
            request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
            request.query_count = chosen.size();
            request.k = 1;
            request.aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN;
            request.direction = CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER;
            request.expected_query_identity = identity(point.tree.srid);
            request.expected_region_identity = index_info.region_identity;
            auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            cugeo_geometry_cuda_point_region_knn_bound_cursor *raw = nullptr;
            observe(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
                        f.handle.get(), source.get(), raw_index, &request, &selection, &raw, &stats, &d),
                    stats, "bound-selected-create");
            std::unique_ptr<cugeo_geometry_cuda_point_region_knn_bound_cursor,
                            decltype(&cugeo_geometry_cuda_point_region_knn_bound_cursor_release)>
                cursor(raw, cugeo_geometry_cuda_point_region_knn_bound_cursor_release);
            cugeo_geometry_cuda_result *output = nullptr;
            stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            observe(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(raw, chosen.size(), &output, &stats, &d), stats,
                    "bound-selected-next");
            cugeo::geometry::cuda::result result(output);
            std::vector<uint64_t> ids(chosen.size());
            std::vector<double> values(chosen.size());
            expect(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(output, ids.data(), values.data(),
                                                                 ids.size(), &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                       ids == chosen,
                   "selected certificate windows keep every original row occurrence");
            for (size_t i = 0; i < ids.size(); ++i) {
                expect(!std::isnan(values[i]) && values[i] <= 0,
                       "selected lower certificate against exact boundary distance");
                if (rows[ids[i]].state != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                    expect(values[i] == -INFINITY, "selected inactive queries retain unproved certificate");
            }
        }
        allocator.budget=UINT64_MAX;
    }
}
void public_prepared_shapes(Fixture &f, const Row &polygon, const Row &point,uint64_t first=0,
                            cugeo::geometry::cuda::test::HostAllocator* allocator=nullptr) {
    auto empty_point =
        row({1, 0, point.tree.srid, {{{bits(NAN), bits(NAN)}}}, {}}, CUGEO_GEOMETRY_CUDA_EMPTY, 0, {{Path{}, CUGEO_GEOMETRY_CUDA_EMPTY}});
    std::vector<Row> point_rows(first ? 65537 : 3);
    point_rows[first]=point;
    point_rows[first+2]=empty_point;
    auto points=public_rows(f,point_rows),regions=public_rows(f,{polygon});
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<int64_t> keys{7, 8, 9};
    std::vector<uint8_t> key_valid{1, 1, 1};
    auto key = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
    key.values = keys.data();
    key.validity = key_valid.data();
    key.rows = 1;
    key.version_hi = 17;
    cugeo_geometry_cuda_index *raw = nullptr;
    expect(cugeo_geometry_cuda_index_prepare(f.handle.get(), regions.get(), &key, &raw, nullptr, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "public WKB index");
    cugeo::geometry::cuda::index index(raw);
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    expect(cugeo_geometry_cuda_index_get_info(raw, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "index identity");
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_offset=first;
    request.left_count = 3;
    request.expected_region_identity = info.region_identity;
    request.expected_key_version_hi = key.version_hi;
    auto result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_execute_prepared(f.handle.get(), points.get(), raw, &request, out, stats, diagnostic);
    });
    int64_t out_key = 0, count = -1;
    uint8_t valid = 0;
    expect(cugeo_geometry_cuda_result_copy_counts_host(result.get(), &out_key, &valid, &count, 1, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               out_key == 7 && valid && count == 1,
           "prepared boundary Point count");
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    cugeo_geometry_cuda_pair_cursor *pair = nullptr;
    expect(cugeo_geometry_cuda_pair_cursor_create(f.handle.get(), points.get(), raw, &request, &pair, nullptr, &d) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "prepared cursor context producer");
    std::unique_ptr<cugeo_geometry_cuda_pair_cursor, decltype(&cugeo_geometry_cuda_pair_cursor_release)> cursor(
        pair, cugeo_geometry_cuda_pair_cursor_release);
    std::vector<std::pair<uint64_t, uint64_t>> bag;
    auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>();
    do {
        result = public_result([&](auto out, auto stats, auto diagnostic) {
            return cugeo_geometry_cuda_pair_cursor_next(pair, 3, out, stats, diagnostic);
        });
        auto page = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
        expect(cugeo_geometry_cuda_result_get_info(result.get(), &page, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "prepared page extent");
        std::vector<uint64_t> l(page.length), r(page.length);
        expect(cugeo_geometry_cuda_result_copy_pairs_host(result.get(), l.data(), r.data(), page.length, &d) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS,
               "prepared row payloads");
        for (size_t i = 0; i < l.size(); ++i)
            bag.emplace_back(l[i], r[i]);
        expect(cugeo_geometry_cuda_pair_cursor_get_info(pair, &cursor_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "prepared cursor phase");
    } while (cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    expect(bag == std::vector<std::pair<uint64_t, uint64_t>>({{first, 0}}), "independent prepared pair identity");
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    auto classify = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
    classify.spatial = request;
    classify.expected_point_identity = identity(point.tree.srid);
    auto telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_classify_prepared_point_regions_device(f.handle.get(), points.get(), raw, &classify, out,
                                                            &telemetry, stats, diagnostic);
    });
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    expect(cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
               result.get(), static_cast<CUstream>(f.c->stream), &view, lease.out(), &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "classification rows lease");
    expect(read(f, view.match_counts, 3) == std::vector<uint32_t>({1, 0, 0}) &&
               read(f, view.first_regions, 3) == std::vector<uint64_t>({0, UINT64_MAX, UINT64_MAX}),
           "classification full NULL/EMPTY row results");
    expect(lease.release(&d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "classification completion");
    auto accumulator = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    accumulator.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    accumulator.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto reduce = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    device_owner(f, reduce);
    reduce.spatial = request;
    reduce.expected_point_identity = classify.expected_point_identity;
    reduce.accumulators = &accumulator;
    reduce.accumulator_count = 1;
    reduce.accumulators_bytes = sizeof(accumulator);
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_reduce_prepared_point_regions_device(f.handle.get(), points.get(), raw, &reduce, out,
                                                          &telemetry, stats, diagnostic);
    });
    uint64_t region = UINT64_MAX, n = 0;
    expect(cugeo_geometry_cuda_result_copy_point_region_reductions_host(result.get(), &region, &count, &n, &valid, 1, 1,
                                                          &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               region == 0 && count == 1 && n == 1 && valid,
           "independent COUNT_VALID occurrence");
    if (first) {
        std::vector<int64_t> payload(point_rows.size());
        std::vector<uint8_t> bytes(point_rows.size());
        constexpr uint64_t bit_offset = 5;
        std::vector<uint8_t> bitmap((bit_offset + point_rows.size() + 7) / 8);
        payload[first] = 41;
        bytes[first] = 1;
        bitmap[(bit_offset + first) / 8] |= uint8_t(1u << ((bit_offset + first) % 8));
        auto values = device_values(f, payload), byte_valid = device_values(f, bytes),
             bit_valid = device_values(f, bitmap);
        std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 4> accumulators;
        accumulators.fill(accumulator);
        accumulators[0].kind = accumulators[2].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
        for (auto i : {0, 2}) {
            accumulators[i].values = static_cast<int64_t*>(values->address);
            accumulators[i].values_bytes = payload.size() * sizeof(int64_t);
        }
        for (auto i : {1, 2}) {
            accumulators[i].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
            accumulators[i].validity = static_cast<uint8_t*>(byte_valid->address);
            accumulators[i].validity_bytes = bytes.size();
        }
        accumulators[3].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        accumulators[3].validity = static_cast<uint8_t*>(bit_valid->address);
        accumulators[3].validity_bytes = bitmap.size();
        accumulators[3].validity_bit_offset = bit_offset;
        auto payload_reduce = reduce;
        payload_reduce.accumulators = accumulators.data();
        payload_reduce.accumulator_count = accumulators.size();
        payload_reduce.accumulators_bytes = sizeof(accumulators);
        for (bool full : {false, true}) {
            payload_reduce.spatial.left_offset = full ? 0 : first;
            payload_reduce.spatial.left_count = full ? point_rows.size() : 3;
            result = public_result([&](auto out, auto stats, auto diag) {
                return cugeo_geometry_cuda_reduce_prepared_point_regions_device(f.handle.get(), points.get(), raw,
                                                                  &payload_reduce, out, &telemetry,
                                                                  stats, diag);
            });
            std::vector<int64_t> sums(accumulators.size());
            std::vector<uint64_t> counts(accumulators.size());
            std::vector<uint8_t> validity(accumulators.size());
            expect(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                       result.get(), &region, sums.data(), counts.data(), validity.data(),
                       accumulators.size(), 1, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS && region == 0 &&
                       sums == std::vector<int64_t>({41, 1, 41, 1}) &&
                       counts == std::vector<uint64_t>({1, 1, 1, 1}) &&
                       validity == std::vector<uint8_t>({1, 1, 1, 1}),
                   full ? "full sparse reduction preserves source-aligned values and validity"
                        : "shifted sparse reduction preserves source-aligned values and validity");
            for (auto i : {1, 3}) {
                auto short_span = accumulators[i];
                --short_span.validity_bytes;
                auto rejected = payload_reduce;
                rejected.accumulators = &short_span;
                rejected.accumulator_count = 1;
                rejected.accumulators_bytes = sizeof(short_span);
                cugeo_geometry_cuda_result* failed = nullptr;
                expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                           f.handle.get(), points.get(), raw, &rejected, &failed, &telemetry,
                           nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
                       i == 1 ? "undersized U8 validity refuses without publishing"
                              : "undersized Arrow validity refuses without publishing");
            }
        }
    }
    auto scalar=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    scalar.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    scalar.first_point=first;
    scalar.point_count=3;
    uint64_t scalar_count=UINT64_MAX;
    expect(cugeo_geometry_cuda_count_scalar_region_points(f.handle.get(),points.get(),regions.get(),&scalar,&scalar_count,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && scalar_count==1,
           "scalar predicate reads the original shifted sparse source window");
    auto selected_rows = device_values<uint64_t>(f, {0});
    auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    device_owner(f, selection);
    selection.count = 1;
    selection.rows = static_cast<uint64_t *>(selected_rows->address);
    selection.rows_bytes = 8;
    auto hidden = row({7, 0, polygon.tree.srid, {}, {polygon.tree}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, polygon.npoints);
    std::vector<Row> mixed_rows(first ? 65537 : 3);
    mixed_rows[0]=polygon;
    mixed_rows[1]=hidden;
    auto mixed=public_rows(f,mixed_rows);
    keys.resize(mixed_rows.size(),9); key_valid.resize(mixed_rows.size(),1);
    key.values=keys.data();
    key.validity=key_valid.data();
    auto mask = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_region_selection_create_device(f.handle.get(), mixed.get(), &selection, out, stats,
                                                    diagnostic);
    });
    key.rows = mixed_rows.size();
    cugeo_geometry_cuda_index *selected = nullptr;
    if (allocator) {
        allocator->budget=allocator->live.load()+23*mixed_rows.size();
        allocator->refuse_from=24*(mixed_rows.size()+1);
        allocator->before_refusal=[allocator] {
            const auto requests=allocator->requested();
            std::fprintf(stderr,"selected allocator request=%llu live=%llu budget=%llu refuse_from=%llu\n",
                static_cast<unsigned long long>(requests.back()),static_cast<unsigned long long>(allocator->live.load()),
                static_cast<unsigned long long>(allocator->budget.load()),static_cast<unsigned long long>(allocator->refuse_from.load()));
        };
    }
    const auto selected_status=cugeo_geometry_cuda_index_prepare_selected(f.handle.get(),mixed.get(),mask.get(),
                                                            &key,&selected,nullptr,nullptr,&d);
    if (allocator) {
        allocator->budget=UINT64_MAX;
        allocator->refuse_from=UINT64_MAX;
        allocator->before_refusal={};
    }
    if (selected_status!=CUGEO_GEOMETRY_CUDA_SUCCESS)
        std::fprintf(stderr,"selected Region status=%u diagnostic_status=%u diagnostic=%.*s source=%zu\n",
            selected_status,d.status,int(sizeof(d.message)),d.message,mixed_rows.size());
    expect(selected_status==CUGEO_GEOMETRY_CUDA_SUCCESS && selected,
           "selected sparse Region fits source-status and compact-output budget");
    cugeo::geometry::cuda::index selected_index(selected);
    key.rows = 0;
    cugeo_geometry_cuda_index *failed = nullptr;
    expect(cugeo_geometry_cuda_index_prepare(f.handle.get(), mixed.get(), &key, &failed, nullptr, &d) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !failed,
           "malformed keys precede unsupported collection materialization");
    expect(cugeo_geometry_cuda_index_get_info(selected, &info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "selected identity");
    auto query_rows=device_values<uint64_t>(f,{first});
    auto query_selection=selection;
    query_selection.rows=static_cast<uint64_t*>(query_rows->address);
    for (bool sparse : {false, true}) {
        auto nearest = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
        nearest.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
        nearest.query_count = nearest.k = 1;
        nearest.first_query=sparse ? 0 : first;
        nearest.expected_query_identity = identity(point.tree.srid);
        nearest.expected_region_identity = info.region_identity;
        cugeo_geometry_cuda_point_region_nearest_cursor *near = nullptr;
        auto status =
            sparse ? cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
                         f.handle.get(), points.get(), selected, &nearest, &query_selection, &near, nullptr, &d)
                   : cugeo_geometry_cuda_point_region_nearest_cursor_create(f.handle.get(), points.get(), selected,
                                                              &nearest, &near, nullptr, &d);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "nearest actual sparse/range demand");
        std::unique_ptr<cugeo_geometry_cuda_point_region_nearest_cursor,
                        decltype(&cugeo_geometry_cuda_point_region_nearest_cursor_release)>
            near_owner(near, cugeo_geometry_cuda_point_region_nearest_cursor_release);
        result = public_result([&](auto out, auto stats, auto diagnostic) {
            return cugeo_geometry_cuda_point_region_nearest_cursor_next(near, 1, out, stats, diagnostic);
        });
        uint64_t query = UINT64_MAX, target = UINT64_MAX;
        double distance = -1;
        expect(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(result.get(), &query, &target, &distance, 1,
                                                                 &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   query == first && target == 0 && distance == 0,
               "captured boundary nearest row and distance");
        auto bound = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
        bound.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
        bound.query_count = bound.k = 1;
        bound.first_query=sparse ? 0 : first;
        bound.aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN;
        bound.direction = CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER;
        bound.expected_query_identity = nearest.expected_query_identity;
        bound.expected_region_identity = nearest.expected_region_identity;
        cugeo_geometry_cuda_point_region_knn_bound_cursor *certificate = nullptr;
        status = sparse ? cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
                              f.handle.get(), points.get(), selected, &bound, &query_selection, &certificate,
                              nullptr, &d)
                        : cugeo_geometry_cuda_point_region_knn_bound_cursor_create(f.handle.get(), points.get(), selected,
                                                                     &bound, &certificate, nullptr, &d);
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
            std::fprintf(stderr,
                         "public KNN bound failure: mode=%s status=%u diagnostic_status=%u "
                         "diagnostic=%.*s certificate=%d\n",
                         sparse ? "selected" : "range", status, d.status,
                         int(sizeof(d.message)), d.message, certificate != nullptr);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "KNN actual sparse/range demand");
        std::unique_ptr<cugeo_geometry_cuda_point_region_knn_bound_cursor,
                        decltype(&cugeo_geometry_cuda_point_region_knn_bound_cursor_release)>
            bound_owner(certificate, cugeo_geometry_cuda_point_region_knn_bound_cursor_release);
        result = public_result([&](auto out, auto stats, auto diagnostic) {
            return cugeo_geometry_cuda_point_region_knn_bound_cursor_next(certificate, 1, out, stats, diagnostic);
        });
        uint64_t certificate_query = UINT64_MAX;
        double certificate_value = NAN;
        d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto copy_status = cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
            result.get(), &certificate_query, &certificate_value, 1, &d);
        // Missing bounds evidence permits -INFINITY for this single-target fixture
        // (contracts/point-region-knn-bound.md, "Admitted profile").
        const bool valid_certificate =
            copy_status == CUGEO_GEOMETRY_CUDA_SUCCESS && certificate_query == query &&
            !std::isnan(certificate_value) && certificate_value <= distance &&
            (std::isfinite(certificate_value) || (info.rows == 1 && certificate_value == -INFINITY));
        if (!valid_certificate) {
            std::fprintf(stderr,
                         "public KNN lower certificate failure: mode=%s copy_status=%u "
                         "diagnostic_status=%u diagnostic=%.*s",
                         sparse ? "selected" : "range", copy_status, d.status,
                         int(sizeof(d.message)), d.message);
            if (copy_status == CUGEO_GEOMETRY_CUDA_SUCCESS)
                std::fprintf(stderr, " query=%llu bound=%.17g bits=0x%016llx exact=%.17g\n",
                             static_cast<unsigned long long>(certificate_query), certificate_value,
                             static_cast<unsigned long long>(bits(certificate_value)), distance);
            else
                std::fprintf(stderr, " certificate_payload=unavailable\n");
        }
        expect(valid_certificate, "boundary box lower certificate");
    }
    auto member_rows = device_values<uint64_t>(f, {first, first, first+1, first+2}),
         offsets = device_values<uint64_t>(f, {0, 2, 3, 4});
    auto groups = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_grouped_point_rows_desc>();
    device_owner(f, groups);
    groups.member_count = 4;
    groups.point_rows = static_cast<uint64_t *>(member_rows->address);
    groups.point_rows_bytes = 32;
    groups.group_count = 3;
    groups.group_offsets = static_cast<uint64_t *>(offsets->address);
    groups.group_offsets_bytes = 32;
    groups.expected_point_identity = identity(point.tree.srid);
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(f.handle.get(), points.get(), &groups, out,
                                                             stats, diagnostic);
    });
    std::vector<double> areas(3);
    std::vector<uint8_t> validity(3);
    expect(cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(result.get(), areas.data(), validity.data(), 3,
                                                           &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               areas == std::vector<double>({0, 0, 0}) && validity == std::vector<uint8_t>({1, 0, 1}),
           "duplicate/NULL/EMPTY grouped hull model");
    result = public_result([&](auto out, auto stats, auto diagnostic) {
        return cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(f.handle.get(), points.get(), &groups, out,
                                                               stats, diagnostic);
    });
    std::vector<uint64_t> vertices(2);
    expect(cugeo_geometry_cuda_result_copy_selection_host(result.get(), vertices.data(), 2, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
               vertices == std::vector<uint64_t>({first, first+2}),
           "grouped strict hull vertex and EMPTY representative");
    for (auto radius : {std::optional<double>{}, std::optional<double>{NAN}, std::optional<double>{-1},
                        std::optional<double>{0}}) {
        auto grid_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_grid_request>();
        grid_request.first_row=first;
        grid_request.row_count = 3;
        grid_request.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
        grid_request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        grid_request.radius.count = 1;
        grid_request.radius.scalar_validity = radius.has_value();
        grid_request.radius.scalar_value = radius.value_or(-1);
        cugeo_geometry_cuda_point_grid *grid = nullptr;
        expect(cugeo_geometry_cuda_point_grid_prepare(f.handle.get(), points.get(), &grid_request, &grid, nullptr, &d) ==
                   CUGEO_GEOMETRY_CUDA_SUCCESS,
               "grid radius demand");
        std::unique_ptr<cugeo_geometry_cuda_point_grid, decltype(&cugeo_geometry_cuda_point_grid_release)> grid_owner(
            grid, cugeo_geometry_cuda_point_grid_release);
        auto grid_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_grid_info>();
        expect(cugeo_geometry_cuda_point_grid_get_info(grid, &grid_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   grid_info.nonnull_rows == 2,
               "api.h: grid nonnull_rows counts authoritative input including EMPTY, independent of radius");
        auto join = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_request>();
        join.first_row=first;
        join.row_count = 1;
        cugeo_geometry_cuda_point_dwithin_join_cursor *joined = nullptr;
        auto status = cugeo_geometry_cuda_point_dwithin_join_cursor_create(f.handle.get(), grid, points.get(), &join,
                                                             &joined, nullptr, &d);
        if (radius && *radius < 0) {
            expect(status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS && !joined,
                   "negative radius with authoritative present inputs");
            continue;
        }
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && joined, "grid join context producer");
        std::unique_ptr<cugeo_geometry_cuda_point_dwithin_join_cursor, decltype(&cugeo_geometry_cuda_point_dwithin_join_cursor_release)>
            join_owner(joined, cugeo_geometry_cuda_point_dwithin_join_cursor_release);
        std::vector<std::pair<uint64_t, uint64_t>> pairs;
        auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_cursor_info>();
        do {
            result = public_result([&](auto out, auto stats, auto diagnostic) {
                return cugeo_geometry_cuda_point_dwithin_join_cursor_next(joined, 3, out, stats, diagnostic);
            });
            auto page = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
            expect(cugeo_geometry_cuda_result_get_info(result.get(), &page, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS, "grid page info");
            std::vector<uint64_t> left(page.length), right(page.length);
            expect(cugeo_geometry_cuda_result_copy_pairs_host(result.get(), left.data(), right.data(), page.length, &d) ==
                       CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "grid page complete pairs");
            for (size_t i = 0; i < page.length; ++i)
                pairs.emplace_back(left[i], right[i]);
            expect(cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(joined, &cursor_info, &d) == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "grid cursor phase");
        } while (cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
        const std::vector<std::pair<uint64_t, uint64_t>> expected =
            radius && *radius == 0 ? std::vector<std::pair<uint64_t, uint64_t>>{{first, first}}
                                   : std::vector<std::pair<uint64_t, uint64_t>>{};
        expect(pairs == expected, "NULL/NaN radius emits none; zero radius emits the full self pair");
    }
}
void sparse_buffer_lineage(Fixture& f) {
    cc::Scope scope(f.c);
    const auto records=buffer_fixture::read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+"/tests/geometry/fixtures/buffer-oracle.tsv");
    expect(!records.empty(),"independent buffer corpus is nonempty");
    const auto& capture=records.front();
    const auto tree=*wire::decode(capture.at("input_wkb").c_str());
    const auto expected=buffer_fixture::parse_wkb_hex(capture.at("output_wkb"));
    expect(tree.family==1 && expected.family==3,"captured Point-to-Polygon buffer association");
    std::vector<Row> rows(4098);
    rows.front()=row({7,0,tree.srid,{}, {tree}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    rows.back()=row(tree,CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    auto input=pack(f,rows);
    auto geometry=public_fill(f,*input);
    std::vector<uint8_t> selected(rows.size(),0);
    selected.back()=1;
    auto mask=device_values(f,selected);
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    device_owner(f,request);
    request.identity=identity(tree.srid);
    request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
    request.distance=std::stod(capture.at("distance"));
    request.quadrant_segments=std::stoul(capture.at("quad_segs"));
    request.selected=static_cast<uint8_t*>(mask->address);
    request.selected_bytes=selected.size();
    cugeo_geometry_cuda_geometry* output=nullptr;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_geometry_derive_device(f.handle.get(),geometry.get(),&request,&output,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && output,
           "buffer preserves selected physical-part-to-original-row lineage");
    cugeo::geometry::cuda::geometry result(output);
    geometry.reset(); input.reset();
    auto storage=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    expect(cugeo_geometry_cuda_geometry_borrow_storage_device(output,request.producer_stream,&storage,lease.out(),&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
           "borrow independent sparse buffer output");
    const auto& value=storage.geometry;
    auto states=std::vector<uint8_t>(rows.size(),CUGEO_GEOMETRY_CUDA_NULL);
    states.back()=CUGEO_GEOMETRY_CUDA_NONEMPTY;
    expect(value.rows==rows.size() && read(f,value.states,rows.size())==states,"complete buffer original-row and NULL domain");
    const auto families=read(f,value.families,rows.size());
    expect(families.back()==expected.family && read(f,value.dimensions,rows.size())==std::vector<uint8_t>(rows.size(),CUGEO_GEOMETRY_CUDA_XY),
           "captured buffer family and XY axes");
    buffer_fixture::HostColumn oracle; oracle.add(expected);
    auto prefixes=std::vector<uint64_t>(rows.size()+1,0);
    prefixes.back()=expected.parts.size();
    expect(read(f,value.row_parts,rows.size()+1)==prefixes &&
        read(f,value.part_rings,value.parts+1)==oracle.part_rings &&
        read(f,value.ring_coordinates,value.rings+1)==oracle.ring_coordinates && value.vertices==std::stoull(capture.at("npoints")),
        "complete captured buffer member/sequence inventory at original last row");
    const auto coordinates=read(f,value.coordinates,value.vertices*4);
    buffer_fixture::Geometry actual;
    actual.family=families.back();
    for (size_t part=0;part<value.parts;++part) {
        buffer_fixture::Polygon polygon;
        for (auto ring=oracle.part_rings[part];ring<oracle.part_rings[part+1];++ring) {
            buffer_fixture::Ring line;
            for (auto i=oracle.ring_coordinates[ring];i<oracle.ring_coordinates[ring+1];++i)
                line.push_back({coordinates[4*i],coordinates[4*i+1]});
            polygon.push_back(std::move(line));
        }
        actual.parts.push_back(std::move(polygon));
    }
    const auto source=buffer_fixture::parse_wkb_hex(capture.at("input_wkb"));
    expect(!buffer_fixture::resolution_limited(source,request.distance) &&
               buffer_fixture::compare_polygons_within(buffer_fixture::polygons_of(expected),buffer_fixture::polygons_of(actual),
                   buffer_fixture::buffer_tolerance(source,request.distance),true).empty(),
           "full independent captured buffer rings within the BUFFER tolerance after source release");
    expect(lease.release(&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,"buffer output lease retires");
}
std::vector<Row> pinned();
void sparse_selection_budget() {
    const auto captured=pinned();
    const auto finite=std::find_if(captured.begin(),captured.end(),[](const Row& r) {
        return r.tree.family==1 && r.state==CUGEO_GEOMETRY_CUDA_NONEMPTY &&
            std::isfinite(number(r.tree.rings[0][0][0])) && std::isfinite(number(r.tree.rings[0][0][1]));
    });
    expect(finite!=captured.end(),"independent finite Point source");
    const auto empty=std::find_if(captured.begin(),captured.end(),[&](const Row& r) {
        return r.tree.family==1 && r.state==CUGEO_GEOMETRY_CUDA_EMPTY && r.tree.srid==finite->tree.srid;
    });
    const auto special=std::find_if(captured.begin(),captured.end(),[&](const Row& r) {
        return r.tree.family==1 && r.state==CUGEO_GEOMETRY_CUDA_NONEMPTY && r.tree.srid==finite->tree.srid &&
            (r.tree.axes || nan(r.tree.rings[0][0][0]) || nan(r.tree.rings[0][0][1]));
    });
    expect(empty!=captured.end() && special!=captured.end(),"captured EMPTY/axes/NaN input inventory");
    constexpr uint64_t extent=65537;
    std::vector<Row> rows(extent,*finite);
    rows[1]=Row{};
    rows[2]=*empty;
    rows.back()=*special;
    cugeo::geometry::cuda::test::HostAllocator allocator;
    auto callbacks=allocator.callbacks();
    auto options=sample_options();
    options.device_allocator=&callbacks;
    Fixture f(options);
    auto input=pack(f,rows);
    auto geometry=public_fill(f,*input);
    input.reset();
    std::vector<uint64_t> ids{extent-1,1,2,0,extent-1,17};
    auto map=device_values(f,ids);
    auto selection=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    device_owner(f,selection);
    selection.count=ids.size();
    selection.rows=static_cast<uint64_t*>(map->address);
    selection.rows_bytes=ids.size()*8;
    allocator.budget=allocator.live.load()+16*extent;
    allocator.refuse_from=32*extent;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto result=public_result([&](auto out,auto stats,auto diagnostic) {
        const auto status=cugeo_geometry_cuda_gather_point_coordinates_device(f.handle.get(),geometry.get(),&selection,out,stats,diagnostic);
        if (status!=CUGEO_GEOMETRY_CUDA_SUCCESS)
            std::fprintf(stderr,"sparse selection status=%u diagnostic_status=%u diagnostic=%.*s source=%llu selected=%zu\n",
                status,diagnostic->status,int(sizeof(diagnostic->message)),diagnostic->message,
                static_cast<unsigned long long>(extent),ids.size());
        return status;
    });
    std::vector<double> x(ids.size()),y(ids.size());
    std::vector<uint8_t> valid(ids.size());
    expect(cugeo_geometry_cuda_result_copy_point_coordinates_host(result.get(),x.data(),y.data(),valid.data(),ids.size(),&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
           "sparse budget result export");
    for (size_t i=0;i<ids.size();++i) {
        const auto& r=rows[ids[i]];
        expect(bool(valid[i])==(r.state==CUGEO_GEOMETRY_CUDA_NONEMPTY),"sparse source IDs preserve NULL/EMPTY validity");
        if (valid[i]) expect(bits(x[i])==r.tree.rings[0][0][0] && bits(y[i])==r.tree.rings[0][0][1],
                             "last-row/reordered/duplicate captured ordinate bits");
    }
    for (uint64_t invalid:{extent,UINT64_MAX}) {
        ids[0]=invalid;
        cc::upload(f.c,map->address,ids.data(),ids.size()*8);
        cugeo_geometry_cuda_result* failed=result.get();
        expect(cugeo_geometry_cuda_gather_point_coordinates_device(f.handle.get(),geometry.get(),&selection,&failed,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
               "sparse invalid ID retains typed failure and atomic publication");
    }
    ids[0]=extent-1;
    cc::upload(f.c,map->address,ids.data(),ids.size()*8);
    auto left_ids=device_values<uint64_t>(f,{17,1,2,17});
    auto right_ids=device_values<uint64_t>(f,{0,0,0,0});
    cc::Buffer distances(f.c,32),distance_validity(f.c,4);
    auto distance_request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    distance_request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    device_owner(f,distance_request);
    distance_request.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    distance_request.count=4;
    distance_request.left_rows=static_cast<uint64_t*>(left_ids->address);
    distance_request.right_rows=static_cast<uint64_t*>(right_ids->address);
    distance_request.left_rows_bytes=distance_request.right_rows_bytes=32;
    distance_request.values=distances.address;
    distance_request.values_bytes=32;
    distance_request.valid=static_cast<uint8_t*>(distance_validity.address);
    distance_request.valid_bytes=4;
    expect(cugeo_geometry_cuda_measure_distance_pairs_device(f.handle.get(),geometry.get(),geometry.get(),&distance_request,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
           "same-handle sparse distance operands");
    const auto measured=read(f,static_cast<double*>(distances.address),4);
    expect(read(f,static_cast<uint8_t*>(distance_validity.address),4)==std::vector<uint8_t>({1,0,0,1}) && measured[0]==0 && measured[3]==0,
           "sparse distance occurrence order and independently exact finite self distances");
    auto* left=static_cast<cc::Geometry*>(geometry.get()->state);
    auto* right=left;
    cugeo_geometry_cuda_stats stats{};
    cc::Operands operands(f.c,&stats);
    operands.pairs(left,right,ids.size(),static_cast<uint64_t*>(map->address),nullptr,
                   0,1,0,0,nullptr,static_cast<CUstream>(f.c->stream),false,true);
    expect(left==right && operands.used==1 && left->rows<=2*ids.size()+1 && left->vertices==left->rows,
           "same-handle independent union uses one physical compact normalized owner");
    expect(operands.extent(left)==extent && operands.mapping(left).keys,"source extent belongs to retained operation view");
    auto metric=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_filter_request>();
    metric.first_row=17;
    metric.row_count=1;
    cugeo_geometry_cuda_point_metric_cursor* cursor=nullptr;
    expect(cugeo_geometry_cuda_point_metric_cursor_create(f.handle.get(),geometry.get(),geometry.get(),&metric,&cursor,nullptr,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS,
           "sparse metric literal and source window");
    std::unique_ptr<cugeo_geometry_cuda_point_metric_cursor,decltype(&cugeo_geometry_cuda_point_metric_cursor_release)> retained(cursor,cugeo_geometry_cuda_point_metric_cursor_release);
    geometry.reset();
    result=public_result([&](auto out,auto stats,auto diagnostic) {
        return cugeo_geometry_cuda_point_metric_cursor_next(cursor,1,out,stats,diagnostic);
    });
    uint64_t original=UINT64_MAX;
    double distance=NAN;
    expect(cugeo_geometry_cuda_result_copy_point_metrics_host(result.get(),&original,&distance,1,&d)==CUGEO_GEOMETRY_CUDA_SUCCESS && original==17 && distance==0,
           "retained compact window publishes original ID and independent finite self distance");
    allocator.budget=UINT64_MAX;
    allocator.refuse_from=UINT64_MAX;
    std::vector<Row> unsupported(extent);
    unsupported.back()=row({7,0,finite->tree.srid,{}, {finite->tree}},CUGEO_GEOMETRY_CUDA_NONEMPTY,finite->npoints);
    auto collection=pack(f,unsupported);
    auto duplicate=device_values<uint64_t>(f,{extent-1,extent-1});
    auto carrier=public_fill(f,*collection);
    auto* source=static_cast<cc::Geometry*>(carrier.get()->state);
    cc::Operands rejected(f.c,&stats);
    try {
        rejected.rows(source,2,static_cast<uint64_t*>(duplicate->address),0,1,static_cast<CUstream>(f.c->stream));
        expect(false,"demanded collection must retain its typed capability error");
    } catch (const cc::Failure& failure) {
        expect(failure.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::string(failure.what())==
            "invalid WKB row 65536: unsupported geometry family GeometryCollection",
            "duplicate occurrences preserve original failure row and unique failing-source cardinality");
    }
}
void counts_before_allocation(Fixture& f,const std::vector<Row>& rows) {
    cc::Scope scope(f.c);
    auto input=pack(f,rows);
    cc::Layout l;
    const auto co=l.slot((rows.size()+1)*sizeof(cugeo_geometry_cuda_cpp_wkb_counts));
    const auto so=l.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata)),ro=l.slot(rows.size());
    cc::Buffer scratch(f.c,l.bytes);cugeo_geometry_cuda_stats stats{};
    {
        cc::Drain drain{f.c};
        auto* metadata=cc::at<cugeo_geometry_cuda_cpp_wkb_operand_metadata>(scratch,so);
        const uint64_t empty=0;cc::upload(f.c,&metadata->empty_parts,&empty,8);
        auto* status=&metadata->facts;
        cc::launched(cugeo_geometry_cuda_cpp_wkb_status_init(status,f.c->stream,&stats.kernel_launches),"count fact init");
        cc::launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(input->native().wkb->view,{},nullptr,srid_of(rows),true,
            cc::at<cugeo_geometry_cuda_cpp_wkb_counts>(scratch,co),nullptr,metadata,cc::at<uint8_t>(scratch,ro),
            f.c->stream,&stats.kernel_launches),"count fact pass");
        drain.retire();
    }
    const auto counts=read(f,cc::at<cugeo_geometry_cuda_cpp_wkb_counts>(scratch,co),rows.size());
    for (size_t i=0;i<rows.size();++i)
        expect(counts[i].vertices==uint64_t(rows[i].npoints),"authoritative Point facts precede output sizing");
}
void verify(Fixture& f,const std::vector<Row>& rows,const std::vector<uint8_t>& demand={}) {
    cc::Scope scope(f.c);
    auto input=pack(f,rows);uint32_t mask=0;bool xy=true;
    for (const auto& r:rows) if (r.state) {mask|=1u<<(r.tree.family-1);xy=xy && !r.tree.axes;}
    const bool region=(mask&~1u)!=0;
    // wkb_operand.hpp: an XY Point-only handle reads only its demand count.
    const uint64_t packets=region || !xy || !demand.empty() ? 1 : 0;
    auto expected=normalized(f,rows,region,demand);
    cc::Buffer selected(f.c,demand.size());cc::upload(f.c,selected.address,demand.data(),demand.size());
    cugeo_geometry_cuda_stats stats{};
    const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
    cugeo_geometry_cuda::geometry::OperandRows mapping;
    auto actual=cc::wkb_operand(f.c,input->native(),static_cast<uint8_t*>(selected.address),
        static_cast<CUstream>(f.c->stream),&stats,{},&mapping);
    const auto copied=cugeo::geometry::cuda::test_support::device_to_host_copies()-before;
    if (rows.size()<=2) std::cout<<"D2H copies="<<copied.copies<<" bytes="<<copied.bytes
        <<" rows="<<rows.size()<<" region="<<region<<'\n';
    if (copied.copies!=packets) std::cerr<<"read budget copies="<<copied.copies<<" bytes="<<copied.bytes
        <<" rows="<<rows.size()<<" region="<<region<<'\n';
    expect(copied.copies==packets,"one observed SDK D2H copy per operand batch, none for XY Points");
    expect(stats.scalar_reads==copied.copies && stats.d2h_bytes==copied.bytes,"stats match actual SDK copy submissions");
    if (demand.empty() || std::count(demand.begin(),demand.end(),1)+1>=rows.size())
        expect(!mapping.keys && actual->rows==rows.size(),"dense/full demand retains the native direct-storage path");
    const auto keys=mapping.keys ? read(f,mapping.keys,actual->rows) : std::vector<uint64_t>{};
    auto source_row=[&](size_t physical) { return keys.empty() ? uint64_t(physical) : keys[physical]>>1; };
    auto physical_row=[&](size_t original) {
        return keys.empty() ? original : size_t(std::lower_bound(keys.begin(),keys.end(),original*2)-keys.begin());
    };
    // wkb_operand.hpp fixes layout from the whole handle across demand batches.
    expect(actual->empty_parts==expected->empty_parts,"independent ringless member inventory before sizing");
    expect(actual->kind==(region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT),"stable whole-handle operand layout");
    expect(actual->identity.hi==identity().hi && actual->identity.lo==identity().lo &&
           actual->identity.assurance==identity().assurance && actual->identity.srid==srid_of(rows),"identity and assurance");
    uint32_t demanded_families=0;
    for (size_t i=0;i<rows.size();++i) if (rows[i].state && (demand.empty() || demand[i]))
        demanded_families|=1u<<(rows[i].tree.family-1);
    cugeo_geometry_cuda_geometry inspection(f.handle.get(),actual->kind,actual->rows);
    inspection.state=actual.get();
    auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status=cugeo_geometry_cuda_geometry_get_info(f.handle.get(),&inspection,&info,&diagnostic);
    inspection.state=nullptr;
    expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS,"materialized operand passes real SDK info validation");
    uint8_t fallback=region ? 3 : 1;
    if (region) for (uint8_t family=1;family<=6;++family) if (mask&(1u<<(family-1))) {
        fallback=family;break;
    }
    const auto published=demanded_families ? demanded_families : 1u<<(fallback-1);
    expect(info.family_mask==published,"family admission facts exclude undemanded rows");
    uint8_t null_family=1;
    while (!(published&(1u<<(null_family-1)))) ++null_family;
    // region_layout.h requires NULL families to belong to the published mask.
    if (region) {
        const auto families=read(f,actual->zones.families,actual->rows);
        for (size_t i=0;i<actual->rows;++i) {
            const auto source=source_row(i);
            const bool present=source<rows.size() && rows[source].state && (demand.empty() || demand[source]);
            expect(families[i]==(present ? rows[source].tree.family : null_family),"NULL family follows independent published-family model");
            expect((published&(1u<<(families[i]-1)))!=0,"row family belongs to SDK info mask");
        }
    }
    input.reset();
    const auto astate=region ? actual->zones.states : actual->points.states;
    const auto estate=region ? expected->zones.states : expected->points.states;
    const auto states=read(f,astate,actual->rows),expected_states=read(f,estate,rows.size());
    const auto adim=region ? actual->zones.dimensions : actual->points.dimensions;
    const auto edim=region ? expected->zones.dimensions : expected->points.dimensions;
    const auto dimensions=read(f,adim,actual->rows),expected_dimensions=read(f,edim,rows.size());
    for (size_t i=0;i<rows.size();++i) {
        const auto at=physical_row(i);
        const bool included=keys.empty() || (at<keys.size() && source_row(at)==i);
        expect((included ? states[at] : CUGEO_GEOMETRY_CUDA_NULL)==expected_states[i],"NULL/EMPTY/demand states after source release");
        expect((included ? dimensions[at] : CUGEO_GEOMETRY_CUDA_XY)==expected_dimensions[i],"per-row axes");
    }
    if (region) {
        expect(actual->parts==expected->parts && actual->rings==expected->rings &&
               actual->vertices==expected->vertices,"input-model member/vertex inventory");
        const auto parts=read(f,actual->zones.row_parts,actual->rows+1);
        const auto expected_parts=read(f,expected->zones.row_parts,rows.size()+1);
        for (size_t i=0;i<=rows.size();++i)
            expect(parts[physical_row(i)]==expected_parts[i],"row identity and missing-row insertion prefix");
        expect(read(f,actual->zones.part_rings,actual->parts+1)==read(f,expected->zones.part_rings,expected->parts+1),"EMPTY member identity");
        expect(read(f,actual->zones.ring_coordinates,actual->rings+1)==read(f,expected->zones.ring_coordinates,expected->rings+1),"sequence identity");
    }
    const auto ac=region ? actual->zones.coordinates : actual->points.coordinates;
    const auto ec=region ? expected->zones.coordinates : expected->points.coordinates;
    const auto av=read(f,reinterpret_cast<const uint64_t*>(ac),actual->vertices*4);
    const auto ev=read(f,reinterpret_cast<const uint64_t*>(ec),expected->vertices*4);
    if (region) expect(av==ev,"exact input ordinate bits, including sparse NONEMPTY NaN Points");
    else for (size_t i=0;i<rows.size();++i) {
        if (!rows[i].state || (!demand.empty() && !demand[i])) continue;
        const auto at=physical_row(i);
        expect(std::equal(av.begin()+4*at,av.begin()+4*at+4,ev.begin()+4*i),"exact present Point ordinate bits");
    }
    for (auto* geometry:{actual.get(),expected.get()}) {
        std::vector<uint8_t> nv,tv;
        const auto ns=measure<int32_t>(f,*geometry,CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS,nv);
        const auto ts=measure<uint8_t>(f,*geometry,CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE,tv);
        for (size_t i=0;i<geometry->rows;++i) {
            const auto source=geometry==actual.get() ? source_row(i) : i;
            const bool present=source<rows.size() && rows[source].state && (demand.empty() || demand[source]);
            expect(bool(nv[i])==present && bool(tv[i])==present,"measure validity follows demand");
            if (!present) continue;
            const auto& r=rows[source];
            expect(ns[i]==r.npoints,"independent NPoints fact");
            expect(ts[i]==(r.tree.family | (r.tree.axes<<3)),"independent type/axes fact");
        }
    }
    oracle_rows+=rows.size();
}
std::vector<Row> pinned() {
    std::vector<Row> rows;
    for (const auto& record:constructor_records) {
        if (!record.ewkb) continue;
        const auto tree=*wire::decode(record.ewkb);
        std::map<Path,uint8_t> facts;
        for (const auto& f:record.nodes) if (f.state>=0) facts[f.path]=f.state;
        for (const auto& f:record.components) if (f.state>=0) facts[f.path]=f.state;
        for (const auto& fact:record.nodes) {
            if (fact.family<1 || fact.family>6 || fact.state<0 || fact.npoints<0) continue;
            const auto* node=&tree;for (auto p:fact.path) node=&node->members.at(p-1);
            std::map<Path,uint8_t> local;
            for (const auto& [path,state]:facts) {
                if (path.size()<fact.path.size() || !std::equal(fact.path.begin(),fact.path.end(),path.begin())) continue;
                local[Path(path.begin()+fact.path.size(),path.end())]=state;
            }
            for (bool little:{false,true}) for (bool iso:{false,true}) for (bool with_srid:{false,true})
                rows.push_back(row(*node,fact.state,fact.npoints,local,little,iso,with_srid));
        }
    }
    expect(!rows.empty(),"pinned constructor selection is nonempty");return rows;
}
void plain_members(Fixture& f) {
    const wire::Tree point{1,0,4326,{{{bits(7),bits(9)}}},{}};
    const wire::Tree multi{4,0,4326,{}, {point}};
    for (bool little:{false,true}) for (bool iso:{false,true})
        verify(f,{row(multi,CUGEO_GEOMETRY_CUDA_NONEMPTY,1,{},little,iso,false),
                  row(point,CUGEO_GEOMETRY_CUDA_NONEMPTY,1,{},little,iso,false)});
}
void finite_families(Fixture& f) {
    cc::Scope scope(f.c);
    const wire::Tree p{1,0,0,{{{bits(2),bits(2)}}},{}};
    const wire::Tree line{2,0,0,{{{bits(0),bits(0)},{bits(3),bits(4)}}},{}};
    const wire::Tree polygon{3,0,0,{{{bits(0),bits(0)},{bits(4),bits(0)},
        {bits(4),bits(4)},{bits(0),bits(4)},{bits(0),bits(0)}}},{}};
    std::vector<Row> rows{row(p,CUGEO_GEOMETRY_CUDA_NONEMPTY,1),row(line,CUGEO_GEOMETRY_CUDA_NONEMPTY,2),row(polygon,CUGEO_GEOMETRY_CUDA_NONEMPTY,5)};
    for (const auto& leaf:{p,line,polygon}) {
        auto empty=leaf;
        if (leaf.family==1) empty.rings={{{bits(NAN),bits(NAN)}}};
        else if (leaf.family==2) empty.rings={{}};
        else empty.rings={};
        rows.push_back(row(empty,CUGEO_GEOMETRY_CUDA_EMPTY,0,{{{},CUGEO_GEOMETRY_CUDA_EMPTY}}));
        const auto family=leaf.family+3;
        wire::Tree multi{family,0,0,{}, {empty,leaf,empty}};
        const auto count=leaf.family==1 ? 1 : leaf.family==2 ? 2 : 5;
        rows.push_back(row(multi,CUGEO_GEOMETRY_CUDA_NONEMPTY,count,{{{1},CUGEO_GEOMETRY_CUDA_EMPTY},{{3},CUGEO_GEOMETRY_CUDA_EMPTY}}));
        rows.push_back(row({family,0,0,{}, {empty,empty}},CUGEO_GEOMETRY_CUDA_EMPTY,0,
            {{{1},CUGEO_GEOMETRY_CUDA_EMPTY},{{2},CUGEO_GEOMETRY_CUDA_EMPTY}}));
        rows.push_back(row({family,0,0,{},{}},CUGEO_GEOMETRY_CUDA_EMPTY,0));
    }
    const auto xy=rows;
    for (unsigned axes=1;axes<4;++axes) for (const auto& r:xy) {
        auto tree=r.tree;
        auto extend=[&](auto&& self,wire::Tree& t)->void {
            t.axes=axes;
            for (auto& ring:t.rings) for (auto& p:ring) {
                const bool empty=t.family==1 && nan(p[0]) && nan(p[1]);
                if (axes&1) p.push_back(bits(empty ? NAN : 7.0));
                if (axes&2) p.push_back(bits(empty ? NAN : -9.0));
            }
            for (auto& child:t.members) self(self,child);
        };
        extend(extend,tree);
        rows.push_back(row(tree,r.state,r.npoints,r.leaf_states,false,true));
    }
    std::vector<Row> plain;
    for (const auto& r:rows) for (bool little:{false,true}) for (bool iso:{false,true})
        plain.push_back(row(r.tree,r.state,r.npoints,r.leaf_states,little,iso,false));
    verify(f,plain);
    rows.push_back(Row{});verify(f,rows);
    std::vector<Row> batches;
    for (unsigned i=0;i<257;++i) batches.insert(batches.end(),rows.begin(),rows.end());
    operand_hardware::one_sm=true;
    verify(f,batches);
    std::vector<Row> points(4097,rows.front());verify(f,points);
    operand_hardware::one_sm=false;
    for (size_t i=0;i<rows.size();++i) {
        std::vector<uint8_t> demand(rows.size(),0);demand[i]=1;verify(f,rows,demand);
    }
    auto input=pack(f,rows);cugeo_geometry_cuda_stats stats{};
    auto actual=cc::wkb_operand(f.c,input->native(),nullptr,static_cast<CUstream>(f.c->stream),&stats);
    auto expected=normalized(f,rows,true,{});
    // Shoelace on these integral square vertices is an exact independent area
    // model; lines/Points and EMPTY members contribute zero.
    for (auto* g:{actual.get(),expected.get()}) {
        std::vector<uint8_t> valid;const auto areas=measure<double>(f,*g,CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA,valid);
        for (size_t i=0;i<rows.size();++i) {
            expect(bool(valid[i])==bool(rows[i].state),"area NULL validity");
            if (!valid[i]) continue;
            const auto family=rows[i].tree.family;
            const double want=rows[i].state==CUGEO_GEOMETRY_CUDA_NONEMPTY && (family==3 || family==6) ? 16.0 : 0.0;
            expect(areas[i]==want,"exact independent integral square area");
        }
    }
}
void guards(Fixture& f) {
    cc::Scope scope(f.c);
    auto nanpoint=row({1,0,0,{{{bits(NAN),bits(NAN)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1,{{{},CUGEO_GEOMETRY_CUDA_NONEMPTY}});
    auto line=row({2,0,0,{{{bits(0),bits(0)},{bits(3),bits(4)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,2);
    wire::Tree collection{7,0,0,{},{{1,0,0,{{{bits(1),bits(2)}}},{}}}};
    auto hidden=row(collection,CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    auto point=row({1,0,0,{{{bits(7),bits(9)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    auto empty_point=row({1,0,0,{{{bits(NAN),bits(NAN)}}},{}},CUGEO_GEOMETRY_CUDA_EMPTY,0,{{Path{},CUGEO_GEOMETRY_CUDA_EMPTY}});
    verify(f,{point,Row{},empty_point,nanpoint,point},{1,1,0,0,1});
    verify(f,{point,empty_point,nanpoint},{0,1,1});
    verify(f,{nanpoint,line},{1,0});verify(f,{nanpoint,line},{0,1});verify(f,{nanpoint,line},{0,0});
    verify(f,{nanpoint,hidden},{1,0});verify(f,{hidden},{0});
    auto empty_line=row({2,0,0,{{}},{}},CUGEO_GEOMETRY_CUDA_EMPTY,0);
    verify(f,{empty_line});verify(f,{empty_line},{0});
    std::vector<Row> selected_rows(257,line);
    selected_rows[1]=Row{};
    selected_rows.back()=empty_line;
    std::vector<uint8_t> demand(selected_rows.size(),0);
    verify(f,selected_rows,demand);
    demand[1]=demand.back()=1;
    verify(f,selected_rows,demand);
    std::fill(demand.begin(),demand.end(),1);
    verify(f,selected_rows,demand);
    demand[3]=0;
    verify(f,selected_rows,demand);
    verify(f,selected_rows);
    {
        // geometry-constructors.md: a sparse demand on XY Points decodes into
        // a demand-sized output; NULL rows, demanded or not, stay NULL.
        std::vector<Row> column(65536,point);
        for (size_t i=0;i<column.size();i+=7) column[i]=Row{};
        std::vector<uint8_t> sparse(column.size(),0);
        for (size_t i=3;i<column.size();i+=1024) sparse[i]=1;
        verify(f,column,sparse);
        auto source=pack(f,column);
        cc::Buffer mask(f.c,sparse.size());cc::upload(f.c,mask.address,sparse.data(),sparse.size());
        cugeo_geometry_cuda_stats stats{};cugeo_geometry_cuda::geometry::OperandRows mapping;
        auto some=cc::wkb_operand(f.c,source->native(),static_cast<uint8_t*>(mask.address),
            static_cast<CUstream>(f.c->stream),&stats,{},&mapping);
        const uint64_t demanded=std::count(sparse.begin(),sparse.end(),1);
        std::cout<<"sparse XY Point demand rows="<<column.size()<<" demanded="<<demanded
                 <<" output-rows="<<some->rows<<'\n';
        // Output storage is per row; one row beyond the demand is the absent-slot sentinel.
        expect(mapping.keys && mapping.count==some->rows && some->rows<=demanded+1,
               "sparse XY Point demand sizes its output by the demanded rows");
    }
    auto input=pack(f,{hidden});cugeo_geometry_cuda_stats stats{};
    try { cc::wkb_operand(f.c,input->native(),nullptr,static_cast<CUstream>(f.c->stream),&stats);
        expect(false,"demanded collection retains typed admission"); }
    catch(const cc::Failure& e) { expect(e.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"collection missing capability status"); }
    verify(f,{});verify(f,{Row{},Row{}});verify(f,{nanpoint,Row{},nanpoint});
}
void scan_failures(Fixture& f) {
    cc::Scope scope(f.c);
    wire::Tree polygon{3,0,0,{{{bits(0),bits(0)},{bits(4),bits(0)},
        {bits(4),bits(4)},{bits(2),bits(2)}}},{}};
    const auto unclosed=bytes(wire::encode(polygon,true,false,true));
    auto truncated=unclosed;truncated.pop_back();
    auto trailing=unclosed;trailing.push_back(0);
    auto mismatch=unclosed;mismatch[5]=1;
    auto overflow=unclosed;overflow[12]=0x80;
    auto short_ring=unclosed;short_ring[13]=3;
    const std::vector<std::pair<std::vector<uint8_t>,uint8_t>> cases{
        {unclosed,CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED},{truncated,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED},
        {trailing,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES},{mismatch,CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH},
        {overflow,CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW},{short_ring,CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS}};
    for (const auto& [payload,want]:cases) {
        cc::Layout l;const auto po=l.slot(payload.size()),of=l.slot(24),st=l.slot(2),
            co=l.slot(3*sizeof(cugeo_geometry_cuda_cpp_wkb_counts)),mo=l.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata)),rs=l.slot(2);
        uint64_t bytes=0;cc::launched(cugeo_geometry_cuda_cpp_wkb_failure_scratch(2,&bytes,f.c->stream),"failure sizing");
        const auto tmp=l.slot(bytes);cc::Buffer b(f.c,l.bytes);
        // A raw bridge fixture exercises defensive validation before allocation;
        // no invalid record is admitted through the public private authority.
        int64_t offsets[]={0,int64_t(payload.size()),int64_t(payload.size())};
        uint8_t states[]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL};const uint64_t empty=0;
        cugeo_geometry_cuda_cpp_wkb_view view{};view.rows=2;view.payload=cc::at<uint8_t>(b,po);view.payload_bytes=payload.size();
        view.offsets=cc::at<int64_t>(b,of);view.states=cc::at<uint8_t>(b,st);
        auto* metadata=cc::at<cugeo_geometry_cuda_cpp_wkb_operand_metadata>(b,mo);
        cc::Drain drain{f.c};
        cc::upload(f.c,const_cast<uint8_t*>(view.payload),payload.data(),payload.size());
        cc::upload(f.c,const_cast<int64_t*>(view.offsets),offsets,sizeof(offsets));
        cc::upload(f.c,const_cast<uint8_t*>(view.states),states,sizeof(states));
        cc::upload(f.c,&metadata->empty_parts,&empty,8);
        cc::launched(cugeo_geometry_cuda_cpp_wkb_status_init(&metadata->facts,f.c->stream,nullptr),"failure facts init");
        cc::launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(view,{},nullptr,0,true,cc::at<cugeo_geometry_cuda_cpp_wkb_counts>(b,co),
            nullptr,metadata,cc::at<uint8_t>(b,rs),f.c->stream,nullptr),"failure scan");
        cc::launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(view.payload,view.offsets,8,cc::at<uint8_t>(b,rs),2,
            &metadata->failure,cc::at<uint8_t>(b,tmp),bytes,f.c->stream,nullptr),"failure summary");
        drain.retire();const auto observed=read(f,metadata,1).front();
        expect(observed.failure.failed_rows==1 && observed.failure.first_row==0 &&
               observed.failure.first_status==want,"private scan closes full failure and within-row precedence before sizing");
        expect(observed.empty_parts==0,"failed polygon creates no empty members");
        drain.retired=false;
        auto* total=cc::at<cugeo_geometry_cuda_cpp_wkb_counts>(b,co);
        cc::launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(view,{},nullptr,0,true,nullptr,total,metadata,
            cc::at<uint8_t>(b,rs),f.c->stream,nullptr),"totals failure scan");
        cc::launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(view.payload,view.offsets,8,cc::at<uint8_t>(b,rs),2,
            &metadata->failure,cc::at<uint8_t>(b,tmp),bytes,f.c->stream,nullptr),"totals failure summary");
        drain.retire();
        const auto aggregated=read(f,metadata,1).front().failure;
        expect(aggregated.failed_rows==1 && aggregated.first_row==0 && aggregated.first_status==want &&
            aggregated.first_family==0,"totals preserve complete original-source failures");
        offsets[2]+=1;cc::upload(f.c,const_cast<int64_t*>(view.offsets),offsets,sizeof(offsets));
        cc::launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(view,{},nullptr,0,true,cc::at<cugeo_geometry_cuda_cpp_wkb_counts>(b,co),
            nullptr,metadata,cc::at<uint8_t>(b,rs),f.c->stream,nullptr),"NULL offset validation");
        expect(read(f,cc::at<uint8_t>(b,rs),2)[1]==CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS,"NULL bounds checked before demand/state guard");
        cc::launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(view.payload,view.offsets,8,cc::at<uint8_t>(b,rs),2,
            &metadata->failure,cc::at<uint8_t>(b,tmp),bytes,f.c->stream,nullptr),"multi-failure summary");
        const auto first=read(f,metadata,1).front().failure;
        expect(first.failed_rows==2 && first.first_row==0 && first.first_status==want,"full failure packet preserves lowest-row precedence");
    }
}
void allocator_binding() {
    cugeo::geometry::cuda::test::HostAllocator foreign;
    auto callbacks = foreign.callbacks();
    auto options = sample_options();
    options.device_allocator = &callbacks;
    {
        Fixture owner;
        Fixture ambient(options);
        const auto baseline = foreign.live.load();
        {
            const std::vector<uint64_t> input{0, 17, 29, UINT64_MAX};
            cc::Buffer page(owner.c, input.size() * sizeof(uint64_t));
            expect(page.page != nullptr, "fresh shared-page allocation reached");
            // api.h's cugeo_geometry_cuda_device_allocator contract binds allocations to their context.
            expect(foreign.live.load() == baseline, "owner page does not charge ambient allocator");
            cc::Scope scope(owner.c);
            cc::Drain drain{owner.c};
            cc::upload(owner.c, page.address, input.data(), input.size() * sizeof(uint64_t));
            expect(read(owner, static_cast<const uint64_t*>(page.address), input.size()) == input,
                   "owner stream reads complete shared-page payload");
            drain.retire();
        }
        expect(foreign.live.load() == baseline, "owner page retirement preserves ambient accounting");
    }
    expect(foreign.live.load() == 0 && foreign.outstanding() == 0 && foreign.releases.load() == 1,
           "ambient allocator lifetime remains independent");
}
void lifetime() {
    cugeo::geometry::cuda::test::HostAllocator allocator;auto options=sample_options();auto callbacks=allocator.callbacks();options.device_allocator=&callbacks;
    {
        Fixture f(options);
        auto point=row({1,0,0,{{{bits(7),bits(9)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
        auto input=pack(f,{point});const auto baseline=allocator.live.load();
        cc::Buffer selected(f.c,1);uint8_t no=0;cc::upload(f.c,selected.address,&no,1);cc::synchronize(f.c);
        cudaStream_t producer{};cc::launched(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking),"producer create");
        uint8_t yes=1;cc::driver(cuMemHostRegister(&yes,1,0));
        cugeo_geometry_cuda_stats stats{};stats.runtime_baseline=f.c->residency();
        cc::AllocationPlan allocation(f.c,&stats);
        cugeo::geometry::cuda::test_support::StreamGate gate(producer);expect(gate.wait_entered(),"producer gate reached");
        cc::launched(cudaMemcpyAsync(selected.address,&yes,1,cudaMemcpyHostToDevice,producer),"late demand write");
        cugeo_geometry_cuda_test_fence_arm(0,nullptr);
        native_fence::producer_readback(f.c->stream,producer,&gate);
        auto actual=cc::wkb_operand(f.c,input->native(),static_cast<uint8_t*>(selected.address),producer,&stats);
        native_fence::producer_readback(nullptr,nullptr,nullptr);
        expect(!gate.expired(),"producer gate released without expiry");
        input.reset();std::vector<uint8_t> valid;
        auto counts=measure<int32_t>(f,*actual,CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS,valid);
        expect(valid[0] && counts[0]==1,"late demand write and independent result lifetime");actual.reset();
        cc::launched(cudaStreamDestroy(producer),"producer destroy");
        cc::driver(cuMemHostUnregister(&yes));
        expect(allocator.live.load()<=baseline,"completed output storage released");
        auto source=pack(f,{point});const auto before=allocator.live.load();allocator.refuse_from=1;
        try { cugeo_geometry_cuda_stats stats{};cc::wkb_operand(f.c,source->native(),nullptr,
                static_cast<CUstream>(f.c->stream),&stats);expect(false,"allocator capacity refusal"); }
        catch(const cc::Failure& e) { expect(e.status==CUGEO_GEOMETRY_CUDA_CAPACITY,"allocator refusal classification"); }
        allocator.refuse_from=UINT64_MAX;expect(allocator.live.load()==before,"failed allocation restores accounting");
        // The armed fault fails the operand's readback; an XY Point operand has none.
        const auto xyz=row({1,CUGEO_GEOMETRY_CUDA_XYZ,0,{{{bits(7),bits(9),bits(1)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
        for (bool region:{false,true}) {
            source=pack(f,{region ? row({2,0,0,{{{bits(0),bits(0)},{bits(3),bits(4)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,2) : xyz});
            const auto retained=allocator.live.load();
            cugeo_geometry_cuda_test_fence_arm(region ? 6 : 1,f.c->stream);
            auto failed=std::async(std::launch::async,[&] {
                cc::Scope scope(f.c);cugeo_geometry_cuda_stats stats{};
                try { auto output=cc::wkb_operand(f.c,source->native(),nullptr,
                        static_cast<CUstream>(f.c->stream),&stats);return cugeo_geometry_cuda_status(CUGEO_GEOMETRY_CUDA_SUCCESS); }
                catch(const cc::Failure& e) { return e.status; }
            });
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while ((!cugeo_geometry_cuda_test_fence_info(native_fence::retiring) || !cugeo_geometry_cuda_test_fence_info(1)) &&
                   std::chrono::steady_clock::now()<until) std::this_thread::yield();
            const bool retiring=cugeo_geometry_cuda_test_fence_info(native_fence::retiring) && cugeo_geometry_cuda_test_fence_info(1);
            const bool early=cugeo_geometry_cuda_test_fence_info(3);
            cugeo_geometry_cuda_test_fence_release();const auto status=failed.get();cugeo_geometry_cuda_test_fence_arm(0,nullptr);
            expect(retiring && !early,"failed operand completion retires queued work before free");
            expect(status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && allocator.live==retained,"failed copy publishes no output or leak");
        }

    }
    expect(allocator.live==0 && allocator.outstanding()==0 && allocator.releases==1,"allocator final lifetime");
}
}
void scalar_window_family(bool emit_mask) {
    auto options=sample_options();options.point_tile=1;
    Fixture f(options);
    const auto point=row({1,0,0,{{{bits(0.5),bits(0.5)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    const auto other=row({1,0,0,{{{bits(9),bits(9)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
    const auto line=row({2,0,0,{{{bits(0),bits(0)},{bits(1),bits(0)},
                               {bits(1),bits(1)},{bits(0),bits(1)},{bits(0),bits(0)}}},{}},
                        CUGEO_GEOMETRY_CUDA_NONEMPTY,5);
    auto regions=public_rows(f,{other,line});
    for (const bool null_first:{false,true}) {
        auto points=public_rows(f,null_first ? std::vector<Row>{Row{},point}
                                            : std::vector<Row>{point,Row{}});
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
        request.region_row=1;request.point_count=2;
        auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto order=null_first ? "NULL first" : "Point first";
        if (emit_mask) {
            cugeo_geometry_cuda_result* raw=nullptr;
            const auto status=cugeo_geometry_cuda_evaluate_scalar_region_points(
                f.handle.get(),points.get(),regions.get(),&request,&raw,nullptr,&diagnostic);
            cugeo::geometry::cuda::result result(raw);
            std::cout<<"scalar mask "<<order<<" status="<<status<<'\n';
            expect(status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && diagnostic.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !result,
                   std::string("scalar mask refuses a demanded LineString Region: ")+order);
        } else {
            uint64_t count=99;
            const auto status=cugeo_geometry_cuda_count_scalar_region_points(
                f.handle.get(),points.get(),regions.get(),&request,&count,nullptr,&diagnostic);
            std::cout<<"scalar count "<<order<<" status="<<status<<" count="<<count<<'\n';
            expect(status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && diagnostic.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && count==0,
                   std::string("scalar count refuses a demanded LineString Region: ")+order);
        }
    }
}
void selected_window_reload() {
    Fixture f;
    std::ifstream input(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+
                        "/tests/geometry/fixtures/point-windows.tsv");
    std::vector<Row> points;
    for (unsigned i=0;i<2;++i) {
        std::string line,hex;unsigned ordinal=0,state=0;
        expect(bool(std::getline(input,line)),"selected-window reference Point row exists");
        std::istringstream fields(line);
        expect(bool(fields>>ordinal>>hex>>state) && ordinal==i && state==CUGEO_GEOMETRY_CUDA_NONEMPTY,
               "selected-window reference Point row is present");
        const auto tree=*wire::decode(hex.c_str());
        expect(tree.family==1 && tree.axes==CUGEO_GEOMETRY_CUDA_XY,"selected-window reference is an XY Point");
        points.push_back(row(tree,CUGEO_GEOMETRY_CUDA_NONEMPTY,1));
    }
    expect(points[0].tree.rings.front().front()!=points[1].tree.rings.front().front(),
           "selected-window reference Points have different coordinates");
    auto source=public_rows(f,points);
    auto selection=device_values<uint64_t>(f,{0});
    cugeo_geometry_cuda_stats stats{};
    cc::PointWindows windows(f.c,&stats,static_cast<cc::Geometry*>(source.get()->state));
    for (const uint64_t selected:{uint64_t{0},uint64_t{1}}) {
        cc::upload(f.c,selection->address,&selected,sizeof(selected));
        windows.load(0,1,static_cast<const uint64_t*>(selection->address));
        auto mapping=windows.view.operand_rows;
        const auto keys=mapping.keys ? read(f,mapping.keys,mapping.count) : std::vector<uint64_t>{};
        if (mapping.keys) mapping.keys=keys.data();
        const auto slot=mapping.slot(selected);
        expect(read(f,windows.view.states+slot,1).front()==CUGEO_GEOMETRY_CUDA_NONEMPTY &&
               read(f,windows.view.dimensions+slot,1).front()==CUGEO_GEOMETRY_CUDA_XY,
               "changed selection exposes the current nonempty XY Point");
        const auto actual=read(f,reinterpret_cast<const uint64_t*>(windows.view.coordinates)+4*slot,2);
        const auto& expected=points[selected].tree.rings.front().front();
        expect(std::equal(actual.begin(),actual.end(),expected.begin()),
               "changed selection preserves the reference Point ordinate bits");
    }
}
void window_room_failures() {
    Fixture f;cc::Geometry source;source.kind=CUGEO_GEOMETRY_CUDA_POINT;
    cugeo_geometry_cuda_stats stats{};cc::PointWindows windows(f.c,&stats,&source);
    const auto owned=f.c->owned;
    uint64_t bytes=UINT64_MAX;
    f.c->owned=f.c->options.owned_device_bytes+1;
    const auto status=cc::PointWindows::room(&windows,&bytes);
    f.c->owned=owned;
    expect(status==CUGEO_GEOMETRY_CUDA_CAPACITY && windows.diagnostic.status==CUGEO_GEOMETRY_CUDA_CAPACITY &&
           bytes==UINT64_MAX,"window budget exhaustion keeps its resource refusal");
    const auto* previous=f.c->free_memory_sources;
    auto sources=*previous;
    static CUresult error=CUDA_SUCCESS;
    sources.mem_get_info=[](size_t*,size_t*) { return error; };
    for (const auto code:{CUDA_ERROR_OUT_OF_MEMORY,CUDA_ERROR_INVALID_CONTEXT}) {
        error=code;f.c->free_memory_sources=&sources;f.c->forget_residency();
        const auto result=cc::PointWindows::room(&windows,&bytes);
        f.c->free_memory_sources=previous;f.c->forget_residency();
        const auto expected=code==CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        expect(result==expected && windows.diagnostic.status==expected && bytes==UINT64_MAX,
               "window driver failure preserves its code and publishes no capacity");
    }
}
int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string(argv[1])=="--scalar-window-family") {
            const std::string mode=argv[2];
            expect(mode=="count" || mode=="mask","known scalar-window family mode");
            scalar_window_family(mode=="mask");return 0;
        }
        if (argc==2 && std::string(argv[1])=="--selected-window-reload") {
            selected_window_reload();return 0;
        }
        if (argc==2 && std::string(argv[1])=="--window-room") {
            window_room_failures();return 0;
        }
        namespace support = cugeo::geometry::cuda::test_support;
        support::sdk_image_anchor=reinterpret_cast<const void*>(&cc::wkb_operand);
        expect(support::called_from_sdk(reinterpret_cast<const void*>(&cugeo_geometry_cuda_rt_runtime_copy)),"recorder anchor is the actual SDK runtime image");
        expect(::dlsym(RTLD_DEFAULT,"cudaMemcpyAsync")==reinterpret_cast<void*>(static_cast<cudaError_t(*)(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t)>(&cudaMemcpyAsync)) &&
               ::dlsym(RTLD_DEFAULT,"cudaMemcpy2DAsync")==reinterpret_cast<void*>(&cudaMemcpy2DAsync) &&
               ::dlsym(RTLD_DEFAULT,"cuMemcpyDtoHAsync_v2")==reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2),"real-image recorder symbols bind first");
        if (argc == 3 && std::string(argv[1]) == "--cursor-transfers") {
            const std::string kind = argv[2];
            expect(kind == "metric" || kind == "pair" || kind == "join", "known cursor transfer control");
            Fixture f;
            auto polygon = public_area_shapes(f);
            auto point =
                row({1, 0, polygon.tree.srid, {{polygon.tree.rings.front().front()}}, {}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
            public_cursor_transfers(point, kind);
            return 0;
        }
        if (argc==3 && std::string(argv[1])=="--cursor-memory") {
            support::sdk_image_anchor=reinterpret_cast<const void*>(&cugeo_geometry_cuda_context_create);
            const std::string kind=argv[2];
            expect(kind == "prepared" || kind == "metric" || kind == "pair" || kind == "join" ||
                       kind == "nearest" || kind == "bound",
                   "known cursor memory control");
            Fixture f;
            auto polygon=public_area_shapes(f);
            auto point=row({1,0,polygon.tree.srid,{{polygon.tree.rings.front().front()}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1);
            if (kind == "nearest")
                public_nearest_admission(f, polygon, point);
            public_cursor_windows(polygon,point,kind);
            expect(support::stream_waits!=0,"SDK stream wait recorder reached real traversal");
            return 0;
        }
        if (argc==2) {
            if (std::string(argv[1]) == "--public") {
                constexpr size_t tail_rows = 4097;
                auto options = sample_options();
                options.output_rows = 2 * tail_rows;
                Fixture f(options);
                struct HardwareScope {
                    bool previous = operand_hardware::one_sm;
                    HardwareScope() {
                        operand_hardware::one_sm = true;
                    }
                    ~HardwareScope() {
                        operand_hardware::one_sm = previous;
                    }
                } hardware;
                std::map<int32_t, std::vector<Row>> groups;
                for (const auto &r : pinned())
                    groups[r.tree.srid].push_back(r);
                for (const auto &entry : groups) {
                    public_access(f, entry.second);
                    std::vector<Row> points;
                    for (const auto &r : entry.second)
                        if (r.tree.family == 1)
                            points.push_back(r);
                    public_access(f, points);
                    const auto finite = std::find_if(points.begin(), points.end(), [](const Row &r) {
                        if (r.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || r.tree.axes != 0)
                            return false;
                        const auto &p = r.tree.rings[0][0];
                        return std::isfinite(number(p[0])) && std::isfinite(number(p[1]));
                    });
                    if (finite != points.end()) {
                        public_guarded_derive(f, *finite);
                        public_guarded_derive(f, *finite,4097);
                    }
                    if (!points.empty())
                        public_access(f, std::vector<Row>(tail_rows, points.front()));
                }
                auto polygon = public_area_shapes(f);
                public_area_shapes(f,true);
                auto point = row({1, 0, polygon.tree.srid, {{polygon.tree.rings.front().front()}}, {}},
                                 CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
                public_sparse_identity(f,polygon,point);
                public_null_regions(f,polygon,point);
                public_compact_strict_null(f,polygon,point);
                public_pair_shapes(f, polygon, point);
                auto tiled_options=options;
                tiled_options.point_tile=2;
                Fixture tiled(tiled_options);
                public_pair_shapes(tiled,polygon,point,true);
                public_prepared_shapes(f, polygon, point);
                public_nearest_admission(f, polygon, point);
                public_cursor_windows(polygon,point);
                public_cursor_transfers(point);
                cugeo::geometry::cuda::test::HostAllocator selected_allocator;
                auto selected_callbacks=selected_allocator.callbacks();
                auto sparse_options=options;
                sparse_options.output_rows=65537;
                sparse_options.device_allocator=&selected_callbacks;
                Fixture sparse(sparse_options);
                public_prepared_shapes(sparse,polygon,point,4097,&selected_allocator);
                sparse_buffer_lineage(f);
                sparse_selection_budget();
                public_access(f, {});
                public_access(f, {Row{}, Row{}});
                std::cout << "PASS public operand rows=" << oracle_rows << " assertions=" << assertions
                          << '\n';
                return 0;
            }
            Fixture f;
            const bool region=std::string(argv[1])=="--read-region";
            expect(region || std::string(argv[1])=="--read-point","recognized budget selection");
            if (region) verify(f,{row({2,0,0,{{{bits(0),bits(0)},{bits(3),bits(4)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,2)});
            else verify(f,{row({1,0,0,{{{bits(7),bits(9)}}},{}},CUGEO_GEOMETRY_CUDA_NONEMPTY,1)});
            std::cout<<"PASS read budget rows="<<oracle_rows<<" assertions="<<assertions<<'\n';return 0;
        }
        expect(argc==1,"recognized operand invocation");
        allocator_binding();
        Fixture f;verify(f,{Row{},Row{}});plain_members(f);auto rows=pinned();
        std::map<int32_t,std::vector<Row>> groups;
        for (const auto& r:rows) groups[r.tree.srid].push_back(r);
        uint32_t families=0;
        for (const auto& [srid,group]:groups) {
            std::vector<Row> points;
            for (const auto& r:group) {
                families|=1u<<(r.tree.family-1);
                if (r.tree.family==1) points.push_back(r);
            }
            counts_before_allocation(f,group);verify(f,points);verify(f,group);
        }
        std::cout<<"pinned admitted family mask="<<families<<'\n';
        finite_families(f);guards(f);scan_failures(f);lifetime();
        auto polygon = public_area_shapes(f);
        auto point =
            row({1, 0, polygon.tree.srid, {{polygon.tree.rings.front().front()}}, {}}, CUGEO_GEOMETRY_CUDA_NONEMPTY, 1);
        public_nearest_admission(f, polygon, point);
        std::cout<<"PASS private operand rows="<<oracle_rows<<" assertions="<<assertions<<'\n';return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL "<<e.what()<<'\n';return 1; }
}
