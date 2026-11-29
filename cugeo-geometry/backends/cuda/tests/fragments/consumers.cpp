// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../sdk/row_ordinal_index.hpp"
#include "../count_rows.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include "../../src/providers/reuse_count.hpp"
#include "../../src/fragments/telemetry_limits.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <map>
#include <set>
#include <thread>
#include <vector>
using namespace cugeo::geometry::cuda;
#define EXPECT(x) do { if (!(x)) throw std::runtime_error("line "+std::to_string(__LINE__)+": " #x); } while (0)
using Pair=std::pair<uint64_t,uint64_t>;
struct Fixture {
    sample_data sample;
    std::vector<double> coordinates;
    std::array<uint8_t,5> states{2,2,2,1,0},dimensions{},families{3,3,3,3,3},valid{1,1,0,1,1};
    std::array<uint64_t,6> row_parts{0,1,2,3,3,3};
    std::array<uint64_t,4> part_rings{0,1,2,3},ring_coordinates{0,5,10,15};
    std::array<int64_t,5> keys{7,7,0,9,9};
    cugeo_geometry_cuda_geometry_desc regions;
    Fixture() { sample_initialize(&sample); regions=sample.region_desc;
        coordinates.insert(coordinates.end(),sample.coordinates,sample.coordinates+20);
        coordinates.insert(coordinates.end(),sample.coordinates,sample.coordinates+40);
        regions.rows=5; regions.parts=regions.rings=3; regions.vertices=15;
        regions.coordinates=coordinates.data(); regions.coordinates_bytes=coordinates.size()*8;
        regions.states=states.data(); regions.states_bytes=5; regions.dimensions=dimensions.data(); regions.dimensions_bytes=5;
        regions.families=families.data(); regions.families_bytes=5; regions.row_parts=row_parts.data(); regions.row_parts_bytes=sizeof(row_parts);
        regions.part_rings=part_rings.data(); regions.part_rings_bytes=sizeof(part_rings); regions.ring_coordinates=ring_coordinates.data(); regions.ring_coordinates_bytes=sizeof(ring_coordinates);
    }
    cugeo_geometry_cuda_group_keys grouping() { auto k=descriptor<cugeo_geometry_cuda_group_keys>(); k.rows=5; k.values=keys.data(); k.validity=valid.data(); k.version_hi=34; k.version_lo=56; return k; }
    // Exact rectangle membership is independent of the production classifier and grouped results.
    bool hit(uint64_t p,uint64_t z,uint32_t op,uint32_t order) const {
        if (sample.point_states[p]!=2 || states[z]!=2) return false;
        const double low=z==2 ? 1 : 0,high=low+2,x=sample.points[4*p],y=sample.points[4*p+1];
        const bool covered=x>=low && x<=high && y>=low && y<=high;
        const bool interior=x>low && x<high && y>low && y<high;
        return op==1 ? covered : op==2 ? order==1 && interior : op==3 ? order==0 && interior : op==4 ? order==1 && covered : order==0 && covered;
    }
    std::vector<Pair> pairs(uint32_t op,uint32_t order,uint64_t begin,uint64_t count) const {
        std::vector<Pair> out;
        for (uint64_t l=begin;l<begin+count;++l) for (uint64_t r=0;r<(order ? 7 : 5);++r)
            if (hit(order ? r : l,order ? l : r,op,order)) out.emplace_back(l,r);
        return out;
    }
};
cugeo_geometry_cuda_prepared_request request(const cugeo::geometry::cuda::index& index,uint32_t op,uint32_t order,uint32_t consumer,uint64_t begin,uint64_t n) {
    const auto metadata=info(index); auto r=descriptor<cugeo_geometry_cuda_prepared_request>(); r.operation=op; r.operand_order=order; r.consumer=consumer;
    r.left_offset=begin; r.left_count=n; r.expected_region_identity=metadata.region_identity;
    r.expected_key_version_hi=metadata.key_version_hi; r.expected_key_version_lo=metadata.key_version_lo; return r;
}
std::vector<uint64_t> rows(const result& result) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto metadata=info(result); EXPECT(metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION);
    std::vector<uint64_t> out(metadata.length); check(cugeo_geometry_cuda_result_copy_selection_host(result.get(),out.data(),out.size(),&d),d); return out;
}
// Kind-tagged host copy of a prepared-consumer result (selection rows or
// grouped key/validity/count triples) for exact result comparison.
std::vector<int64_t> snapshot(const result& result) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); const auto metadata=info(result);
    std::vector<int64_t> out{int64_t(metadata.kind)};
    if (metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION) { for (const auto row:rows(result)) out.push_back(int64_t(row)); return out; }
    EXPECT(metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS);
    std::vector<int64_t> keys(metadata.length),counts(metadata.length); std::vector<uint8_t> valid(metadata.length);
    check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),keys.data(),valid.data(),counts.data(),metadata.length,&d),d);
    for (uint64_t i=0;i<metadata.length;++i) { out.push_back(valid[i]); out.push_back(valid[i] ? keys[i] : 0); out.push_back(counts[i]); }
    return out;
}
std::vector<Pair> pairs(const result& result) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); const auto metadata=info(result); EXPECT(metadata.kind==CUGEO_GEOMETRY_CUDA_RESULT_PAIRS);
    std::vector<uint64_t> left(metadata.length),right(metadata.length);
    check(cugeo_geometry_cuda_result_copy_pairs_host(result.get(),left.data(),right.data(),left.size(),&d),d);
    std::vector<Pair> out; for (size_t i=0;i<left.size();++i) out.emplace_back(left[i],right[i]); return out;
}
void functional() {
    Fixture fixture; auto options=sample_options(); options.point_tile=2; options.work_per_launch=2;
    auto c=create_context(options); auto p=upload(c,fixture.sample.point_desc),z=upload(c,fixture.regions);
    auto index=prepare(c,z,fixture.grouping()); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    auto reusable_index_info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index.get(),&reusable_index_info,&d),d);
    check(cugeo_geometry_cuda_index_get_info(index.get(),&reusable_index_info,&d),d);
    EXPECT(reusable_index_info.point_region_path.branch==CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES);
    auto reusable_stats=descriptor<cugeo_geometry_cuda_stats>();
    for (unsigned attempt=0;attempt<2;++attempt) {
        cugeo_geometry_cuda_result* raw=nullptr;
        const auto count_request=cugeo::geometry::cuda::test::count_rows_request(c,p,index);
        check(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),index.get(),&count_request,&raw,&reusable_stats,&d),d);
        result counted(raw); EXPECT(info(counted).length==2);
        EXPECT(reusable_stats.candidate_pairs==reusable_stats.refinement_pairs && reusable_stats.candidate_pairs>0);
        EXPECT(reusable_stats.edge_visits==0 && reusable_stats.edge_skips==0);
    }
    uint64_t reuse=UINT64_MAX-1;
    EXPECT(cugeo_geometry_cuda::cuda_cpp::increment_reuse_count(reuse) && reuse==UINT64_MAX);
    EXPECT(!cugeo_geometry_cuda::cuda_cpp::increment_reuse_count(reuse) && reuse==UINT64_MAX);
    EXPECT(cugeo_geometry_cuda::fragments::edge_telemetry_work_is_bounded(
        cugeo_geometry_cuda::fragments::maximum_edge_telemetry_work_per_launch));
    EXPECT(!cugeo_geometry_cuda::fragments::edge_telemetry_work_is_bounded(
        cugeo_geometry_cuda::fragments::maximum_edge_telemetry_work_per_launch+1));
    for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) for (bool sliced:{false,true}) {
        const uint64_t begin=sliced ? 1 : 0,count=(order ? 5 : 7)-(sliced ? 2 : 0);
        const auto expected=fixture.pairs(op,order,begin,count);
        for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
            auto r=request(index,op,order,consumer,begin,count); const auto actual=rows(execute_prepared(c,p,index,r));
            std::vector<uint64_t> reference;
            for (uint64_t left=begin;left<begin+count;++left) {
                const bool exists=std::any_of(expected.begin(),expected.end(),[&](Pair pair) { return pair.first==left; });
                if (exists==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS)) reference.push_back(left);
            }
            EXPECT(actual==reference);
        }
        auto r=request(index,op,order,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,begin,count); auto cursor=create_cursor(c,p,index,r);
        cugeo_geometry_cuda_result* rejected=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),0,&rejected,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected);
        EXPECT(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),options.output_rows+1,&rejected,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected);
        EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
        std::vector<Pair> actual; std::vector<result> retained;
        do { auto batch=next(cursor,1); const auto values=pairs(batch); EXPECT(values.size()<=1);
            actual.insert(actual.end(),values.begin(),values.end()); retained.push_back(std::move(batch));
        } while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
        EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE); EXPECT(info(cursor).emitted_rows==actual.size());
        const auto receipt=telemetry(cursor); const auto index_receipt=info(index);
        EXPECT(receipt.index_preparation_count==1 && index_receipt.preparation_count==1);
        EXPECT(receipt.retained_index_bytes==index_receipt.retained_device_bytes && receipt.retained_index_bytes>0);
        EXPECT(receipt.index_reuse_count==index_receipt.reuse_count && receipt.index_reuse_count>0);
        EXPECT(receipt.branch==CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES);
        EXPECT(receipt.fallback_reason==CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE);
        EXPECT(receipt.requested_pair_capacity==1 && receipt.effective_pair_capacity==1);
        EXPECT(receipt.maximum_emitted_page_rows<=1 && receipt.emitted_pairs==actual.size());
        EXPECT(receipt.candidate_pairs>=receipt.refinement_pairs && receipt.refinement_pairs>=receipt.exact_match_pairs);
        EXPECT(receipt.exact_match_pairs==receipt.emitted_pairs && receipt.cursor_launches>0);
        std::sort(actual.begin(),actual.end()); EXPECT(actual==expected);
        std::vector<Pair> reread; for (const auto& batch:retained) { const auto v=pairs(batch); reread.insert(reread.end(),v.begin(),v.end()); }
        std::sort(reread.begin(),reread.end()); EXPECT(reread==expected);
        EXPECT(pairs(next(cursor,1)).empty()); check(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(),&d),d); EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    }
    // Empty opposite side is a full complement, including NULL/typed-empty rows.
    auto empty=fixture.regions; empty.rows=empty.parts=empty.rings=empty.vertices=0;
    empty.coordinates=nullptr; empty.coordinates_bytes=0; empty.states=nullptr; empty.states_bytes=0;
    empty.dimensions=nullptr; empty.dimensions_bytes=0; empty.families=nullptr; empty.families_bytes=0;
    uint64_t zero=0; empty.row_parts=empty.part_rings=empty.ring_coordinates=&zero;
    empty.row_parts_bytes=empty.part_rings_bytes=empty.ring_coordinates_bytes=8;
    auto ez=upload(c,empty); auto ei=row_ordinal_index::prepare(c,ez);
    const auto empty_index_info=info(ei);
    EXPECT(empty_index_info.point_region_path.branch==CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE);
    EXPECT(empty_index_info.point_region_path.fallback_reason==CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE);
    auto r=request(ei,CUGEO_GEOMETRY_CUDA_COVERED_BY,0,CUGEO_GEOMETRY_CUDA_NOT_EXISTS,0,7);
    EXPECT(rows(execute_prepared(c,p,ei,r))==std::vector<uint64_t>({0,1,2,3,4,5,6}));
    auto ep=fixture.sample.point_desc; ep.rows=ep.vertices=0; ep.coordinates=nullptr; ep.coordinates_bytes=0;
    ep.states=ep.dimensions=nullptr; ep.states_bytes=ep.dimensions_bytes=0; auto no_points=upload(c,ep);
    r=request(index,CUGEO_GEOMETRY_CUDA_WITHIN,0,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,0); auto empty_cursor=create_cursor(c,no_points,index,r);
    EXPECT(info(empty_cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    auto empty_page=next(empty_cursor,7); EXPECT(info(empty_page).capacity==0 && info(empty_page).length==0);
    const auto empty_receipt=telemetry(empty_cursor);
    EXPECT(empty_receipt.requested_pair_capacity==0 && empty_receipt.effective_pair_capacity==0);
    r=request(index,CUGEO_GEOMETRY_CUDA_CONTAINS,1,CUGEO_GEOMETRY_CUDA_NOT_EXISTS,1,3); EXPECT(rows(execute_prepared(c,no_points,index,r))==std::vector<uint64_t>({1,2,3}));
    // Complete-domain guard preflight precedes first output and existence stop.
    auto mismatch_desc=fixture.sample.point_desc; mismatch_desc.identity.srid=3857; auto mismatch=upload(c,mismatch_desc);
    for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS}) {
        r=request(index,CUGEO_GEOMETRY_CUDA_COVERED_BY,0,consumer,4,1); cugeo_geometry_cuda_pair_cursor* cursor=nullptr; cugeo_geometry_cuda_result* out=nullptr;
        const auto status=consumer==CUGEO_GEOMETRY_CUDA_EMIT_PAIRS ? cugeo_geometry_cuda_pair_cursor_create(c.get(),mismatch.get(),index.get(),&r,&cursor,nullptr,&d) :
            cugeo_geometry_cuda_execute_prepared(c.get(),mismatch.get(),index.get(),&r,&out,nullptr,&d);
        EXPECT(status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !cursor && !out);
        r.operation=CUGEO_GEOMETRY_CUDA_COVERS;
        if (consumer==CUGEO_GEOMETRY_CUDA_EMIT_PAIRS) { auto good=create_cursor(c,mismatch,index,r); EXPECT(pairs(next(good,1)).empty()); }
        else { auto good=rows(execute_prepared(c,mismatch,index,r)); EXPECT(good== (consumer==CUGEO_GEOMETRY_CUDA_NOT_EXISTS ? std::vector<uint64_t>{4} : std::vector<uint64_t>{})); }
        r.left_offset=3; r.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        if (consumer==CUGEO_GEOMETRY_CUDA_EMIT_PAIRS) { auto good=create_cursor(c,mismatch,index,r); EXPECT(pairs(next(good,1)).empty()); }
    }
    r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,7); ++r.expected_key_version_hi;
    cugeo_geometry_cuda_pair_cursor* bad=nullptr; EXPECT(cugeo_geometry_cuda_pair_cursor_create(c.get(),p.get(),index.get(),&r,&bad,nullptr,&d)==CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && !bad);
    --r.expected_key_version_hi; ++r.expected_region_identity.hi;
    EXPECT(cugeo_geometry_cuda_pair_cursor_create(c.get(),p.get(),index.get(),&r,&bad,nullptr,&d)==CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && !bad);
}
void backpressure_and_cancel() {
    sample_data data; sample_initialize(&data); constexpr uint64_t n=200;
    std::vector<double> coordinates(n*4,1); std::vector<uint8_t> states(n,2),dims(n);
    auto pd=data.point_desc; pd.rows=pd.vertices=n; pd.coordinates=coordinates.data(); pd.coordinates_bytes=n*32;
    pd.states=states.data(); pd.states_bytes=n; pd.dimensions=dims.data(); pd.dimensions_bytes=n;
    auto options=sample_options(); options.host_output_bytes=4096; options.point_tile=17; options.work_per_launch=3;
    auto c=create_context(options); auto p=upload(c,pd),z=upload(c,data.region_desc);
    auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity; auto index=prepare(c,z,keys);
    auto r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,n); auto cursor=create_cursor(c,p,index,r);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); std::vector<result> retained; std::vector<Pair> actual;
    while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
        cugeo_geometry_cuda_result* raw=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),32,&raw,nullptr,&d),d); result batch(raw); const auto v=pairs(batch); actual.insert(actual.end(),v.begin(),v.end()); retained.push_back(std::move(batch));
    }
    std::sort(actual.begin(),actual.end()); std::vector<Pair> expected;
    for (uint64_t point=0;point<n;++point) for (uint64_t region=0;region<2;++region) expected.emplace_back(point,region);
    EXPECT(actual==expected); retained.clear(); cursor.reset();
    // Concurrent next callers serialize one continuation and retain every pair.
    cursor=create_cursor(c,p,index,r); std::vector<Pair> a,b;
    auto consume=[&](std::vector<Pair>& out) { while (true) { auto batch=next(cursor,7); const auto v=pairs(batch); out.insert(out.end(),v.begin(),v.end()); if (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break; } };
    std::thread worker([&] { consume(a); }); consume(b); worker.join(); a.insert(a.end(),b.begin(),b.end()); std::sort(a.begin(),a.end()); EXPECT(a==expected);
    cursor.reset();
    // Releasing public input/context handles before the cursor cannot deadlock.
    cursor=create_cursor(c,p,index,r); p.reset(); z.reset(); index.reset(); c.reset();
    auto first=next(cursor,1); EXPECT(pairs(first).size()==1); check(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(),&d),d);
    cugeo_geometry_cuda_result* cancelled=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),1,&cancelled,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CANCELLED && !cancelled);
    EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED); cursor.reset(); EXPECT(pairs(first).size()==1);
}
void prepared_jobs() {
    Fixture f; auto c=create_context(sample_options()); auto p=upload(c,f.sample.point_desc),z=upload(c,f.regions); auto index=prepare(c,z,f.grouping());
    for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
        auto r=request(index,op,order,consumer,0,order ? 5 : 7); const auto expected=rows(execute_prepared(c,p,index,r));
        auto pending=submit_prepared(c,p,index,r); r.operation=99; r.left_count=UINT64_MAX;
        EXPECT(rows(wait(pending))==expected);
    }
    auto r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_COUNT_ROWS,0,7); auto pending=submit_prepared(c,p,index,r);
    p.reset(); z.reset(); index.reset(); c.reset(); auto result=wait(pending); EXPECT(info(result).length==2);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); std::array<int64_t,2> keys{},counts{}; std::array<uint8_t,2> valid{};
    auto polled=descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_job_get_stats(pending.get(),&polled,&d),d);
    check(cugeo_geometry_cuda_job_get_stats(pending.get(),&polled,&d),d);
    EXPECT(polled.point_region_path.branch==CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES);
    check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),keys.data(),valid.data(),counts.data(),2,&d),d);
    for (size_t i=0;i<2;++i) EXPECT(counts[i]==(valid[i] ? 6 : 3));
}
void bounded_cartesian_and_selection_budget() {
    sample_data data; sample_initialize(&data); constexpr uint64_t n=10000;
    std::vector<double> point_coordinates(n*4,1),region_coordinates;
    std::vector<uint8_t> states(n,2),dims(n),families(n,3),valid(n,1);
    std::vector<int64_t> key_values(n,7); std::vector<uint64_t> row_parts(n+1),part_rings(n+1),ring_coordinates(n+1);
    region_coordinates.reserve(n*20);
    for (uint64_t i=0;i<n;++i) { region_coordinates.insert(region_coordinates.end(),data.coordinates,data.coordinates+20);
        row_parts[i+1]=part_rings[i+1]=i+1; ring_coordinates[i+1]=(i+1)*5; }
    auto pd=data.point_desc; pd.rows=pd.vertices=n; pd.coordinates=point_coordinates.data(); pd.coordinates_bytes=n*32;
    pd.states=states.data(); pd.states_bytes=n; pd.dimensions=dims.data(); pd.dimensions_bytes=n;
    auto zd=data.region_desc; zd.rows=zd.parts=zd.rings=n; zd.vertices=n*5; zd.coordinates=region_coordinates.data(); zd.coordinates_bytes=n*160;
    zd.states=states.data(); zd.states_bytes=n; zd.dimensions=dims.data(); zd.dimensions_bytes=n; zd.families=families.data(); zd.families_bytes=n;
    zd.row_parts=row_parts.data(); zd.part_rings=part_rings.data(); zd.ring_coordinates=ring_coordinates.data();
    zd.row_parts_bytes=zd.part_rings_bytes=zd.ring_coordinates_bytes=(n+1)*8;
    auto options=sample_options(); options.owned_device_bytes=64ull<<20; options.point_tile=32;
    auto c=create_context(options); auto p=upload(c,pd),z=upload(c,zd); auto keys=descriptor<cugeo_geometry_cuda_group_keys>();
    keys.rows=n; keys.values=key_values.data(); keys.validity=valid.data(); auto index=prepare(c,z,keys);
    auto r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,n); auto cursor=create_cursor(c,p,index,r); auto batch=next(cursor,8);
    const auto actual=pairs(batch); EXPECT(actual.size()==8); for (auto pair:actual) EXPECT(pair.first<n && pair.second<n);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto memory=descriptor<cugeo_geometry_cuda_memory_info>(); check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&memory,&d),d);
    EXPECT(memory.owned_device_peak_bytes<=options.owned_device_bytes && n*n*16>options.owned_device_bytes);
    std::cout<<"bounded cursor: "<<n*n<<" declared pairs, "<<memory.owned_device_peak_bytes<<" peak owned bytes, batch 8\n";
    check(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(),&d),d); cursor.reset(); batch.reset(); index.reset(); z.reset(); p.reset(); c.reset();
    // Only actual selected rows reserve host export/output quota, even when the
    // declared left span is much larger than the output capacity.
    options=sample_options(); options.host_output_bytes=16; options.output_rows=2;
    std::fill(point_coordinates.begin(),point_coordinates.end(),9); point_coordinates[0]=point_coordinates[1]=1; point_coordinates[4]=point_coordinates[5]=1;
    c=create_context(options); p=upload(c,pd); z=upload(c,data.region_desc); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity; index=prepare(c,z,keys);
    r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_EXISTS,0,n); auto selected=execute_prepared(c,p,index,r); EXPECT(rows(selected)==std::vector<uint64_t>({0,1})); selected.reset();
    r.consumer=CUGEO_GEOMETRY_CUDA_NOT_EXISTS; cugeo_geometry_cuda_result* rejected=nullptr;
    EXPECT(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),index.get(),&r,&rejected,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected);
}
void resumable_and_cancel() {
    sample_data data; sample_initialize(&data); constexpr uint64_t vertices=100005;
    std::vector<double> coordinates(vertices*4,0);
    coordinates[(vertices-4)*4]=2; coordinates[(vertices-3)*4]=2; coordinates[(vertices-3)*4+1]=2; coordinates[(vertices-2)*4+1]=2;
    auto zone=data.region_desc; zone.rows=zone.parts=zone.rings=1; zone.vertices=vertices;
    zone.coordinates=coordinates.data(); zone.coordinates_bytes=vertices*32;
    zone.states_bytes=zone.dimensions_bytes=zone.families_bytes=1;
    const uint64_t rowparts[]={0,1},ringcoords[]={0,vertices}; zone.row_parts=zone.part_rings=rowparts; zone.ring_coordinates=ringcoords;
    zone.row_parts_bytes=zone.part_rings_bytes=zone.ring_coordinates_bytes=16;
    auto point=data.point_desc; point.rows=point.vertices=1; point.coordinates_bytes=32; point.states_bytes=point.dimensions_bytes=1;
    auto options=sample_options(); options.point_tile=1; options.work_per_launch=1;
    auto c=create_context(options); auto p=upload(c,point),z=upload(c,zone); auto keys=descriptor<cugeo_geometry_cuda_group_keys>();
    keys.rows=1; keys.values=data.keys; keys.validity=data.key_validity; auto index=prepare(c,z,keys);
    auto r=request(index,CUGEO_GEOMETRY_CUDA_CONTAINS,CUGEO_GEOMETRY_CUDA_REGION_POINT,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,1);
    // A next runs until its page is full or the domain completes, however
    // many single-edge launches that takes; the continuation is never cut
    // short by a launch budget.
    {
        auto whole=create_cursor(c,p,index,r); std::vector<Pair> bag; uint64_t nexts=0;
        while (info(whole).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            auto batch=next(whole,1); const auto page=pairs(batch); ++nexts;
            EXPECT(info(whole).state!=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE || page.size()==1);
            bag.insert(bag.end(),page.begin(),page.end());
        }
        EXPECT(info(whole).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE && bag==std::vector<Pair>({{0,0}}) && nexts<=2);
        const auto progress=telemetry(whole);
        EXPECT(progress.branch==CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES && progress.fallback_reason==CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE);
        EXPECT(progress.requested_pair_capacity==1 && progress.effective_pair_capacity==1 && progress.maximum_emitted_page_rows==1);
        EXPECT(progress.edge_skips>0 && info(whole).submitted_launches>64);
    }
    // A concurrent cancel interrupts a long next.
    auto cursor=create_cursor(c,p,index,r);
    const auto before=info(cursor).submitted_launches; cugeo_geometry_cuda_status status=-1; cugeo_geometry_cuda_result* raw=nullptr;
    std::thread worker([&] { auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); status=cugeo_geometry_cuda_pair_cursor_next(cursor.get(),1,&raw,nullptr,&d); });
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    while (info(cursor).submitted_launches<=before+2 && std::chrono::steady_clock::now()<deadline) std::this_thread::yield();
    EXPECT(info(cursor).submitted_launches>before+2); auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); check(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(),&d),d);
    worker.join(); result raced(raw); EXPECT(status==CUGEO_GEOMETRY_CUDA_CANCELLED || status==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_result* rejected=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    if (status==CUGEO_GEOMETRY_CUDA_CANCELLED) {
        EXPECT(!raced);
        EXPECT(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),1,&rejected,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CANCELLED && !rejected);
        EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED);
    } else {
        // The next completed before the cancel arrived; cancel after DONE is a no-op.
        EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    }
    // Cancellation may reach a terminal job and become a no-op. Both complete
    // output and accepted cancellation must release job-held storage.
    unsigned cancelled=0;
    for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_COUNT_ROWS,CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
        r.consumer=consumer; const auto expected=snapshot(execute_prepared(c,p,index,r));
        auto m=descriptor<cugeo_geometry_cuda_memory_info>(); check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&m,&d),d); const auto idle=m;
        auto pending=submit_prepared(c,p,index,r); auto ji=descriptor<cugeo_geometry_cuda_job_info>();
        do { check(cugeo_geometry_cuda_job_query(pending.get(),&ji,&d),d); std::this_thread::yield(); } while (ji.submission_progress<3 && ji.state<CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED);
        EXPECT(ji.submission_progress>=3);
        check(cugeo_geometry_cuda_job_cancel(pending.get(),&d),d); const auto status=cugeo_geometry_cuda_job_wait(pending.get(),UINT64_MAX,&d);
        EXPECT(status==CUGEO_GEOMETRY_CUDA_CANCELLED || status==CUGEO_GEOMETRY_CUDA_SUCCESS);
        cugeo_geometry_cuda_result* raw_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1); const auto retrieval=cugeo_geometry_cuda_job_get_result(pending.get(),&raw_result,&d);
        result published(raw_result); EXPECT(retrieval==status);
        check(cugeo_geometry_cuda_job_query(pending.get(),&ji,&d),d); EXPECT(ji.execution_status==status && !ji.host_staging_bytes);
        if (status==CUGEO_GEOMETRY_CUDA_CANCELLED) { ++cancelled; EXPECT(ji.state==CUGEO_GEOMETRY_CUDA_JOB_CANCELLED && !published); }
        else EXPECT(ji.state==CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED && published && snapshot(published)==expected);
        published.reset(); pending.reset(); check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&m,&d),d);
        EXPECT(m.owned_device_bytes==idle.owned_device_bytes && m.host_reserved_bytes==idle.host_reserved_bytes);
    }
    std::cout<<"prepared job cancel after progress: "<<cancelled<<"/3 cancelled mid-flight, remainder completed first\n";
}
void million_vertex_y_directory_cursor_schedules() {
    sample_data data; sample_initialize(&data);
    constexpr uint64_t vertices=1000001;
    std::vector<double> coordinates(vertices*4,0);
    coordinates[(vertices-4)*4]=2;
    coordinates[(vertices-3)*4]=2;
    coordinates[(vertices-3)*4+1]=2;
    coordinates[(vertices-2)*4+1]=2;
    auto zone=data.region_desc; zone.rows=zone.parts=zone.rings=1;
    zone.vertices=vertices; zone.coordinates=coordinates.data();
    zone.coordinates_bytes=vertices*32;
    zone.states_bytes=zone.dimensions_bytes=zone.families_bytes=1;
    const uint64_t rowparts[]={0,1},ringcoords[]={0,vertices};
    zone.row_parts=zone.part_rings=rowparts; zone.ring_coordinates=ringcoords;
    zone.row_parts_bytes=zone.part_rings_bytes=zone.ring_coordinates_bytes=16;
    const double point_coordinates[]={0,1,0,0};
    auto point=data.point_desc; point.rows=point.vertices=1;
    point.coordinates=point_coordinates; point.coordinates_bytes=32;
    point.states_bytes=point.dimensions_bytes=1;
    constexpr uint64_t work_schedules[]={1,31,32,33};
    constexpr uint64_t capacities[]={1,8};
    for (const auto work:work_schedules) {
        auto options=sample_options(); options.point_tile=1;
        options.work_per_launch=work;
        auto c=create_context(options); auto p=upload(c,point),z=upload(c,zone);
        auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=1;
        keys.values=data.keys; keys.validity=data.key_validity;
        auto index=prepare(c,z,keys);
        EXPECT(info(index).point_region_path.branch==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY);
        for (uint32_t op=CUGEO_GEOMETRY_CUDA_INTERSECTS;op<=CUGEO_GEOMETRY_CUDA_COVERED_BY;++op)
            for (uint32_t order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
                 order<=CUGEO_GEOMETRY_CUDA_REGION_POINT;++order)
                for (const auto capacity:capacities) {
                    auto r=request(index,op,order,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,0,1);
                    auto cursor=create_cursor(c,p,index,r);
                    std::vector<Pair> actual;
                    uint64_t pages=0;
                    do {
                        const auto page=next(cursor,capacity);
                        const auto values=pairs(page);
                        actual.insert(actual.end(),values.begin(),values.end());
                        EXPECT(++pages<64);
                    } while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
                    const bool expected=op==CUGEO_GEOMETRY_CUDA_INTERSECTS ||
                        (order==CUGEO_GEOMETRY_CUDA_REGION_POINT && op==CUGEO_GEOMETRY_CUDA_COVERS) ||
                        (order==CUGEO_GEOMETRY_CUDA_POINT_REGION && op==CUGEO_GEOMETRY_CUDA_COVERED_BY);
                    EXPECT(actual==(expected ? std::vector<Pair>{{0,0}} :
                                                std::vector<Pair>{}));
                    const auto receipt=telemetry(cursor);
                    EXPECT(receipt.branch==
                           CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY);
                    EXPECT(receipt.fallback_reason==CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE);
                    EXPECT(receipt.edge_visits==2 && receipt.edge_skips>999000);
                    EXPECT(receipt.exact_match_pairs==actual.size());
                }
    }
    std::cout<<"million-vertex public Y-directory cursor: work 1/31/32/33, "
                "five predicates, both orders and capacities 1/8 pass\n";
}
// The million-Point lattice supplies full 32-Point groups on every supported device; overlapping rectangles make neighboring lanes finish at different times, exposing divergent collectives.
void point_group_consumers() {
    constexpr uint64_t side=1024,n=side*side,regions=64;
    std::vector<double> points(4*n,0); std::vector<uint8_t> point_states(n,CUGEO_GEOMETRY_CUDA_NONEMPTY),point_dimensions(n,0);
    for (uint64_t i=0;i<n;++i) {
        points[4*i]=double(i%side)*0.25; points[4*i+1]=double(i/side)*0.25;
        if (i%4099==7) point_states[i]=CUGEO_GEOMETRY_CUDA_NULL;
        if (i%4099==11) point_states[i]=CUGEO_GEOMETRY_CUDA_EMPTY;
    }
    std::vector<std::array<double,4>> boxes;
    std::vector<double> coordinates; std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<uint8_t> states(regions,CUGEO_GEOMETRY_CUDA_NONEMPTY),dimensions(regions,0),families(regions,3),validity(regions,1);
    std::vector<int64_t> keys(regions);
    for (uint64_t k=0;k<regions;++k) {
        const double x0=double(k*37%200),y0=double(k*53%200),x1=x0+8+double(k*11%48),y1=y0+8+double(k*7%48);
        boxes.push_back({x0,y0,x1,y1});
        for (const auto& v:std::array<std::array<double,2>,5>{{{x0,y0},{x1,y0},{x1,y1},{x0,y1},{x0,y0}}})
            coordinates.insert(coordinates.end(),{v[0],v[1],0,0});
        row_parts.push_back(k); part_rings.push_back(k); ring_coordinates.push_back(5*k);
        keys[k]=int64_t(k%7); validity[k]=k%13!=0;
    }
    row_parts.push_back(regions); part_rings.push_back(regions); ring_coordinates.push_back(5*regions);
    sample_data sample; sample_initialize(&sample);
    auto pd=sample.point_desc; pd.rows=pd.vertices=n; pd.coordinates=points.data(); pd.coordinates_bytes=points.size()*8;
    pd.states=point_states.data(); pd.dimensions=point_dimensions.data(); pd.states_bytes=pd.dimensions_bytes=n;
    auto zd=sample.region_desc; zd.rows=zd.parts=zd.rings=regions; zd.vertices=5*regions;
    zd.coordinates=coordinates.data(); zd.coordinates_bytes=coordinates.size()*8;
    zd.states=states.data(); zd.dimensions=dimensions.data(); zd.families=families.data(); zd.states_bytes=zd.dimensions_bytes=zd.families_bytes=regions;
    zd.row_parts=row_parts.data(); zd.part_rings=part_rings.data(); zd.ring_coordinates=ring_coordinates.data();
    zd.row_parts_bytes=zd.part_rings_bytes=zd.ring_coordinates_bytes=(regions+1)*8;
    auto options=sample_options(); options.output_rows=n; options.host_output_bytes=64ull<<20;
    auto c=create_context(options); auto p=upload(c,pd),z=upload(c,zd);
    auto grouping=descriptor<cugeo_geometry_cuda_group_keys>(); grouping.rows=regions; grouping.values=keys.data(); grouping.validity=validity.data();
    grouping.version_hi=3; grouping.version_lo=4;
    auto index=prepare(c,z,grouping); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    {
        // contracts/allocation-accounting.md: scratch_bytes counts the physical union of simultaneous temporaries.
        const auto memory=[&] { auto m=descriptor<cugeo_geometry_cuda_memory_info>(); check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&m,&d),d); return m; };
        const auto before=memory();
        auto r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_POINT_REGION,CUGEO_GEOMETRY_CUDA_EXISTS,0,n); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),index.get(),&r,&raw,&stats,&d),d); result held(raw);
        const auto after=memory();
        EXPECT(after.owned_device_peak_bytes>before.owned_device_peak_bytes);
        EXPECT(stats.scratch_bytes>=after.owned_device_peak_bytes-after.owned_device_bytes);
    }
    const auto hit=[&](uint64_t point,uint64_t region,uint32_t op) {
        if (point_states[point]!=CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
        const auto& b=boxes[region]; const double x=points[4*point],y=points[4*point+1];
        const bool covered=x>=b[0] && x<=b[2] && y>=b[1] && y<=b[3];
        const bool interior=x>b[0] && x<b[2] && y>b[1] && y<b[3];
        return op==CUGEO_GEOMETRY_CUDA_WITHIN ? interior : (op==CUGEO_GEOMETRY_CUDA_INTERSECTS || op==CUGEO_GEOMETRY_CUDA_COVERED_BY) && covered;
    };
    // Point slice [begin, begin+count) of the left domain, so flags start
    // `begin` rows into the Points.
    for (uint32_t op=CUGEO_GEOMETRY_CUDA_INTERSECTS;op<=CUGEO_GEOMETRY_CUDA_COVERED_BY;++op) for (const uint64_t begin:{uint64_t{0},uint64_t{12345}}) {
        const auto count=n-2*begin;
        std::vector<uint64_t> matched,unmatched; std::vector<std::array<int64_t,3>> grouped;
        std::map<std::pair<int64_t,int64_t>,int64_t> counts;
        for (uint64_t point=begin;point<begin+count;++point) {
            bool any=false;
            for (uint64_t region=0;region<regions;++region) if (hit(point,region,op)) {
                any=true; ++counts[{validity[region],validity[region] ? keys[region] : 0}];
            }
            (any ? matched : unmatched).push_back(point);
        }
        for (const auto& [key,value]:counts) grouped.push_back({key.first,key.second,value});
        for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
            auto r=request(index,op,CUGEO_GEOMETRY_CUDA_POINT_REGION,consumer,begin,count); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
            check(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),index.get(),&r,&raw,&stats,&d),d); result selected(raw);
            EXPECT(rows(selected)==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? matched : unmatched));
            // Point-left traversal stops at the first TRUE, and matched_pairs
            // reports observed TRUE witnesses: one per matching Point.
            EXPECT(stats.matched_pairs==matched.size());
            EXPECT(stats.edge_visits==0 && stats.edge_skips==0);
        }
        auto r=request(index,op,CUGEO_GEOMETRY_CUDA_POINT_REGION,CUGEO_GEOMETRY_CUDA_COUNT_ROWS,begin,count); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),index.get(),&r,&raw,&stats,&d),d); result counted(raw);
        EXPECT(stats.edge_visits==0 && stats.edge_skips==0);
        const auto snap=snapshot(counted);
        std::vector<std::array<int64_t,3>> actual;
        for (size_t i=1;i+2<snap.size();i+=3) actual.push_back({snap[i],snap[i+1],snap[i+2]});
        std::sort(actual.begin(),actual.end());
        EXPECT(snap[0]==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS && actual==grouped);
    }
    std::cout<<"point-group EXISTS/NOT_EXISTS/CountRows: 1M Points, 64 overlapping regions, five predicates, whole and sliced domains pass\n";
}
void leases() {
    Fixture f; auto c=create_context(sample_options()); auto p=upload(c,f.sample.point_desc),z=upload(c,f.regions); auto index=prepare(c,z,f.grouping());
    auto r=request(index,CUGEO_GEOMETRY_CUDA_INTERSECTS,0,CUGEO_GEOMETRY_CUDA_EXISTS,0,7); auto selection=execute_prepared(c,p,index,r); const auto expected=rows(selection);
    r.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; auto cursor=create_cursor(c,p,index,r); auto batch=next(cursor,32); const auto expected_pairs=pairs(batch);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); CUcontext context=nullptr,retained=nullptr,previous=nullptr; int32_t device=-1;
    check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&context,&device,&d),d); EXPECT(cuDevicePrimaryCtxRetain(&retained,device)==CUDA_SUCCESS);
    EXPECT(cuCtxGetCurrent(&previous)==CUDA_SUCCESS); EXPECT(cuCtxSetCurrent(context)==CUDA_SUCCESS); CUstream stream=nullptr; EXPECT(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS);
    auto sv=descriptor<cugeo_geometry_cuda_cuda_row_result_view>(),pv=descriptor<cugeo_geometry_cuda_cuda_row_result_view>(); cugeo_geometry_cuda_device_lease *sl=nullptr,*pl=nullptr;
    check(cugeo_geometry_cuda_result_borrow_rows_device(selection.get(),stream,&sv,&sl,&d),d); check(cugeo_geometry_cuda_result_borrow_rows_device(batch.get(),stream,&pv,&pl,&d),d);
    EXPECT(sv.kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION && !sv.right_rows && sv.length==expected.size()); EXPECT(pv.kind==CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && pv.right_rows);
    auto old=descriptor<cugeo_geometry_cuda_cuda_result_view>(); cugeo_geometry_cuda_device_lease* wrong=nullptr;
    EXPECT(cugeo_geometry_cuda_result_borrow_device(batch.get(),stream,&old,&wrong,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !wrong);
    CUdeviceptr output=0; const uint64_t bytes=(sv.length+2*pv.length)*8; EXPECT(cuMemAlloc(&output,bytes)==CUDA_SUCCESS);
    EXPECT(cuMemcpyDtoDAsync(output,reinterpret_cast<CUdeviceptr>(sv.left_rows),sv.length*8,stream)==CUDA_SUCCESS);
    EXPECT(cuMemcpyDtoDAsync(output+sv.length*8,reinterpret_cast<CUdeviceptr>(pv.left_rows),pv.length*8,stream)==CUDA_SUCCESS);
    EXPECT(cuMemcpyDtoDAsync(output+(sv.length+pv.length)*8,reinterpret_cast<CUdeviceptr>(pv.right_rows),pv.length*8,stream)==CUDA_SUCCESS);
    selection.reset(); batch.reset(); cursor.reset(); p.reset(); z.reset(); index.reset(); c.reset();
    check(cugeo_geometry_cuda_device_lease_release(sl,&d),d); check(cugeo_geometry_cuda_device_lease_release(pl,&d),d);
    std::vector<uint64_t> values(bytes/8); EXPECT(cuMemcpyDtoH(values.data(),output,bytes)==CUDA_SUCCESS);
    EXPECT(std::equal(expected.begin(),expected.end(),values.begin()));
    for (size_t i=0;i<expected_pairs.size();++i) EXPECT(expected_pairs[i]==Pair(values[sv.length+i],values[sv.length+pv.length+i]));
    EXPECT(cuMemFree(output)==CUDA_SUCCESS); EXPECT(cuStreamDestroy(stream)==CUDA_SUCCESS); EXPECT(cuCtxSetCurrent(previous)==CUDA_SUCCESS); EXPECT(cuDevicePrimaryCtxRelease(device)==CUDA_SUCCESS);
}
int main() { try { functional(); prepared_jobs(); backpressure_and_cancel(); bounded_cartesian_and_selection_budget(); resumable_and_cancel(); million_vertex_y_directory_cursor_schedules(); point_group_consumers(); leases();
    std::cout<<"independent row-ID selections and pair bags: five predicates/both orders, duplicates, NULL/empty, slices, capacity-one, retry, concurrency, early release and typed device leases pass\n";
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
