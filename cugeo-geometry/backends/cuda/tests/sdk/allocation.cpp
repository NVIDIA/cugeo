// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
using namespace cugeo::geometry::cuda;
namespace {
uint64_t page=0,metadata=0,occurrences=0;
unsigned checks=0;
void expect(bool v,const char* m){++checks;if(!v)throw std::runtime_error(m);}
using cugeo::geometry::cuda::test_support::memory;
struct Fixture {
    sample_data data{};context c;geometry p,z;
    explicit Fixture(cugeo_geometry_cuda_context_options o):c(create_context(o)) {
        sample_initialize(&data);p=upload(c,data.point_desc);z=upload(c,data.region_desc);
    }
};
cugeo_geometry_cuda_context_options options(){auto o=sample_options();o.owned_device_bytes=page;o.host_output_bytes=16ull<<20;o.output_rows=occurrences;o.point_tile=4096;o.work_per_launch=17;return o;}
cugeo_geometry_cuda_pairing_request pairing(Fixture& f,uint64_t* pm){auto r=descriptor<cugeo_geometry_cuda_pairing_request>();r.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;r.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;r.pair_count=7;r.point_indices=pm;r.region_indices=f.data.targets;r.point_indices_bytes=r.region_indices_bytes=56;return r;}
void boolean_result(cugeo_geometry_cuda_result* r){uint8_t values[9],valid[9];std::memset(values,0x9b,9);std::memset(valid,0x9b,9);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();check(cugeo_geometry_cuda_result_copy_booleans_host(r,values,valid,9,&d),d);
 const uint8_t expected[7]={1,1,0,0,0,1,0},validity[7]={1,1,1,0,1,1,0};
 for(unsigned i=0;i<7;++i){expect(valid[i]==validity[i],"Boolean validity mismatch");if(valid[i])expect(values[i]<=1&&values[i]==expected[i],"Boolean value mismatch");}
 expect(values[7]==0x9b&&values[8]==0x9b&&valid[7]==0x9b&&valid[8]==0x9b,"published output poisoned tail overwritten");
}
}
int main(){try{
    {sample_data data;sample_initialize(&data);auto probe=create_context(sample_options());
     auto input=upload(probe,data.point_desc);const auto m=memory(probe);
     page=m.owned_device_bytes;metadata=m.host_reserved_bytes;occurrences=page/32;
     expect(page>=65536 && metadata>0,"actual C++ shared-page policy acquired");}
    uint64_t pm[7]={0,1,2,3,4,5,6};
    {
        Fixture f(options());const auto before=memory(f.c);expect(before.owned_device_bytes==page&&before.host_reserved_bytes==metadata,"two geometries share charged page");
        auto q=pairing(f,pm);auto stats=descriptor<cugeo_geometry_cuda_stats>();auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_evaluate_pairing(f.c.get(),f.p.get(),f.z.get(),&q,&raw,&stats,&diagnostic),diagnostic);result out(raw);boolean_result(out.get());
        const auto m=memory(f.c);const auto ri=info(out);
        expect(m.owned_device_bytes==page&&m.owned_device_peak_bytes==page,"paired call fits exact single physical page cap");
        expect(m.host_reserved_bytes==metadata&&ri.host_output_bytes==14&&ri.owned_device_bytes==page,"device result reports but does not charge its host export size");
        expect(stats.retained_bytes==page&&stats.scratch_bytes==page&&stats.context_owned_device_bytes==page,"nonadditive footprints and exact context commitment");
        expect(stats.planned_peak==stats.runtime_baseline,"reuse plan introduces zero physical commitment");
        f.p.reset();f.z.reset();expect(memory(f.c).owned_device_bytes==page,"result retains shared page after both inputs drop");boolean_result(out.get());out.reset();
        expect(!memory(f.c).owned_device_bytes&&!memory(f.c).host_reserved_bytes,"last result immediately reclaims physical page and descriptor");
    }
    {auto o=options();o.owned_device_bytes=8*page;o.host_output_bytes=14;Fixture f(o);expect(memory(f.c).owned_device_bytes==2*page&&!memory(f.c).host_reserved_bytes,"descriptor-shortage dedicated fallback");auto q=pairing(f,pm);auto out=evaluate_pairing(f.c,f.p,f.z,q);boolean_result(out.get());expect(!memory(f.c).host_reserved_bytes,"fallback charges no host bytes for a device result");}
    {
        Fixture f(options());const uint64_t n=page*57000/(2ull<<20);
        std::vector<double> coords(n*4,0);std::vector<uint8_t> states(n,2),dims(n,0);
        auto desc=f.data.point_desc;desc.rows=desc.vertices=n;desc.coordinates=coords.data();desc.coordinates_bytes=coords.size()*8;desc.states=states.data();desc.dimensions=dims.data();desc.states_bytes=desc.dimensions_bytes=n;
        desc.identity.hi=desc.identity.assurance_hi=77;auto filler=upload(f.c,desc);
        std::vector<uint64_t> points(occurrences,0),regions(occurrences,0);auto q=pairing(f,pm);q.pair_count=points.size();q.point_indices=points.data();q.region_indices=regions.data();q.point_indices_bytes=q.region_indices_bytes=points.size()*8;
        const auto before=memory(f.c);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* bad=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_evaluate_pairing(f.c.get(),f.p.get(),f.z.get(),&q,&bad,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY&&!bad,"actual post-acquisition scratch capacity failure");
        const auto after=memory(f.c);expect(after.owned_device_bytes==before.owned_device_bytes&&after.host_reserved_bytes==before.host_reserved_bytes,"scratch failure rolls back unpublished output");
        filler.reset();auto retry=evaluate_pairing(f.c,f.p,f.z,q);std::vector<uint8_t> values(points.size()+1,0x9b),valid(values.size(),0x9b);
        check(cugeo_geometry_cuda_result_copy_booleans_host(retry.get(),values.data(),valid.data(),values.size(),&d),d);
        for(size_t i=0;i<points.size();++i)expect(values[i]==1&&valid[i]==1,"same-cap retry exact Boolean bag");expect(values.back()==0x9b&&valid.back()==0x9b,"large output tail preserved");
        expect(memory(f.c).owned_device_peak_bytes==page,"capacity failure never overcommitted page cap");
    }
    // Public async jobs hold their geometry wrappers and output slices across
    // early parent drops. A live device lease survives a second job's copied
    // maps, result/scratch allocation and cancellation after actual progress.
    {
        auto o=options();o.point_tile=32;o.work_per_launch=1;Fixture f(o);auto q=pairing(f,pm);auto held=evaluate_pairing(f.c,f.p,f.z,q);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        CUcontext native=nullptr;int ordinal=-1;check(cugeo_geometry_cuda_context_cuda_identity(f.c.get(),&native,&ordinal,&d),d);
        expect(cuCtxSetCurrent(native)==CUDA_SUCCESS,"select actual SDK context");CUstream consumer=nullptr;expect(cuStreamCreate(&consumer,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS,"consumer stream");
        auto view=descriptor<cugeo_geometry_cuda_cuda_result_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;check(cugeo_geometry_cuda_result_borrow_device(held.get(),consumer,&view,&lease,&d),d);held.reset();
        std::vector<uint64_t> lm(occurrences,0),rm(lm.size(),0);auto radius=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();radius.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;radius.pair_count=lm.size();radius.left_indices=lm.data();radius.right_indices=rm.data();radius.left_indices_bytes=radius.right_indices_bytes=lm.size()*8;radius.radius=descriptor<cugeo_geometry_cuda_radius_desc>();radius.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;radius.radius.count=1;radius.radius.scalar_validity=1;radius.radius.scalar_value=0;
        cugeo_geometry_cuda_job* raw=nullptr;check(cugeo_geometry_cuda_evaluate_dwithin_pairs_submit(f.c.get(),f.p.get(),f.z.get(),&radius,&raw,&d),d);job work(raw);lm.clear();rm.clear();f.p.reset();f.z.reset();
        auto state=descriptor<cugeo_geometry_cuda_job_info>();const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        do{check(cugeo_geometry_cuda_job_query(work.get(),&state,&d),d);if(state.submission_progress>=4)break;std::this_thread::yield();}while(std::chrono::steady_clock::now()<deadline);
        // api.h permits late cancellation to succeed as a no-op; both outcomes
        // must release job-held storage.
        expect(state.submission_progress>=4,"cancel after real submission progress");check(cugeo_geometry_cuda_job_cancel(work.get(),&d),d);
        const auto status=cugeo_geometry_cuda_job_wait(work.get(),UINT64_MAX,&d);expect(status==CUGEO_GEOMETRY_CUDA_CANCELLED||status==CUGEO_GEOMETRY_CUDA_SUCCESS,"job drains to a terminal status");
        {cugeo_geometry_cuda_result* raw_out=reinterpret_cast<cugeo_geometry_cuda_result*>(1);expect(cugeo_geometry_cuda_job_get_result(work.get(),&raw_out,&d)==status,"job result status");result published(raw_out);
         if(status==CUGEO_GEOMETRY_CUDA_CANCELLED)expect(!published,"cancelled result slot cleared");
         else{expect(published&&info(published).kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS&&info(published).length==occurrences,"completed DWithin job publishes every pair");
              std::vector<uint8_t> values(occurrences,0),valid(occurrences,0);check(cugeo_geometry_cuda_result_copy_booleans_host(published.get(),values.data(),valid.data(),occurrences,&d),d);
              for(uint64_t i=0;i<occurrences;++i)expect(values[i]==1&&valid[i]==1,"completed DWithin job exact Boolean bag");}}
        work.reset();
        const auto live=memory(f.c);expect(live.owned_device_bytes==page&&live.host_reserved_bytes==metadata+16,"result lease charges its exact private Lease footprint");
        uint8_t values[7],valid[7];expect(cuMemcpyDtoHAsync(values,reinterpret_cast<CUdeviceptr>(view.values),7,consumer)==CUDA_SUCCESS,"device-chain values copy");expect(cuMemcpyDtoHAsync(valid,reinterpret_cast<CUdeviceptr>(view.validity),7,consumer)==CUDA_SUCCESS,"device-chain validity copy");
        check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);expect(valid[0]==1&&values[0]==1&&valid[3]==0&&valid[6]==0,"leased result immutable through cancelled sibling job");
        expect(!memory(f.c).owned_device_bytes&&!memory(f.c).host_reserved_bytes,"lease retirement reclaims final physical page");expect(cuStreamDestroy(consumer)==CUDA_SUCCESS,"destroy consumer");
    }
    // A shared limit (owned_device_limit) narrows admission below the owned
    // cap: the callback sees the bytes the context owns and returns the most
    // it may own. Raising the limit restores admission without a new context.
    {
        struct Shared {uint64_t limit=0,seen=UINT64_MAX;unsigned calls=0,released=0;} shared;
        auto o=options();o.owned_device_bytes=8*page;o.owned_device_limit_state=&shared;
        o.owned_device_limit=[](void* state,uint64_t owned)->uint64_t{auto& s=*static_cast<Shared*>(state);s.seen=owned;++s.calls;return s.limit;};
        o.owned_device_limit_release=[](void* state){++static_cast<Shared*>(state)->released;};
        sample_data data;sample_initialize(&data);auto c=create_context(o);shared.limit=page/2;
        try{auto refused=upload(c,data.point_desc);expect(false,"upload admitted past the shared limit");}
        catch(const error& e){expect(e.status()==CUGEO_GEOMETRY_CUDA_CAPACITY,"shared limit refusal is not CUGEO_GEOMETRY_CUDA_CAPACITY");}
        expect(shared.calls>0&&shared.seen==0&&!memory(c).owned_device_bytes,"shared limit refusal saw or left owned bytes");
        shared.limit=page;auto admitted=upload(c,data.point_desc);
        expect(memory(c).owned_device_bytes==page&&memory(c).owned_device_peak_bytes<=shared.limit,"shared limit admission exceeded the limit");
        // Every change to the owned bytes is reported, the release included.
        expect(shared.seen==page,"shared limit did not see the committed page");
        admitted.reset();expect(shared.seen==0&&!memory(c).owned_device_bytes,"shared limit did not see the release");
        // A child retains the context: its release, after the caller's last
        // context release, still reports to the state, and only the
        // context's destruction releases the state, once.
        auto child=upload(c,data.point_desc);c.reset();
        expect(shared.released==0&&shared.seen==page,"shared limit state released before the last child");
        child.reset();expect(shared.released==1&&shared.seen==0,"shared limit state not released once after the last child");
        // A failed creation (here in the provider, past the descriptor checks)
        // leaves the state with the caller.
        auto failing=o;failing.device_ordinal=1<<20;cugeo_geometry_cuda_context* none=nullptr;auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&failing,&none,&d)!=CUGEO_GEOMETRY_CUDA_SUCCESS&&!none&&shared.released==1,"failed creation released the shared limit state");
    }
    // Fill the shared page's actual slot capacity using ordinary public input
    // ownership. All inputs/index exist before every rejected query. Empty
    // selections still execute real mandatory scratch/device-count storage.
    unsigned selection_branches=0;
    {
        // Preparation needs its dedicated retained+build scratch headroom.
        // Fill all remaining admitted pages only after that acquisition ends.
        auto o=options();o.owned_device_bytes=4*page;o.point_tile=7;
        Fixture f(o);auto k=descriptor<cugeo_geometry_cuda_group_keys>();k.rows=2;k.values=f.data.keys;k.validity=f.data.key_validity;k.version_hi=19;
        auto index=prepare(f.c,f.z,k);const auto im=info(index);std::vector<geometry> fillers;
        auto fill_slots=[&]{bool full=false;for(unsigned n=0;n<512;++n){
            try{fillers.push_back(upload(f.c,f.data.point_desc));}
            catch(const error& e){expect(e.status()==CUGEO_GEOMETRY_CUDA_CAPACITY,"slot pressure returned wrong error");full=true;break;}}
            expect(full&&fillers.size()>=2,"bounded public slot pressure did not fill page");};
        fill_slots();
        for(uint32_t op=CUGEO_GEOMETRY_CUDA_INTERSECTS;op<=CUGEO_GEOMETRY_CUDA_COVERED_BY;++op)for(uint32_t order:{CUGEO_GEOMETRY_CUDA_POINT_REGION,CUGEO_GEOMETRY_CUDA_REGION_POINT})for(uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
            auto q=descriptor<cugeo_geometry_cuda_prepared_request>();q.operation=op;q.operand_order=order;q.consumer=consumer;q.left_count=order==CUGEO_GEOMETRY_CUDA_POINT_REGION?7:2;
            q.expected_region_identity=im.region_identity;q.expected_key_version_hi=im.key_version_hi;q.expected_key_version_lo=im.key_version_lo;
            const auto before=memory(f.c);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* out=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
            expect(cugeo_geometry_cuda_execute_prepared(f.c.get(),f.p.get(),index.get(),&q,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY&&!out,"selection mandatory scratch pressure did not reject");
            expect(memory(f.c).owned_device_bytes==before.owned_device_bytes&&memory(f.c).host_reserved_bytes==before.host_reserved_bytes,"selection pressure changed reservations");
            fillers.pop_back();fillers.pop_back();
            {auto result=execute_prepared(f.c,f.p,index,q);const auto ri=info(result);std::vector<uint64_t> rows(ri.length+1,UINT64_MAX);
             check(cugeo_geometry_cuda_result_copy_selection_host(result.get(),rows.data(),rows.size(),&d),d);
             std::vector<uint64_t> expected;
             for(uint64_t left=0;left<q.left_count;++left){bool hit=false;
                for(uint64_t right=0;right<(order==CUGEO_GEOMETRY_CUDA_POINT_REGION?2:7);++right){const uint64_t p=order==CUGEO_GEOMETRY_CUDA_POINT_REGION?left:right,z=order==CUGEO_GEOMETRY_CUDA_POINT_REGION?right:left;
                 if(f.data.point_states[p]!=CUGEO_GEOMETRY_CUDA_NONEMPTY)continue;
                 const auto x=f.data.points[4*p],y=f.data.points[4*p+1];const double lo=z,hi=z+2;
                 const bool inside=x>lo&&x<hi&&y>lo&&y<hi,covered=x>=lo&&x<=hi&&y>=lo&&y<=hi;
                 hit|=op==CUGEO_GEOMETRY_CUDA_INTERSECTS?covered:op==CUGEO_GEOMETRY_CUDA_CONTAINS?(order==CUGEO_GEOMETRY_CUDA_REGION_POINT&&inside):op==CUGEO_GEOMETRY_CUDA_WITHIN?(order==CUGEO_GEOMETRY_CUDA_POINT_REGION&&inside):op==CUGEO_GEOMETRY_CUDA_COVERS?(order==CUGEO_GEOMETRY_CUDA_REGION_POINT&&covered):(order==CUGEO_GEOMETRY_CUDA_POINT_REGION&&covered);}
                if(hit==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS))expected.push_back(left);}
             expect(rows.back()==UINT64_MAX,"selection retry export tail overwritten");rows.pop_back();expect(rows==expected,"selection same-cap retry row IDs differ");
             expect(memory(f.c).owned_device_peak_bytes<=o.owned_device_bytes,"selection retry exceeded unchanged cap");}
            ++selection_branches;fill_slots();
        }
    }
    expect(selection_branches==20,"missing shared selection pressure branch");
    std::cout<<"{\"passed\":true,\"checks\":"<<checks<<",\"page_bytes\":"<<page<<",\"descriptor_bytes\":"<<metadata<<",\"scenario_groups\":9,\"selection_branches\":"<<selection_branches<<"}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
