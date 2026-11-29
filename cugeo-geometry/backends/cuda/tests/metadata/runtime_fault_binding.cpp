// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/api/api_internal.hpp"
#include "../../src/providers/region_union_workspace.hpp"
#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include "native_fence.hpp"
#include "../sdk/host_allocator.hpp"
#include <array>
#include <exception>
#include <iostream>

namespace cc = cugeo_geometry_cuda::cuda_cpp;
namespace {
unsigned checks=0;
bool after_copy_requested=false;
void expect(bool ok,const char* message) {
    ++checks;
    if(!ok)throw std::runtime_error(message);
}
using native_fence::Fault;
using native_fence::Join;
struct Packet {
    std::array<uint64_t,4> words{};
    ~Packet(){cugeo_geometry_cuda_test_fence_host_retire(words.data());}
};
struct Fixture {
    cugeo::geometry::cuda::context handle;
    explicit Fixture(cugeo_geometry_cuda_context_options options=sample_options())
        :handle(cugeo::geometry::cuda::create_context(options)) {}
    cc::Context* context=static_cast<cc::Context*>(handle.get()->state);
    cugeo_geometry_cuda_memory_info memory() const {
        auto result=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
        auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(handle.get(),&result,&diagnostic),diagnostic);
        return result;
    }
};

struct GatherInput {
    Fixture& fixture;
    cc::Scope scope;
    sample_data input{};
    const std::array<uint64_t,4> rows{1,0,1,CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW};
    cugeo::geometry::cuda::geometry source;
    cc::Buffer selected;
    cugeo_geometry_cuda_cuda_geometry_gather_desc selection=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();

    explicit GatherInput(Fixture& f):fixture(f),scope(f.context),selected(f.context,sizeof(rows)) {
        sample_initialize(&input);
        source=cugeo::geometry::cuda::upload(f.handle,input.region_desc);
        cc::upload(f.context,selected.address,rows.data(),sizeof(rows));
        cc::synchronize(f.context);
        selection.count=rows.size();
        selection.rows=static_cast<const uint64_t*>(selected.address);
        selection.rows_bytes=sizeof(rows);
        selection.identity={907,313,907,313,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,4326};
        selection.cuda_context=f.context->context;
        selection.producer_stream=static_cast<CUstream>(f.context->stream);
        selection.device_ordinal=f.context->options.device_ordinal;
    }
    cugeo_geometry_cuda_status gather(cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats& stats,cugeo_geometry_cuda_diagnostic& diagnostic) {
        cugeo_geometry_cuda_geometry* sources[]={source.get()};
        return cugeo_geometry_cuda_geometry_gather_device(fixture.handle.get(),sources,1,&selection,out,&stats,&diagnostic);
    }
    cugeo::geometry::cuda::geometry gather(cugeo_geometry_cuda_stats& stats) {
        auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry* out=nullptr;
        const auto status=gather(&out,stats,diagnostic);
        cugeo::geometry::cuda::geometry result(out);
        cugeo::geometry::cuda::check(status,diagnostic);
        return result;
    }
    void verify(const cugeo::geometry::cuda::geometry& result) {
        const auto info=cugeo::geometry::cuda::info(fixture.handle,result);
        std::array<uint8_t,4> states{};
        const auto* geometry=static_cast<cc::Geometry*>(result.get()->state);
        cc::download(fixture.context,states.data(),geometry->zones.states,sizeof(states));
        cc::synchronize(fixture.context);
        expect(states==std::array<uint8_t,4>{CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL},
               "gather caller-selected row states");
        expect(info.rows==rows.size() && info.parts==3 && info.rings==3 && info.vertices==15,
               "gather caller-selected structure");
        const auto same=[&](const auto& actual) {
            const auto& expected=selection.identity;
            return actual.hi==expected.hi && actual.lo==expected.lo &&
                actual.assurance_hi==expected.assurance_hi && actual.assurance_lo==expected.assurance_lo &&
                actual.assurance==expected.assurance && actual.srid==expected.srid;
        };
        expect(same(info.identity),"CONTRACT gather public identity");
        expect(same(geometry->zones.identity),"CONTRACT gather zone identity");
    }
};

void gather_accounting() {
    // allocation-accounting.md: pin unions may overlap inputs and retained output.
    {
        Fixture fixture;
        auto* context=fixture.context;
        {
            GatherInput input(fixture);
            const auto page=fixture.memory().owned_device_bytes;
            expect(!context->allocator && page==context->granularity && context->owned_peak==page,
                   "SETUP gather one-page acquisition");
            context->options.owned_device_bytes=page;
            auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            auto result=input.gather(stats);
            input.verify(result);
            const auto held=fixture.memory();
            expect(held.owned_device_bytes==page && held.owned_device_peak_bytes==page,
                   "SETUP gather one-page execution");
            expect(stats.scratch_bytes==page,"CONTRACT gather scratch union");
            expect(stats.retained_bytes==page && stats.context_owned_device_bytes==page,
                   "CONTRACT gather shared retained/context footprint");
            result.reset();
            expect(context->owned==page,"gather shared output release preserves input page");
            std::cout<<"gather shared page="<<page<<" scratch="<<stats.scratch_bytes<<" PASS\n";
        }
        expect(!context->owned && !context->host_reserved,"gather shared final accounting");
    }
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks=allocator.callbacks();
    auto options=sample_options();
    options.device_allocator=&callbacks;
    {
        Fixture fixture(options);
        auto* context=fixture.context;
        {
            GatherInput input(fixture);
            const auto before=allocator.live.load();
            allocator.peak=before;
            auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            auto result=input.gather(stats);
            const auto after=allocator.live.load(),peak=allocator.peak.load();
            input.verify(result);
            expect(peak>after && after>before,"SETUP gather reclaimed temporary allocations");
            // All temporaries coexist with the sole output, then their real callbacks free them.
            expect(stats.context_owned_device_bytes==after && fixture.memory().owned_device_bytes==after,
                   "CONTRACT gather projected context");
            expect(stats.retained_bytes==after-before && stats.scratch_bytes==peak-after,
                   "CONTRACT gather callback pin footprints");
            result.reset();
            expect(allocator.live==before && context->owned==before,"gather callback output release");
            std::cout<<"gather callbacks before="<<before<<" peak="<<peak<<" after="<<after<<" PASS\n";
        }
        expect(!allocator.live && !allocator.outstanding() && !context->owned && !context->host_reserved,
               "gather callback final accounting");
    }
    expect(allocator.releases==1,"gather callback state release");
}

void gather_retirement() {
    Fixture fixture;
    GatherInput input(fixture);
    auto* context=fixture.context;
    auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    {
        auto warm=input.gather(stats);
        input.verify(warm);
    }
    const auto owned=context->owned,host=context->host_reserved;
    {
        // resource-retirement.md: failed checked retirement publishes no geometry.
        Fault fault(6,context->stream);
        std::atomic<bool> done{false};
        auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        struct Output {
            cugeo_geometry_cuda_geometry* value=nullptr;
            ~Output(){cugeo_geometry_cuda_geometry_release(value);}
        } output;
        cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;
        std::exception_ptr error;
        std::thread worker([&] {
            try {
                status=input.gather(&output.value,stats,diagnostic);
            } catch(...) {
                error=std::current_exception();
            }
            done.store(true,std::memory_order_release);
        });
        Join join{worker};
        fault.pending(&done);
        const bool blocked=!done.load(std::memory_order_acquire);
        const bool retained=!fault.info(2) && !fault.info(3);
        cugeo_geometry_cuda_test_fence_release();
        worker.join();
        cugeo::geometry::cuda::geometry result(std::exchange(output.value,nullptr));
        if(error)std::rethrow_exception(error);
        expect(blocked && status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && diagnostic.status==status && !result,
               "CONTRACT gather checked retirement");
        expect(std::strcmp(diagnostic.message,"injected pending stream fence failure")==0,
               "gather retirement original diagnostic");
        expect(retained && fault.info(2) && !fault.info(3) && !fault.info(4),
               "gather storage retired before release");
        expect(fault.info(native_fence::copies) && fault.info(native_fence::fences) &&
                   fault.info(native_fence::diagnostics),"SETUP gather native interception");
        expect(context->owned==owned && context->host_reserved==host,"gather failure reservations");
        std::cout<<"gather checked retirement mode=6 pending_work PASS\n";
    }
    auto retry=input.gather(stats);
    input.verify(retry);
    retry.reset();
    expect(context->owned==owned && context->host_reserved==host,"gather retry reservations");
}
// The local destination ends before the caller's Buffer/Drain unwind. A
// Buffer cleanup fence therefore cannot hide a missing host retirement fence.
void read_packet(cc::Context* context,const void* device,Packet& result) {
    cugeo_geometry_cuda_stats stats{};
    cc::ContextWorkspace workspace(context,&stats);
    Packet temporary;
    void* retained=workspace.allocate(context->granularity);
    cc::stream_check(context,cugeo_geometry_cuda_rt_runtime_copy(retained,device,sizeof(temporary.words),3,context->stream));
    workspace.release(retained);
    workspace.download(temporary.words.data(),retained,sizeof(temporary.words));
    result.words=temporary.words;
}
void roundtrip(Fixture& fixture) {
    auto* context=fixture.context;
    cc::Scope scope(context);
    const auto owned=context->owned,host=context->host_reserved;
    uint64_t identity=0,granularity=0;
    cc::check(cugeo_geometry_cuda_rt_runtime_identity(&identity,&granularity));
    expect(identity==reinterpret_cast<uint64_t>(context->context) && granularity==context->granularity,
           "private provider and compiled runtime use different CUDA state");
    expect(cugeo_geometry_cuda_rt_runtime_copy(nullptr,nullptr,1,0,context->stream)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "disarmed real copy lost typed descriptor failure");
    expect(std::strcmp(cugeo_geometry_cuda_rt_query_error(),"invalid transfer descriptor")==0,"disarmed error did not forward to real runtime state");
    const std::array<uint64_t,4> expected={17,29,43,71};
    {
        cc::Buffer first(context,sizeof(expected)),second(context,sizeof(expected));
        cc::Drain drain{context};
        cc::upload(context,first.address,expected.data(),sizeof(expected));
        cc::stream_check(context,cugeo_geometry_cuda_rt_runtime_copy(second.address,first.address,sizeof(expected),3,context->stream));
        Packet actual;
        read_packet(context,second.address,actual);
        drain.retire();
        expect(actual.words==expected,"disarmed real provider copies changed caller payload");
    }
    expect(context->owned==owned && context->host_reserved==host,"disarmed buffers failed to restore accounting");
}
void pending_failure(Fixture& fixture,int mode,bool drain_only=false) {
    auto* context=fixture.context;
    const auto owned=context->owned,host=context->host_reserved;
    Fault fault(mode,context->stream);
    expect(bool(fault.info(6))==after_copy_requested,"fault gate mode differs from the requested pending-copy proof");
    std::atomic<bool> done{false},published{false};
    cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;
    cugeo_geometry_cuda_diagnostic diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    std::thread worker([&]{
        cc::Scope scope(context);
        {
        const std::array<uint64_t,4> input={17,29,43,71};
        cc::Buffer first(context,sizeof(input)),second(context,sizeof(input));
        status=cc::guarded(&diagnostic,[&]{
            cc::Drain drain{context};
            cc::upload(context,first.address,input.data(),sizeof(input));
            if(mode!=5)cc::synchronize(context);
            if(mode==8 || mode==5){
                const auto copied=cugeo_geometry_cuda_rt_runtime_copy(second.address,first.address,sizeof(input),3,context->stream);
                if(drain_only)cc::check(copied);
                else cc::stream_check(context,copied);
            } else {
                Packet output;
                read_packet(context,first.address,output);
            }
            drain.retire();
            published=true;
        });
        }
        done=true;
    });
    Join join{worker};
    fault.pending();
    const bool blocked=!done.load()&&!published.load();
    const bool retained=!fault.info(2)&&!fault.info(3);
    const bool destination=mode==8 || mode==5 || fault.info(native_fence::destination);
    cugeo_geometry_cuda_test_fence_release();
    worker.join();
    expect(!fault.info(native_fence::early_host),"temporary host destination ended before retirement");
    expect(fault.info(2)&&!fault.info(3)&&!fault.info(4),"device buffers released before a real retirement fence");
    expect(blocked,"failed provider published or returned before retirement");
    expect(retained,"device storage ended before retirement");
    expect(destination,"pending D2H did not register its exact destination");
    const bool copied_error=mode==7 || mode==8;
    expect(bool(fault.info(native_fence::copy_errors))==copied_error,"provider copy-error path differs from the selected failure");
    expect(status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && diagnostic.status==status,"provider lost original typed failure");
    expect(std::strcmp(diagnostic.message,"injected pending stream fence failure")==0,"retirement replaced original diagnostic");
    expect(!published,"failed provider published output");
    expect(fault.info(native_fence::copies)&&fault.info(native_fence::fences)&&
           fault.info(native_fence::diagnostics)&&fault.info(native_fence::frees),
           "copy/fence/diagnostic/free binding was not reached");
    expect(context->owned==owned && context->host_reserved==host,"failed provider leaked owned or host reservations");
    std::cout<<"provider mode="<<mode<<" drain_only="<<drain_only<<" gate="<<(!fault.info(6) && (mode==1 || mode==7)?"before_copy_pending_D2H":"pending_work")<<" PASS\n";
}
void leases(Fixture& fixture) {
    sample_data input;
    sample_initialize(&input);
    auto geometry=cugeo::geometry::cuda::upload(fixture.handle,input.point_desc);
    auto* context=fixture.context;
    cc::Scope scope(context);
    CUstream stream=nullptr;
    cc::driver(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    struct Stream {CUstream value;~Stream(){cuStreamDestroy(value);}} stream_owner{stream};
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
    cugeo_geometry_cuda_device_lease* lease=nullptr;
    const auto host=context->host_reserved,owned=context->owned;
    {
        Fault fault(3,nullptr);
        const auto events=fault.info(5);
        expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.get(),stream,&view,&lease,&diagnostic)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !lease,
               "event publication failure published a geometry lease");
        expect(!view.states&&!view.length&&!view.bytes,"failed readiness published a geometry view");
        expect(fault.info(0)&&fault.info(5)==events,"failed readiness event was not intercepted and destroyed");
        expect(fault.info(native_fence::creates)&&fault.info(native_fence::destroys),
               "real geometry readiness create/destroy binding was not reached");
        expect(context->host_reserved==host && context->owned==owned,"failed readiness publication leaked accounting");
    }
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.get(),stream,&view,&lease,&diagnostic),diagnostic);
    const auto live_host=context->host_reserved;
    geometry.reset();
    expect(cugeo_geometry_cuda_rt_runtime_test_delay(stream,0)==0,"consumer delay warmup failed");
    cc::driver(cuStreamSynchronize(stream));
    {
        Fault fault(2,stream);
        expect(cugeo_geometry_cuda_rt_runtime_test_delay(stream,100)==0,"consumer work submission failed");
        expect(cugeo_geometry_cuda_device_lease_release(lease,&diagnostic)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && fault.info(0),"consumer fence failure did not retain retryable lease");
        expect(cuStreamQuery(stream)==CUDA_ERROR_NOT_READY,"consumer work was not pending at failed release");
        expect(context->host_reserved==live_host && context->owned==owned,"failed release retired live accounting");
        std::array<uint8_t,7> states{};
        cc::driver(cuMemcpyDtoHAsync(states.data(),reinterpret_cast<CUdeviceptr>(view.states),states.size(),stream));
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_device_lease_release(lease,&diagnostic),diagnostic);
        lease=nullptr;
        expect(std::equal(states.begin(),states.end(),input.point_states),"geometry payload lost through consumer release retry");
    }
    expect(!context->owned&&!context->host_reserved,"final consumer release did not restore accounting");
}
}
int wkb_private_test(const char* mode);
int main(int argc,char** argv) {
    if (argc==2 && std::strncmp(argv[1],"--wkb-",6)==0) return wkb_private_test(argv[1]+6);
    try {
        if(argc==2 && std::strcmp(argv[1],"--after-copy")==0){
            after_copy_requested=true;
            setenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY","1",1);
        } else {
            expect(argc==1,"unknown private runtime control argument");
            unsetenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY");
        }
        gather_accounting();
        gather_retirement();
        Fixture fixture;
        roundtrip(fixture);
        for(int mode:{1,7,8,5}){
            pending_failure(fixture,mode);
            roundtrip(fixture);
        }
        pending_failure(fixture,8,true);
        roundtrip(fixture);
        leases(fixture);
        expect(!fixture.context->owned&&!fixture.context->host_reserved,"final context retained reservations");
        std::cout<<"private actual-runtime fault binding checks="<<checks<<" PASS\n";
    } catch(const std::exception& error){
        std::cerr<<"FAIL: "<<error.what()<<'\n';
        return 1;
    }
}
