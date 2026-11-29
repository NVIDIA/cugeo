// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/api/api_internal.hpp"
#include "../../src/providers/cuda_cpp_internal.hpp"
#include "native_fence.hpp"
#define CUGEO_GEOMETRY_CUDA_SELECTED_RELATE_NO_MAIN
#include "../sdk/selected_relate.cpp"

namespace cc=cugeo_geometry_cuda::cuda_cpp;
namespace {
void control_reads(Device& d,const s::geometry& point,bool extra) {
    for(uint64_t count:{uint64_t(0),uint64_t(1),uint64_t(4099)}) {
        Maps maps(d,std::vector<uint64_t>(count,0),std::vector<uint64_t>(count,0));
        auto selection=maps.selection(d);auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
        auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();auto stats=s::descriptor<cugeo_geometry_cuda_stats>();cugeo_geometry_cuda_result* raw=nullptr;
        auto* context=static_cast<cc::Context*>(d.context.get()->state);
        native_fence::Fault observe(0,context->stream);
        s::check(cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),point.get(),point.get(),&request,&selection,&raw,&stats,&diag),diag);
        s::result result(raw);
        if(extra && count) {
            uint8_t byte=0;cc::Scope scope(context);
            cc::download(context,&byte,static_cast<cc::Result*>(raw->state)->values,1);cc::synchronize(context);
        }
        const auto copies=observe.info(native_fence::copies),reads=observe.info(native_fence::reads),waits=observe.info(native_fence::fences);
        std::cout<<"control count="<<count<<" actual_copies="<<copies<<" actual_reads="<<reads<<" actual_waits="<<waits<<" scalar_reads="<<stats.scalar_reads<<" d2h_bytes="<<stats.d2h_bytes<<'\n';
        expect(reads==(count ? 1 : 0) && waits==1,"selected relation requires one control read and checked wait");
        expect(stats.scalar_reads==uint64_t(count!=0),"control transport accounting");
    }
}
void failed_retirement(Device& d,const s::geometry& point) {
    auto* context=static_cast<cc::Context*>(d.context.get()->state);
    Maps maps(d,{0},{0});auto selection=maps.selection(d);auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    for(int mode:{1,7,5}) {
        const auto owned=d.used();native_fence::Fault fault(mode,context->stream);
        auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* out=nullptr;
        cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;std::atomic<bool> done{false};
        std::thread worker([&]{status=cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),point.get(),point.get(),&request,&selection,&out,nullptr,&diag);done=true;});
        native_fence::Join join{worker};fault.pending(&done);
        const bool blocked=!done;cugeo_geometry_cuda_test_fence_release();worker.join();
        expect(blocked && status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !out,"failed control submission/fence returned before retirement or published output");
        expect(fault.info(2) && !fault.info(3) && !fault.info(4),"failed control work released device storage before retirement");
        expect(d.used()==owned,"failed control call leaked accounting");
        std::cout<<"retirement mode="<<mode<<" PASS\n";
    }
}
}
int main(int argc,char** argv) {try {
    expect(argc==2 || argc==3,"usage: private_selected_relate rows.tsv [--extra-read|--after-copy]");
    const bool extra=argc==3 && std::string(argv[2])=="--extra-read";
    if(argc==3 && std::string(argv[2])=="--after-copy")setenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY","1",1);
    else expect(argc==2 || extra,"unknown private relation control");
    const auto rows=load(argv[1]);Device device;
    auto it=std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="point_equal";});
    auto point=h::decode(device.context,{it->left},it->srid,CUGEO_GEOMETRY_CUDA_POINT);
    control_reads(device,point,extra);failed_retirement(device,point);
    std::cout<<"private selected relation PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
