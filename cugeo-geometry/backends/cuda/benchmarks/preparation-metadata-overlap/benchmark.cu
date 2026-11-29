// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "support.cuh"
#include "import.cuh"
#include <nvtx3/nvToolsExt.h>
#include <iomanip>
#include <iostream>

using namespace experiment;
namespace codec=metadata_encoding;
namespace {
struct Case {
    std::string name;uint64_t rows;
    std::array<std::vector<unsigned char>,6> owned;
    std::array<const void*,6> source{};uint64_t host_bytes=0;
};
Case make_case(const Fixture& fixture,unsigned kind){
    Case c;c.name=std::array<const char*,4>{"original_1m","heterogeneous_1m","last_mismatch_1m","original_1k_prefix"}[kind];
    c.rows=kind==3?1024:1000000;c.source=sources(fixture.zones());
    if(kind==1||kind==2){const auto counts=extents(c.rows);for(unsigned f=0;f<6;++f){const auto bytes=counts[f]*(f<3?8:1);
        c.owned[f].resize(bytes);std::memcpy(c.owned[f].data(),c.source[f],bytes);c.source[f]=c.owned[f].data();c.host_bytes+=c.owned[f].capacity();
        if(kind==2)c.owned[f][bytes-1]^=1;else for(uint64_t i=0;i<counts[f];++i){if(f<3){uint64_t v=(f==2?5:1)*i+i%2;std::memcpy(c.owned[f].data()+8*i,&v,8);}else c.owned[f][i]=static_cast<unsigned char>(f==3?i%3:(f==4?(i%2?6:3):i%4));}
    }}return c;
}
void emit(const cooperative::Result& r,const Case& c,const char* mode,int iteration,double verify_ms,uint64_t verified){
    std::cout<<"{\"case\":\""<<c.name<<"\",\"mode\":\""<<mode<<"\",\"iteration\":"<<iteration<<",\"phase\":\""<<(iteration?"warm":"first_after_readiness")
        <<"\",\"complete_import_ms\":"<<r.complete_ms<<",\"recognition_ms\":"<<r.recognition_ms<<",\"verification_ms\":"<<verify_ms<<",\"verified_bytes\":"<<verified
        <<",\"coordinate_h2d_bytes\":"<<r.coordinate_bytes<<",\"key_h2d_bytes\":"<<r.key_bytes<<",\"metadata_h2d_bytes\":"<<r.metadata.explicit_h2d_bytes
        <<",\"metadata_materialized_bytes\":"<<r.metadata.materialized_bytes<<",\"metadata_scanned_bytes\":"<<r.metadata.scanned_bytes<<",\"encoded_fields\":"<<r.metadata.encoded_fields
        <<",\"kernel_argument_bytes\":"<<r.metadata.kernel_argument_bytes<<",\"encoded_value_bytes\":"<<r.metadata.encoded_value_bytes
        <<",\"projection_launches\":"<<r.projection_launches<<",\"materialization_launches\":"<<r.metadata.custom_launches<<",\"last_chunk_vertices\":"<<r.last_chunk_vertices
        <<",\"recognition_slices\":"<<r.slices<<",\"cooperative_slices\":"<<r.cooperative_slices<<",\"cooperative_scanned_bytes\":"<<r.cooperative_scanned_bytes
        <<",\"remaining_scanned_bytes\":"<<r.remaining_scanned_bytes<<"}";
}
}
int main(int argc,char** argv){try{
    std::string library,input,layout;int process=0,warm=30;
    for(int i=1;i<argc;++i){require(i+1<argc,"missing argument");const std::string key=argv[i],value=argv[++i];
        if(key=="--library")library=value;else if(key=="--input")input=value;else if(key=="--layout")layout=value;
        else if(key=="--process")process=std::stoi(value);else if(key=="--warm-samples")warm=std::stoi(value);else throw std::runtime_error("unknown argument");}
    require(!library.empty()&&!input.empty()&&!layout.empty()&&warm>=0,"explicit frozen source required");
    check(cudaSetDevice(0));check(cudaFree(nullptr));Module module(library.c_str());Reference reference(module);
    auto phase=Clock::now();Fixture fixture(input,layout);const auto load_ms=milliseconds(phase);const auto reference_ms=reference.warm(fixture);
    phase=Clock::now();std::array<Case,4> cases{make_case(fixture,0),make_case(fixture,1),make_case(fixture,2),make_case(fixture,3)};
    std::vector<uint64_t> xy_readback(10000000);std::vector<unsigned char> readback(8000008);
    uint64_t host_bytes=fixture.physical_host_bytes+xy_readback.capacity()*8+readback.capacity();for(const auto& c:cases)host_bytes+=c.host_bytes;
    require(host_bytes<=host_cap,"host payload cap exceeded");const auto host_setup_ms=milliseconds(phase);
    const auto baseline=residency();require(baseline<device_cap&&200*MiB<=device_cap-baseline,"v2 rounded reservation exceeds fixed cap");
    phase=Clock::now();auto retained=std::make_unique<sx::DeviceArena>(),scratch=std::make_unique<sx::DeviceArena>();
    retained->reserve(184*MiB,184*MiB,0);scratch->reserve(16*MiB,16*MiB,0);
    auto* xy=retained->allocate<uint64_t>(10000000);std::array<void*,6> destination{};
    const auto capacity=extents(1000000);for(unsigned i=0;i<6;++i)destination[i]=retained->allocate<unsigned char>(capacity[i]*(i<3?8:1));
    auto* output_keys=retained->allocate<int64_t>(1000000);auto* output_valid=retained->allocate<uint8_t>(1000000);
    const auto allocation_ms=milliseconds(phase);const auto peak=residency();require(peak<=device_cap,"allocated state exceeds cap");
    // Separate readiness for unchanged projection and metadata kernels; no full
    // recognition is credited or run during readiness.
    const auto z=fixture.zones();std::array<codec::Span,6> readiness{};
    for(unsigned i=0;i<6;++i)readiness[i]={static_cast<codec::Field>(i),cases[0].source[i],uint64_t(i<3?8:1),destination[i],uint64_t(i<3?8:1),1};
    phase=Clock::now();codec::run(readiness,true,nullptr,0);
    cooperative::import(z.coordinates,1,xy,scratch->phase_storage(),scratch->physical_bytes(),readiness,z.ids,z.id_valid,output_keys,output_valid,1,cooperative::Mode::Raw,nullptr);
    const auto readiness_ms=milliseconds(phase);
    std::cout<<std::setprecision(12)<<"{\"passed\":true,\"full_preparation_qualification\":false,\"process\":"<<process<<",\"warm_samples_per_arm_case\":"<<warm
        <<",\"fixture_load_ms\":"<<load_ms<<",\"reference_warmup_ms\":"<<reference_ms<<",\"reference_bag_passed\":true,\"kernel_readiness_ms\":"<<readiness_ms
        <<",\"common_host_setup_ms\":"<<host_setup_ms<<",\"common_allocation_ms\":"<<allocation_ms<<",\"host_reserved_payload_bytes\":"<<host_bytes
        <<",\"host_payload_cap\":"<<host_cap<<",\"device_cap\":"<<device_cap<<",\"runtime_baseline\":"<<baseline<<",\"observed_peak\":"<<peak
        <<",\"retained_physical_bytes\":"<<retained->physical_bytes()<<",\"scratch_physical_bytes\":"<<scratch->physical_bytes()<<",\"stream_policy\":\"legacy_default\",\"staging_view_bytes\":8388608,\"extra_device_allocation_bytes\":0,\"stack_state_bytes\":"<<sizeof(cooperative::State)<<",\"samples\":[";
    bool comma=false;
    for(int iteration=0;iteration<=warm;++iteration)for(const auto& c:cases)for(int order=0;order<3;++order){
        const int base=(process+iteration)%3,selected=(base+((process+iteration)%2?-order:order)+3)%3;
        const auto mode=static_cast<cooperative::Mode>(selected);const char* name=std::array<const char*,3>{"raw","sequential","cooperative"}[selected];
        const auto counts=extents(c.rows);std::array<codec::Span,6> spans{};
        for(unsigned i=0;i<6;++i)spans[i]={static_cast<codec::Field>(i),c.source[i],counts[i]*(i<3?8:1),destination[i],capacity[i]*(i<3?8:1),counts[i]};
        const auto label=c.name+"."+name+"."+std::to_string(iteration);nvtxRangePushA(label.c_str());
        const auto result=cooperative::import(z.coordinates,z.vertices,xy,scratch->phase_storage(),scratch->physical_bytes(),spans,z.ids,z.id_valid,output_keys,output_valid,c.rows,mode,nullptr);nvtxRangePop();
        require(result.coordinate_bytes==160000000&&result.projection_launches==20&&result.last_chunk_vertices==19264,"coordinate chunk sequence changed");
        require(result.metadata.encoded_fields==(selected&&c.name=="original_1m"?6:0),"field selection differs");
        phase=Clock::now();check(cudaMemcpy(xy_readback.data(),xy,80000000,cudaMemcpyDeviceToHost));
        for(uint64_t i=0;i<z.vertices;++i){uint64_t expected[2];std::memcpy(expected,z.coordinates+4*i,16);require(xy_readback[2*i]==expected[0]&&xy_readback[2*i+1]==expected[1],"XY bits differ");}
        uint64_t verified=80000000;
        auto verify=[&](const void* dst,const void* src,uint64_t bytes){check(cudaMemcpy(readback.data(),dst,bytes,cudaMemcpyDeviceToHost));require(std::memcmp(readback.data(),src,bytes)==0,"metadata/key bytes differ");verified+=bytes;};
        for(unsigned i=0;i<6;++i)verify(destination[i],c.source[i],spans[i].source_bytes);
        verify(output_keys,z.ids,c.rows*8);verify(output_valid,z.id_valid,c.rows);
        const auto verify_ms=milliseconds(phase);require(residency()<=device_cap,"sample exceeds fixed device cap");
        if(comma){std::cout<<',';}comma=true;emit(result,c,name,iteration,verify_ms,verified);
    }
    const auto before=residency();phase=Clock::now();scratch.reset();retained.reset();const auto device_cleanup_ms=milliseconds(phase);const auto after=residency();
    require(before>=after&&before-after==200*MiB,"physical pages remain after cleanup");
    phase=Clock::now();for(auto& c:cases)for(auto& data:c.owned)std::vector<unsigned char>().swap(data);std::vector<uint64_t>().swap(xy_readback);std::vector<unsigned char>().swap(readback);fixture.buffers.clear();const auto host_cleanup_ms=milliseconds(phase);
    std::cout<<"],\"common_device_cleanup_ms\":"<<device_cleanup_ms<<",\"common_host_cleanup_ms\":"<<host_cleanup_ms<<",\"released_physical_bytes\":"<<before-after<<",\"loaded_cuda_libraries\":[";
    comma=false;for(const auto& path:libraries()){if(comma){std::cout<<',';}comma=true;std::cout<<'"'<<path<<'"';}std::cout<<"]}\n";return 0;
}catch(const std::exception& e){std::cerr<<"overlap benchmark: "<<e.what()<<'\n';return 1;}}
