// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier; --rectangle adds a synthetic neighborhood, not a Sentinel product.
#include <cugeo/proj/experimental/device/transform.cuh>
#include <cuda_runtime.h>
#include "utm_wrapped_cases.hpp"
#include <cuda.h>
#include <proj.h>
#include <geodesic.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace dev = cugeo::proj::experimental::device_v1;
struct Input { double x, y; bool valid=true; };
static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static void check(cugeo_proj_error_code c, const cugeo_proj_error& e) { if (c != CUGEO_PROJ_SUCCESS) throw std::runtime_error(e.message); }
static cugeo_proj_buffer buffer(double* p, size_t n) { return {sizeof(cugeo_proj_buffer),0,p,n*sizeof(double),0,sizeof(double),n}; }
static cugeo_proj_status_buffer status_buffer(uint8_t* p, size_t n) { return {sizeof(cugeo_proj_status_buffer),0,p,n,0,1,n}; }
template<dev::direction Direction>
__global__ void device_rows(dev::utm_plan<Direction> plan, const Input* input, dev::result2d* output, size_t n) {
  const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) output[i]=dev::transform(plan,{input[i].x,input[i].y},input[i].valid);
}
static size_t comparisons[3]{}; static double maxima[3]{};
static bool boundary_rows=false, corrupt_oracle=false;
static bool quiet_nan(double x) { return (std::bit_cast<uint64_t>(x) & UINT64_C(0x7ff8000000000000)) == UINT64_C(0x7ff8000000000000); }
static double threshold_ulps(double longitude) {
  const double edge=(dev::detail::pi+1e-12)*(180./dev::detail::pi);
  return std::min(fabs(fabs(longitude)-edge),fabs(fabs(longitude)-(360.-edge))) /
      (std::nextafter(180.,INFINITY)-180.);
}
static size_t ambiguous[3]{}; static double maximum_threshold_ulps[3]{};
static void run(unsigned zone, bool south, bool inverse, const std::vector<Input>& corpus, bool require_success=false) {
  std::vector<Input> input=corpus;
  if(input.empty()) throw std::runtime_error("empty required corpus");
  const unsigned epsg=(south?32700:32600)+zone;
  const unsigned source=inverse?epsg:4326, target=inverse?4326:epsg;
  const auto plan=cugeo::proj::plan::from_epsg(source,target);
  const std::string expected_version=std::string("\"proj_version\": \"")+proj_info().version+"\"";
  if(plan.explain().find(expected_version)==std::string::npos) throw std::runtime_error("oracle/runtime identity mismatch");
  PJ_CONTEXT* context=proj_context_create();
  const std::string s="EPSG:"+std::to_string(source),t="EPSG:"+std::to_string(target);
  PJ* raw=proj_create_crs_to_crs(context,s.c_str(),t.c_str(),nullptr);
  PJ* oracle=raw?proj_normalize_for_visualization(context,raw):nullptr;
  if(raw) proj_destroy(raw);
  if(!oracle) throw std::runtime_error("required independent PROJ oracle unavailable");
  proj_log_level(context, PJ_LOG_NONE);
  if(boundary_rows) {
    auto neighbors=[&](double x,double y){for(double v:{std::nextafter(x,-INFINITY),x,std::nextafter(x,INFINITY)})input.push_back({v,y});};
    if(inverse) {
      const double edge=500000.+6378137.*dev::detail::wgs84_coefficients().qn*dev::detail::utm_maximum_conformal_easting;
      neighbors(edge,0.);neighbors(1000000.-edge,0.);
      if(zone==1||zone==60)for(double longitude:{-180.,180.})for(double latitude:{-80.,0.,80.}){
        proj_errno_reset(oracle);auto projected=proj_trans(oracle,PJ_INV,proj_coord(longitude,latitude,0,0));
        if(proj_errno(oracle)||!std::isfinite(projected.xy.x)||!std::isfinite(projected.xy.y))throw std::runtime_error("required antimeridian oracle failed");
        for(int ulps=-32;ulps<=32;++ulps){double x=projected.xy.x;for(int step=0;step<std::abs(ulps);++step)x=std::nextafter(x,ulps<0?-INFINITY:INFINITY);input.push_back({x,projected.xy.y});}
      }
      size_t thresholds=0;
      auto longitude_at=[&](double x,double y){
        proj_errno_reset(oracle);auto q=proj_trans(oracle,PJ_FWD,proj_coord(x,y,0,0));
        if(proj_errno(oracle)||!std::isfinite(q.xy.x)||!std::isfinite(q.xy.y))throw std::runtime_error("required threshold oracle failed");
        return q.xy.x;
      };
      for(double lat:{-85.,-80.,-60.,-30.,-1.,0.,1.,30.,60.,80.,85.})for(double lon:{-180.,180.}){
        proj_errno_reset(oracle);auto p=proj_trans(oracle,PJ_INV,proj_coord(lon,lat,0,0));
        if(proj_errno(oracle)||!std::isfinite(p.xy.x)||!std::isfinite(p.xy.y))continue;
        for(double step:{-1e-4,1e-4}){
          double a=p.xy.x,b=a+step;const bool side=std::signbit(longitude_at(a,p.xy.y));
          if(side==std::signbit(longitude_at(b,p.xy.y)))continue;
          while(true){double m=.5*(a+b);if(m==a||m==b)break;(std::signbit(longitude_at(m,p.xy.y))==side?a:b)=m;}
          double x=a;for(int k=0;k<256;++k)x=std::nextafter(x,-INFINITY);
          for(int k=0;k<513;++k){input.push_back({x,p.xy.y});x=std::nextafter(x,INFINITY);}
          ++thresholds;
        }
      }
      if(!thresholds)throw std::runtime_error("no required normalization thresholds");
    } else {
      auto accepted=[&](double x,double y){proj_errno_reset(oracle);auto r=proj_trans(oracle,PJ_FWD,proj_coord(x,y,0,0));return proj_errno(oracle)==0&&std::isfinite(r.xy.x)&&std::isfinite(r.xy.y);};
      size_t cutoffs=0;
      for(double lat:{0.,.1,2.5,-2.5,8.})for(double side:{-1.,1.})for(double start:{60.,120.}){
        double inside=-183.+6*zone+side*start,outside=-183.+6*zone+side*90.;
        if(accepted(outside,lat)||!accepted(inside,lat))continue;
        while(std::nextafter(inside,outside)!=outside){double middle=.5*(inside+outside);if(middle==inside||middle==outside)middle=std::nextafter(inside,outside);(accepted(middle,lat)?inside:outside)=middle;}
        neighbors(inside,lat);neighbors(outside,lat);++cutoffs;
      }
      if(!cutoffs)throw std::runtime_error("no required algorithmic boundary comparisons");
      for(double sign:{-1.,1.})for(double radians:{dev::detail::pi/2,dev::detail::pi/2+1e-12}){
        double lat=sign*radians*(180./dev::detail::pi);
        for(double v:{std::nextafter(lat,-INFINITY),lat,std::nextafter(lat,INFINITY)})input.push_back({-183.+6*zone+30.,v});
      }
      neighbors(10.*180./dev::detail::pi,1.);
    }
  }
  const size_t n=input.size(); std::vector<double> x(n),y(n),hx(n),hy(n),gx(n),gy(n);std::vector<uint8_t> hs(n),gs(n);
  for(size_t i=0;i<n;++i){x[i]=input[i].x;y[i]=input[i].y;}
  const bool masked=std::any_of(input.begin(),input.end(),[](const Input& row){return !row.valid;});
  const size_t bitmap_bytes=((n+31)/32)*4;
  std::vector<uint8_t> input_bits(bitmap_bytes,0),host_bits(bitmap_bytes),gpu_bits(bitmap_bytes);
  for(size_t i=0;i<n;++i)if(input[i].valid)input_bits[i/8]|=uint8_t(1u<<(i%8));
  cugeo_proj_bitmap host_input{sizeof(cugeo_proj_bitmap),0,input_bits.data(),bitmap_bytes,0,n};
  cugeo_proj_bitmap host_output{sizeof(cugeo_proj_bitmap),0,host_bits.data(),bitmap_bytes,0,n};
  cugeo_proj_error error{sizeof(error),0,{0}};
  cugeo_proj_transform_io host{};host.abi_size=sizeof(host);host.x=buffer(x.data(),n);host.y=buffer(y.data(),n);host.out_x=buffer(hx.data(),n);host.out_y=buffer(hy.data(),n);host.status=status_buffer(hs.data(),n);
  if(masked){host.input_validity=&host_input;host.output_validity=&host_output;}
  check(cugeo_proj_transform_host(plan.native_handle(),&host, 0, 0, nullptr, &error),error);
  double *dx,*dy,*ox,*oy;uint8_t* status;Input* di;dev::result2d* dout;
  check(cudaMalloc(&dx,n*sizeof(double)));check(cudaMalloc(&dy,n*sizeof(double)));check(cudaMalloc(&ox,n*sizeof(double)));check(cudaMalloc(&oy,n*sizeof(double)));check(cudaMalloc(&status,n));check(cudaMalloc(&di,n*sizeof(Input)));check(cudaMalloc(&dout,n*sizeof(dev::result2d)));
  cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  check(cudaMemcpyAsync(dx,x.data(),n*sizeof(double),cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(dy,y.data(),n*sizeof(double),cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(di,input.data(),n*sizeof(Input),cudaMemcpyHostToDevice,stream));
  uint8_t *device_input_bits=nullptr,*device_output_bits=nullptr;
  cugeo_proj_bitmap device_input{},device_output{};
  if(masked){
    check(cudaMalloc(&device_input_bits,bitmap_bytes));check(cudaMalloc(&device_output_bits,bitmap_bytes));
    check(cudaMemsetAsync(device_output_bits,0,bitmap_bytes,stream));
    check(cudaMemcpyAsync(device_input_bits,input_bits.data(),bitmap_bytes,cudaMemcpyHostToDevice,stream));
    device_input={sizeof(cugeo_proj_bitmap),0,device_input_bits,bitmap_bytes,0,n};
    device_output={sizeof(cugeo_proj_bitmap),0,device_output_bits,bitmap_bytes,0,n};
  }
  cugeo_proj_transform_io io{};io.abi_size=sizeof(io);io.x=buffer(dx,n);io.y=buffer(dy,n);io.out_x=buffer(ox,n);io.out_y=buffer(oy,n);io.status=status_buffer(status,n);
  if(masked){io.input_validity=&device_input;io.output_validity=&device_output;}
  CUcontext current=nullptr;if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS)throw std::runtime_error("no current CUDA context");
  cugeo_proj_prepared* prepared=nullptr;cugeo_proj_workspace* workspace=nullptr;cugeo_proj_execution* execution=nullptr;
  check(cugeo_proj_prepare_cuda(plan.native_handle(),reinterpret_cast<uintptr_t>(current), nullptr, 0, 0, nullptr, &prepared,&error),error);check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr, &workspace,&error),error);check(cugeo_proj_enqueue(prepared,workspace,&io,reinterpret_cast<uintptr_t>(stream),&execution,&error),error);check(cugeo_proj_execution_wait(execution,&error),error);
  if(zone==17&&!south&&inverse){
    cugeo_proj_execution_release(execution);execution=nullptr;
    cudaGraph_t graph;cudaGraphExec_t graph_execution;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    check(cugeo_proj_enqueue(prepared,workspace,&io,reinterpret_cast<uintptr_t>(stream),&execution,&error),error);
    check(cudaStreamEndCapture(stream,&graph));check(cudaGraphInstantiate(&graph_execution,graph,0));
    check(cudaGraphLaunch(graph_execution,stream));check(cugeo_proj_execution_wait(execution,&error),error);
    check(cudaGraphExecDestroy(graph_execution));check(cudaGraphDestroy(graph));
  }
  check(cudaMemcpy(gx.data(),ox,n*sizeof(double),cudaMemcpyDeviceToHost));check(cudaMemcpy(gy.data(),oy,n*sizeof(double),cudaMemcpyDeviceToHost));check(cudaMemcpy(gs.data(),status,n,cudaMemcpyDeviceToHost));
  if(inverse) device_rows<<<(n+255)/256,256,0,stream>>>(dev::utm_plan<dev::direction::inverse>::from(plan.ref()),di,dout,n);
  else device_rows<<<(n+255)/256,256,0,stream>>>(dev::utm_plan<dev::direction::forward>::from(plan.ref()),di,dout,n);
  check(cudaGetLastError());check(cudaStreamSynchronize(stream));std::vector<dev::result2d> device(n);check(cudaMemcpy(device.data(),dout,n*sizeof(dev::result2d),cudaMemcpyDeviceToHost));
  if(masked)check(cudaMemcpy(gpu_bits.data(),device_output_bits,bitmap_bytes,cudaMemcpyDeviceToHost));
  geod_geodesic geod;geod_init(&geod,6378137.,1./298.257223563);
  for(size_t i=0;i<n;++i){
    proj_errno_reset(oracle);auto expected=proj_trans(oracle,PJ_FWD,proj_coord(x[i],y[i],0,0));if(corrupt_oracle)expected.xy.x+=1e-3;const int code=proj_errno(oracle);
    const bool finite=std::isfinite(expected.xy.x)&&std::isfinite(expected.xy.y);
    uint8_t wanted=code==0&&finite?0:(code==2049||code==2050?3:4);
    if(!std::isfinite(x[i])||!std::isfinite(y[i])) wanted=2;
    if(!input[i].valid)wanted=CUGEO_PROJ_ROW_NULL_INPUT;
    if(masked && (((host_bits[i/8]>>(i%8))&1)!=unsigned(input[i].valid) ||
                  ((gpu_bits[i/8]>>(i%8))&1)!=unsigned(input[i].valid)))
      throw std::runtime_error("wrong public output validity");
    if(require_success&&wanted!=0)throw std::runtime_error("required regression oracle did not succeed");
    const double ax[]={hx[i],gx[i],device[i].coordinate.x},ay[]={hy[i],gy[i],device[i].coordinate.y};
    const uint8_t statuses[]={hs[i],gs[i],uint8_t(device[i].status)};
    if(device[i].output_valid!=unsigned(input[i].valid))throw std::runtime_error("wrong device validity");
    for(size_t surface=0;surface<3;++surface){
      if(statuses[surface]!=wanted){std::fprintf(stderr,"status zone=%u south=%d inverse=%d row=%zu input=(%.17g,%.17g) surface=%zu actual=%u expected=%u proj=%d all=(%u,%u,%u)\n",zone,south,inverse,i,x[i],y[i],surface,statuses[surface],wanted,code,hs[i],gs[i],uint8_t(device[i].status));throw std::runtime_error("status mismatch");}
      if(wanted==0){if(inverse&&fabs(ax[surface]-expected.xy.x)>180){
          const double ulps=std::max(threshold_ulps(ax[surface]),threshold_ulps(expected.xy.x));
          if(!(ulps<=4)){std::fprintf(stderr,"normalization EPSG:%u surface=%zu input=(%.17g,%.17g) actual=%.17g expected=%.17g\n",source,surface,x[i],y[i],ax[surface],expected.xy.x);throw std::runtime_error("longitude normalization mismatch");}
          ++ambiguous[surface];maximum_threshold_ulps[surface]=std::max(maximum_threshold_ulps[surface],ulps);
        }double metres;if(inverse)geod_inverse(&geod,expected.xy.y,expected.xy.x,ay[surface],ax[surface],&metres,nullptr,nullptr);else metres=std::hypot(ax[surface]-expected.xy.x,ay[surface]-expected.xy.y);
        if(!std::isfinite(metres)||metres>1e-6){std::fprintf(stderr,"numeric zone=%u south=%d inverse=%d input=(%.17g,%.17g) surface=%zu error=%.17g\n",zone,south,inverse,x[i],y[i],surface,metres);throw std::runtime_error("horizontal numerical disagreement");}++comparisons[surface];maxima[surface]=std::max(maxima[surface],metres);
      }else if(!quiet_nan(ax[surface])||!quiet_nan(ay[surface]))throw std::runtime_error("failed row lacks NaNs");
    }
  }
  cugeo_proj_execution_release(execution);cugeo_proj_workspace_release(workspace);cugeo_proj_prepared_release(prepared);
  if(masked){check(cudaFree(device_input_bits));check(cudaFree(device_output_bits));}
  check(cudaStreamDestroy(stream));for(void* p:{(void*)dx,(void*)dy,(void*)ox,(void*)oy,(void*)status,(void*)di,(void*)dout})check(cudaFree(p));proj_destroy(oracle);proj_context_destroy(context);
}
int main(int argc,char** argv)try{
  int devices = 0;
  auto available = cudaGetDeviceCount(&devices);
  if (available == cudaSuccess && devices > 0) available = cudaSetDevice(0);
  if (available == cudaErrorNoDevice || available == cudaErrorInsufficientDriver ||
      (available == cudaSuccess && devices == 0)) {
    std::puts("SKIP no usable CUDA device");
    return 77;
  }
  check(available);
  std::printf("independent PROJ %s\n",proj_info().version);
  corrupt_oracle=argc>1&&std::string(argv[1])=="--bad-oracle";
  run(17,false,true,{{199980.,3100020.}},true);
  run(1,false,true,{{500000.,5e-6},{500000.,-5e-6},{500000.,std::nextafter(5e-6,0.)},{500000.,std::nextafter(5e-6,INFINITY)}},true);
  if(argc>1&&std::string(argv[1])=="--exact")return 0;
  boundary_rows=true;
  const bool wrapped_only=argc>1&&std::string(argv[1])=="--wrapped";
  for(unsigned zone=1;zone<=60;++zone)for(bool south:{false,true}){
    const double c=-183.+6*zone;std::vector<Input> geographic;
    for(double d:{-180.,-90.,-4.,-3.,0.,3.,4.,90.,180.})for(double lat:{-90.,-80.,-1.,-0.,0.,1.,84.,90.})for(double toward:{-double(INFINITY),0.,double(INFINITY)})geographic.push_back({toward==0?c+d:std::nextafter(c+d,toward),lat});
    for(double wrap:{-360.,360.})geographic.push_back({c+wrap,south?1.:-1.});
    if(!wrapped_only)run(zone,south,false,geographic);
    std::vector<Input> wrapped;
    for(const auto& point:wrapped_forward_cases(zone))wrapped.push_back({point[0],point[1]});
    run(zone,south,false,wrapped);
    wrapped.push_back({c,0.,false});
    wrapped.push_back({NAN,0.});wrapped.push_back({c,91.});
    run(zone,south,false,wrapped);
    if(wrapped_only)continue;
    std::vector<Input> projected;for(double x:{199980.,500000.,99999.,900001.,-1e7,1e7})for(double y:{-1e100,-1e8,-5e-6,0.,5e-6,3100020.,1e8,1e16,1e300,std::numeric_limits<double>::max()})projected.push_back({x,y});
    run(zone,south,true,projected);
    run(zone,south,false,{{NAN,0},{0,INFINITY},{1e300,1},{c,91}});
  }
  if(argc>1&&std::string(argv[1])=="--rectangle"){
    std::vector<Input> synthetic{{199980.,3100020.}};
    for(unsigned i=0;i<=200;++i)for(unsigned j=0;j<=200;++j)synthetic.push_back({150000.+1000*i,2950000.+1000*j});
    run(17,false,true,synthetic);
  }
  for(size_t i=0;i<3;++i){if(comparisons[i]==0)throw std::runtime_error("empty successful oracle comparison");std::printf("surface=%zu compared=%zu max_metres=%.17g\n",i,comparisons[i],maxima[i]);std::printf("normalization surface=%zu equivalent_wraps=%zu max_threshold_ulps=%.17g\n",i,ambiguous[i],maximum_threshold_ulps[i]);}
  return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
