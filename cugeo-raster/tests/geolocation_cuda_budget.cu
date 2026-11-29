// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand device state qualification of the retained per-branch work contract.
#include "geolocation_planning.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <utility>
#include <vector>
using namespace geolocation_inverse;

struct RangeControl { unsigned count, block; double first, end; };
bool lattice_ranges(std::vector<RangeControl> &controls) {
  for(unsigned count : {2u,1022u,1023u,1024u,1025u,2046u,2047u,2048u,2049u}) {
    const double step=1./1.3;
    unsigned blocks=(count+1023)/1024;
    std::vector<std::pair<double,double>> reference(blocks+1);
    int previous=-1;
    double position=-step;
    for(;position<=double(count)+2*step;position+=step) {
      int block=int(position/1024);
      if(block!=previous) {
        if(previous>=0) reference[previous].second=position+step/10;
        reference[block].first=position;
        previous=block;
      }
    }
    reference[int(position/1024)].second=position+step/10;
    geolocation_planning::RangeCursor cursor(count);
    for(unsigned block=0;block<blocks;++block) {
      auto range=cursor.next();
      if(range.first!=reference[block].first || range.end!=reference[block].second) return false;
      controls.push_back({count,block,reference[block].first,reference[block].second});
    }
  }
  return !controls.empty();
}

__global__ void device_lattice_ranges(const RangeControl *controls,size_t count,unsigned *result) {
  for(size_t i=0;i<count;++i) {
    auto expected=controls[i];
    geolocation_planning::RangeCursor cursor(expected.count);
    geolocation_planning::Range actual{};
    for(unsigned block=0;block<=expected.block;++block) actual=cursor.next();
    if(actual.first!=expected.first || actual.end!=expected.end) { *result=70+unsigned(i); return; }
  }
  *result=0;
}

__global__ void retained_budget(double *storage, unsigned *result) {
  Arena arena{storage};
  Witness w{};
  const double nodes[4][2] = {{0,0},{0,1},{0,-0x1p-140},{1,2}};
  for (int n=0;n<4;++n) for(int k=0;k<2;++k) w.nodes[n][k]=nodes[n][k];
  w.query[0]=0x1p-280;
  w.kind=3;
  w.domain[0]={-1,1};
  // The positive root lies in (2^-211,2^-209). The parameter domain has
  // unit scale; pure bisection cannot reach it in128 updates; all saved brackets contain it.
  unsigned checkpoints=0;
  for (unsigned end : {64u,96u,128u}) {
    Point p(arena,w,checkpoints!=0);
    if (!p.recover()) { *result=1; return; }
    if (p.branch.updates != (checkpoints==0 ? 0u : checkpoints==1 ? 64u : 96u)) { *result=2; return; }
    while(p.branch.updates<end) if(!p.branch.refine(false)) { *result=3; return; }
    p.save(w);
    if (w.updates != end || arena.reason!=None || arena.exhausted) { *result=4; return; }
    ++checkpoints;
  }
  Point restored(arena,w,true);
  if(!restored.recover()) { *result=5; return; }
  bool continued=restored.branch.refine(false);
  *result = !continued && arena.reason==WorkLimit && restored.branch.updates==128 && !arena.exhausted ? 0 : 6;
}
__global__ void coordinate_origin(double *storage,unsigned *result) {
  Arena arena{storage};
  Witness w{};
  const double nodes[4][2]={{499995,81.25},{500005,81.25},{499995,68.75},{500005,68.75}};
  for(int n=0;n<4;++n) for(int k=0;k<2;++k) w.nodes[n][k]=nodes[n][k];
  w.query[0]=500000; w.query[1]=70;
  for(int k=0;k<2;++k) { w.axes[k]={0,1,0,2,false}; w.domain[k]={0,1}; }
  Witness roots[2];
  if(solve_cell(arena,w,roots)!=1) { *result=10; return; }
  w=roots[0];
  // The exact parameters are (1/2,9/10); registration maps both to zero.
  w.axes[0]={-2,.5,3,6,true}; w.axes[1]={-3,1.25,1,4,true};
  double out[2]={NAN,NAN}; Interval bounds[2];
  auto status=complete(arena,w,false,out,bounds,true);
  if(status || arena.reason || arena.exhausted) { *result=20+arena.reason; return; }
  for(int k=0;k<2;++k) if(out[k]!=0 || bounds[k].lo!=0 || bounds[k].hi!=0) {
    *result=30+k; return;
  }
  *result=0;
}
__global__ void finite_domain_planning(double *storage,unsigned *result) {
  unsigned compared=0;
  for(double coupling : {0x1p-8,0x1p-20,0x1p-40,0x1p-48}) {
    const double x[4]={0,1,0,2},y[4]={0,0,1,1+coupling};
    GeolocationGrid grid{};grid.x={x,16,8,1,0};grid.y={y,16,8,1,0};
    grid.node_width=grid.node_height=grid.source_width=grid.source_height=2;
    grid.steps[0]=grid.steps[1]=1;
    for(double u : {.25,.5,.75}) {
      const double v=1-u;
      // X=u(1+v), Y=v(1+coupling*u). Positive Jacobian gives one root in the cell;
      // the other quadratic root lies outside its finite parameter domain.
      geolocation_planning::Pair target{u*(1+v),v*(1+coupling*u)},observed;
      Arena arena{storage};
      int code=geolocation_planning::quad(arena,grid,false,0,0,target,observed,true);
      if(code!=1 || arena.reason || arena.exhausted || !isfinite(observed.x) || !isfinite(observed.y) ||
         fabs(observed.x-u)>1e-7 || fabs(observed.y-v)>1e-7) {
        printf("finite-domain inverse failure: coupling %.17g query %.17g/%.17g status %d reason %u\n",
               coupling,u,v,code,arena.reason);
        *result=300+arena.reason;return;
      }
      ++compared;
    }
  }
  printf("geolocation finite-domain planning: %u independent inverse queries\n",compared);
  *result=0;
}
__global__ void overlapping_cells(double *storage,unsigned *result) {
  Arena arena{storage};
  const double x[6]={0,1,0,1,0,1}, y[6]={0,0,1,1,0,0};
  GeolocationGrid grid{};
  grid.x={x,2*sizeof(double),sizeof(double),1,0};
  grid.y={y,2*sizeof(double),sizeof(double),1,0};
  grid.node_width=grid.source_width=2;
  grid.node_height=grid.source_height=3;
  grid.steps[0]=grid.steps[1]=1;
  const double target[2]={.5,.5};
  double output[2]; Interval bounds[2];
  // Each row strip has an exact root: (1/2,1/2) and (1/2,3/2).
  uint8_t status=query(arena,grid,target,false,output,bounds);
  *result=status==3 && arena.classification==2 && !arena.exhausted ? 0 : 40+status;
}
__global__ void geometry_endpoints(double *storage,unsigned *result) {
  const double x[4]={-.5,.5,-.5,1.5},y[4]={-.5,.5,.5,4.5};
  GeolocationGrid grid{}; grid.x={x,16,8,1,0};grid.y={y,16,8,1,0};
  grid.node_width=grid.node_height=grid.source_width=grid.source_height=2;
  grid.steps[0]=grid.steps[1]=1;
  Arena arena{storage};
  for(int exponent : {30,60,90}) {
    // X=(u-1/2)+uv, Y=(u-1/2)+v+3uv. These exact dyadic inputs
    // give the independent virtual-edge root u=1/2, v=-2^-exponent.
    const double v=ldexp(1.,-exponent);
    geolocation_planning::Pair out;
    arena.reason=None;
    int code=geolocation_planning::quad(arena,grid,false,0,-1,{-v*.5,-v*2.5},out,true);
    if(code!=1 || arena.reason || fabs(out.x-.5)>0x1p-52 || fabs(out.y/v+1)>0x1p-50) {
      *result=60+arena.reason;return;
    }
  }
  *result=0;
}
__global__ void negative_seed_edge(unsigned *result) {
  const double x[4]={0,100,0,100},y[4]={0,0,100,100};
  GeolocationGrid grid{}; grid.x={x,16,8,1,0}; grid.y={y,16,8,1,0};
  grid.node_width=grid.node_height=2;grid.steps[0]=grid.steps[1]=1;
  GeolocationPlanningInfo info{};info.transform[1]=1;info.transform[5]=-1;
  for(int axis=0;axis<2;++axis) {
    float a=3,b=3,total=1;
    double u=axis ? .2 : -1./1.3,v=axis ? -1./1.3 : .2;
    // Truncation selects node(0,0). The proposed average selects node(1,1),
    // whose 100-unit separation exceeds the two-unit closeness window.
    geolocation_planning::update_seed(grid,info,u,v,.5,a,b,total);
    if(a!=3 || b!=3 || total!=1) { *result=50+axis; return; }
  }
  *result=0;
}
__global__ void translated_vertices(double *storage,unsigned *result) {
  const double shifts[]={1e-11,1e-12,1e-50,1e-100,1e-300,0x1p-1074};
  for(double epsilon : shifts) for(int sx : {-1,1}) for(int sy : {-1,1}) {
    double x[4]={sx*epsilon,1+sx*epsilon,sx*epsilon,1.25+sx*epsilon};
    double y[4]={sy*epsilon,sy*epsilon,1+sy*epsilon,1.5+sy*epsilon};
    GeolocationGrid grid{};grid.x={x,16,8,1,0};grid.y={y,16,8,1,0};
    grid.node_width=grid.node_height=2;grid.source_width=8;grid.source_height=9;
    grid.offsets[0]=-1;grid.offsets[1]=4;grid.steps[0]=2;grid.steps[1]=-3;grid.center=1;
    // Each encoded vertex is exactly the image of its integer local parameter.
    // The positive Jacobian preserves the isolated root at every corner.
    for(int n=0;n<4;++n) {
      Arena arena{storage};geolocation_planning::Pair out;
      int code=geolocation_planning::quad(arena,grid,false,0,0,{x[n],y[n]},out,true);
      double ex=-1+2*((n&1)+.5),ey=4-3*((n>>1)+.5);
      if(code!=1 || arena.reason || arena.exhausted || out.x!=ex || out.y!=ey) {
        *result=80+arena.reason;return;
      }
    }
  }
  *result=0;
}
__global__ void ordered_completion(double *storage,unsigned *result) {
  for(double exact : {0x1p-1000,0x1p-1074}) {
    Arena arena{storage};arena.dyadic=true;
    Witness w{};
    const double nodes[4][2]={{0,0},{1,0},{0,1},{1,1}};
    for(int n=0;n<4;++n) for(int k=0;k<2;++k) w.nodes[n][k]=nodes[n][k];
    w.query[0]=exact;w.query[1]=.5;w.axes[0]={0,1,0,2,false};
    Point p(arena,w);
    if(!p.recover()) {*result=100+arena.reason;return;}
    // F(u,v)=(u,v), so the encoded query supplies its exact source coordinate.
    double coordinate=NAN;Interval certified{};
    bool ok=materialize(p,0,w.axes[0],{0,1},Footprint{},false,NAN,true,
                        coordinate,certified,true);
    if(!ok || arena.reason || arena.exhausted || fabs(coordinate-exact)>0x1p-52 ||
       certified.lo>exact || certified.hi<exact) {
      *result=110+arena.reason;return;
    }
  }
  *result=0;
}
__global__ void retry_budget(double *storage,unsigned *result) {
  Arena arena{storage}; unsigned updates[2]={};
  RefinementScope scope(arena,updates);
  Witness w{};
  const double nodes[4][2]={{0,0},{0,1},{0,-0x1p-140},{1,2}};
  for(int n=0;n<4;++n) for(int k=0;k<2;++k) w.nodes[n][k]=nodes[n][k];
  w.query[0]=0x1p-280; w.kind=3; w.domain[0]={-4,4};
  {
    Point p(arena,w);
    if(!p.recover()) {*result=120+arena.reason;return;}
    for(int n=0;n<17;++n) if(!p.branch.refine(false)) {*result=130+arena.reason;return;}
  }
  arena.dyadic=true;
  Point p(arena,w);
  if(!p.recover() || p.branch.updates!=17) {*result=140+arena.reason;return;}
  // The positive root lies below 2^-209. Neither unit-scale bracket can
  // isolate it in the remaining pure bisections; representation adds no work.
  while(p.branch.updates<128) if(!p.branch.refine(false)) {*result=150+arena.reason;return;}
  bool continued=p.branch.refine(false);
  *result=!continued && arena.reason==WorkLimit && updates[1]==128 && !updates[0] &&
          !arena.exhausted ? 0 : 160+arena.reason;
}
__global__ void underflow_execution(double *storage,unsigned *result) {
  const double tiny=__longlong_as_double(1);
  const double x0[8]={0,tiny,3,4,0,tiny,3,4};
  const double y0[8]={0,0,2,2,0,0,3,3};
  const double x1[6]={tiny,1,2,0,1,2},y1[6]={0,0,0,1,1,1};
  const double x2[4]={0,1,0,1},y2[4]={0,0,1,1};
  const double x3[4]={tiny,1,0,1};
  const double x4[4]={-tiny,1,.5,1.75},y4[4]={tiny,0,1,1.5};
  for(unsigned scenario=0;scenario<6;++scenario) for(bool bilinear : {false,true}) {
    Arena arena{storage};
    GeolocationGrid grid{};
    grid.node_width=grid.source_width=scenario==0?4:scenario==1?3:2;
    grid.node_height=grid.source_height=2;
    grid.x={scenario==0?x0:scenario==1?x1:scenario==3?x3:scenario==4?x4:x2,grid.node_width*8,8,1,0};
    grid.y={scenario==0?y0:scenario==1?y1:scenario==4?y4:y2,grid.node_width*8,8,1,0};
    grid.steps[0]=grid.steps[1]=scenario==2?tiny:scenario==5?-tiny:1.;
    grid.offsets[0]=grid.offsets[1]=scenario==2||scenario==5?1.:0.;
    const double q[2]={scenario==0?3.5:scenario==1?1.:scenario==2||scenario==5?.25:scenario==3?.5:.8125,scenario==0?2.5:scenario==2||scenario==5?.75:scenario==4?.625:.5};
    const double expected[2]={scenario==0?2.5:scenario==3||scenario==4?.5:1.,scenario==2||scenario==5?1.:.5};
    double output[2]; Interval bounds[2];
    // The first two strips in scenario0 have X<=3, so only the final affine
    // cell contains Q. Scenario1 has the same exact root on a shared edge.
    // Scenario2 maps (1/4,3/4) strictly above source coordinate1 on each axis.
    // Scenario3 has u=(1/2-tiny/2)/(1-tiny/2), v=1/2 inside the tiny-node cell.
    // Scenario4 has P(1/2)=-15*tiny/32, P'>1 near1/2, and v<1/2;
    // both recovery denominators stay above1/4 on the complete-cell band.
    // Scenario5 reverses registration, placing both source values below1.
    uint8_t status=query(arena,grid,q,bilinear,output,bounds);
    if(status || arena.reason || arena.exhausted) {
      printf("underflow scenario %u method %u: status %u reason %u exhausted %u\n",scenario,unsigned(bilinear),unsigned(status),arena.reason,unsigned(arena.exhausted));
      *result=200+10*scenario+arena.reason; return;
    }
    for(int k=0;k<2;++k) {
      bool wrong=scenario<2 ? output[k]!=expected[k] :
        !isfinite(output[k]) || fabs(output[k]-expected[k])>2e-10 || floor(output[k])!=(scenario==2?1.:0.);
      if(wrong) {
        printf("underflow scenario %u method %u axis %d: coordinate %.17g expected %.17g\n",scenario,unsigned(bilinear),k,output[k],expected[k]);
        *result=240+2*scenario+k; return;
      }
      if(scenario==4 && bilinear && !k && output[k]<=.5) { *result=249; return; }
      double lo=expected[k],hi=expected[k];
      if(scenario==2) hi=__longlong_as_double(0x3ff0000000000001ULL);
      if(scenario==3 && !k) lo=__longlong_as_double(0x3fdfffffffffffffULL);
      if(scenario==4) {
        if(k) lo=__longlong_as_double(0x3fdfffffffffffffULL);
        else hi=__longlong_as_double(0x3fe0000000000001ULL);
      }
      if(scenario==5) lo=__longlong_as_double(0x3fefffffffffffffULL);
      if(bounds[k].lo>lo || bounds[k].hi<hi) { *result=250+2*scenario+k; return; }
      const double infinity=__longlong_as_double(0x7ff0000000000000ULL);
      if(bounds[k].lo<nextafter(output[k],-infinity) || bounds[k].hi>nextafter(output[k],infinity) ||
         (bounds[k].lo==bounds[k].hi && output[k]!=bounds[k].lo)) { *result=270+2*scenario+k; return; }
    }
  }
  *result=0;
}

int main() {
  std::vector<RangeControl> controls;
  if(!lattice_ranges(controls)) { std::fputs("lattice range failure\n",stderr); return 1; }
  double *arena=nullptr;
  unsigned *result=nullptr, observed=99;
  auto check=[](cudaError_t code) { if(code!=cudaSuccess) { std::fprintf(stderr,"CUDA error %d\n",int(code)); return false; } return true; };
  if(!check(cudaMalloc(&arena,worker_bytes)) || !check(cudaMalloc(&result,sizeof(unsigned)))) return 1;
  RangeControl *device_controls=nullptr;
  if(!check(cudaMalloc(&device_controls,controls.size()*sizeof(RangeControl))) ||
     !check(cudaMemcpy(device_controls,controls.data(),controls.size()*sizeof(RangeControl),cudaMemcpyHostToDevice))) return 1;
  device_lattice_ranges<<<1,1>>>(device_controls,controls.size(),result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost)) ||
     !check(cudaFree(device_controls))) return 1;
  if(observed) {std::fprintf(stderr,"device lattice range failure %u\n",observed);return 1;}
  retained_budget<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"retained budget failure %u\n",observed); return 1;}
  retry_budget<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"arithmetic retry budget failure %u\n",observed);return 1;}
  coordinate_origin<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) { std::fprintf(stderr,"coordinate origin failure %u\n",observed); return 1; }
  finite_domain_planning<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) { std::fprintf(stderr,"finite-domain planning failure %u\n",observed); return 1; }
  overlapping_cells<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"overlapping cells failure %u\n",observed);return 1;}
  geometry_endpoints<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"geometry endpoints failure %u\n",observed);return 1;}
  negative_seed_edge<<<1,1>>>(result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"negative seed edge failure %u\n",observed);return 1;}
  translated_vertices<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) {std::fprintf(stderr,"translated vertex failure %u\n",observed);return 1;}
  ordered_completion<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  if(observed) { std::fprintf(stderr,"ordered completion failure %u\n",observed); return 1; }
  underflow_execution<<<1,1>>>(arena,result);
  if(!check(cudaGetLastError()) || !check(cudaMemcpy(&observed,result,sizeof(observed),cudaMemcpyDeviceToHost))) return 1;
  bool freed=check(cudaFree(result)) && check(cudaFree(arena));
  if(!freed || observed) { std::fprintf(stderr,"underflow execution failure %u\n",observed); return 1; }
  std::printf("geolocation lattice traversal: %zu independent host/device ranges\n",controls.size());
  std::puts("geolocation geometry endpoints: three independent dyadic roots");
  std::puts("geolocation seed edges: negative fractions retain truncation and closeness");
  std::puts("geolocation branch budget: 3 checkpoints, arithmetic retry and WorkLimit");
  std::puts("geolocation coordinate origin: exact source and singleton certificates");
  std::puts("geolocation complete candidates: two independently known roots remain ambiguous");
  std::puts("geolocation translated vertices: registered corners and finite coordinates");
  std::puts("geolocation ordered completion: independent tiny and subnormal source certificates");
  std::puts("geolocation underflow execution: excluded degenerate cells, shared-edge identity and subnormal registration");
}
