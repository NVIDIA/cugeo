// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {
struct Field {
  const void *data;
  size_t width, height, row_stride, pixel_stride;
};
struct Parameters { Field inputs[12]; Field outputs[6]; };

__device__ float read(Field f, size_t x, size_t y) {
  const auto *p = static_cast<const unsigned char *>(f.data);
  return *reinterpret_cast<const float *>(p + (f.height == 1 ? 0 : y) * f.row_stride +
                                        (f.width == 1 ? 0 : x) * f.pixel_stride);
}
template<class T> __device__ void write(Field f, size_t x, size_t y, T value) {
  auto *p = static_cast<unsigned char *>(const_cast<void *>(f.data));
  *reinterpret_cast<T *>(p + y * f.row_stride + x * f.pixel_stride) = value;
}
unsigned blocks(Field f) {
  const size_t n = f.width * f.height;
  const size_t groups = n / 256 + (n % 256 != 0);
  return static_cast<unsigned>(groups < 65535 ? groups : 65535);
}
Parameters params(const Field *inputs, int ni, const Field *outputs, int no) {
  Parameters p{};
  for (int i=0; i<ni; ++i) p.inputs[i]=inputs[i];
  for (int i=0; i<no; ++i) p.outputs[i]=outputs[i];
  return p;
}
int finish(uintptr_t stream) {
  const auto status=cudaGetLastError();
  if (status != cudaSuccess) return static_cast<int>(status);
  return static_cast<int>(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}
template<class T,class P,class U,class S>
__device__ float inverse(T toa, P p, U t, S s) {
  const auto d=toa-p;const auto denominator=t+s*d;
  const bool valid=isfinite(toa) && isfinite(p) && isfinite(t) && isfinite(s) &&
    p>=0 && t>0 && s>=0 && s<1 && isfinite(denominator) && denominator>0;
  const float result=valid ? d/denominator : nanf("");
  return isfinite(result) ? result : nanf("");
}
__global__ void invert(Parameters p) {
  const Field out=p.outputs[0];
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<out.width*out.height; i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    const size_t x=i%out.width, y=i/out.width;
    write(out,x,y,inverse(read(p.inputs[0],x,y),read(p.inputs[1],x,y),
                          read(p.inputs[2],x,y),read(p.inputs[3],x,y)));
  }
}
__device__ bool indices(float vis, float sun, float height, float view, float azimuth,
                        float positions[5]) {
  if (!(isfinite(vis) && vis>=5 && vis<=120 && isfinite(sun) && sun>=0 && sun<=70 &&
        isfinite(height) && height>=0 && isfinite(view) && view>=0 && view<=10 &&
        isfinite(azimuth) && azimuth>=0 && azimuth<=180)) return false;
  const float visibility[8]={5,7,10,15,23,40,80,120};
  int lo=0;
  while (lo<6 && vis>visibility[lo+1]) ++lo;
  positions[0]=static_cast<float>(lo+(static_cast<double>(vis)-visibility[lo])/
                                     (visibility[lo+1]-visibility[lo]));
  positions[1]=static_cast<float>(sun/10.0);
  positions[2]=static_cast<float>(fmin(static_cast<double>(height),3.5)*2);
  positions[3]=static_cast<float>(view/10.0);
  positions[4]=static_cast<float>(azimuth/30.0);
  return true;
}
__device__ bool interpolate(const float *table, const float coordinates[5], float terms[6]) {
  float positions[5];
  if (!indices(coordinates[0],coordinates[1],coordinates[2],coordinates[3],coordinates[4],positions)) {
    for (int t=0;t<6;++t) terms[t]=nanf("");
    return false;
  }
  const int extents[5]={8,8,8,2,7};
  int lower[5],upper[5];
  double fraction[5];
  for (int axis=0;axis<5;++axis) {
    lower[axis]=static_cast<int>(floorf(positions[axis]));
    upper[axis]=lower[axis]+1<extents[axis] ? lower[axis]+1 : lower[axis];
    fraction[axis]=positions[axis]-lower[axis];
  }
  double result[6]={};
  for (int corner=0;corner<32;++corner) {
    size_t index=0;
    double weight=1;
    for (int axis=0;axis<5;++axis) {
      const bool high=(corner & (1<<axis))!=0;
      index=index*extents[axis]+(high ? upper[axis] : lower[axis]);
      weight*=high ? fraction[axis] : 1-fraction[axis];
    }
    if (weight!=0) {
      for (int t=0;t<6;++t) result[t]+=weight*table[index*6+t];
    }
  }
  for (int t=0;t<6;++t) terms[t]=static_cast<float>(result[t]);
  return true;
}
__global__ void sample(const float *table, Parameters p) {
  const Field out=p.outputs[0];
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<out.width*out.height; i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    const size_t x=i%out.width, y=i/out.width;
    float coordinates[5], terms[6];
    for (int a=0;a<5;++a) coordinates[a]=read(p.inputs[a],x,y);
    interpolate(table,coordinates,terms);
    for (int t=0;t<6;++t) write(p.outputs[t],x,y,terms[t]);
  }
}
__global__ void normalize(Parameters p, double irradiance) {
  const Field out=p.outputs[0];
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<out.width*out.height; i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    const size_t x=i%out.width, y=i/out.width;
    const float sun=read(p.inputs[4],x,y);
    const double mu=cos(static_cast<double>(sun)*0.017453292519943295769);
    const double denominator=(sun>=0 && sun<=70 && mu>0) ? irradiance*mu : nan("");
    write(p.outputs[0],x,y,static_cast<float>(3.14159265358979323846*read(p.inputs[0],x,y)/denominator));
    write(p.outputs[1],x,y,static_cast<float>((read(p.inputs[1],x,y)+read(p.inputs[2],x,y)*mu)/denominator));
    write(p.outputs[2],x,y,read(p.inputs[3],x,y));
  }
}
__global__ void encode(Parameters p, double quantification, double offset) {
  const Field out=p.outputs[0];
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<out.width*out.height; i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    const size_t x=i%out.width, y=i/out.width;
    const float surface=read(p.inputs[0],x,y);
    const double dn=rint(static_cast<double>(surface)*quantification-offset);
    const uint16_t encoded=isfinite(surface) ? static_cast<uint16_t>(fmin(65535.,fmax(1.,dn))) : 0;
    write(out,x,y,encoded);
  }
}
}  // namespace

extern "C" int cugeo_reflectance_invert(const Field *in, const Field *out, uintptr_t stream) {
  invert<<<blocks(out[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(in,4,out,1));
  return finish(stream);
}
extern "C" int cugeo_reflectance_upload(const float *data, const Field *out, uintptr_t stream) {
  const auto queue=reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus capture;
  const auto admitted=cudaStreamIsCapturing(queue,&capture);
  if (admitted!=cudaSuccess) return static_cast<int>(admitted);
  if (capture!=cudaStreamCaptureStatusNone) return static_cast<int>(cudaErrorStreamCaptureUnsupported);
  // Captures on other streams must not prevent this stream's completion wait.
  auto mode=cudaStreamCaptureModeRelaxed;
  const auto exchanged=cudaThreadExchangeStreamCaptureMode(&mode);
  // A failed exchange does not establish the original thread mode.
  if (exchanged!=cudaSuccess) std::abort();
  const auto status=cudaMemcpyAsync(const_cast<void *>(out->data),data,8*8*8*2*7*6*sizeof(float),
                                    cudaMemcpyHostToDevice,queue);
  // A copy error can report earlier asynchronous work without proving that
  // the borrowed host source is ready for reclamation.
  const auto completed=cudaStreamSynchronize(queue);
  auto restore_mode=mode;
  const auto restored=cudaThreadExchangeStreamCaptureMode(&restore_mode);
  if (restored!=cudaSuccess) {
    restore_mode=mode;
    if (cudaThreadExchangeStreamCaptureMode(&restore_mode)!=cudaSuccess) std::abort();
  }
  if (completed!=cudaSuccess) std::abort();
  return static_cast<int>(status!=cudaSuccess?status:restored);
}
extern "C" int cugeo_reflectance_sample(const Field *table, const Field *in, const Field *out, uintptr_t stream) {
  sample<<<blocks(out[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(static_cast<const float *>(table->data),params(in,5,out,6));
  return finish(stream);
}
extern "C" int cugeo_reflectance_normalize(const Field *in, const Field *out, double irradiance, uintptr_t stream) {
  normalize<<<blocks(out[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(in,5,out,3),irradiance);
  return finish(stream);
}
extern "C" int cugeo_reflectance_encode(const Field *in, const Field *out, double quantification, double offset, uintptr_t stream) {
  encode<<<blocks(out[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(in,1,out,1),quantification,offset);
  return finish(stream);
}

namespace {
struct Stats {
  uint64_t valid, low05, low10, ddv, bounded;
  double sum, minimum, maximum;
  __host__ __device__ Stats():valid(0),low05(0),low10(0),ddv(0),bounded(0),
    sum(0),minimum(INFINITY),maximum(-INFINITY) {}
};
static_assert(sizeof(Stats)==64);
struct Combine {
  __device__ Stats operator()(const Stats &a,const Stats &b) const {
    Stats r;
    r.valid=a.valid+b.valid;r.low05=a.low05+b.low05;r.low10=a.low10+b.low10;
    r.ddv=a.ddv+b.ddv;r.bounded=a.bounded+b.bounded;r.sum=a.sum+b.sum;
    r.minimum=fmin(a.minimum,b.minimum);r.maximum=fmax(a.maximum,b.maximum);
    return r;
  }
};
struct DdvWorkspace {
  float *swir, *visibility;
  uint8_t *flags;
  double *temporary;
  Stats *partial, *total;
  double *weights;
};
DdvWorkspace workspace(void *base,const size_t *offsets) {
  auto *p=static_cast<unsigned char *>(base);
  return {reinterpret_cast<float *>(p),reinterpret_cast<float *>(p+offsets[2]),
    p+offsets[3],reinterpret_cast<double *>(p+offsets[4]),
    reinterpret_cast<Stats *>(p+offsets[5]),reinterpret_cast<Stats *>(p+offsets[6]),
    reinterpret_cast<double *>(p+offsets[7])};
}
__device__ void reduce_block(Stats local,Stats *output) {
  using Reduce=cub::BlockReduce<Stats,256>;
  __shared__ Reduce::TempStorage temporary;
  const Stats total=Reduce(temporary).Reduce(local,Combine{});
  if (threadIdx.x==0) output[blockIdx.x]=total;
}
__host__ __device__ bool sufficient(Stats s) {
  return s.valid>0 && s.bounded>0 && static_cast<double>(s.bounded)>=.01*static_cast<double>(s.valid);
}
__host__ __device__ double threshold(Stats s) {
  if (static_cast<double>(s.low05)>=.02*static_cast<double>(s.valid)) return .05;
  return static_cast<double>(s.low10)>=.02*static_cast<double>(s.valid) ? .10 : .12;
}
__device__ void coefficients(const float *table,float vis,Parameters p,size_t x,size_t y,
                             double irradiance,float &path,float &transmission,float &albedo) {
  float coords[5]={vis,read(p.inputs[3],x,y),read(p.inputs[4],x,y),
    read(p.inputs[5],x,y),read(p.inputs[6],x,y)};
  float terms[6];interpolate(table,coords,terms);
  const double mu=cos(static_cast<double>(coords[1])*0.017453292519943295769);
  const double denominator=irradiance*mu;
  path=static_cast<float>(3.14159265358979323846*terms[0]/denominator);
  transmission=static_cast<float>((terms[1]+terms[2]*mu)/denominator);
  albedo=terms[5];
}
__device__ float forward(const float *table,float vis,Parameters p,size_t x,size_t y,
                         double irradiance,float predicted) {
  float path,t,s;coefficients(table,vis,p,x,y,irradiance,path,t,s);
  return path+t*predicted/(1-s*predicted);
}
__global__ void ddv_prepare(const float *table,Parameters p,DdvWorkspace w,double irradiance,float initial) {
  Stats local;
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    float path,t,s;coefficients(table,initial,p,x,y,irradiance,path,t,s);
    const float swir=inverse(read(p.inputs[2],x,y),path,t,s);
    const float red=read(p.inputs[0],x,y),nir=read(p.inputs[1],x,y);
    const float ndvi=(nir-red)/(nir+red);
    const bool valid=isfinite(ndvi)&&isfinite(swir);
    const bool lower=valid&&swir>.01f&&ndvi>.1f;
    w.swir[i]=swir;w.flags[i]=static_cast<uint8_t>((valid?1:0)|(lower?2:0));
    local.valid+=valid;local.low05+=lower&&swir<.05;local.low10+=lower&&swir<.10;
  }
  reduce_block(local,w.partial);
}
__global__ void ddv_reduce(DdvWorkspace w,size_t count,int stage) {
  Stats local;
  for(size_t i=threadIdx.x;i<count;i+=256) local=Combine{}(local,w.partial[i]);
  using Reduce=cub::BlockReduce<Stats,256>;
  __shared__ Reduce::TempStorage temporary;
  const Stats total=Reduce(temporary).Reduce(local,Combine{});
  if(threadIdx.x==0) w.total[stage]=total;
}
__global__ void ddv_solve(const float *table,Parameters p,DdvWorkspace w,double irradiance) {
  Stats local;const Field out=p.outputs[0];
  const double upper=threshold(w.total[0]);
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    uint8_t flags=w.flags[i];
    const bool ddv=(flags&2)&&w.swir[i]<upper;
    const float predicted=.5f*w.swir[i],red=read(p.inputs[0],x,y);
    const float first=forward(table,5,p,x,y,irradiance,predicted);
    const float last=forward(table,120,p,x,y,irradiance,predicted);
    const bool bounded=ddv&&isfinite(first)&&isfinite(last)&&red<=first&&red>=last&&first>last;
    float lo=5,hi=120;
    if(bounded) for(int step=0;step<11;++step) {
      const float mid=(lo+hi)*.5f;
      if(forward(table,mid,p,x,y,irradiance,predicted)>red)lo=mid;else hi=mid;
    }
    const float vis=(lo+hi)*.5f;
    w.visibility[i]=bounded ? vis : nanf("");
    w.flags[i]=flags|static_cast<uint8_t>((ddv?4:0)|(bounded?8:0));
    local.valid+=(flags&1)!=0;local.ddv+=ddv;local.bounded+=bounded;
    if(bounded)local.sum+=vis;
  }
  reduce_block(local,w.partial);
}
__device__ size_t reflect(int64_t index,size_t extent) {
  const int64_t period=static_cast<int64_t>(extent)*2;
  index%=period;if(index<0)index+=period;
  return static_cast<size_t>(index<static_cast<int64_t>(extent)?index:period-1-index);
}
__global__ void ddv_horizontal(Parameters p,DdvWorkspace w,size_t radius) {
  const Field out=p.outputs[0];
  const Stats stats=w.total[1];
  const double mean=stats.bounded ? stats.sum/static_cast<double>(stats.bounded):0;
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    double result=0;
    if(sufficient(stats))for(int64_t d=-static_cast<int64_t>(radius);d<=static_cast<int64_t>(radius);++d) {
      const size_t source=i/out.width*out.width+reflect(static_cast<int64_t>(i%out.width)+d,out.width);
      result+=w.weights[d+radius]*((w.flags[source]&8)?w.visibility[source]:mean);
    }
    w.temporary[i]=result;
  }
}
__global__ void ddv_vertical(Parameters p,DdvWorkspace w,size_t radius,float initial) {
  const Field out=p.outputs[0];const Stats stats=w.total[1];Stats local;
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    double result=initial;
    if(sufficient(stats)) {
      result=0;
      for(int64_t d=-static_cast<int64_t>(radius);d<=static_cast<int64_t>(radius);++d)
        result+=w.weights[d+radius]*w.temporary[reflect(static_cast<int64_t>(y)+d,out.height)*out.width+x];
    }
    const bool valid=(w.flags[i]&1)!=0;
    const float value=valid?static_cast<float>(result):nanf("");
    const uint8_t support=valid?(sufficient(stats)?((w.flags[i]&8)?1:2):3):0;
    write(out,x,y,value);write(p.outputs[1],x,y,support);
    if(valid){local.valid++;local.sum+=value;local.minimum=fmin(local.minimum,static_cast<double>(value));local.maximum=fmax(local.maximum,static_cast<double>(value));}
  }
  reduce_block(local,w.partial);
}
}  // namespace

extern "C" int cugeo_reflectance_ddv(const Field *tables,const Field *inputs,const Field *outputs,
    void *memory,const size_t *offsets,const double *parameters,const double *weights,size_t radius,
    uint64_t *counts,double *statistics,uintptr_t stream) {
  const auto queue=reinterpret_cast<cudaStream_t>(stream);
  const auto w=workspace(memory,offsets);const Parameters p=params(inputs,7,outputs,2);
  const unsigned groups=static_cast<unsigned>(offsets[1]);
  auto checked=[queue](cudaError_t status) {
    if(status!=cudaSuccess)cudaStreamSynchronize(queue);
    return static_cast<int>(status);
  };
  int status=checked(cudaMemcpyAsync(w.weights,weights,(2*radius+1)*sizeof(double),cudaMemcpyHostToDevice,queue));
  if(status)return status;
  ddv_prepare<<<groups,256,0,queue>>>(static_cast<const float *>(tables[1].data),p,w,parameters[1],static_cast<float>(parameters[2]));
  if((status=checked(cudaGetLastError())))return status;
  ddv_reduce<<<1,256,0,queue>>>(w,groups,0);
  if((status=checked(cudaGetLastError())))return status;
  ddv_solve<<<groups,256,0,queue>>>(static_cast<const float *>(tables[0].data),p,w,parameters[0]);
  if((status=checked(cudaGetLastError())))return status;
  ddv_reduce<<<1,256,0,queue>>>(w,groups,1);
  if((status=checked(cudaGetLastError())))return status;
  ddv_horizontal<<<groups,256,0,queue>>>(p,w,radius);
  if((status=checked(cudaGetLastError())))return status;
  ddv_vertical<<<groups,256,0,queue>>>(p,w,radius,static_cast<float>(parameters[2]));
  if((status=checked(cudaGetLastError())))return status;
  ddv_reduce<<<1,256,0,queue>>>(w,groups,2);
  if((status=checked(cudaGetLastError())))return status;
  Stats host[3];
  status=checked(cudaMemcpyAsync(host,w.total,sizeof(host),cudaMemcpyDeviceToHost,queue));
  if(status)return status;
  status=static_cast<int>(cudaStreamSynchronize(queue));if(status)return status;
  counts[0]=host[1].valid;counts[1]=host[1].ddv;counts[2]=host[1].bounded;
  counts[3]=sufficient(host[1]);
  statistics[0]=threshold(host[0]);
  statistics[1]=host[1].bounded?host[1].sum/static_cast<double>(host[1].bounded):NAN;
  statistics[2]=host[2].valid?host[2].sum/static_cast<double>(host[2].valid):NAN;
  statistics[3]=host[2].valid?host[2].minimum:NAN;statistics[4]=host[2].valid?host[2].maximum:NAN;
  return 0;
}

namespace {
template<class T> __device__ T read_typed(Field f,size_t x,size_t y) {
  const auto *p=static_cast<const unsigned char *>(f.data);
  return *reinterpret_cast<const T *>(p+(f.height==1?0:y)*f.row_stride+(f.width==1?0:x)*f.pixel_stride);
}
__global__ void calibrate(Parameters p,float offset,float coefficient,uint16_t nodata,uint16_t saturated) {
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    const size_t x=i%out.width,y=i/out.width;
    const uint16_t dn=read_typed<uint16_t>(p.inputs[0],x,y);
    const float illumination=read(p.inputs[1],x,y);
    const bool valid=dn!=nodata&&dn!=saturated&&read_typed<uint8_t>(p.inputs[2],x,y)!=0
      &&isfinite(illumination)&&illumination>0;
    write(out,x,y,valid?(static_cast<float>(dn)+offset)*coefficient/illumination:nanf(""));
  }
}
}
extern "C" int cugeo_reflectance_calibrate(const Field *inputs,const Field *output,const double *parameters,uintptr_t stream) {
  const float coefficient=static_cast<float>(3.14159265358979323846/(parameters[0]*parameters[2]));
  calibrate<<<blocks(output[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(inputs,3,output,1),
      static_cast<float>(parameters[1]),coefficient,static_cast<uint16_t>(parameters[3]),static_cast<uint16_t>(parameters[4]));
  return finish(stream);
}

namespace {
__global__ void quality_validity(Parameters p) {
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    bool valid=true;
    for(int band=0;band<8;++band)valid=valid&&read_typed<uint8_t>(p.inputs[band],x,y)==0;
    write(out,x,y,static_cast<uint8_t>(valid));
  }
}
__device__ size_t clamp_index(int64_t i,size_t extent) {
  return static_cast<size_t>(i<0?0:(i>=static_cast<int64_t>(extent)?extent-1:i));
}
__global__ void illumination(Parameters p,double dx,double dy,uint32_t horn) {
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    float gx=0,gy=0;
    if(horn) {
      // ndimage's Float32 convolution accumulates nonzero weights in row order.
      for(int r=-1;r<=1;++r)for(int c=-1;c<=1;++c) {
        if(r==0 && c==0)continue;
        const float h=read(p.inputs[0],clamp_index(static_cast<int64_t>(x)+c,out.width),
                                         clamp_index(static_cast<int64_t>(y)+r,out.height));
        if(c!=0)gx=fmaf(float(c*(r==0?2:1)),h,gx);
        if(r!=0)gy=fmaf(float(r*(c==0?2:1)),h,gy);
      }
      gx/=float(8*dx);gy/=float(8*dy);
    } else {
      const size_t xl=x==0?0:x-1,xr=x+1<out.width?x+1:x;
      const size_t yl=y==0?0:y-1,yr=y+1<out.height?y+1:y;
      gx=(read(p.inputs[0],xr,y)-read(p.inputs[0],xl,y))/float((xr-xl)*dx);
      gy=(read(p.inputs[0],x,yr)-read(p.inputs[0],x,yl))/float((yr-yl)*dy);
    }
    const float sza=read(p.inputs[1],x,y),azimuth=read(p.inputs[2],x,y)*0.017453292519943295769f;
    const float sun=sza*0.017453292519943295769f,norm=sqrtf(1+gx*gx+gy*gy);
    const float dot=(cosf(sun)-sinf(sun)*(gx*sinf(azimuth)-gy*cosf(azimuth)))/norm;
    const bool valid=isfinite(sza)&&sza>=0&&sza<=70&&isfinite(azimuth)&&isfinite(dot);
    write(out,x,y,valid?fmaxf(0,dot):nanf(""));
    write(p.outputs[1],x,y,valid?(1+1/norm)/2:nanf(""));
  }
}
struct SumPair { double sum,weight; };
struct SumPairs {
  __device__ SumPair operator()(SumPair a,SumPair b) const {return {a.sum+b.sum,a.weight+b.weight};}
};
struct CorrectionWork {float *mean,*value;SumPair *prefix;float2 *intermediate;};
CorrectionWork correction_work(void *base,size_t n) {
  auto *p=static_cast<unsigned char *>(base);
  return {reinterpret_cast<float *>(p),reinterpret_cast<float *>(p+4*n),
    reinterpret_cast<SumPair *>(p+8*n),reinterpret_cast<float2 *>(p+24*n)};
}
__global__ void mean_prefix(Field out,CorrectionWork w,bool vertical) {
  using Scan=cub::BlockScan<SumPair,256>;
  __shared__ Scan::TempStorage temporary;
  __shared__ SumPair carry;
  const size_t lines=vertical?out.width:out.height,length=vertical?out.height:out.width;
  for(size_t line=blockIdx.x;line<lines;line+=gridDim.x) {
    if(threadIdx.x==0)carry={0,0};
    __syncthreads();
    for(size_t base=0;base<length;base+=256) {
      const size_t position=base+threadIdx.x;
      SumPair input{0,0},prefix;
      if(position<length) {
        if(vertical) {
          const float value=w.value[position*out.width+line];
          input={isfinite(value)?value:0.,isfinite(value)?1.:0.};
        } else {
          const float2 value=w.intermediate[line*out.width+position];
          input={value.x,value.y};
        }
      }
      Scan(temporary).InclusiveScan(input,prefix,SumPairs{});
      prefix=SumPairs{}(carry,prefix);
      if(position<length)w.prefix[line*length+position]=prefix;
      __syncthreads();
      if(threadIdx.x==255)carry=prefix;
      __syncthreads();
    }
  }
}
__global__ void mean_window(Field out,CorrectionWork w,size_t size,bool vertical) {
  const int64_t before=static_cast<int64_t>(size/2),after=static_cast<int64_t>(size-1)-before;
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t length=vertical?out.height:out.width;
    const size_t line=vertical?i%out.width:i/out.width,position=vertical?i/out.width:i%out.width;
    const int64_t first=static_cast<int64_t>(position)-before,last=static_cast<int64_t>(position)+after;
    const size_t hi=static_cast<size_t>(last>=static_cast<int64_t>(length)?length-1:last);
    const SumPair upper=w.prefix[line*length+hi];
    const SumPair lower=first>0?w.prefix[line*length+static_cast<size_t>(first-1)]:SumPair{0,0};
    const float total=static_cast<float>((upper.sum-lower.sum)/static_cast<double>(size));
    const float weight=static_cast<float>((upper.weight-lower.weight)/static_cast<double>(size));
    if(vertical)w.intermediate[i]=make_float2(total,weight);
    else w.mean[i]=weight>0?total/fmaxf(weight,1e-20f):nanf("");
  }
}
__global__ void correction_initial(Field out,CorrectionWork w) {
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256)w.mean[i]=.1f;
}
struct TerrainTerms {float path,transmission,albedo;double mu,denominator;bool geometry_valid;};
__device__ TerrainTerms terrain_terms(Parameters p,CorrectionWork w,size_t i,double irradiance) {
    const Field out=p.outputs[0];const size_t x=i%out.width,y=i/out.width;
    const double sun=read(p.inputs[7],x,y),mu=cos(sun*0.017453292519943295769);
    const double ed=read(p.inputs[2],x,y),eb=read(p.inputs[3],x,y);
    const double tsun=eb/((read(p.inputs[4],x,y)+read(p.inputs[5],x,y))*irradiance);
    const double cosine=read(p.inputs[8],x,y),sky=read(p.inputs[9],x,y);
    const double flux=eb*cosine+ed*(tsun*cosine/mu+(1-tsun)*sky);
    const double horizontal=eb*mu+ed,denominator=flux+horizontal*w.mean[i]*(1-sky);
    const float path=static_cast<float>(3.14159265358979323846*read(p.inputs[1],x,y)/(irradiance*mu));
    const float transmission=static_cast<float>(denominator/(irradiance*mu));
    return {path,transmission,read(p.inputs[6],x,y),mu,denominator,isfinite(sun)&&sun>=0&&sun<=70&&isfinite(cosine)&&isfinite(sky)};
}
__global__ void terrain_iteration(Parameters p,CorrectionWork w,double irradiance,bool sequential) {
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    const auto t=terrain_terms(p,w,i,irradiance);
    const float toa=read(p.inputs[0],x,y);
    float value=sequential?static_cast<float>((toa-t.path)*irradiance*t.mu/t.denominator):inverse(toa,t.path,t.transmission,t.albedo);
    if(!(t.geometry_valid&&isfinite(value)))value=nanf("");
    w.value[i]=value;
  }
}
__global__ void terrain_coefficients(Parameters p,CorrectionWork w,double irradiance) {
  const Field out=p.outputs[0];
  for(size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;i+=size_t(gridDim.x)*256) {
    const auto t=terrain_terms(p,w,i,irradiance);const size_t x=i%out.width,y=i/out.width;
    write(p.outputs[0],x,y,t.geometry_valid?t.path:nanf(""));
    write(p.outputs[1],x,y,t.geometry_valid?t.transmission:nanf(""));
    write(p.outputs[2],x,y,t.geometry_valid?t.albedo:nanf(""));
  }
}
__global__ void correction_output(Parameters p,CorrectionWork w,uint32_t mode,uint32_t band) {
  const Field out=p.outputs[0];
  for(size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;i<out.width*out.height;
      i+=static_cast<size_t>(gridDim.x)*256) {
    const size_t x=i%out.width,y=i/out.width;
    float value=w.value[i];
    if(mode!=0) {
      const float q=read(p.inputs[5],x,y)/read(p.inputs[4],x,y);
      value=value+q*(value-w.mean[i]);
    }
    if(mode==2)value=value/(1+read(p.inputs[6],x,y)*value);
    if(mode==3) {
      const float sun=read(p.inputs[7],x,y),beta=sun+(sun<45?20:(sun<=55?15:10));
      const double power=pow(read(p.inputs[8],x,y)/cos(beta*0.017453292519943295769),band==8?1./3.:.75);
      value=static_cast<float>(value*fmin(1.,fmax(.22,power)));
      if(!isfinite(power))value=nanf("");
    }
    write(out,x,y,isfinite(value)?value:nanf(""));
  }
}
}
extern "C" int cugeo_reflectance_quality(const Field *inputs,const Field *output,uintptr_t stream) {
  quality_validity<<<blocks(output[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(inputs,9,output,1));
  return finish(stream);
}
extern "C" int cugeo_reflectance_illumination(const Field *inputs,const Field *outputs,const double *spacing,uint32_t horn,uintptr_t stream) {
  illumination<<<blocks(outputs[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(inputs,3,outputs,2),spacing[0],spacing[1],horn);
  return finish(stream);
}
extern "C" int cugeo_reflectance_correct(const Field *inputs,const Field *output,void *memory,
    const double *parameters,const size_t *sizes,uint32_t mode,uint32_t band,uintptr_t stream) {
  const auto queue=reinterpret_cast<cudaStream_t>(stream);const Field out=output[0];
  const unsigned groups=blocks(out);const auto w=correction_work(memory,out.width*out.height);
  const auto p=params(inputs,10,output,mode==4?3:1);
  auto checked=[queue](cudaError_t status) {if(status!=cudaSuccess)cudaStreamSynchronize(queue);return static_cast<int>(status);};
  int status=0;
  auto mean=[&](size_t size) {
    mean_prefix<<<static_cast<unsigned>(out.width<65535?out.width:65535),256,0,queue>>>(out,w,true);
    if((status=checked(cudaGetLastError())))return status;
    mean_window<<<groups,256,0,queue>>>(out,w,size,true);
    if((status=checked(cudaGetLastError())))return status;
    mean_prefix<<<static_cast<unsigned>(out.height<65535?out.height:65535),256,0,queue>>>(out,w,false);
    if((status=checked(cudaGetLastError())))return status;
    mean_window<<<groups,256,0,queue>>>(out,w,size,false);
    return checked(cudaGetLastError());
  };
  correction_initial<<<groups,256,0,queue>>>(out,w);
  if((status=checked(cudaGetLastError())))return status;
  for(int iteration=0;iteration<3;++iteration) {
    terrain_iteration<<<groups,256,0,queue>>>(p,w,parameters[0],mode==2);
    if((status=checked(cudaGetLastError())))return status;
    if(iteration<2 && (status=mean(sizes[0])))return status;
  }
  if(mode!=0 && mode!=4 && (status=mean(sizes[1])))return status;
  if(mode==4)terrain_coefficients<<<groups,256,0,queue>>>(p,w,parameters[0]);
  else correction_output<<<groups,256,0,queue>>>(p,w,mode,band);
  const int result=finish(stream);if(result)cudaStreamSynchronize(queue);return result;
}

#include "../../../kernels/cuda/terrain_sampling.cuh"
namespace {
__device__ bool solar_bilinear(double x,double y,size_t width,size_t height,
                               const float *nodes,double &value) {
  cugeo::raster::terrain::LinearAxis a,b;
  if(!width || !height || !cugeo::raster::terrain::linear_axis(x,width,a) ||
      !cugeo::raster::terrain::linear_axis(y,height,b))return false;
  float sum=0;
  // Float32 ndimage samples round each combined weight and fused accumulator update.
  for(int r=0;r<(b.lower==b.upper?1:2);++r)for(int c=0;c<(a.lower==a.upper?1:2);++c) {
    const float node=nodes[(r?b.upper:b.lower)*width+(c?a.upper:a.lower)];
    if(!isfinite(node))return false;
    const float weight=float((r?b.fraction:1-b.fraction)*(c?a.fraction:1-a.fraction));
    sum=fmaf(node,weight,sum);
  }
  value=sum;
  return isfinite(value);
}
struct ViewingGrid {
  const float *nodes;
  size_t width,height;
  double registration[4];
};
__device__ bool viewing_component(ViewingGrid g,double x,double y,bool circular,double &value) {
  if(!g.nodes || !g.width || !g.height)return false;
  const double u=(x-g.registration[0])/g.registration[2];
  const double v=(g.registration[1]-y)/g.registration[3];
  auto load=[&](size_t row,size_t col,double &out) {
    out=g.nodes[row*g.width+col];return isfinite(out);
  };
  if(!circular)return cugeo::raster::terrain::bilinear(u,v,g.width,g.height,load,value);
  auto sine=[&](size_t row,size_t col,double &out) {
    if(!load(row,col,out))return false;out=sin(out*0.017453292519943295769);return true;
  };
  auto cosine=[&](size_t row,size_t col,double &out) {
    if(!load(row,col,out))return false;out=cos(out*0.017453292519943295769);return true;
  };
  double s,c;
  if(!cugeo::raster::terrain::bilinear(u,v,g.width,g.height,sine,s) ||
     !cugeo::raster::terrain::bilinear(u,v,g.width,g.height,cosine,c) || hypot(s,c)<=1e-12)return false;
  value=atan2(s,c)*57.295779513082320877;
  if(value<0)value+=360;
  return true;
}
struct GeometryParameters {
  Field outputs[6], longitude, latitude;
  const float *solar_zenith, *solar_azimuth;
  const double *terrain;
  double *x, *y, *lon, *lat, *dem_x, *dem_y, *convergence;
  unsigned char *coordinate_status, *solar_status, *dem_status;
  size_t width,height,origin_x,origin_y,solar_width,solar_height,dem_width,dem_height;
  double destination[6], solar[4], dem[6];
  double view_azimuth, irradiance_factor, source_registration[4];
  unsigned cubic, source_coordinates, relative_only, dem_direct;
  ViewingGrid viewing[2];
  double view_zenith;
  unsigned viewing_nodal;
};
static_assert(sizeof(GeometryParameters)==808);
__device__ double coordinate(Field f,size_t x,size_t y) {
  return *reinterpret_cast<const double *>(static_cast<const unsigned char *>(f.data)+y*f.row_stride+x*f.pixel_stride);
}
__device__ double2 source_lattice_position(size_t x,size_t y,size_t ox,size_t oy,double left,double top,double dx,double dy) {
  return make_double2((double(x+ox)+0.5-left)/dx,(double(y+oy)+0.5-top)/dy);
}
__device__ void source_lattice_lonlat(Field longitude,Field latitude,double2 position,double &lon,double &lat) {
  auto load_lon=[&](size_t r,size_t c,double &v){v=coordinate(longitude,c,r);return isfinite(v)&&v>=-180&&v<=180;};
  auto load_lat=[&](size_t r,size_t c,double &v){v=coordinate(latitude,c,r);return isfinite(v)&&v>=-90&&v<=90;};
  lon=lat=NAN;
  if(!cugeo::raster::terrain::bilinear(position.x,position.y,longitude.width,longitude.height,load_lon,lon))lon=NAN;
  if(!cugeo::raster::terrain::bilinear(position.x,position.y,latitude.width,latitude.height,load_lat,lat))lat=NAN;
}
__global__ void geometry_coordinates(GeometryParameters p) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.width*p.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%p.width,y=i/p.width;
    double a,b;
    if(p.source_coordinates==1) {a=coordinate(p.longitude,x,y);b=coordinate(p.latitude,x,y);}
    else if(p.source_coordinates==2) {
      const auto position=source_lattice_position(x,y,p.origin_x,p.origin_y,p.source_registration[0],p.source_registration[1],p.source_registration[2],p.source_registration[3]);
      source_lattice_lonlat(p.longitude,p.latitude,position,a,b);
    }
    else {
      const double px=double(x+p.origin_x)+0.5,py=double(y+p.origin_y)+0.5;
      a=p.destination[0]+px*p.destination[1]+py*p.destination[2];
      b=p.destination[3]+px*p.destination[4]+py*p.destination[5];
    }
    p.x[i]=a;p.y[i]=b;
    p.solar_status[i]=0;
    if(p.relative_only==2)continue;
    p.lon[i]=a;p.lat[i]=b;
    if(p.dem_direct && !p.source_coordinates && !p.relative_only) {
      p.dem_x[i]=a;p.dem_y[i]=b;
    }
    p.coordinate_status[i]=p.solar_status[i]=p.dem_status[i]=0;
  }
}
__global__ void geometry_sample(GeometryParameters p) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.width*p.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%p.width,y=i/p.width;
    double z=NAN,a=NAN,h=NAN;
    if(p.solar_status[i]==0 && (p.relative_only==2 || p.coordinate_status[i]==0)) {
      const double sx=(p.x[i]-p.solar[0])/p.solar[2];
      const double sy=(p.solar[1]-p.y[i])/p.solar[3];
      if(!solar_bilinear(sx,sy,p.solar_width,p.solar_height,p.solar_zenith,z))z=NAN;
      if(p.relative_only!=2 && !solar_bilinear(sx,sy,p.solar_width,p.solar_height,p.solar_azimuth,a))a=NAN;
    }
    if(p.relative_only==2) {
      write(p.outputs[0],x,y,float(p.irradiance_factor*cos(z*0.017453292519943295769)));
      continue;
    }
    double vz=p.view_zenith,va=p.view_azimuth;
    if(p.viewing_nodal) {
      if(p.solar_status[i]!=0 ||
         !viewing_component(p.viewing[0],p.x[i],p.y[i],false,vz) ||
         !viewing_component(p.viewing[1],p.x[i],p.y[i],true,va))vz=va=NAN;
    }
    a=static_cast<float>(a);
    const double relative=180-fabs(remainder(a-va,360.0));
    if(p.relative_only==3) {
      write(p.outputs[0],x,y,float(vz));write(p.outputs[1],x,y,float(relative));continue;
    }
    if(!p.source_coordinates && !p.relative_only && p.dem_status[i]==0 && p.coordinate_status[i]==0) {
      const double dx=(p.dem_x[i]-p.dem[0])/p.dem[1],dy=(p.dem_y[i]-p.dem[3])/p.dem[5];
      auto load_h=[&](size_t r,size_t c,double &v) {v=p.terrain[r*p.dem_width+c];return isfinite(v);};
      const bool valid=p.cubic ? cugeo::raster::terrain::cubic_bspline(dx,dy,p.dem_width,p.dem_height,load_h,h)
                              : cugeo::raster::terrain::bilinear(dx,dy,p.dem_width,p.dem_height,load_h,h);
      if(!valid)h=NAN;
    }
    write(p.outputs[1],x,y,float(relative));
    if(p.relative_only)continue;
    write(p.outputs[0],x,y,float(z));
    double grid_azimuth=fmod(a-p.convergence[i],360.0);if(grid_azimuth<0)grid_azimuth+=360;
    write(p.outputs[2],x,y,float(grid_azimuth));
    write(p.outputs[3],x,y,float(h));write(p.outputs[4],x,y,float(h/1000));
    write(p.outputs[5],x,y,float(p.irradiance_factor*cos(z*0.017453292519943295769)));
  }
}
}
extern "C" int cugeo_surface_geometry_coordinates(const GeometryParameters *p,uintptr_t stream) {
  const size_t groups=(p->width*p->height-1)/256+1;
  geometry_coordinates<<<unsigned(groups<65535?groups:65535),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*p);
  return int(cudaGetLastError());
}
extern "C" int cugeo_surface_geometry_sample(const GeometryParameters *p,uintptr_t stream) {
  const size_t groups=(p->width*p->height-1)/256+1;
  geometry_sample<<<unsigned(groups<65535?groups:65535),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*p);
  return finish(stream);
}

namespace {
struct GeometryComposition { Field input[7],output[7],selected;unsigned count,mode;int index;bool has_selection; };
__global__ void compose_geometry(GeometryComposition p) {
  const size_t width=p.output[0].width,height=p.output[0].height;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<width*height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%width,y=i/width;
    auto selected=[&]() -> int & { return *reinterpret_cast<int *>(static_cast<unsigned char *>(const_cast<void *>(p.selected.data))+y*p.selected.row_stride+x*p.selected.pixel_stride); };
    if(p.index==0) {
      for(unsigned c=0;c<p.count;++c)write(p.output[c],x,y,float(NAN));
      if(p.has_selection && p.mode==0)selected()=-1;
    }
    if(p.mode==1) {if(selected()!=p.index)continue;}
    else {
      if(p.has_selection ? selected()>=0 : isfinite(read(p.output[0],x,y)))continue;
      bool valid=true;
      for(unsigned c=0;c<p.count;++c)valid &= isfinite(read(p.input[c],x,y));
      if(!valid)continue;
      if(p.has_selection)selected()=p.index;
    }
    for(unsigned c=0;c<p.count;++c)write(p.output[c],x,y,read(p.input[c],x,y));
  }
}
}
extern "C" int cugeo_surface_geometry_compose(const Field *input,const Field *output,const Field *selected,
    unsigned count,int index,unsigned mode,uintptr_t stream) {
  GeometryComposition p{};
  for(unsigned i=0;i<count;++i){p.input[i]=input[i];p.output[i]=output[i];}
  if(selected)p.selected=*selected;
  p.count=count;p.index=index;p.mode=mode;p.has_selection=selected;
  compose_geometry<<<blocks(output[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return static_cast<int>(cudaGetLastError());
}

namespace {
__global__ void source_nodal_illumination(Parameters p,double *scratch) {
  const auto f=p.inputs[0];
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<f.width*f.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%f.width,y=i/f.width;
    auto get=[&](int k){auto v=p.inputs[k];return coordinate(v,v.width==1?0:x,v.height==1?0:y);};
    const double lon=get(0),lat=get(1),height=get(2),sx=get(3),sy=get(4),sz=get(5);
    double result=NAN;
    if(isfinite(lon)&&lon>=-180&&lon<=180&&isfinite(lat)&&lat>=-90&&lat<=90&&isfinite(height)&&isfinite(sx)&&isfinite(sy)&&isfinite(sz)) {
      const double phi=lat*0.017453292519943295769,lambda=lon*0.017453292519943295769;
      const double nx=cos(phi)*cos(lambda),ny=cos(phi)*sin(lambda),nz=sin(phi);
      const double radius=6378137.0/sqrt(1-0.0066943799901413165*nz*nz);
      const double dx=sx-(radius+height)*nx,dy=sy-(radius+height)*ny,dz=sz-(radius*(1-0.0066943799901413165)+height)*nz;
      const double distance=sqrt(dx*dx+dy*dy+dz*dz), sun2=sx*sx+sy*sy+sz*sz;
      if(isfinite(distance) && isfinite(sun2) && distance>0 && sun2>0) result=(dx*nx+dy*ny+dz*nz)/distance*(149597870700.0*149597870700.0/sun2);
    }
    scratch[i]=isfinite(result)?result:NAN;
  }
}
__global__ void source_interpolate_illumination(Field lattice,Field out,const double *scratch,double left,double top,double dx,double dy,size_t ox,size_t oy) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<out.width*out.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%out.width,y=i/out.width;
    auto load=[&](size_t r,size_t c,double &v){v=scratch[r*lattice.width+c];return isfinite(v);};
    double value=NAN;
    const auto position=source_lattice_position(x,y,ox,oy,left,top,dx,dy);
    if(!cugeo::raster::terrain::bilinear(position.x,position.y,lattice.width,lattice.height,load,value))value=NAN;
    write(out,x,y,float(value));
  }
}
}
extern "C" int cugeo_surface_source_illumination(const Field *input,const Field *out,double *scratch,const double *registration,const size_t *origin,uintptr_t stream) {
  const auto queue=reinterpret_cast<cudaStream_t>(stream);
  source_nodal_illumination<<<blocks(input[0]),256,0,queue>>>(params(input,6,out,1),scratch);
  const auto status=cudaGetLastError();if(status!=cudaSuccess){cudaStreamSynchronize(queue);return int(status);}
  source_interpolate_illumination<<<blocks(out[0]),256,0,queue>>>(input[0],out[0],scratch,registration[0],registration[1],registration[2],registration[3],origin[0],origin[1]);
  const int result=finish(stream);if(result)cudaStreamSynchronize(queue);return result;
}

namespace {
struct SourceFieldCoordinates {
  Field longitude,latitude;
  double *x,*y;
  size_t width,height,origin_x,origin_y;
  double registration[4];
};
__global__ void source_field_coordinates(SourceFieldCoordinates p) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.width*p.height;i+=size_t(gridDim.x)*blockDim.x) {
    const auto position=source_lattice_position(i%p.width,i/p.width,p.origin_x,p.origin_y,p.registration[0],p.registration[1],p.registration[2],p.registration[3]);
    double x,y;
    source_lattice_lonlat(p.longitude,p.latitude,position,x,y);
    p.x[i]=x;p.y[i]=y;
  }
}
__global__ void source_field_sample(Parameters p,const double *x,const double *y,const unsigned char *status,double left,double top,double dx,double dy) {
  const auto out=p.outputs[0];
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<out.width*out.height;i+=size_t(gridDim.x)*blockDim.x) {
    const double gx=(x[i]-left)/dx-0.5,gy=(y[i]-top)/dy-0.5;
    for(int k=0;k<3;++k) {
      double value=NAN;
      const auto f=p.inputs[k];
      auto load=[&](size_t r,size_t c,double &v){v=read(f,c,r);return isfinite(v);};
      if(status[i]==0 && !cugeo::raster::terrain::bilinear(f.width==1?0:gx,f.height==1?0:gy,f.width,f.height,load,value))value=NAN;
      write(p.outputs[k],i%out.width,i/out.width,float(value));
    }
  }
}
}
extern "C" int cugeo_surface_field_coordinates(const Field *coordinates,double *x,double *y,const size_t *shape_origin,const double *registration,uintptr_t stream) {
  SourceFieldCoordinates p{coordinates[0],coordinates[1],x,y,shape_origin[0],shape_origin[1],shape_origin[2],shape_origin[3],{registration[0],registration[1],registration[2],registration[3]}};
  const size_t groups=(p.width*p.height-1)/256+1;
  source_field_coordinates<<<unsigned(groups<65535?groups:65535),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return int(cudaGetLastError());
}
extern "C" int cugeo_surface_field_sample(const Field *input,const Field *output,const double *x,const double *y,const unsigned char *status,const double *transform,uintptr_t stream) {
  source_field_sample<<<blocks(output[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(params(input,3,output,3),x,y,status,transform[0],transform[3],transform[1],transform[5]);
  return int(cudaGetLastError());
}

namespace {
struct AtmosphericParameters {
  Field coordinates[6],outputs[3];
  const double *axes,*values;
  size_t offsets[6],lengths[6],strides[6];
  unsigned dimensions,coordinate_f64,output_f64,reserved;
};
static_assert(sizeof(AtmosphericParameters)==536);
__global__ void atmospheric_lut_sample(AtmosphericParameters p) {
  const auto out=p.outputs[0];
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<out.width*out.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%out.width,y=i/out.width;
    size_t low[6];double fraction[6];bool valid=true;
    for(unsigned d=0;d<p.dimensions;++d) {
      const double q=(p.coordinate_f64&(1u<<d))?read_typed<double>(p.coordinates[d],x,y):double(read(p.coordinates[d],x,y));
      const auto *nodes=p.axes+p.offsets[d];const size_t last=p.lengths[d]-1;
      if(!isfinite(q)||q<nodes[0]||q>nodes[last]){valid=false;break;}
      size_t a=0,b=last;
      while(a+1<b) {const size_t m=a+(b-a)/2;if(q<nodes[m])b=m;else a=m;}
      const double span=nodes[a+1]-nodes[a];
      low[d]=a;fraction[d]=q==nodes[last]?1:isfinite(span)?(q-nodes[a])/span:
        (q*.5-nodes[a]*.5)/(nodes[a+1]*.5-nodes[a]*.5);
    }
    double value[3]={0,0,0};
    if(valid)for(unsigned corner=0;corner<(1u<<p.dimensions);++corner) {
      size_t index=0;double weight=1;
      for(unsigned d=0;d<p.dimensions;++d){const bool upper=corner&(1u<<d);weight*=upper?fraction[d]:1-fraction[d];index+=(low[d]+size_t(upper))*p.strides[d];}
      if(weight==0)continue;
      for(int k=0;k<3;++k)value[k]+=weight*p.values[index+k];
    }
    for(int k=0;k<3;++k){const double v=valid?value[k]:NAN;if(p.output_f64)write(p.outputs[k],x,y,v);else write(p.outputs[k],x,y,float(v));}
  }
}
template<unsigned Mask,int K> __device__ auto native_input(Field field,size_t x,size_t y) {
  if constexpr((Mask&(1u<<K))!=0)return read_typed<double>(field,x,y);
  else return read(field,x,y);
}
template<unsigned Mask> __global__ void invert_native(Parameters p) {
  const auto out=p.outputs[0];
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<out.width*out.height;i+=size_t(gridDim.x)*blockDim.x){const size_t x=i%out.width,y=i/out.width;
    write(out,x,y,inverse(native_input<Mask,0>(p.inputs[0],x,y),native_input<Mask,1>(p.inputs[1],x,y),native_input<Mask,2>(p.inputs[2],x,y),native_input<Mask,3>(p.inputs[3],x,y)));
  }
}
}
extern "C" int cugeo_surface_atmospheric_lut_sample(const AtmosphericParameters *p,uintptr_t stream) {
  atmospheric_lut_sample<<<blocks(p->outputs[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*p);
  return finish(stream);
}
extern "C" int cugeo_surface_invert_native(const Field *input,const Field *output,unsigned mask,uintptr_t stream) {
  const auto p=params(input,4,output,1);const auto queue=reinterpret_cast<cudaStream_t>(stream);const auto groups=blocks(output[0]);
  switch(mask) {
  case 0:invert_native<0><<<groups,256,0,queue>>>(p);break;
  case 1:invert_native<1><<<groups,256,0,queue>>>(p);break;
  case 2:invert_native<2><<<groups,256,0,queue>>>(p);break;
  case 3:invert_native<3><<<groups,256,0,queue>>>(p);break;
  case 4:invert_native<4><<<groups,256,0,queue>>>(p);break;
  case 5:invert_native<5><<<groups,256,0,queue>>>(p);break;
  case 6:invert_native<6><<<groups,256,0,queue>>>(p);break;
  case 7:invert_native<7><<<groups,256,0,queue>>>(p);break;
  case 8:invert_native<8><<<groups,256,0,queue>>>(p);break;
  case 9:invert_native<9><<<groups,256,0,queue>>>(p);break;
  case 10:invert_native<10><<<groups,256,0,queue>>>(p);break;
  case 11:invert_native<11><<<groups,256,0,queue>>>(p);break;
  case 12:invert_native<12><<<groups,256,0,queue>>>(p);break;
  case 13:invert_native<13><<<groups,256,0,queue>>>(p);break;
  case 14:invert_native<14><<<groups,256,0,queue>>>(p);break;
  case 15:invert_native<15><<<groups,256,0,queue>>>(p);break;
  default:return int(cudaErrorInvalidValue);
  }
  return finish(stream);
}

namespace {
__global__ void atmospheric_lut_copy(Field source,double *target,unsigned precision) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<source.width*source.height;i+=size_t(gridDim.x)*blockDim.x) {
    const size_t x=i%source.width,y=i/source.width;
    target[i]=precision?read_typed<double>(source,x,y):double(read(source,x,y));
  }
}
}
extern "C" int cugeo_surface_atmospheric_lut_copy(const Field *source,double *target,unsigned precision,uintptr_t stream) {
  atmospheric_lut_copy<<<blocks(source[0]),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(source[0],target,precision);
  return finish(stream);
}
