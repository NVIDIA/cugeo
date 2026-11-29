// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand CUDA-only checks of upload_lut_cuda's borrowed-source completion.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <future>
#include <thread>

namespace {
bool copy_attempted=false, drained=false;
bool copy_error=false, completion_error=false;
bool query_error=false, exchange_error=false, restore_error=false;
bool entry_post_error=false;
unsigned restore_post_errors=0;
bool relaxed_entered=false, mode_restored=false;

void require(bool condition,const char *message) {
  if (!condition) {
    std::fprintf(stderr,"FAIL %s\n",message);
    std::exit(1);
  }
}
void checked(cudaError_t status) {
  if (status!=cudaSuccess) {
    std::fprintf(stderr,"unexpected CUDA status %d\n",int(status));
    std::exit(1);
  }
}
cudaError_t copy_boundary(void *dst,const void *src,size_t bytes,cudaMemcpyKind kind,cudaStream_t stream) {
  const auto status=cudaMemcpyAsync(dst,src,bytes,kind,stream);
  checked(status);
  copy_attempted=true;
  std::puts("COPY_ATTEMPTED");
  return copy_error?cudaErrorInvalidValue:status;
}
cudaError_t completion_boundary(cudaStream_t stream) {
  if (completion_error) {
    std::puts("COMPLETION_UNCERTAIN");
    return cudaErrorUnknown;
  }
  const auto status=cudaStreamSynchronize(stream);
  drained=status==cudaSuccess;
  if (drained) std::puts("DRAINED");
  return status;
}
cudaError_t query_boundary(cudaStream_t stream,cudaStreamCaptureStatus *state) {
  if (query_error) {
    *state=cudaStreamCaptureStatusActive;
    return cudaErrorInvalidValue;
  }
  return cudaStreamIsCapturing(stream,state);
}
cudaError_t exchange_boundary(cudaStreamCaptureMode *mode) {
  if (!relaxed_entered&&exchange_error) {
    std::puts("ENTRY_UNCERTAIN");
    return cudaErrorInvalidValue;
  }
  if (relaxed_entered&&restore_error) {
    std::puts("RESTORATION_UNCERTAIN");
    return cudaErrorUnknown;
  }
  const bool entering=!relaxed_entered;
  const auto status=cudaThreadExchangeStreamCaptureMode(mode);
  if (status==cudaSuccess) {
    if (relaxed_entered) mode_restored=true;
    else relaxed_entered=true;
  }
  if (status==cudaSuccess&&entering&&entry_post_error) {
    // Error returns do not establish the in/out mode value.
    *mode=cudaStreamCaptureModeRelaxed;
    std::puts("REAL_ENTRY_EXCHANGED");
    std::puts("ENTRY_UNCERTAIN");
    return cudaErrorInvalidValue;
  }
  if (status==cudaSuccess&&!entering&&restore_post_errors!=0) {
    --restore_post_errors;
    *mode=cudaStreamCaptureModeRelaxed;
    std::puts("REAL_RESTORE_EXCHANGED");
    std::puts("RESTORATION_UNCERTAIN");
    return cudaErrorUnknown;
  }
  return status;
}
}

// Interpose only in this translation unit; every copy delegates to CUDA.
#define cudaMemcpyAsync copy_boundary
#define cudaStreamSynchronize completion_boundary
#define cudaStreamIsCapturing query_boundary
#define cudaThreadExchangeStreamCaptureMode exchange_boundary
#include "surface_reflectance.cu"
#undef cudaMemcpyAsync
#undef cudaStreamSynchronize
#undef cudaStreamIsCapturing
#undef cudaThreadExchangeStreamCaptureMode

namespace {
constexpr size_t elements=8*8*8*2*7*6;
struct Staging {
  std::vector<float> values;
  Staging():values(elements) {
    for (size_t i=0;i<elements;++i) values[i]=float(i)*.125f;
  }
  ~Staging() {
    // upload_lut_cuda permits reclamation only after bound-stream completion.
    require(!copy_attempted||drained,"host release before completion");
    std::puts("HOST_RELEASED");
  }
};
__global__ void poison() {
  *static_cast<volatile int *>(nullptr)=1;
}
}

int main(int argc,char **argv) {
  std::setbuf(stdout,nullptr);
  if (argc!=2) return 2;
  const char *mode=argv[1];
  const bool normal=std::strcmp(mode,"normal")==0;
  const bool capture=std::strcmp(mode,"capture")==0;
  const bool sticky=std::strcmp(mode,"sticky-sample")==0;
  const bool sticky_upload=std::strcmp(mode,"sticky-upload")==0;
  const bool other_thread=std::strcmp(mode,"other-thread-global")==0;
  const bool other_global=std::strcmp(mode,"other-global")==0;
  const bool other_local=std::strcmp(mode,"other-local")==0;
  const bool other=other_thread||other_global||other_local;
  const bool ambient_local=std::strcmp(mode,"ambient-local")==0;
  const bool ambient_relaxed=std::strcmp(mode,"ambient-relaxed")==0;
  query_error=std::strcmp(mode,"query-error")==0;
  exchange_error=std::strcmp(mode,"exchange-error")==0;
  entry_post_error=std::strcmp(mode,"entry-post-error")==0;
  const bool recover_restore=std::strcmp(mode,"restore-post-error")==0||
    std::strcmp(mode,"copy-restore-post-errors")==0;
  const bool retry_post_error=std::strcmp(mode,"restore-retry-post-error")==0;
  restore_post_errors=retry_post_error?2:recover_restore?1:0;
  restore_error=std::strcmp(mode,"restore-error")==0||std::strcmp(mode,"copy-restore-errors")==0;
  copy_error=std::strcmp(mode,"copy-error")==0||std::strcmp(mode,"both-errors")==0||
    std::strcmp(mode,"copy-restore-errors")==0||std::strcmp(mode,"copy-restore-post-errors")==0;
  completion_error=std::strcmp(mode,"completion-error")==0||std::strcmp(mode,"both-errors")==0;
  if (!(normal||capture||sticky||sticky_upload||other||ambient_local||ambient_relaxed||
        query_error||exchange_error||entry_post_error||recover_restore||retry_post_error||restore_error||copy_error||completion_error)) return 2;
  int devices=0;
  const auto available=cudaGetDeviceCount(&devices);
  if (available!=cudaSuccess||devices==0) {
    std::printf("SKIP CUDA device unavailable (status %d, devices %d)\n",int(available),devices);
    return 77;
  }
  int runtime_version,driver_version;
  checked(cudaRuntimeGetVersion(&runtime_version));
  checked(cudaDriverGetVersion(&driver_version));
  std::printf("CUDA runtime %d driver %d\n",runtime_version,driver_version);
  cudaStream_t stream;
  checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  float *device;
  checked(cudaMalloc(&device,elements*sizeof(float)));
  Field destination{device,6,elements/6,24,4};
  if (sticky||sticky_upload) {
    poison<<<1,1,0,stream>>>();
    require(cudaStreamSynchronize(stream)==cudaErrorIllegalAddress,"real sticky fault");
    if (sticky_upload) {
      Staging staging;
      require(cugeo_reflectance_upload(staging.values.data(),&destination,reinterpret_cast<uintptr_t>(stream))
                ==int(cudaErrorIllegalAddress),"upload preserves real sticky query status");
      require(!copy_attempted&&!relaxed_entered,"failed query must reject before copy or mode change");
      std::puts("PASS sticky-upload");
      return 0;
    }
    Field coordinates[5],outputs[6];
    for (auto &field:coordinates) field=Field{device,1,1,4,4};
    for (auto &field:outputs) field=Field{device,1,1,4,4};
    require(cugeo_reflectance_sample(&destination,coordinates,outputs,reinterpret_cast<uintptr_t>(stream))
              ==int(cudaErrorIllegalAddress),"sampling preserves real sticky status");
    std::puts("PASS sticky-sample");
    return 0;
  }
  const auto ambient=ambient_local||copy_error||query_error||exchange_error||entry_post_error||recover_restore||retry_post_error||capture?cudaStreamCaptureModeThreadLocal:
    ambient_relaxed?cudaStreamCaptureModeRelaxed:cudaStreamCaptureModeGlobal;
  auto prior=ambient;
  checked(cudaThreadExchangeStreamCaptureMode(&prior));
  cudaStream_t other_stream;
  if (other) checked(cudaStreamCreateWithFlags(&other_stream,cudaStreamNonBlocking));
  std::promise<void> started,release;
  auto released=release.get_future();
  std::thread worker;
  if (other_thread) {
    worker=std::thread([&] {
      checked(cudaStreamBeginCapture(other_stream,cudaStreamCaptureModeGlobal));
      started.set_value();
      released.wait();
      cudaGraph_t graph;
      checked(cudaStreamEndCapture(other_stream,&graph));
      checked(cudaGraphDestroy(graph));
    });
    started.get_future().wait();
  } else if (other) {
    checked(cudaStreamBeginCapture(other_stream,other_local?cudaStreamCaptureModeThreadLocal:cudaStreamCaptureModeGlobal));
  }
  {
    Staging staging;
    if (capture) checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    const int result=cugeo_reflectance_upload(staging.values.data(),&destination,reinterpret_cast<uintptr_t>(stream));
    std::puts("RETURNED");
    auto observed=ambient;
    checked(cudaThreadExchangeStreamCaptureMode(&observed));
    require(observed==ambient,"upload restores calling thread's ambient capture mode");
    if (other_thread) {
      release.set_value();
      worker.join();
    } else if (other) {
      cudaGraph_t graph;
      checked(cudaStreamEndCapture(other_stream,&graph));
      checked(cudaGraphDestroy(graph));
    }
    if (query_error) {
      require(result==int(cudaErrorInvalidValue),"primary admission status");
      require(!copy_attempted,"admission failure must not borrow host data");
      require(!relaxed_entered,"failed admission must preserve ambient mode");
      std::printf("PASS %s\n",mode);
      return 0;
    }
    if (capture) {
      require(result==int(cudaErrorStreamCaptureUnsupported),"recoverable capture status");
      require(!copy_attempted,"capture must not borrow host data");
      cudaStreamCaptureStatus state;
      checked(cudaStreamIsCapturing(stream,&state));
      require(state==cudaStreamCaptureStatusActive,"rejection preserves live capture");
      cudaGraph_t graph;
      checked(cudaStreamEndCapture(stream,&graph));
      checked(cudaGraphDestroy(graph));
      // The retained stream remains usable after the recoverable rejection.
      require(cugeo_reflectance_upload(staging.values.data(),&destination,reinterpret_cast<uintptr_t>(stream))==0,
              "upload after capture rejection");
    } else {
      require(result==int(copy_error?cudaErrorInvalidValue:recover_restore?cudaErrorUnknown:cudaSuccess),"primary upload status");
      require(copy_attempted&&drained,"copy attempt must drain before return");
      require(relaxed_entered&&mode_restored,"temporary relaxed mode must restore before return");
    }
    std::vector<float> actual(elements);
    checked(cudaMemcpyAsync(actual.data(),device,elements*sizeof(float),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    require(actual==staging.values,"complete copied lattice");
  }
  if (other) checked(cudaStreamDestroy(other_stream));
  checked(cudaThreadExchangeStreamCaptureMode(&prior));
  checked(cudaFree(device));
  checked(cudaStreamDestroy(stream));
  std::printf("PASS %s\n",mode);
}
