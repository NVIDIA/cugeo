// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include "convergence_cases.h"
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static uint32_t invoke(int enqueue, const cugeo_proj_convergence_io *io, cugeo_proj_error *error) {
  return enqueue?cugeo_proj_utm_convergence_enqueue(NULL,io,3,error)
                :cugeo_proj_utm_convergence_host(31,0,io,error);
}

static void descriptors(int compare_values) {
  const size_t page=(size_t)sysconf(_SC_PAGESIZE);
  unsigned char *mapping=mmap(NULL,page*2,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  convergence_require(mapping!=MAP_FAILED,"guard-page mapping");
  convergence_require(!mprotect(mapping+page,page,PROT_NONE),"guard-page protection");
  for(int enqueue=0;enqueue<2;++enqueue) {
    cugeo_proj_error error={0};error.abi_size=sizeof(error);
    const uint32_t sizes[]={0,4,8};
    for(size_t i=0;i<sizeof(sizes)/sizeof(*sizes);++i) {
      uint32_t *prefix=(uint32_t *)(mapping+page-8); prefix[0]=sizes[i];prefix[1]=0;
      convergence_require(invoke(enqueue,(const cugeo_proj_convergence_io *)prefix,&error)==1,"short IO refusal");
      convergence_require(error.code==1,"short IO error record");
      convergence_require(invoke(enqueue,(const cugeo_proj_convergence_io *)prefix,NULL)==1,"short IO without error");
    }
    convergence_require(invoke(enqueue,NULL,&error)==1 && error.code==1,"null IO refusal");
    convergence_require(invoke(enqueue,NULL,NULL)==1,"null IO without error");
    unsigned char *unaligned=mapping+page-7;
    const uint32_t full=sizeof(cugeo_proj_convergence_io);memcpy(unaligned,&full,4);
    convergence_require(invoke(enqueue,(const cugeo_proj_convergence_io *)unaligned,&error)==1 && error.code==1,"misaligned IO refusal");
    _Alignas(cugeo_proj_error) unsigned char storage[1024];memset(storage,0xA5,sizeof(storage));
    cugeo_proj_error *overlap=(cugeo_proj_error *)storage;overlap->abi_size=sizeof(*overlap);
    uint32_t *short_io=(uint32_t *)(storage+512);*short_io=8;
    unsigned char saved[sizeof(storage)];memcpy(saved,storage,sizeof(saved));
    convergence_require(invoke(enqueue,(const cugeo_proj_convergence_io *)short_io,overlap)==1,"short IO error alias refusal");
    convergence_require(!memcmp(saved,storage,sizeof(saved)),"short IO error alias preserves bytes");
    double lon=3,lat=0,out=7;uint8_t status=9;
    cugeo_proj_convergence_io io={sizeof(io),0,
      {sizeof(cugeo_proj_buffer),0,&lon,8,0,8,1},
      {sizeof(cugeo_proj_buffer),0,&lat,8,0,8,1},
      {sizeof(cugeo_proj_buffer),0,&out,8,0,8,1},
      {sizeof(cugeo_proj_status_buffer),0,&status,1,0,1,1}};
    io.longitude.data=&error;io.longitude.extent_bytes=sizeof(error);
    cugeo_proj_error saved_error=error;
    convergence_require(invoke(enqueue,&io,&error)==1,"data error alias refusal");
    convergence_require(!memcmp(&saved_error,&error,sizeof(error)) && out==7 && status==9,"data error alias preserves buffers");
    io.longitude.data=&lon;io.longitude.extent_bytes=8;
    io.status.data=(uint8_t *)&out;
    convergence_require(invoke(enqueue,&io,&error)==CUGEO_PROJ_BUFFER_ERROR && error.code==CUGEO_PROJ_BUFFER_ERROR,"status output overlap");
    io.status.data=&status;
    io.latitude.stride_bytes=SIZE_MAX/2;
    io.longitude.count=io.latitude.count=io.convergence.count=io.status.count=3;
    double values[3]={3,3,3};uint8_t statuses[3]={9,9,9};double outputs[3]={7,7,7};
    io.longitude.data=values;io.longitude.extent_bytes=sizeof(values);
    io.latitude.data=values;io.latitude.extent_bytes=sizeof(values);
    io.convergence.data=outputs;io.convergence.extent_bytes=sizeof(outputs);
    io.status.data=statuses;io.status.extent_bytes=sizeof(statuses);
    const uint32_t code=invoke(enqueue,&io,NULL);
    convergence_require(code==CUGEO_PROJ_BUFFER_ERROR,"invalid span without error");
    error.code=99;
    convergence_require(invoke(enqueue,&io,&error)==code && error.code==code,"invalid span error parity");
    convergence_require(outputs[0]==7 && statuses[0]==9,"invalid span preserves outputs");
    if(!enqueue && compare_values) {
      io.latitude.stride_bytes=8;
      convergence_require(!invoke(0,&io,&error),"shared longitude/latitude input");
      PJ *p=proj_create(NULL,"+proj=utm +zone=31 +ellps=WGS84");
      convergence_require(p!=NULL,"shared input oracle");
      for(size_t i=0;i<3;++i) {
        double expected;const unsigned char wanted=convergence_oracle(p,3,3,&expected);
        convergence_compare(outputs[i],statuses[i],expected,wanted,"shared inputs",31,0,3,3);
      }
      proj_destroy(p);
    }
  }
  convergence_require(!munmap(mapping,page*2),"guard-page unmap");
  puts("host/enqueue descriptor guard-page and alias checks passed");
}

int main(int argc, char **argv) {
  if(argc>1 && !strcmp(argv[1],"--descriptors-only")) { descriptors(1); return 0; }
  if(argc>1 && !strcmp(argv[1],"--descriptor-errors-only")) { descriptors(0); return 0; }
  const int adversarial=argc>1 && !strcmp(argv[1],"--adversarial-only");
  double maximum=0;size_t compared=0,failures=0;
  enum {capacity=32000};
  double *lon=calloc(capacity*2,sizeof(double)),*lat=calloc(capacity*2,sizeof(double)),*output=calloc(capacity*2,sizeof(double));
  unsigned char *status=malloc(capacity*3);
  convergence_require(lon&&lat&&output&&status,"sample allocation");
  proj_log_level(NULL,PJ_LOG_NONE);
  for(unsigned zone=1;zone<=60;zone++) for(unsigned south=0;south<2;south++) {
    char definition[128];snprintf(definition,sizeof definition,"+proj=utm +zone=%u %s +ellps=WGS84",zone,south?"+south":"");
    PJ *p=proj_create(NULL,definition);convergence_require(p!=NULL,"PROJ oracle creation");
    const size_t count=convergence_cases(zone,south,adversarial,lon,lat,capacity);
    memset(status,0xA5,capacity*3);
    cugeo_proj_convergence_io io={sizeof(io),0,
      {sizeof(cugeo_proj_buffer),0,lon,capacity*16,8,16,count},
      {sizeof(cugeo_proj_buffer),0,lat,capacity*16,8,16,count},
      {sizeof(cugeo_proj_buffer),0,output,capacity*16,8,16,count},
      {sizeof(cugeo_proj_status_buffer),0,status,capacity*3,1,3,count}};
    convergence_require(!cugeo_proj_utm_convergence_host(zone,south,&io,NULL),"host call");
    for(size_t i=0;i<count;i++) {
      double expected;const unsigned char wanted=convergence_oracle(p,lon[2*i+1],lat[2*i+1],&expected);
      const double error=convergence_compare(output[2*i+1],status[3*i+1],expected,wanted,"host",zone,south,lon[2*i+1],lat[2*i+1]);
      convergence_require(status[3*i]==0xA5 && status[3*i+2]==0xA5,"host status stride guards");
      convergence_require(output[2*i]==0,"host output stride guards");
      if(error>maximum)maximum=error;
      if(wanted==CUGEO_PROJ_ROW_OK)++compared;else ++failures;
    }
    proj_destroy(p);
  }
  convergence_require(compared!=0 && failures!=0,"successful and rejected oracle comparisons");
  printf("%zu successful, %zu rejected PROJ %s factors: maximum absolute error %.12g degrees\n",compared,failures,proj_info().version,maximum);
  free(lon);free(lat);free(output);free(status);
  descriptors(1);
}
