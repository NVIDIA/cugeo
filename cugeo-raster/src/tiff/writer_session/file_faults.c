// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/types.h>
#include <fcntl.h>
#include <time.h>
static int applies(int fd, const char *kind) {
 const char *fault=getenv("CUGEO_WRITER_FAULT"), *trigger=getenv("CUGEO_WRITER_TRIGGER");
 if(!fault || strcmp(fault,kind) || !trigger || access(trigger,F_OK)) return 0;
 char link[64], path[4096]; snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);
 ssize_t n=readlink(link,path,sizeof(path)-1); if(n<0) return 0; path[n]=0;
 return strstr(path,".cugeo-raster-")!=NULL;
}
ssize_t pwrite64(int fd,const void *buf,size_t n,off64_t offset) {
 static ssize_t (*real)(int,const void*,size_t,off64_t);
 if(!real) real=dlsym(RTLD_NEXT,"pwrite64");
 if(applies(fd,"stage")) { errno=EIO; return -1; }
 static int observed = 0;
 if(!observed && applies(fd,"backing")) {
  observed = 1;
  const char *trigger = getenv("CUGEO_WRITER_TRIGGER");
  char entered[4096], released[4096];
  int entered_size=snprintf(entered,sizeof(entered),"%s.entered",trigger);
  int released_size=snprintf(released,sizeof(released),"%s.released",trigger);
  if(entered_size<0 || (size_t)entered_size>=sizeof(entered) || released_size<0 || (size_t)released_size>=sizeof(released)) { errno=EINVAL; return -1; }
  int observer=open(entered,O_WRONLY|O_CREAT|O_EXCL,0600);
  if(observer<0) return -1;
  close(observer);
  struct timespec started,current;
  if(clock_gettime(CLOCK_MONOTONIC,&started)) return -1;
  while(access(released,F_OK)) {
   if(clock_gettime(CLOCK_MONOTONIC,&current)) return -1;
   if(current.tv_sec-started.tv_sec>=5) { errno=ETIMEDOUT; return -1; }
   usleep(1000);
  }
 }
 return real(fd,buf,n,offset);
}
ssize_t write(int fd,const void *buf,size_t n) {
 static ssize_t (*real)(int,const void*,size_t);
 if(!real) real=dlsym(RTLD_NEXT,"write");
 if(applies(fd,"encode")) { errno=ENOSPC; return -1; }
 return real(fd,buf,n);
}
int fsync(int fd) {
 static int (*real)(int);
 if(!real) real=dlsym(RTLD_NEXT,"fsync");
 if(applies(fd,"sync")) { errno=EIO; return -1; }
 if(applies(fd,"metadata") || applies(fd,"metadata-missing")) {
  off64_t end=lseek64(fd,0,SEEK_END);
  if(end<0) return -1;
  char *bytes=malloc((size_t)end); if(!bytes) return -1;
  ssize_t (*pr)(int,void*,size_t,off64_t)=dlsym(RTLD_NEXT,"pread64");
  ssize_t (*pw)(int,const void*,size_t,off64_t)=dlsym(RTLD_NEXT,"pwrite64");
  if(pr(fd,bytes,(size_t)end,0)!=end) { free(bytes); return -1; }
  const char *marker=applies(fd,"metadata-missing") ? "role=\042description\042" : "verification-band";
  char *field=memmem(bytes,(size_t)end,marker,strlen(marker));
  if(!field) { free(bytes); errno=EINVAL; return -1; }
  off64_t position=field-bytes+(applies(fd,"metadata-missing") ? 16 : 0);
  free(bytes);
  if(pw(fd,"X",1,position)!=1) return -1;
 }
 if(applies(fd,"verify")) {
  ssize_t (*pw)(int,const void*,size_t,off64_t)=dlsym(RTLD_NEXT,"pwrite64");
  if(pw(fd,"BAD!",4,0)!=4) return -1;
 }
 int result=real(fd);
 if(!result && (applies(fd,"metadata") || applies(fd,"metadata-missing"))) {
  int witness=open(getenv("CUGEO_WRITER_TRIGGER"),O_WRONLY|O_TRUNC);
  if(witness<0) return -1;
  ssize_t written=write(witness,"metadata-mutated",16);
  close(witness);
  if(written!=16) { errno=EIO; return -1; }
 }
 return result;
}
