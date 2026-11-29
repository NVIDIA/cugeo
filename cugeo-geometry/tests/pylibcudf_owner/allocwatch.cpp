// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
extern "C" void* __libc_malloc(std::size_t);
extern "C" void __libc_free(void*);
extern "C" void* __libc_calloc(std::size_t,std::size_t);
extern "C" void* __libc_realloc(void*,std::size_t);
namespace {
struct Allocation { std::uintptr_t address; std::size_t bytes; std::uint64_t sequence; };
struct Watch { std::uintptr_t address; std::size_t bytes; std::uint64_t allocated; std::uint64_t freed; };
Allocation allocations[65536]{};
Watch watches[512]{};
std::atomic_flag lock=ATOMIC_FLAG_INIT;
bool active=false;
std::uint64_t sequence=0;
std::size_t count=0, watched=0;
int overflow=0;
struct Guard { Guard(){while(lock.test_and_set(std::memory_order_acquire)) {}} ~Guard(){lock.clear(std::memory_order_release);} };
void allocation(void* pointer,std::size_t bytes) noexcept {
  if(!pointer)return;
  Guard guard;
  if(!active)return;
  if(count==65536){overflow=1;return;}
  allocations[count++]={reinterpret_cast<std::uintptr_t>(pointer),bytes,++sequence};
}
void deallocation(void* pointer) noexcept {
  if(!pointer)return;
  Guard guard;
  auto address=reinterpret_cast<std::uintptr_t>(pointer);
  for(std::size_t i=0;i<watched;++i)if(watches[i].address==address && watches[i].freed==0)watches[i].freed=++sequence;
}
}
extern "C" void* malloc(std::size_t bytes) noexcept {auto p=__libc_malloc(bytes);allocation(p,bytes);return p;}
extern "C" void free(void* pointer) noexcept {deallocation(pointer);__libc_free(pointer);}
extern "C" void* calloc(std::size_t n,std::size_t bytes) noexcept {auto p=__libc_calloc(n,bytes);allocation(p,n*bytes);return p;}
extern "C" void* realloc(void* old,std::size_t bytes) noexcept {
  auto p=__libc_realloc(old,bytes);
  if(p!=old && (p || bytes==0))deallocation(old);
  if(p && p!=old)allocation(p,bytes);
  return p;
}
extern "C" int owner_trace_begin() noexcept {Guard guard;if(active)return -1;active=true;return 0;}
extern "C" int owner_trace_watch(std::uintptr_t address) noexcept {
  Guard guard;
  if(!active || overflow || watched==512)return -1;
  for(std::size_t i=count;i>0;--i)if(allocations[i-1].address==address){auto a=allocations[i-1];watches[watched]={address,a.bytes,a.sequence,0};return static_cast<int>(watched++);}
  return -1;
}
extern "C" int owner_trace_read(int index,std::uintptr_t* address,std::size_t* bytes,std::uint64_t* allocated,std::uint64_t* freed) noexcept {
  Guard guard;if(index<0 || static_cast<std::size_t>(index)>=watched || overflow)return -1;
  auto w=watches[index];*address=w.address;*bytes=w.bytes;*allocated=w.allocated;*freed=w.freed;return 0;
}
extern "C" int owner_trace_status() noexcept {Guard guard;return overflow ? -1 : 0;}
extern "C" void* owner_trace_control_new(std::size_t bytes) {return ::operator new(bytes);}
extern "C" void owner_trace_control_delete(void* pointer) noexcept {::operator delete(pointer);}
