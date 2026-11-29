// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The SDK's free-memory reading (src/runtime/device_free_memory.hpp) over
// injected sources: which device kind reads /proc/meminfo, that residency
// telemetry never does, and the room a context sizes work from
// (Context::cap), page-locked bytes excluded from what swap can take. Needs
// no GPU. The parse and the estimate are
// host_meminfo.cpp; the live reading of device 0 is device_free_memory.cpp.
#include "cuda_cpp_internal.hpp"

#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

using cugeo_geometry_cuda::runtime::DriverMemory;
using cugeo_geometry_cuda::runtime::FreeMemory;
using cugeo_geometry_cuda::runtime::FreeMemorySources;
using cugeo_geometry_cuda::runtime::HostMeminfo;
using cugeo_geometry_cuda::runtime::parse_host_meminfo;
using cugeo_geometry_cuda::runtime::read_driver_memory;
using cugeo_geometry_cuda::runtime::read_free_memory;

namespace {

unsigned checks=0;
void ensure(bool condition,const char* what) {
    ++checks;
    if (!condition) throw std::runtime_error(what);
}

constexpr std::uint64_t kKib=1024;

// One controlled reading of each source; the meminfo source parses text.
struct Readings {
    CUresult driver_status=CUDA_SUCCESS;
    std::size_t driver_free=0,driver_total=400;
    CUresult integrated_status=CUDA_SUCCESS;
    int integrated=0;
    std::string meminfo;
    int meminfo_reads=0;
} readings;

CUresult mem_get_info(std::size_t* free_bytes,std::size_t* total_bytes) {
    *free_bytes=readings.driver_free; *total_bytes=readings.driver_total;
    return readings.driver_status;
}
CUresult integrated(int* value) {
    *value=readings.integrated;
    return readings.integrated_status;
}
std::optional<HostMeminfo> host_meminfo() {
    ++readings.meminfo_reads;
    return parse_host_meminfo(readings.meminfo);
}
const FreeMemorySources controlled{mem_get_info,integrated,host_meminfo};

// 300 kB available, 100 kB used, 30 kB of it the device's, 200 kB free swap:
// 370 kB allocatable.
constexpr char kWarm[]="MemTotal: 400 kB\nMemAvailable: 300 kB\nSwapFree: 200 kB\nNvMapMemUsed: 30 kB\n";

FreeMemory read(const Readings& next) {
    readings=next;
    FreeMemory memory;
    ensure(read_free_memory(memory,controlled)==CUDA_SUCCESS,"controlled reading succeeds");
    return memory;
}

Readings device(std::size_t driver_free,int attribute,const char* text=kWarm) {
    Readings value;
    value.driver_free=driver_free; value.driver_total=1000*kKib; value.integrated=attribute; value.meminfo=text;
    return value;
}

void combines_the_readings() {
    // A discrete device reads the driver's free figure and never /proc/meminfo.
    auto memory=read(device(50*kKib,0));
    ensure(memory.allocatable==50*kKib && !memory.integrated && readings.meminfo_reads==0,"discrete: driver free");
    ensure(memory.driver_free==50*kKib && memory.driver_total==1000*kKib && memory.residency()==950*kKib,
           "discrete: the driver's figures");
    ensure(read(device(0,0)).allocatable==0,"discrete: nothing free");
    // So does a device whose attribute cannot be read.
    auto unread=device(50*kKib,1);
    unread.integrated_status=CUDA_ERROR_INVALID_VALUE;
    memory=read(unread);
    ensure(memory.allocatable==50*kKib && !memory.integrated && readings.meminfo_reads==0,"unread attribute: discrete");
    // An integrated device whose driver free figure is below its allocatable
    // figure sizes work from the allocatable figure, and keeps the driver's
    // figures for residency.
    memory=read(device(50*kKib,1));
    ensure(memory.allocatable==370*kKib && memory.integrated && readings.meminfo_reads==1,"integrated: allocatable");
    ensure(memory.driver_free==50*kKib && memory.residency()==950*kKib,"integrated: the driver's figures");
    ensure(read(device(500*kKib,1)).allocatable==500*kKib,"integrated: driver figure larger");
    ensure(read(device(50*kKib,1,"")).allocatable==50*kKib,"integrated: driver figure without meminfo");
}

void reports_the_driver_failure() {
    auto failing=device(50*kKib,1);
    failing.driver_status=CUDA_ERROR_INVALID_CONTEXT;
    readings=failing;
    FreeMemory memory;
    memory.allocatable=99;
    ensure(read_free_memory(memory,controlled)==CUDA_ERROR_INVALID_CONTEXT,"driver failure returned");
    ensure(memory.allocatable==99 && readings.meminfo_reads==0,"failure writes nothing and reads no meminfo");
}

// A context's room (Context::cap, which bounds every operation's
// memory_cap through execution()) is min(owned budget, allocatable memory)
// without a pool or allocator reserve; residency stays the driver's.
void context_room_is_the_allocatable_figure() {
    using cugeo_geometry_cuda::cuda_cpp::Context;
    Context context;
    context.options.owned_device_bytes=1000*kKib;
    context.free_memory_sources=&controlled;
    readings=device(50*kKib,1);
    ensure(context.cap(0)==370*kKib,"integrated room is the allocatable figure");
    ensure(context.residency()==950*kKib,"integrated residency is the driver's");
    context.forget_residency();
    readings=device(50*kKib,0);
    ensure(context.cap(0)==50*kKib,"discrete room is the driver free figure");
    context.forget_residency();
    readings=device(5000*kKib,0);
    ensure(context.cap(0)==1000*kKib,"room is at most the owned budget");
    context.forget_residency();
    readings=device(50*kKib,1);
    auto failing=readings; failing.driver_status=CUDA_ERROR_INVALID_CONTEXT; readings=failing;
    bool refused=false;
    try { static_cast<void>(context.cap(0)); } catch (const cugeo_geometry_cuda::cuda_cpp::Failure& failure) { refused=failure.status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
    ensure(refused,"a failed reading refuses with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
}

// Of the warm reading's 70 host kB, 20 are Unevictable (mlocked): free swap
// takes the other 50, so 350 kB allocatable. kUnmapped is the same host on a
// kernel without NvMapMemUsed (GB10-class): MemAvailable alone, 300 kB.
constexpr char kLocked[]="MemTotal: 400 kB\nMemAvailable: 300 kB\nSwapFree: 200 kB\nNvMapMemUsed: 30 kB\n"
                         "Unevictable: 20 kB\nMlocked: 20 kB\n";
constexpr char kUnmapped[]="MemTotal: 400 kB\nMemAvailable: 300 kB\nSwapFree: 200 kB\n"
                           "Unevictable: 20 kB\nMlocked: 20 kB\n";

// The estimate counts no page-locked host byte as swappable: neither the
// kernel's Unevictable pages nor the context's own kept control-mirror
// blocks, which sit among the used bytes outside NvMapMemUsed. The oracle is
// MemAvailable + min(used - NvMapMemUsed - Unevictable - kept, SwapFree),
// from the case's own fields; a room with no minimum adds the kept blocks
// back, which admission frees before it refuses. A discrete device and a
// kernel without NvMapMemUsed keep their figures whatever is pinned.
void pinned_bytes_are_not_swappable() {
    ensure(read(device(50*kKib,1,kLocked)).allocatable==(300+std::min<std::uint64_t>(100-30-20,200))*kKib,
           "integrated: Unevictable is not swappable");
    using cugeo_geometry_cuda::cuda_cpp::Context;
    const auto room=[](const Readings& next,std::uint64_t kept) {
        Context context;
        context.options.owned_device_bytes=1000*kKib;
        context.free_memory_sources=&controlled;
        context.mirror_free_bytes=kept;
        readings=next;
        const auto free_bytes=context.device_free();
        const auto cap=context.cap(0);
        context.mirror_free_bytes=0;
        return std::pair{free_bytes,cap};
    };
    constexpr std::uint64_t kKept=10*kKib;
    const auto [locked_free,locked_room]=room(device(50*kKib,1,kLocked),kKept);
    ensure(locked_free==(300+std::min<std::uint64_t>(100-30-20-10,200))*kKib,
           "integrated: the context's kept blocks are not swappable");
    ensure(locked_room==locked_free+kKept,"integrated: the room adds the kept blocks back");
    ensure(room(device(50*kKib,1),kKept).first==360*kKib,"integrated: kept blocks without Unevictable");
    // Controls: a discrete device reads the driver alone; a kernel without
    // NvMapMemUsed reads MemAvailable alone, the room adding the kept blocks.
    const auto discrete=room(device(50*kKib,0,kLocked),kKept);
    ensure(discrete.first==50*kKib && discrete.second==50*kKib,"discrete: driver free whatever is pinned");
    const auto unmapped=room(device(50*kKib,1,kUnmapped),kKept);
    ensure(unmapped.first==300*kKib && unmapped.second==310*kKib,"no NvMapMemUsed: MemAvailable whatever is pinned");
    ensure(read(device(50*kKib,1,kUnmapped)).allocatable==300*kKib,"no NvMapMemUsed: reading unchanged");
}

// Keeping or taking a mirror block changes the page-locked bytes the
// integrated figure excludes, so on an integrated device it invalidates the
// cached sample and the next figure follows; a discrete device, whose figure
// does not read them, keeps reusing its sample. The block is host memory the
// context only links, taken back before the context is destroyed.
void keep_and_take_invalidate_the_sample() {
    alignas(16) static unsigned char block[64];
    for (int attribute:{1,0}) {
        cugeo_geometry_cuda::cuda_cpp::Context context;
        context.options.owned_device_bytes=1000*kKib;
        context.free_memory_sources=&controlled;
        readings=device(50*kKib,attribute);
        const auto before=context.device_free();
        context.keep_mirror(block,10*kKib);
        if (attribute) {
            ensure(context.device_free()==before-10*kKib,"integrated: a kept block's bytes leave the figure");
            ensure(context.take_mirror(10*kKib)==block && context.device_free()==before,
                   "integrated: a taken block's bytes return to it");
        } else {
            ensure(context.sample_current() && context.device_free()==before,"discrete: the sample stays");
            ensure(context.take_mirror(10*kKib)==block && context.sample_current(),"discrete: the sample stays");
        }
    }
}

// Residency telemetry reads only the driver's figures, never /proc/meminfo,
// even on an integrated device; only a figure that bounds a room reads it,
// once per sample.
void telemetry_reads_no_meminfo() {
    readings=device(50*kKib,1);
    DriverMemory driver;
    ensure(read_driver_memory(driver,controlled)==CUDA_SUCCESS && driver.driver_free==50*kKib &&
           driver.residency()==950*kKib,"the driver's figures");
    ensure(readings.meminfo_reads==0,"a driver reading reads no meminfo");
    cugeo_geometry_cuda::cuda_cpp::Context context;
    context.options.owned_device_bytes=1000*kKib;
    context.free_memory_sources=&controlled;
    ensure(context.residency()==950*kKib && context.observed_residency()==950*kKib,"context residency");
    ensure(readings.meminfo_reads==0,"residency samples read no meminfo");
    ensure(context.cap(0)==370*kKib && readings.meminfo_reads==1,"the room reads meminfo");
    ensure(context.cap(0)==370*kKib && readings.meminfo_reads==1,"once per sample");
    ensure(context.residency()==950*kKib && readings.meminfo_reads==1,"a new residency sample reads none");
}

}  // namespace

int main() {
    try {
        combines_the_readings();
        reports_the_driver_failure();
        context_room_is_the_allocatable_figure();
        telemetry_reads_no_meminfo();
        pinned_bytes_are_not_swappable();
        keep_and_take_invalidate_the_sample();
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL after %u checks: %s\n",checks,error.what());
        return 1;
    }
    std::printf("device free memory sources: %u checks\n",checks);
    return 0;
}
