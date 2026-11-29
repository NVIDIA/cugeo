// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace sx {
struct Failure : std::runtime_error {
    int code;
    Failure(int c, const char* message) : std::runtime_error(message), code(c) {}
};
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw Failure(e == cudaErrorMemoryAllocation ? 2 : 3, cudaGetErrorString(e));
}
inline void check(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char* message = "CUDA driver error";
        cuGetErrorString(e, &message);
        throw Failure(e == CUDA_ERROR_OUT_OF_MEMORY ? 2 : 3, message);
    }
}
inline uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX-a) throw Failure(2, "size overflow");
    return a+b;
}
inline uint64_t mul(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX/b) throw Failure(2, "size overflow");
    return a*b;
}
inline uint64_t round_up(uint64_t n, uint64_t alignment) {
    const auto remainder = n % alignment;
    return remainder ? add(n,alignment-remainder) : n;
}
inline uint64_t layout_bytes(std::initializer_list<uint64_t> sizes) {
    uint64_t n=0;
    for (const auto size : sizes) if (size) n=add(round_up(n,256),size);
    return round_up(n,256);
}

// A bounded, non-owning allocation cursor. Only its owner can create a view;
// allocating views from one arena consumes disjoint, aligned extents. A view
// never frees storage and must retire before the owning arena does.
class ArenaView {
    friend class DeviceArena;
    uint8_t* data_=nullptr;
    uint64_t capacity_=0, used_=0;
    ArenaView(uint8_t* data,uint64_t bytes):data_(data),capacity_(bytes) {}
public:
    ArenaView()=default;
    ArenaView(const ArenaView&)=delete;
    ArenaView& operator=(const ArenaView&)=delete;
    ArenaView(ArenaView&& other) noexcept
        :data_(std::exchange(other.data_,nullptr)),capacity_(std::exchange(other.capacity_,0)),
         used_(std::exchange(other.used_,0)) {}
    ArenaView& operator=(ArenaView&& other) noexcept {
        if (this!=&other) {
            data_=std::exchange(other.data_,nullptr); capacity_=std::exchange(other.capacity_,0);
            used_=std::exchange(other.used_,0);
        }
        return *this;
    }
    template<class T> T* allocate(uint64_t n) {
        if (!n) return nullptr;
        const auto offset=round_up(used_,256),end=add(offset,mul(n,sizeof(T)));
        if (end>capacity_) throw Failure(3,"bounded arena view layout mismatch");
        used_=end;
        return reinterpret_cast<T*>(data_+offset);
    }
    void* data() const { return data_; }
    uint64_t size_bytes() const { return capacity_; }
};

// A host's device allocator (cugeo_geometry_cuda_device_allocator), shared by the context
// that received it and every arena allocated through it. All calls use the
// context's stream. The last reference calls the host's release, once the
// context has been created; a failed creation leaves user_data to the host.
struct DeviceAllocator {
    static constexpr uint64_t alignment=256;
    int32_t (*allocate)(void*,uint64_t,uint64_t,CUstream,void**)=nullptr;
    void (*deallocate)(void*,void*,uint64_t,uint64_t,CUstream)=nullptr;
    void (*release)(void*)=nullptr;
    int32_t (*owns)(void*,const void*,uint64_t)=nullptr;
    uint64_t (*available)(void*)=nullptr;
    void* user_data=nullptr;
    CUstream stream=nullptr;
    bool releases=false;
    std::atomic<uint64_t> references{1};
    void retain() noexcept { references.fetch_add(1,std::memory_order_relaxed); }
    void drop() noexcept {
        if (references.fetch_sub(1,std::memory_order_acq_rel)!=1) return;
        if (releases && release) release(user_data);
        delete this;
    }
};

// One explicitly backed allocation: a VMM mapping whose physical size is
// rounded to the CUDA allocation granularity before admission, or, with a
// host allocator, an allocation from it rounded to 256 bytes. Slices are
// aligned to 256 bytes; callers retain the arena until completion.
class DeviceArena {
    CUdeviceptr address_=0;
    CUmemGenericAllocationHandle handle_=0;
    uint64_t physical_=0, used_=0;
    bool mapped_=false;
    DeviceAllocator* allocator_=nullptr;
    void reset() noexcept {
        if (allocator_) {
            allocator_->deallocate(allocator_->user_data,reinterpret_cast<void*>(address_),physical_,
                                   DeviceAllocator::alignment,allocator_->stream);
            allocator_->drop();
        } else {
            if (mapped_) cuMemUnmap(address_,physical_);
            if (handle_) cuMemRelease(handle_);
            if (address_) cuMemAddressFree(address_,physical_);
        }
        address_=0; handle_=0; physical_=0; used_=0; mapped_=false; allocator_=nullptr;
    }
public:
    DeviceArena() = default;
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&& other) noexcept
        :address_(std::exchange(other.address_,0)),
         handle_(std::exchange(other.handle_,0)),
         physical_(std::exchange(other.physical_,0)),
         used_(std::exchange(other.used_,0)),
         mapped_(std::exchange(other.mapped_,false)),
         allocator_(std::exchange(other.allocator_,nullptr)) {}
    DeviceArena& operator=(DeviceArena&& other) noexcept {
        if (this!=&other) {
            reset();
            address_=std::exchange(other.address_,0);
            handle_=std::exchange(other.handle_,0);
            physical_=std::exchange(other.physical_,0);
            used_=std::exchange(other.used_,0);
            mapped_=std::exchange(other.mapped_,false);
            allocator_=std::exchange(other.allocator_,nullptr);
        }
        return *this;
    }
    ~DeviceArena() { reset(); }
    static CUmemAllocationProp properties(int device) {
        CUmemAllocationProp p{};
        p.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id=device;
        return p;
    }
    static uint64_t granularity(int device) {
        auto p=properties(device);
        size_t n;
        check(cuMemGetAllocationGranularity(&n,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        return n;
    }
    // Backs `bytes`, rounded up, from `allocator` when given, else as a VMM
    // mapping on `device`; throws Failure(2) past `physical_cap` or on
    // exhaustion, Failure(3) on any other error. An allocator's refusal
    // (status 2, or success with a null address) is recoverable: when the
    // allocator left cudaErrorMemoryAllocation as the runtime's last error,
    // reserve consumes exactly that error, so a caller's fallback does not
    // report it. Any other pending error, sticky ones included, stays.
    void reserve(uint64_t bytes, uint64_t physical_cap, int device, DeviceAllocator* allocator=nullptr) {
        if (allocator) {
            const auto physical=round_up(bytes,DeviceAllocator::alignment);
            if (physical > physical_cap) throw Failure(2,"device arena exceeds admitted capacity");
            if (!physical) return;
            void* address=nullptr;
            const auto status=allocator->allocate(allocator->user_data,physical,DeviceAllocator::alignment,allocator->stream,&address);
            if (status!=0 && status!=2) throw Failure(3,"the host device allocator failed");
            if (status || !address) {
                if (cudaPeekAtLastError()==cudaErrorMemoryAllocation) cudaGetLastError();
                throw Failure(2,"the host device allocator refused the allocation");
            }
            allocator->retain();
            allocator_=allocator; address_=reinterpret_cast<CUdeviceptr>(address); physical_=physical; mapped_=true;
            return;
        }
        physical_=round_up(bytes,granularity(device));
        if (physical_ > physical_cap) throw Failure(2,"device arena exceeds admitted capacity");
        if (!physical_) return;
        auto p=properties(device);
        check(cuMemAddressReserve(&address_,physical_,0,0,0));
        check(cuMemCreate(&handle_,physical_,&p,0));
        check(cuMemMap(address_,physical_,0,handle_,0));
        mapped_=true;
        CUmemAccessDesc access{};
        access.location=p.location;
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(cuMemSetAccess(address_,physical_,&access,1));
    }
    template<class T> T* allocate(uint64_t n) {
        if (!n) return nullptr;
        const auto offset=round_up(used_,256);
        const auto end=add(offset,mul(n,sizeof(T)));
        if (!mapped_ || end>physical_) throw Failure(3,"internal arena layout mismatch");
        used_=end;
        return reinterpret_cast<T*>(address_+offset);
    }
    ArenaView allocate_view(uint64_t bytes) { return ArenaView(allocate<uint8_t>(bytes),bytes); }
    uint64_t physical_bytes() const { return physical_; }
};
}
