// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../providers/provider.h"
#include "../fragments/telemetry_limits.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

extern "C" const char* cugeo_geometry_cuda_rt_backend_contract_json();
namespace {
struct Invalid { cugeo_geometry_cuda_status status; const char* message; };
void require(bool condition, cugeo_geometry_cuda_status status, const char* message) {
    if (!condition) throw Invalid{status,message};
}
void wkb_srid_flags(uint32_t flags, cugeo_geometry_cuda_srid_mode mode) {
    require((flags&(CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID))!=(CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB SRID flags EXPLICIT_SRID and RECORD_SRID exclude each other");
    require(!(flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID) || mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB RECORD_SRID requires UNIFORM SRID mode");
}
template<class T> void descriptor_header(const T* value) {
    require(value && value->struct_size>=sizeof(T),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing or short structure");
    // A larger descriptor is accepted only when its declared extension is zero.
    const auto* bytes=reinterpret_cast<const uint8_t*>(value);
    for (uint64_t i=sizeof(T);i<value->struct_size;++i)
        require(bytes[i]==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero structure extension");
}
template<class T> void descriptor(const T* value) {
    descriptor_header(value);
    for (auto word:value->reserved) require(word==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
}
// Output descriptors may be reused without clearing fields assigned by a prior
// successful call. Only their caller-owned ABI prefix/extension is input.
template<class T> void output_descriptor(const T* value) { descriptor_header(value); }
void diagnostic(cugeo_geometry_cuda_diagnostic* d, cugeo_geometry_cuda_status status, const char* message) {
    if (!d) return;
    d->status=status; d->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    std::snprintf(d->message,sizeof(d->message),"%s",message ? message : "");
}
template<class F> cugeo_geometry_cuda_status boundary(cugeo_geometry_cuda_diagnostic* d,F f) noexcept {
    try {
        if (d) descriptor(d);
    } catch (...) { return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; }
    diagnostic(d,CUGEO_GEOMETRY_CUDA_SUCCESS,"");
    try { return f(); }
    catch (const Invalid& e) { diagnostic(d,e.status,e.message); return e.status; }
    catch (const std::bad_alloc&) { diagnostic(d,CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,"host allocation failed"); return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED; }
    catch (const std::exception& e) { diagnostic(d,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,e.what()); return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
    catch (...) { diagnostic(d,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"unexpected native failure"); return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
}
const cugeo_geometry_cuda_provider_table* select_provider(uint32_t p) {
    require(p==CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT || p==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP || p==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_OXIDE,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid provider tag");
    require(p!=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_OXIDE,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"cuda_oxide is not installed");
    const auto* provider=cugeo_geometry_cuda_cpp_provider_factory();
    require(provider && provider->provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && provider->struct_size==sizeof(cugeo_geometry_cuda_provider_table),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"incompatible provider table");
    return provider;
}
}
struct cugeo_geometry_cuda_context {
    std::atomic<uint64_t> refs{1};
    const cugeo_geometry_cuda_provider_table* provider=nullptr;
    void* state=nullptr;
    std::mutex mutex;
    ~cugeo_geometry_cuda_context() { if (state) provider->context_destroy(state); }
};
struct Resource {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state=nullptr;
    uint32_t kind;
    /* Private leases of failed borrows whose release failed: the first in
     * unreleased_lease, any later ones in unreleased_overflow. Each still
     * depends on this resource and its context, so release_resource destroys
     * neither while one remains. Guarded by owner->mutex. */
    void* unreleased_lease=nullptr;
    std::vector<void*> unreleased_overflow;
    Resource(cugeo_geometry_cuda_context* c,uint32_t k):owner(c),provider(c->provider),kind(k) { cugeo_geometry_cuda_context_retain(c); }
    /* Makes room for one more unreleased lease. Allocates only while the
     * inline slot is taken; may throw std::bad_alloc. */
    void reserve_unreleased_lease() {
        if (unreleased_lease) unreleased_overflow.reserve(unreleased_overflow.size()+1);
    }
    /* Keeps a lease whose release failed in the room reserve_unreleased_lease()
     * made, without allocating. */
    void keep_unreleased_lease(void* lease) noexcept {
        if (!unreleased_lease) unreleased_lease=lease;
        else unreleased_overflow.push_back(lease);
    }
    /* Releases each unreleased lease once more and keeps those whose release
     * fails again; returns true when none is left. */
    bool release_unreleased_leases() noexcept {
        std::lock_guard<std::mutex> lock(owner->mutex);
        const auto released=[&](void* lease) { return provider->lease_release(owner->state,lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS; };
        if (unreleased_lease && released(unreleased_lease)) unreleased_lease=nullptr;
        unreleased_overflow.erase(std::remove_if(unreleased_overflow.begin(),unreleased_overflow.end(),released),
            unreleased_overflow.end());
        return !unreleased_lease && unreleased_overflow.empty();
    }
    std::vector<std::shared_ptr<Resource>> inputs;
    ~Resource() {
        { std::lock_guard<std::mutex> lock(owner->mutex); if (state) provider->resource_destroy(owner->state,kind,state); }
        cugeo_geometry_cuda_context_release(owner);
    }
};
struct cugeo_geometry_cuda_geometry : Resource {
    uint32_t geometry_kind;
    std::atomic<uint32_t> operand_kind;
    uint64_t rows;
    // Normalized MultiPoint/MultiLineString imports admit inspection and
    // per-row functions through Resource ownership, but not prepared operands.
    bool executable=true;
    // Pending device facts: extraction and stream-ordered export consume them;
    // inspection additionally resolves an extraction at a batch decision.
    std::atomic<bool> pending{false};
    bool inspect_pending=false;
    cugeo_geometry_cuda_geometry(cugeo_geometry_cuda_context *c, uint32_t k, uint64_t n)
        : Resource(c, CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY), geometry_kind(k), operand_kind(k), rows(n) {}
};
inline uint32_t operation_kind(const cugeo_geometry_cuda_geometry *g, uint32_t required = CUGEO_GEOMETRY_CUDA_POINT) {
    const auto kind = g->geometry_kind == CUGEO_GEOMETRY_CUDA_WKB ? g->operand_kind.load() : g->geometry_kind;
    return kind == CUGEO_GEOMETRY_CUDA_ANY ? required : kind;
}
struct cugeo_geometry_cuda_index:Resource { explicit cugeo_geometry_cuda_index(cugeo_geometry_cuda_context* c):Resource(c,CUGEO_GEOMETRY_CUDA_PRIVATE_INDEX) {} };
inline void release_resource(Resource* resource) noexcept;
struct cugeo_geometry_cuda_result:Resource {
    // The geometry a stream-ordered export reads on the device, held for the
    // life of the result.
    cugeo_geometry_cuda_geometry* source=nullptr;
    explicit cugeo_geometry_cuda_result(cugeo_geometry_cuda_context* c):Resource(c,CUGEO_GEOMETRY_CUDA_PRIVATE_RESULT) {}
    ~cugeo_geometry_cuda_result() {
        if (!source) return;
        { std::lock_guard<std::mutex> lock(owner->mutex);
          if (state) provider->resource_destroy(owner->state,kind,state);
          state=nullptr; }
        release_resource(source);
    }
};
/* Drops one reference. The last one retries the resource's unreleased leases
 * and destroys the resource only when none is left; otherwise the resource and
 * its context stay allocated for the life of the process. The caller does not
 * hold owner->mutex. */
inline void release_resource(Resource* resource) noexcept {
    if (resource->refs.fetch_sub(1,std::memory_order_acq_rel)!=1) return;
    if (!resource->release_unreleased_leases()) return;
    switch (resource->kind) {
      case CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY: delete static_cast<cugeo_geometry_cuda_geometry*>(resource); break;
      case CUGEO_GEOMETRY_CUDA_PRIVATE_INDEX: delete static_cast<cugeo_geometry_cuda_index*>(resource); break;
      case CUGEO_GEOMETRY_CUDA_PRIVATE_RESULT: delete static_cast<cugeo_geometry_cuda_result*>(resource); break;
      default: std::terminate();
    }
}
/* A public device lease and the private lease it publishes. Until the SDK
 * returns it to the caller it is unpublished, and every exit before that
 * retires its private lease through borrow() or retire_unpublished(), the
 * latter only after borrow(). Both run under resource->owner->mutex. */
struct cugeo_geometry_cuda_device_lease {
    Resource* resource;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state=nullptr;
    explicit cugeo_geometry_cuda_device_lease(Resource* r):resource(r),provider(r->provider) { r->refs.fetch_add(1,std::memory_order_relaxed); }
    ~cugeo_geometry_cuda_device_lease() { release_resource(resource); }
    /* Runs one provider borrow or acquire entry with &state as its lease
     * output and returns its status. On failure the private lease the entry
     * left, if any, is retired (provider.h). Makes the room
     * retire_unpublished() may need first, so it throws std::bad_alloc before
     * the entry runs or not at all. */
    template<class Borrow> cugeo_geometry_cuda_status borrow(Borrow&& entry) {
        resource->reserve_unreleased_lease();
        const cugeo_geometry_cuda_status status=entry(&state);
        if (status) retire_unpublished();
        return status;
    }
    /* Releases the unpublished private lease and clears it. A lease whose
     * release fails stays with its resource as an unreleased lease; the
     * caller's status stays the borrow's. */
    void retire_unpublished() noexcept {
        if (state && provider->lease_release(resource->owner->state,state,nullptr))
            resource->keep_unreleased_lease(state);
        state=nullptr;
    }
};
namespace {
void same_owner(cugeo_geometry_cuda_context* c,Resource* r) {
    require(c && r,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or resource");
    require(r->owner==c && r->provider==c->provider,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"resource belongs to another context/provider");
}
void not_pending(Resource* r) {
    require(r->kind!=CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY || !static_cast<cugeo_geometry_cuda_geometry*>(r)->pending,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "a pending geometry needs a stream-ordered consumer");
}
void owner(cugeo_geometry_cuda_context* c,Resource* r) {
    same_owner(c,r);
    not_pending(r);
}
// This overload refuses a whole carrier with unsupported families. Operations
// that execute those families or refuse them only for demanded rows check
// ownership on the Resource instead.
void owner(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* g) {
    owner(c,static_cast<Resource*>(g));
    require(g->executable,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"MultiPoint/MultiLineString geometry is not executable by this operation");
}
// The operand kind and executable gate of a geometry its provider has just
// published, from its info: WKB admission uses demanded root facts in the
// batched operand owner, and normalized MultiPoint/MultiLineString keep their
// operation gate. The caller holds the context mutex.
inline cugeo_geometry_cuda_status publish_operand_gates(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,
                                          cugeo_geometry_cuda_diagnostic* d) {
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    const auto status=context->provider->geometry_info(context->state,geometry->state,&info,d);
    if (status) return status;
    geometry->operand_kind=cugeo_geometry_cuda_geometry_operand_kind(info.kind,info.family_mask);
    geometry->executable=info.kind==CUGEO_GEOMETRY_CUDA_WKB ||
        !(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
void stats_init(cugeo_geometry_cuda_stats* stats) { if (stats) output_descriptor(stats); }
void stats_copy(cugeo_geometry_cuda_stats* destination,const cugeo_geometry_cuda_stats& source) {
    if (destination) { const auto size=destination->struct_size; *destination=source; destination->struct_size=size; }
}
template<class T> void retain(T* p) noexcept { if (p) p->refs.fetch_add(1,std::memory_order_relaxed); }
template<class T> void release(T* p) noexcept { if (p && p->refs.fetch_sub(1,std::memory_order_acq_rel)==1) delete p; }
}
