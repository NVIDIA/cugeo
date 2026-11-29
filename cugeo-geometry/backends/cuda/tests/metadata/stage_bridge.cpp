// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_bridge.hpp"
#include "../../src/api/proximity_internal.hpp"
#include "../../src/providers/prepared_metadata.hpp"
#include <stdexcept>
namespace cugeo_geometry_cuda::metadata_test {
cugeo_geometry_cuda_status stage(Kind kind,cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* left,cugeo_geometry_cuda_geometry* right,
    cugeo_geometry_cuda_index* index,const void* request,uint64_t* out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    if (out) *out=0;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        const cugeo_geometry_cuda_prepared_request* prepared_request=nullptr;
        uint64_t pairs=0;
        switch (kind) {
            case Kind::Pairing: {
                const auto* r=static_cast<const cugeo_geometry_cuda_pairing_request*>(request);
                pairing_metadata(context,left,right,r); pairs=r->pair_count; break;
            }
            case Kind::DWithinPairs: {
                const auto* r=static_cast<const cugeo_geometry_cuda_dwithin_pairs_request*>(request);
                dwithin_pairs_descriptor(context,left,right,r); pairs=r->pair_count; break;
            }
            case Kind::Prepared: case Kind::Cursor:
                prepared_request=static_cast<const cugeo_geometry_cuda_prepared_request*>(request);
                prepared_metadata(context,left,index,prepared_request,kind==Kind::Cursor); break;
        }
        result_metadata(stats,out);
        // The actual provider callback establishes this same scope before its
        // authoritative Prepared builder. Include the lock and context binding
        // rather than timing cached index_info or a copied domain formula.
        std::lock_guard<std::mutex> lock(context->mutex);
        return cuda_cpp::guarded(d,[&] {
            auto* c=static_cast<cuda_cpp::Context*>(context->state);
            cuda_cpp::Scope scope(c);
            if (prepared_request) {
                const cuda_cpp::Prepared prepared(c,static_cast<cuda_cpp::Geometry*>(left->state),
                    static_cast<cuda_cpp::Index*>(index->state),*prepared_request);
                *out=1+prepared.domain.point_begin+prepared.domain.point_count+
                    prepared.domain.region_begin+prepared.domain.region_count+prepared.view.groups;
            } else *out=1+pairs;
        });
    });
}
void private_contracts(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,const cugeo_geometry_cuda_prepared_request& request) {
    auto* c=static_cast<cuda_cpp::Context*>(context->state);
    auto* p=static_cast<cuda_cpp::Geometry*>(points->state);
    auto* i=static_cast<cuda_cpp::Index*>(index->state);
    std::lock_guard<std::mutex> lock(context->mutex);
    cuda_cpp::Scope scope(c);
    auto foreign=std::make_unique<cuda_cpp::Context>();
    // No resource access or driver calls through this synthetic context: the
    // actual builder must reject its context identity after obtaining the real
    // index view. Clear the identity before its normal destructor runs.
    foreign->context=reinterpret_cast<CUcontext>(uintptr_t(1));
    bool rejected=false;
    try { const cuda_cpp::Prepared invalid(foreign.get(),p,i,request); }
    catch (const cuda_cpp::Failure& e) { rejected=e.status==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && e.message=="prepared view belongs to another CUDA context"; }
    foreign->context=nullptr;
    if (!rejected) throw std::runtime_error("private prepared view owner invariant was skipped");
    const auto original=i->session; i->session=nullptr;
    try { const cuda_cpp::Prepared invalid(c,p,i,request); rejected=false; }
    catch (const cuda_cpp::Failure& e) { rejected=e.status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && e.message=="prepared provider view is unavailable"; }
    i->session=original;
    if (!rejected) throw std::runtime_error("private prepared view readiness was skipped");
}
}
