// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "api_internal.hpp"
#include "../providers/geometry_gather.hpp"

namespace cugeo_geometry_cuda::private_wkb {
// Internal completed WKB storage, never a cugeo_geometry_cuda_geometry/public kind. Retains
// the existing context reference until Geometry/Buffer destruction under its
// mutex and resource-destruction binding. SDK-owned input spans stay immutable
// through the call; storage is adopted after validation/retirement. Descriptor
// rejection leaves the input caller-owned. Selection/source borrows last through the
// blocking call. No validity check or assurance upgrade is performed.
// gather first checks the selection's header, extension and reserved words as
// the public gather does, with the same status, then admits no gather flag
// (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR), before it retains the context or allocates.
// Failures throw cuda_cpp::Failure or allocation exceptions.
class Geometry {
    std::unique_ptr<cugeo_geometry_cuda_context, decltype(&cugeo_geometry_cuda_context_release)>
        owner_{nullptr, cugeo_geometry_cuda_context_release};
    std::unique_ptr<cuda_cpp::Geometry> value_;

    explicit Geometry(cugeo_geometry_cuda_context* context) {
        cuda_cpp::require(context, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing private WKB context");
        cuda_cpp::require(context->provider == cugeo_geometry_cuda_cpp_provider_factory(), CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                          "private WKB requires the C++ context owner");
        cugeo_geometry_cuda_context_retain(context);
        owner_.reset(context);
    }

public:
    ~Geometry() {
        if (!value_) return;
        std::lock_guard<std::mutex> lock(owner_->mutex);
        owner_->provider->resource_destroy(owner_->state, CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY, value_.release());
    }
    cugeo_geometry_cuda_context* owner() const { return owner_.get(); }
    const cuda_cpp::Geometry& native() const { return *value_; }

    // Blocking nullable large_binary publication; waits for producer, returns
    // ready buffers with no sync_event. A nonzero uniform label or per-value
    // labels select EWKB; otherwise
    // ISO uses the existing geoarrow.wkb metadata. Private structural ISO keeps
    // every collection member, including EMPTY parents/members, in source order.
    // Public normalized ISO export applies its documented ST_AsBinary EMPTY
    // Multi normalization. Release schema/array independently and complete
    // consumer reads before array release. Failure clears both release callbacks.
    // Returns CUGEO_GEOMETRY_CUDA_SUCCESS; CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for missing/invalid outputs,
    // an invalid range or a null/default producer; CUGEO_GEOMETRY_CUDA_WRONG_OWNER for a
    // foreign producer stream; CUGEO_GEOMETRY_CUDA_CAPACITY for allocation/count limits;
    // CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED for host allocation failure;
    // CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for invalid output/stats size or extension; or
    // CUGEO_GEOMETRY_CUDA_DEVICE_ERROR for CUDA/internal publication failure. info.type_mask
    // uses bit (family-1)*4+dimension for families 1..7: bits 24..27 describe
    // GeometryCollection XY/XYZ/XYM/XYZM. NULL contributes no type bit.
    // One complete GPU certificate read precedes exact payload allocation;
    // charged mandatory program scratch can change total-budget admission.
    // Storage of Point records alone is written by the Point row writer after
    // one size-plan read, with no certificate program.
    // Only optional pre-dispatch copy-workspace capacity selects generic GPU
    // execution. No public geometry/decode ABI is involved.
    cugeo_geometry_cuda_status export_arrow(CUstream producer,uint64_t first,uint64_t count,
        ArrowSchema* schema,ArrowDeviceArray* array,cugeo_geometry_cuda_geometry_export_info* info,
        cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) const;

    static std::unique_ptr<Geometry> create(cugeo_geometry_cuda_context* context,
        std::unique_ptr<cuda_cpp::Buffer>&& storage, cugeo_geometry_cuda_cpp_wkb_view view,
        const cugeo_geometry_cuda_geometry_identity& identity, CUstream producer, cugeo_geometry_cuda_stats& stats) {
        auto result = std::unique_ptr<Geometry>(new Geometry(context));
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            auto* c = static_cast<cuda_cpp::Context*>(context->state);
            cuda_cpp::Scope scope(c);
            result->value_ = cuda_cpp::make_wkb(c, storage, view, identity, producer, &stats);
        }
        return result;
    }

    static std::unique_ptr<Geometry> gather(cugeo_geometry_cuda_context* context,
        const std::vector<const Geometry*>& sources,
        const cugeo_geometry_cuda_cuda_geometry_gather_desc& selection, cugeo_geometry_cuda_stats& stats) {
        // The public descriptor rule throws the boundary's Invalid; this
        // entry's contract throws Failure.
        try {
            ::descriptor(&selection);
        } catch (const ::Invalid& invalid) {
            throw cuda_cpp::Failure(invalid.status, invalid.message);
        }
        cuda_cpp::require(cugeo_geometry_cuda_gather_flags_admitted(&selection, 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                          "private WKB gather admits no gather flag or reserved field");
        auto result = std::unique_ptr<Geometry>(new Geometry(context));
        cuda_cpp::require(!sources.empty(), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "private WKB gather needs sources");
        cuda_cpp::require(sources.size() <= UINT32_MAX, CUGEO_GEOMETRY_CUDA_CAPACITY, "private WKB source count overflow");
        std::vector<const cuda_cpp::Geometry*> values;
        for (const auto* source : sources) {
            cuda_cpp::require(source && source->owner() == context, CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                              "private WKB source owner differs");
            if (values.empty()) values.reserve(sources.size());
            values.push_back(&source->native());
        }
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            auto* c = static_cast<cuda_cpp::Context*>(context->state);
            cuda_cpp::Scope scope(c);
            result->value_ = cuda_cpp::gather_wkb(c, values.data(), uint32_t(values.size()), selection, &stats);
        }
        return result;
    }
};
}
