// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>

#include "geometry/EllipsoidPatchTessellation.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo_proj_usd
{
namespace
{

[[noreturn]] void throwCuda(const char* operation, cudaError_t result)
{
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(result)
    );
}

void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        throwCuda(operation, result);
    }
}

cugeo_proj_buffer contiguousBuffer(void* data, std::size_t count, std::size_t width)
{
    cugeo_proj_buffer result{};
    result.abi_size = sizeof(result);
    result.data = data;
    result.extent_bytes = count * width;
    result.stride_bytes = width;
    result.count = count;
    return result;
}

MeshTileOptions meshOptions(const EllipsoidPatchOptions& options)
{
    MeshTileOptions result;
    result.outputPath = options.outputPath;
    result.defaultPrimName = options.defaultPrimName;
    result.meshPrimName = options.meshPrimName;
    result.sourceLabel = options.sourceLabel;
    result.seamGroup = options.seamGroup;
    result.heightPolicy = HeightPolicy::constantEllipsoidalHeightToEcef;
    result.originPolicy = options.originPolicy;
    result.originMetres = options.originMetres;
    result.constantEllipsoidalHeightMetres = 0.0;
    result.maximumQuantizationErrorMetres =
        options.maximumQuantizationErrorMetres;
    result.collectTimings = options.collectTimings;
    result.existingAssetPolicy = options.existingAssetPolicy;
    result.publicationDurability = options.publicationDurability;
    return result;
}

} // namespace

class EllipsoidPatchExporter::Impl
{
public:
    Impl(std::uintptr_t cudaContext, std::size_t maximumVertices)
        : context(reinterpret_cast<CUcontext>(cudaContext)),
          maximumVertices(maximumVertices)
    {
        if (context == nullptr || maximumVertices < 3 ||
            maximumVertices > static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()
            ))
        {
            throw std::invalid_argument(
                "EllipsoidPatchExporter requires a CUDA context and vertex capacity in [3, UINT32_MAX]"
            );
        }
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
        {
            throw std::invalid_argument(
                "EllipsoidPatchExporter CUDA context must be current during construction"
            );
        }
        try
        {
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceLongitudes),
                    maximumVertices * sizeof(double)
                ),
                "cudaMalloc(ellipsoid longitudes)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceLatitudes),
                    maximumVertices * sizeof(double)
                ),
                "cudaMalloc(ellipsoid latitudes)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceIds),
                    maximumVertices * sizeof(std::int64_t)
                ),
                "cudaMalloc(ellipsoid stable IDs)"
            );
            checkCuda(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&hostLongitudes),
                    maximumVertices * sizeof(double),
                    cudaHostAllocPortable
                ),
                "cudaHostAlloc(ellipsoid longitudes)"
            );
            checkCuda(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&hostLatitudes),
                    maximumVertices * sizeof(double),
                    cudaHostAllocPortable
                ),
                "cudaHostAlloc(ellipsoid latitudes)"
            );
            checkCuda(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&hostIds),
                    maximumVertices * sizeof(std::int64_t),
                    cudaHostAllocPortable
                ),
                "cudaHostAlloc(ellipsoid stable IDs)"
            );
        }
        catch (...)
        {
            releaseAllocations();
            throw;
        }
    }

    ~Impl()
    {
        CUcontext current = nullptr;
        bool pushed = false;
        if (context != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
            current != context)
        {
            pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
        }
        if (current == context || pushed)
        {
            releaseAllocations();
        }
        if (pushed)
        {
            CUcontext popped = nullptr;
            cuCtxPopCurrent(&popped);
        }
    }

    DeviceMeshTile prepare(
        const detail::EllipsoidPatchTessellation& tessellation
    )
    {
        const std::size_t count = tessellation.longitudesDegrees.size();
        if (count > maximumVertices ||
            tessellation.latitudesDegrees.size() != count ||
            tessellation.stableVertexIds.size() != count)
        {
            throw std::logic_error("ellipsoid patch tessellation has inconsistent storage");
        }
        std::copy(
            tessellation.longitudesDegrees.begin(),
            tessellation.longitudesDegrees.end(),
            hostLongitudes
        );
        std::copy(
            tessellation.latitudesDegrees.begin(),
            tessellation.latitudesDegrees.end(),
            hostLatitudes
        );
        std::copy(
            tessellation.stableVertexIds.begin(),
            tessellation.stableVertexIds.end(),
            hostIds
        );
        DeviceMeshTile result;
        result.vertices.x = contiguousBuffer(
            deviceLongitudes, count, sizeof(double)
        );
        result.vertices.y = contiguousBuffer(
            deviceLatitudes, count, sizeof(double)
        );
        ids = contiguousBuffer(deviceIds, count, sizeof(std::int64_t));
        result.vertices.ids = &ids;
        result.topology = tessellation.topology;
        return result;
    }

    void upload(std::size_t count, std::uintptr_t streamValue)
    {
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
        {
            throw std::invalid_argument(
                "EllipsoidPatchExporter CUDA context is not current"
            );
        }
        const auto stream = reinterpret_cast<cudaStream_t>(streamValue);
        bool submitted = false;
        try
        {
            checkCuda(
                cudaMemcpyAsync(
                    deviceLongitudes,
                    hostLongitudes,
                    count * sizeof(double),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "cudaMemcpyAsync(ellipsoid longitudes)"
            );
            submitted = count != 0;
            checkCuda(
                cudaMemcpyAsync(
                    deviceLatitudes,
                    hostLatitudes,
                    count * sizeof(double),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "cudaMemcpyAsync(ellipsoid latitudes)"
            );
            checkCuda(
                cudaMemcpyAsync(
                    deviceIds,
                    hostIds,
                    count * sizeof(std::int64_t),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "cudaMemcpyAsync(ellipsoid stable IDs)"
            );
        }
        catch (...)
        {
            if (submitted)
            {
                cudaStreamSynchronize(stream);
            }
            throw;
        }
    }

    std::size_t capacity() const noexcept
    {
        return maximumVertices;
    }

private:
    void releaseAllocations() noexcept
    {
        if (deviceLongitudes != nullptr)
        {
            cudaFree(deviceLongitudes);
            deviceLongitudes = nullptr;
        }
        if (deviceLatitudes != nullptr)
        {
            cudaFree(deviceLatitudes);
            deviceLatitudes = nullptr;
        }
        if (deviceIds != nullptr)
        {
            cudaFree(deviceIds);
            deviceIds = nullptr;
        }
        if (hostLongitudes != nullptr)
        {
            cudaFreeHost(hostLongitudes);
            hostLongitudes = nullptr;
        }
        if (hostLatitudes != nullptr)
        {
            cudaFreeHost(hostLatitudes);
            hostLatitudes = nullptr;
        }
        if (hostIds != nullptr)
        {
            cudaFreeHost(hostIds);
            hostIds = nullptr;
        }
    }

    CUcontext context = nullptr;
    std::size_t maximumVertices = 0;
    double* deviceLongitudes = nullptr;
    double* deviceLatitudes = nullptr;
    std::int64_t* deviceIds = nullptr;
    double* hostLongitudes = nullptr;
    double* hostLatitudes = nullptr;
    std::int64_t* hostIds = nullptr;
    cugeo_proj_buffer ids{};
};

EllipsoidPatchExporter::EllipsoidPatchExporter(
    std::uintptr_t cudaContext,
    std::size_t maximumVertices
)
    : m_vertexExporter(cudaContext, maximumVertices),
      m_impl(std::make_unique<Impl>(cudaContext, maximumVertices))
{
}

EllipsoidPatchExporter::~EllipsoidPatchExporter() = default;
EllipsoidPatchExporter::EllipsoidPatchExporter(EllipsoidPatchExporter&&) noexcept = default;
EllipsoidPatchExporter& EllipsoidPatchExporter::operator=(
    EllipsoidPatchExporter&&
) noexcept = default;

EllipsoidPatchResult EllipsoidPatchExporter::exportPatch(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const EllipsoidPatchRegion& region,
    std::uintptr_t stream,
    const EllipsoidPatchOptions& options
)
{
    if (!m_impl)
    {
        throw std::logic_error("cannot use a moved-from EllipsoidPatchExporter");
    }
    const detail::EllipsoidPatchTessellation tessellation =
        detail::tessellateEllipsoidPatch(
            region,
            options.maximumChordErrorMetres,
            options.stableIdNamespace,
            m_impl->capacity()
        );
    DeviceMeshTile input = m_impl->prepare(tessellation);
    detail::EllipsoidPatchMetadata metadata;
    metadata.region = region;
    metadata.stableIdNamespace = options.stableIdNamespace;
    metadata.longitudeSegmentCount = tessellation.longitudeSegmentCount;
    metadata.latitudeSegmentCount = tessellation.latitudeSegmentCount;
    metadata.longitudeSpanDegrees = tessellation.longitudeSpanDegrees;
    metadata.requestedChordErrorMetres = options.maximumChordErrorMetres;
    metadata.conservativeChordErrorBoundMetres =
        tessellation.conservativeChordErrorBoundMetres;
    const std::size_t count = tessellation.longitudesDegrees.size();
    bool uploadCompleted = false;
    try
    {
        return m_vertexExporter.exportGeocentricEllipsoidPatchWithCallbacks(
            plan,
            prepared,
            workspace,
            input,
            stream,
            meshOptions(options),
            metadata,
            [this, count, stream, &uploadCompleted]() {
                m_impl->upload(count, stream);
                uploadCompleted = true;
            },
            [] {}
        );
    }
    catch (...)
    {
        // A failure after the successful H2D submissions may occur before the
        // shared point path reaches its normal stream wait. Do not allow the
        // next export to overwrite these reusable pinned arrays until those
        // submissions have drained. This synchronization is error-path only.
        if (uploadCompleted)
        {
            cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
        }
        throw;
    }
}

std::size_t EllipsoidPatchExporter::capacity() const noexcept
{
    return m_impl ? m_impl->capacity() : 0;
}

bool cleanupEllipsoidPatchTemporary(const std::string& outputPath)
{
    return cleanupPointTileTemporary(outputPath);
}

} // namespace cugeo_proj_usd
