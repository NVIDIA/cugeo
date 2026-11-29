// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "PointTileExporterImpl.h"

#include "device/BufferValidation.h"
#include "publication/AtomicPublication.h"
#include "publication/AuthoringPublication.h"
#include "publication/TemporaryAsset.h"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace cugeo_proj_usd
{
namespace
{

void validateOutputState(const PointTileOptions& options)
{
    detail::validatePublicationDurability(options.publicationDurability);
    const std::filesystem::path output = std::filesystem::weakly_canonical(
        std::filesystem::absolute(options.outputPath)
    );
    if (!std::filesystem::is_directory(output.parent_path()))
    {
        throw std::invalid_argument("point tile output parent directory does not exist");
    }
    if (std::filesystem::exists(output) && !std::filesystem::is_regular_file(output))
    {
        throw std::invalid_argument("point tile output exists but is not a regular file");
    }
    if (std::filesystem::exists(output) &&
        options.existingAssetPolicy == ExistingAssetPolicy::fail)
    {
        throw std::invalid_argument("point tile output already exists and policy is fail");
    }
    const std::filesystem::path temporary = detail::tileTemporarySibling(output);
    if (std::filesystem::exists(temporary) ||
        std::filesystem::exists(detail::ownershipMarkerPath(temporary)))
    {
        throw std::runtime_error(
            "tile temporary state already exists; call cleanupPointTileTemporary "
            "under application-level exclusion"
        );
    }
}

void validateDoubleBuffer(const cugeo_proj_buffer& buffer, std::size_t count, const char* name)
{
    detail::validateTypedBuffer<double>(buffer, count, name, "fp64");
}

void validateInt64Buffer(const cugeo_proj_buffer& buffer, std::size_t count, const char* name)
{
    detail::validateTypedBuffer<std::int64_t>(buffer, count, name, "int64");
}

bool isDefaultEnuAnchor(const Wgs84EnuAnchor& anchor)
{
    return anchor.longitudeDegrees == 0.0 && anchor.latitudeDegrees == 0.0 &&
        anchor.ellipsoidalHeightMetres == 0.0;
}

} // namespace

void PointTileExporter::Impl::validate(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointTile& input,
    std::uintptr_t streamValue,
    const PointTileOptions& options
) const
{
    if (plan == nullptr || prepared == nullptr || workspace == nullptr)
    {
        throw std::invalid_argument("logical plan, prepared transform, and workspace are required");
    }
    if (options.heightPolicy == HeightPolicy::ellipsoidalToEcef ||
        options.heightPolicy == HeightPolicy::constantEllipsoidalHeightToEcef)
    {
        throw std::invalid_argument(
            "ellipsoidal-to-ecef height is only valid with exportGeocentricTile"
        );
    }
    if (options.geocentricLocalFramePolicy !=
            GeocentricLocalFramePolicy::ecefAxes ||
        options.originPolicy == OriginPolicy::geodeticAnchor ||
        !isDefaultEnuAnchor(options.enuAnchor))
    {
        throw std::invalid_argument(
            "a local ENU frame and geodetic anchor are only valid with "
            "exportGeocentricTile"
        );
    }
    if (input.x.count == 0 || input.x.count > maximumRows || input.y.count != input.x.count)
    {
        throw std::invalid_argument("point tile count must be positive, consistent, and within capacity");
    }
    if (options.outputPath.empty() || std::filesystem::path(options.outputPath).extension() != ".usdc")
    {
        throw std::invalid_argument("outputPath must name a .usdc file");
    }
    validateOutputState(options);
    if (options.defaultPrimName.empty() || options.pointPrimName.empty())
    {
        throw std::invalid_argument("default and point prim names are required");
    }
    if (!detail::isCanonicalPrimName(options.defaultPrimName) ||
        !detail::isCanonicalPrimName(options.pointPrimName))
    {
        throw std::invalid_argument("default and point prim names must already be canonical USD names");
    }
    if (!std::isfinite(options.maximumQuantizationErrorMetres) ||
        options.maximumQuantizationErrorMetres < 0.0 ||
        (options.originPolicy == OriginPolicy::explicitOrigin &&
         !std::all_of(options.originMetres.begin(), options.originMetres.end(), [](double value) {
            return std::isfinite(value);
        })))
    {
        throw std::invalid_argument("origin and quantization policy must contain finite values");
    }
    validateDoubleBuffer(input.x, input.x.count, "x");
    validateDoubleBuffer(input.y, input.x.count, "y");
    if (options.heightPolicy == HeightPolicy::passthroughMetres)
    {
        if (input.z == nullptr)
        {
            throw std::invalid_argument("passthrough-metres height requires a z buffer");
        }
        validateDoubleBuffer(*input.z, input.x.count, "z");
        CUcontext zContext = nullptr;
        const CUresult pointerResult = cuPointerGetAttribute(
            &zContext,
            CU_POINTER_ATTRIBUTE_CONTEXT,
            reinterpret_cast<CUdeviceptr>(input.z->data)
        );
        if (pointerResult != CUDA_SUCCESS || zContext != context)
        {
            throw std::invalid_argument("z buffer does not belong to the exporter CUDA context");
        }
    }
    else if (input.z != nullptr)
    {
        throw std::invalid_argument("zero height policy does not accept a z buffer");
    }
    if (input.ids != nullptr)
    {
        validateInt64Buffer(*input.ids, input.x.count, "ids");
        CUcontext idsContext = nullptr;
        const CUresult pointerResult = cuPointerGetAttribute(
            &idsContext,
            CU_POINTER_ATTRIBUTE_CONTEXT,
            reinterpret_cast<CUdeviceptr>(input.ids->data)
        );
        if (pointerResult != CUDA_SUCCESS || idsContext != context)
        {
            throw std::invalid_argument("ids buffer does not belong to the exporter CUDA context");
        }
    }

    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
    {
        throw std::invalid_argument("PointTileExporter CUDA context is not current");
    }
    CUcontext streamContext = current;
    if (streamValue != 0 &&
        (cuStreamGetCtx(reinterpret_cast<CUstream>(streamValue), &streamContext) != CUDA_SUCCESS ||
         streamContext != context))
    {
        throw std::invalid_argument("stream does not belong to the exporter CUDA context");
    }
}

void PointTileExporter::Impl::validateGeocentric(
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t streamValue,
    const PointTileOptions& options
) const
{
    if (prepared == nullptr || workspace == nullptr)
    {
        throw std::invalid_argument(
            "geocentric prepared transform and workspace are required"
        );
    }
    if (options.heightPolicy != HeightPolicy::ellipsoidalToEcef &&
        options.heightPolicy != HeightPolicy::constantEllipsoidalHeightToEcef)
    {
        throw std::invalid_argument(
            "exportGeocentricTile requires an explicit ellipsoidal-height policy"
        );
    }
    if (options.geocentricLocalFramePolicy ==
        GeocentricLocalFramePolicy::eastNorthUp)
    {
        if (options.originPolicy != OriginPolicy::geodeticAnchor ||
            options.originMetres != std::array<double, 3>{})
        {
            throw std::invalid_argument(
                "east-north-up representation requires geodeticAnchor origin "
                "policy and no conflicting ECEF origin"
            );
        }
        (void)makeWgs84EnuFrame(options.enuAnchor);
    }
    else if (options.geocentricLocalFramePolicy ==
             GeocentricLocalFramePolicy::ecefAxes)
    {
        if (options.originPolicy == OriginPolicy::geodeticAnchor ||
            !isDefaultEnuAnchor(options.enuAnchor))
        {
            throw std::invalid_argument(
                "geodeticAnchor and enuAnchor require east-north-up representation"
            );
        }
    }
    else
    {
        throw std::invalid_argument("unknown geocentric local-frame policy");
    }
    const bool constantHeight =
        options.heightPolicy == HeightPolicy::constantEllipsoidalHeightToEcef;
    if (input.x.count == 0 || input.x.count > maximumRows ||
        input.y.count != input.x.count ||
        (!constantHeight && (input.z == nullptr || input.z->count != input.x.count)) ||
        (constantHeight && input.z != nullptr))
    {
        throw std::invalid_argument(
            "geocentric point tile dimensions must match the selected explicit height policy"
        );
    }
    if (options.outputPath.empty() ||
        std::filesystem::path(options.outputPath).extension() != ".usdc")
    {
        throw std::invalid_argument("outputPath must name a .usdc file");
    }
    validateOutputState(options);
    if (options.defaultPrimName.empty() || options.pointPrimName.empty())
    {
        throw std::invalid_argument("default and point prim names are required");
    }
    if (!detail::isCanonicalPrimName(options.defaultPrimName) ||
        !detail::isCanonicalPrimName(options.pointPrimName))
    {
        throw std::invalid_argument("default and point prim names must already be canonical USD names");
    }
    if (!std::isfinite(options.maximumQuantizationErrorMetres) ||
        options.maximumQuantizationErrorMetres < 0.0 ||
        (options.originPolicy == OriginPolicy::explicitOrigin &&
         !std::all_of(options.originMetres.begin(), options.originMetres.end(), [](double value) {
            return std::isfinite(value);
        })))
    {
        throw std::invalid_argument("origin and quantization policy must contain finite values");
    }
    validateDoubleBuffer(input.x, input.x.count, "source x");
    validateDoubleBuffer(input.y, input.x.count, "source y");
    if (constantHeight)
    {
        if (options.constantEllipsoidalHeightMetres != 0.0)
        {
            throw std::invalid_argument(
                "registered height-zero surface profiles require ellipsoidal height zero"
            );
        }
    }
    else
    {
        validateDoubleBuffer(*input.z, input.x.count, "ellipsoidal height");
    }
    if (input.ids != nullptr)
    {
        validateInt64Buffer(*input.ids, input.x.count, "ids");
    }

    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
    {
        throw std::invalid_argument("PointTileExporter CUDA context is not current");
    }
    CUcontext streamContext = current;
    if (streamValue != 0 &&
        (cuStreamGetCtx(reinterpret_cast<CUstream>(streamValue), &streamContext) != CUDA_SUCCESS ||
         streamContext != context))
    {
        throw std::invalid_argument("stream does not belong to the exporter CUDA context");
    }
    const auto requireContext = [this](const cugeo_proj_buffer& descriptor, const char* name) {
        CUcontext pointerContext = nullptr;
        const CUresult result = cuPointerGetAttribute(
            &pointerContext,
            CU_POINTER_ATTRIBUTE_CONTEXT,
            reinterpret_cast<CUdeviceptr>(descriptor.data)
        );
        if (result != CUDA_SUCCESS || pointerContext != context)
        {
            throw std::invalid_argument(
                std::string(name) + " buffer does not belong to the exporter CUDA context"
            );
        }
    };
    requireContext(input.x, "longitude");
    requireContext(input.y, "latitude");
    if (!constantHeight)
    {
        requireContext(*input.z, "ellipsoidal height");
    }
    if (input.ids != nullptr)
    {
        requireContext(*input.ids, "ids");
    }
}

} // namespace cugeo_proj_usd
