// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>
#include <cugeo/proj/geocentric.hpp>

#include "geometry/EllipsoidPatchTessellation.h"

#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        fail(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

void checkCugeoProj(
    cugeo_proj_error_code result,
    const cugeo_proj_error& error,
    const char* operation
)
{
    if (result != CUGEO_PROJ_SUCCESS)
    {
        fail(std::string(operation) + ": " + error.message);
    }
}

cugeo_proj_buffer buffer(void* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer), 0, data, count * sizeof(double), 0,
        sizeof(double), count
    };
}

cugeo_proj_status_buffer statuses(std::uint8_t* data, std::size_t count)
{
    return cugeo_proj_status_buffer{
        sizeof(cugeo_proj_status_buffer), 0, data, count, 0, 1, count
    };
}

void prepareOutput(const std::filesystem::path& path)
{
    std::error_code error;
    if (std::filesystem::exists(path) &&
        (!std::filesystem::is_regular_file(path) ||
         !std::filesystem::remove(path, error)))
    {
        fail("could not remove prior ellipsoid patch output: " + error.message());
    }
    (void)cugeo_proj_usd::cleanupEllipsoidPatchTemporary(path.string());
}

struct GeocentricHandles
{
    cugeo::proj::detail::geocentric_prepared_handle prepared;
    cugeo::proj::detail::geocentric_workspace_handle workspace;
};

std::vector<std::array<double, 3>> hostOracle(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_usd::detail::EllipsoidPatchTessellation& patch
)
{
    const std::size_t count = patch.longitudesDegrees.size();
    std::vector<double> x(count);
    std::vector<double> y(count);
    std::vector<double> z(count);
    std::vector<std::uint8_t> rowStatuses(count);
    cugeo_proj_buffer unused{};
    unused.abi_size = sizeof(unused);
    cugeo_proj_geocentric_io_v1 io{};
    io.abi_size = sizeof(io);
    io.x = buffer(const_cast<double*>(patch.longitudesDegrees.data()), count);
    io.y = buffer(const_cast<double*>(patch.latitudesDegrees.data()), count);
    io.z = unused;
    io.out_x = buffer(x.data(), count);
    io.out_y = buffer(y.data(), count);
    io.out_z = buffer(z.data(), count);
    io.status = statuses(rowStatuses.data(), count);
    cugeo_proj_error error{ sizeof(error), 0, {} };
    checkCugeoProj(
        cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error),
        error,
        "cugeo_proj_geocentric_transform_host_v1(ellipsoid oracle)"
    );
    if (!std::all_of(
            rowStatuses.begin(), rowStatuses.end(), [](std::uint8_t status) {
                return status == CUGEO_PROJ_ROW_OK;
            }
        ))
    {
        fail("ellipsoid patch host oracle rejected a generated coordinate");
    }
    std::vector<std::array<double, 3>> result(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        result[index] = { x[index], y[index], z[index] };
    }
    return result;
}

bool metadataEquals(
    const pxr::VtDictionary& metadata,
    const char* key,
    const pxr::VtValue& expected
)
{
    const auto found = metadata.find(key);
    return found != metadata.end() && found->second == expected;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "expected one output .usdc path\n";
        return 2;
    }
    if (cuInit(0) != CUDA_SUCCESS)
    {
        std::puts("UNTESTED: CUDA driver initialization failed");
        return 77;
    }
    int deviceCount = 0;
    if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0)
    {
        std::puts("UNTESTED: no CUDA device");
        return 77;
    }
    CUdevice device = 0;
    CUcontext context = nullptr;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS)
    {
        std::puts("UNTESTED: CUDA primary context is unavailable");
        return 77;
    }

    int exitCode = 1;
    try
    {
        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        prepareOutput(output);
        const cugeo_proj_usd::EllipsoidPatchRegion region{
            179.99, 10.0, -179.99, 10.02, true
        };
        constexpr double chordErrorMetres = 1.0;
        constexpr std::uint64_t stableIdNamespace = 4242;
        constexpr std::size_t capacity = 100'000;
        const auto expectedTessellation =
            cugeo_proj_usd::detail::tessellateEllipsoidPatch(
                region, chordErrorMetres, stableIdNamespace, capacity
            );

        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_geocentric_plan_options_v1 planOptions{
            sizeof(planOptions),
            CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
            CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
            2,
            1,
            0,
            0,
            0,
        };
        cugeo_proj_geocentric_plan_v1 plan{};
        checkCugeoProj(
            cugeo_proj_geocentric_plan_create_v1(&planOptions, &plan, &error),
            error,
            "cugeo_proj_geocentric_plan_create_v1(ellipsoid patch)"
        );
        GeocentricHandles handles;
        checkCugeoProj(
            cugeo_proj_geocentric_prepare_cuda(
                &plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr,
                handles.prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_geocentric_prepare_cuda(ellipsoid patch)"
        );
        checkCugeoProj(
            cugeo_proj_geocentric_workspace_create_for_count_v1(
                handles.prepared,
                expectedTessellation.longitudesDegrees.size(),
                handles.workspace.output(),
                &error
            ),
            error,
            "cugeo_proj_geocentric_workspace_create_for_count_v1(ellipsoid patch)"
        );
        cudaStream_t stream = nullptr;
        checkCuda(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(ellipsoid patch)"
        );
        struct StreamGuard
        {
            cudaStream_t value;
            ~StreamGuard() { cudaStreamDestroy(value); }
        } streamGuard{ stream };

        cugeo_proj_usd::EllipsoidPatchExporter exporter(
            reinterpret_cast<std::uintptr_t>(context), capacity
        );
        cugeo_proj_usd::EllipsoidPatchOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "EarthTile";
        options.meshPrimName = "CoordinatePatch";
        options.sourceLabel = "u4-coordinate-only-ellipsoid-patch";
        options.maximumChordErrorMetres = chordErrorMetres;
        options.maximumQuantizationErrorMetres = 0.01;
        options.stableIdNamespace = stableIdNamespace;
        options.collectTimings = true;
        const cugeo_proj_usd::EllipsoidPatchResult result = exporter.exportPatch(
            plan,
            handles.prepared,
            handles.workspace,
            region,
            reinterpret_cast<std::uintptr_t>(stream),
            options
        );
        if (result.mesh.vertices.authoredCount !=
                expectedTessellation.longitudesDegrees.size() ||
            result.mesh.faceCount !=
                expectedTessellation.topology.faceVertexCounts.size() ||
            result.longitudeSegmentCount !=
                expectedTessellation.longitudeSegmentCount ||
            result.latitudeSegmentCount !=
                expectedTessellation.latitudeSegmentCount ||
            result.conservativeChordErrorBoundMetres > chordErrorMetres ||
            result.coordinateOperationErrorBudgetMetres != 1.0e-6 ||
            result.conservativeFloatReconstructionBoundMetres >
                std::sqrt(2.0) * options.maximumQuantizationErrorMetres)
        {
            fail("ellipsoid patch result does not preserve its three error contracts");
        }

        const std::vector<std::array<double, 3>> oracle = hostOracle(
            plan, expectedTessellation
        );
        const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(output.string());
        const pxr::UsdPrim root = stage ? stage->GetDefaultPrim() : pxr::UsdPrim{};
        const pxr::UsdGeomMesh mesh(
            stage ? stage->GetPrimAtPath(pxr::SdfPath("/EarthTile/CoordinatePatch"))
                  : pxr::UsdPrim{}
        );
        pxr::VtVec3fArray points;
        pxr::VtInt64Array ids;
        const pxr::UsdGeomPrimvarsAPI primvars(mesh);
        const pxr::UsdGeomPrimvar idPrimvar = primvars.GetPrimvar(
            pxr::TfToken("cugeo_proj:sourceVertexId")
        );
        const pxr::UsdGeomPrimvar stPrimvar = primvars.GetPrimvar(pxr::TfToken("st"));
        const pxr::GfVec3d origin = root
            ? usdex::core::getLocalTransform(root).GetTranslation()
            : pxr::GfVec3d{};
        if (!mesh || !mesh.GetPointsAttr().Get(&points) ||
            !idPrimvar || !idPrimvar.Get(&ids) || stPrimvar.IsDefined() ||
            points.size() != oracle.size() ||
            ids.size() != expectedTessellation.stableVertexIds.size())
        {
            fail("reopened coordinate-only ellipsoid mesh is incomplete");
        }
        for (std::size_t index = 0; index < points.size(); ++index)
        {
            if (ids[index] != expectedTessellation.stableVertexIds[index])
            {
                fail("ellipsoid patch stable vertex order changed");
            }
            const double dx = origin[0] + points[index][0] - oracle[index][0];
            const double dy = origin[1] + points[index][1] - oracle[index][1];
            const double dz = origin[2] + points[index][2] - oracle[index][2];
            if (std::hypot(dx, dy) > options.maximumQuantizationErrorMetres ||
                std::abs(dz) > options.maximumQuantizationErrorMetres)
            {
                fail("reopened ellipsoid point exceeded float reconstruction policy");
            }
        }

        const pxr::VtValue metadataValue = root.GetCustomDataByKey(
            pxr::TfToken("cugeo_proj")
        );
        bool metadataValid = false;
        if (metadataValue.IsHolding<pxr::VtDictionary>())
        {
            const pxr::VtDictionary& metadata =
                metadataValue.UncheckedGet<pxr::VtDictionary>();
            metadataValid =
                metadataEquals(metadata, "schema", pxr::VtValue(std::string(
                    "cugeo.proj.usd.ellipsoid-patch-metadata.v1"
                ))) &&
                metadataEquals(
                    metadata,
                    "geometryMode",
                    pxr::VtValue(std::string("ellipsoid-patch"))
                ) &&
                metadataEquals(
                    metadata,
                    "rasterUvPolicy",
                    pxr::VtValue(std::string("absent-cugeo-raster-owned"))
                ) &&
                metadataEquals(
                    metadata,
                    "textureGeolocationPolicy",
                    pxr::VtValue(std::string("absent-cugeo-raster-owned"))
                );
        }
        if (!metadataValid)
        {
            fail("reopened ellipsoid patch metadata lost its ownership or error policy");
        }

        cugeo_proj_usd::EllipsoidPatchOptions invalid = options;
        invalid.outputPath = (
            output.parent_path() / (output.stem().string() + "-invalid.usdc")
        ).string();
        prepareOutput(invalid.outputPath);
        bool invalidRejected = false;
        try
        {
            (void)exporter.exportPatch(
                plan,
                handles.prepared,
                handles.workspace,
                cugeo_proj_usd::EllipsoidPatchRegion{
                    170.0, 0.0, -170.0, 1.0, false
                },
                reinterpret_cast<std::uintptr_t>(stream),
                invalid
            );
        }
        catch (const std::invalid_argument&)
        {
            invalidRejected = true;
        }
        if (!invalidRejected || std::filesystem::exists(invalid.outputPath))
        {
            fail("invalid ellipsoid patch was not rejected before publication");
        }

        std::puts("U4 coordinate-only ellipsoid patch device fixture passed");
        exitCode = 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
    cuCtxSetCurrent(nullptr);
    cuDevicePrimaryCtxRelease(device);
    return exitCode;
}
