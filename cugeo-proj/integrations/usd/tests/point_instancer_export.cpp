// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_instancer_tile_exporter.h>
#include <cugeo/proj/transform.hpp>

#include <cugeo/proj/proj.h>

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usd/usdGeom/tokens.h>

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

cugeo_proj_buffer doubleBuffer(void* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer), 0, data, count * sizeof(double), 0,
        sizeof(double), count
    };
}

cugeo_proj_buffer idBuffer(void* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer), 0, data, count * sizeof(std::int64_t), 0,
        sizeof(std::int64_t), count
    };
}

cugeo_proj_status_buffer statusBuffer(std::uint8_t* data, std::size_t count)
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
        fail("could not remove prior PointInstancer fixture output: " + error.message());
    }
    (void)cugeo_proj_usd::cleanupPointInstancerTileTemporary(path.string());
}

void createPrototype(
    const std::filesystem::path& path,
    const char* rootName,
    bool sphere
)
{
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    const pxr::TfToken name = usdex::core::getValidPrimName(rootName);
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        name.GetString(),
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        "cugeo-proj-usd projected PointInstancer fixture"
    );
    if (!stage)
    {
        fail("could not create projected PointInstancer prototype stage");
    }
    const pxr::SdfPath rootPath =
        pxr::SdfPath::AbsoluteRootPath().AppendChild(name);
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        fail("could not create projected PointInstancer prototype root");
    }
    if (sphere)
    {
        const pxr::UsdGeomSphere shape = pxr::UsdGeomSphere::Define(
            stage, rootPath.AppendChild(pxr::TfToken("Geometry"))
        );
        if (!shape || !shape.CreateRadiusAttr().Set(0.75))
        {
            fail("could not author sphere prototype");
        }
    }
    else
    {
        const pxr::UsdGeomCube shape = pxr::UsdGeomCube::Define(
            stage, rootPath.AppendChild(pxr::TfToken("Geometry"))
        );
        if (!shape || !shape.CreateSizeAttr().Set(2.0))
        {
            fail("could not author cube prototype");
        }
    }
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        fail("could not configure PointInstancer prototype component hierarchy");
    }
    usdex::core::saveStage(
        stage,
        "cugeo-proj-usd projected PointInstancer fixture",
        "external prototype for projected instances"
    );
}

struct Handles
{
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    cugeo::proj::detail::workspace_handle workspace;
};

struct DeviceStorage
{
    double* x = nullptr;
    double* y = nullptr;
    std::int64_t* ids = nullptr;
    cudaStream_t stream = nullptr;
    ~DeviceStorage()
    {
        cudaStreamDestroy(stream);
        cudaFree(ids);
        cudaFree(y);
        cudaFree(x);
    }
};

void requireTimings(const cugeo_proj_usd::PointTileResult& result)
{
    const auto& timings = result.timings;
    const std::array<double, 10> values = {
        timings.deviceSetupMilliseconds,
        timings.projectionMilliseconds,
        timings.representationMilliseconds,
        timings.deviceToHostMilliseconds,
        timings.authoringQueueWaitMilliseconds,
        timings.usdAuthoringMilliseconds,
        timings.usdcSaveMilliseconds,
        timings.publicationMilliseconds,
        timings.durabilityMilliseconds,
        timings.totalMilliseconds,
    };
    if (!std::all_of(values.begin(), values.end(), [](double value) {
            return std::isfinite(value) && value >= 0.0;
        }) || timings.totalMilliseconds == 0.0)
    {
        fail("PointInstancer export timings are incomplete");
    }
}

void verifyAsset(
    const std::filesystem::path& path,
    const std::vector<double>& projectedX,
    const std::vector<double>& projectedY,
    const std::array<double, 3>& origin,
    const pxr::VtIntArray& expectedPrototypeIndices,
    const pxr::VtInt64Array& expectedIds,
    const pxr::VtQuatfArray& expectedOrientations,
    const pxr::VtVec3fArray& expectedScales,
    const std::array<double, 6>& expectedWorldBounds
)
{
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(path.string());
    const pxr::UsdGeomPointInstancer instancer(
        stage ? stage->GetPrimAtPath(
            pxr::SdfPath("/InstancerTile/ProjectedInstances")
        ) : pxr::UsdPrim()
    );
    if (!stage || !instancer)
    {
        fail("persisted projected PointInstancer asset could not be reopened");
    }
    const pxr::GfVec3d reopenedOrigin =
        usdex::core::getLocalTransform(stage->GetDefaultPrim()).GetTranslation();
    if (reopenedOrigin != pxr::GfVec3d(origin[0], origin[1], origin[2]))
    {
        fail("persisted PointInstancer origin differs from requested fp64 origin");
    }

    pxr::VtVec3fArray positions;
    pxr::VtIntArray prototypeIndices;
    pxr::VtInt64Array ids;
    pxr::VtQuatfArray orientations;
    pxr::VtVec3fArray scales;
    pxr::VtVec3fArray extent;
    pxr::SdfPathVector prototypes;
    if (!instancer.GetPositionsAttr().Get(&positions) ||
        !instancer.GetProtoIndicesAttr().Get(&prototypeIndices) ||
        !instancer.GetIdsAttr().Get(&ids) ||
        !instancer.GetOrientationsfAttr().Get(&orientations) ||
        !instancer.GetScalesAttr().Get(&scales) ||
        !instancer.GetExtentAttr().Get(&extent) ||
        !instancer.GetPrototypesRel().GetTargets(&prototypes) ||
        positions.size() != projectedX.size() ||
        prototypeIndices != expectedPrototypeIndices || ids != expectedIds ||
        orientations != expectedOrientations || scales != expectedScales ||
        prototypes.size() != 2 || extent.size() != 2)
    {
        fail("persisted projected PointInstancer schema data is inconsistent");
    }
    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        const double reconstructedX = origin[0] + positions[index][0];
        const double reconstructedY = origin[1] + positions[index][1];
        if (std::hypot(
                reconstructedX - projectedX[index],
                reconstructedY - projectedY[index]
            ) > 0.001 || origin[2] + positions[index][2] != 0.0)
        {
            fail("projected PointInstancer position reconstruction exceeded its contract");
        }
    }
    for (const pxr::SdfPath& prototype : prototypes)
    {
        if (!stage->GetPrimAtPath(prototype) ||
            stage->GetPrimAtPath(prototype).GetPrimStack().size() < 2)
        {
            fail("persisted PointInstancer prototype reference is unresolved");
        }
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        if (expectedWorldBounds[axis] != origin[axis] + extent[0][axis] ||
            expectedWorldBounds[axis + 3] != origin[axis] + extent[1][axis])
        {
            fail("PointInstancer result bounds differ from the authored full extent");
        }
    }

    const pxr::VtValue metadataValue = stage->GetDefaultPrim().GetCustomDataByKey(
        pxr::TfToken("cugeo_proj")
    );
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("projected PointInstancer metadata dictionary is missing");
    }
    const pxr::VtDictionary& metadata =
        metadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto schema = metadata.find("schema");
    const auto mode = metadata.find("geometryMode");
    const auto stableId = metadata.find("stableInstanceIdAttribute");
    const auto orientation = metadata.find("orientationPolicy");
    const auto scale = metadata.find("scalePolicy");
    if (schema == metadata.end() ||
        schema->second != pxr::VtValue(
            std::string("cugeo.proj.usd.point-instancer-metadata.v1")
        ) || mode == metadata.end() ||
        mode->second != pxr::VtValue(std::string("point-instancer")) ||
        stableId == metadata.end() ||
        stableId->second != pxr::VtValue(std::string("ids")) ||
        orientation == metadata.end() ||
        orientation->second != pxr::VtValue(
            std::string("caller-supplied-target-usd-frame-unit-quatf")
        ) || scale == metadata.end() ||
        scale->second != pxr::VtValue(
            std::string("caller-supplied-positive-target-usd-frame")
        ))
    {
        fail("projected PointInstancer metadata contract is inconsistent");
    }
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
    CUdevice cudaDevice = 0;
    CUcontext context = nullptr;
    if (cuDeviceGet(&cudaDevice, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, cudaDevice) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS)
    {
        std::puts("UNTESTED: CUDA primary context is unavailable");
        return 77;
    }

    int exitCode = 1;
    try
    {
        constexpr std::size_t count = 5;
        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        const std::filesystem::path cubePath = output.parent_path() /
            "cugeo-proj-usd-u4-instancer-cube.usdc";
        const std::filesystem::path spherePath = output.parent_path() /
            "cugeo-proj-usd-u4-instancer-sphere.usdc";
        prepareOutput(output);
        createPrototype(cubePath, "CubePrototype", false);
        createPrototype(spherePath, "SpherePrototype", true);

        Handles handles;
        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_plan_options planOptions{
            sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
        };
        checkCugeoProj(
            cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error),
            error,
            "cugeo_proj_plan_create(PointInstancer)"
        );
        checkCugeoProj(
            cugeo_proj_prepare_cuda(
                handles.plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
                handles.prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_prepare_cuda(PointInstancer)"
        );
        checkCugeoProj(
            cugeo_proj_workspace_create_for_count(
                handles.prepared, count, 0, 0, nullptr,  handles.workspace.output(), &error
            ),
            error,
            "cugeo_proj_workspace_create_for_count(PointInstancer)"
        );

        DeviceStorage device;
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&device.x), count * sizeof(double)),
            "cudaMalloc(PointInstancer x)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&device.y), count * sizeof(double)),
            "cudaMalloc(PointInstancer y)"
        );
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device.ids),
                count * sizeof(std::int64_t)
            ),
            "cudaMalloc(PointInstancer ids)"
        );
        checkCuda(
            cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(PointInstancer)"
        );

        const std::vector<double> longitude{
            2.9980, 2.9990, 3.0000, 3.0010, 3.0020
        };
        const std::vector<double> latitude{
            0.0000, 0.0005, 0.0010, 0.0015, 0.0020
        };
        const std::vector<std::int64_t> sourceIds{ 7001, 7002, 7003, 7004, 7005 };
        checkCuda(cudaMemcpyAsync(
            device.x, longitude.data(), count * sizeof(double),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(PointInstancer x)");
        checkCuda(cudaMemcpyAsync(
            device.y, latitude.data(), count * sizeof(double),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(PointInstancer y)");
        checkCuda(cudaMemcpyAsync(
            device.ids, sourceIds.data(), count * sizeof(std::int64_t),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(PointInstancer IDs)");

        std::vector<double> projectedX(count);
        std::vector<double> projectedY(count);
        std::vector<std::uint8_t> statuses(count);
        cugeo_proj_transform_io hostIo{};
        hostIo.abi_size = sizeof(hostIo);
        hostIo.x = doubleBuffer(const_cast<double*>(longitude.data()), count);
        hostIo.y = doubleBuffer(const_cast<double*>(latitude.data()), count);
        hostIo.out_x = doubleBuffer(projectedX.data(), count);
        hostIo.out_y = doubleBuffer(projectedY.data(), count);
        hostIo.status = statusBuffer(statuses.data(), count);
        checkCugeoProj(
            cugeo_proj_transform_host(handles.plan, &hostIo, 0, 0, nullptr,  &error),
            error,
            "cugeo_proj_transform_host(PointInstancer oracle)"
        );
        if (!std::all_of(statuses.begin(), statuses.end(), [](std::uint8_t status) {
                return status == CUGEO_PROJ_ROW_OK;
            }))
        {
            fail("PointInstancer host oracle rejected valid fixture coordinates");
        }
        const auto [minX, maxX] = std::minmax_element(
            projectedX.begin(), projectedX.end()
        );
        const auto [minY, maxY] = std::minmax_element(
            projectedY.begin(), projectedY.end()
        );
        const std::array<double, 3> origin{
            *minX + (*maxX - *minX) * 0.5,
            *minY + (*maxY - *minY) * 0.5,
            0.0,
        };

        cugeo_proj_buffer idsDescriptor = idBuffer(device.ids, count);
        cugeo_proj_usd::DevicePointInstancerTile input;
        input.positions.x = doubleBuffer(device.x, count);
        input.positions.y = doubleBuffer(device.y, count);
        input.positions.ids = &idsDescriptor;
        input.instances.prototypes = {
            { "Cube", cubePath.string(), "/CubePrototype" },
            { "Sphere", spherePath.string(), "/SpherePrototype" },
        };
        input.instances.prototypeIndices = { 0, 1, 0, 1, 0 };
        input.instances.targetUsdOrientations = {
            std::array<float, 4>{ 1.0f, 0.0f, 0.0f, 0.0f },
            std::array<float, 4>{ 0.70710677f, 0.0f, 0.0f, 0.70710677f },
            std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f },
            std::array<float, 4>{ 0.70710677f, 0.70710677f, 0.0f, 0.0f },
            std::array<float, 4>{ 1.0f, 0.0f, 0.0f, 0.0f },
        };
        input.instances.targetUsdScales = {
            std::array<float, 3>{ 1.0f, 1.0f, 1.0f },
            std::array<float, 3>{ 2.0f, 2.0f, 2.0f },
            std::array<float, 3>{ 0.5f, 1.0f, 2.0f },
            std::array<float, 3>{ 1.0f, 3.0f, 1.0f },
            std::array<float, 3>{ 1.5f, 1.5f, 1.5f },
        };

        cugeo_proj_usd::PointInstancerTileOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "InstancerTile";
        options.instancerPrimName = "ProjectedInstances";
        options.sourceLabel = "u4-projected-point-instancer-device-fixture";
        options.originPolicy = cugeo_proj_usd::OriginPolicy::explicitOrigin;
        options.originMetres = origin;
        options.maximumQuantizationErrorMetres = 0.001;
        options.collectTimings = true;

        cugeo_proj_usd::PointInstancerTileExporter exporter(
            reinterpret_cast<std::uintptr_t>(context), count
        );
        auto invalid = input;
        invalid.instances.prototypeIndices[0] = 2;
        bool invalidRejected = false;
        try
        {
            (void)exporter.exportTile(
                handles.plan,
                handles.prepared,
                handles.workspace,
                invalid,
                reinterpret_cast<std::uintptr_t>(device.stream),
                options
            );
        }
        catch (const std::invalid_argument&)
        {
            invalidRejected = true;
        }
        if (!invalidRejected || std::filesystem::exists(output))
        {
            fail("invalid PointInstancer topology was not rejected before publication");
        }

        const cugeo_proj_usd::PointInstancerTileResult result = exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            input,
            reinterpret_cast<std::uintptr_t>(device.stream),
            options
        );
        requireTimings(result.positions);
        if (result.positions.authoredCount != count || result.prototypeCount != 2 ||
            !result.orientationsAuthored || !result.scalesAuthored ||
            !(result.instancedWorldBoundsMetres[0] < result.positions.worldBoundsMetres[0]) ||
            !(result.instancedWorldBoundsMetres[5] > result.positions.worldBoundsMetres[5]))
        {
            fail("PointInstancer export result does not describe full schema semantics");
        }

        const pxr::VtIntArray expectedPrototypeIndices(
            input.instances.prototypeIndices.begin(),
            input.instances.prototypeIndices.end()
        );
        const pxr::VtInt64Array expectedIds(sourceIds.begin(), sourceIds.end());
        pxr::VtQuatfArray expectedOrientations;
        for (const auto& value : input.instances.targetUsdOrientations)
        {
            expectedOrientations.emplace_back(
                value[0], pxr::GfVec3f(value[1], value[2], value[3])
            );
        }
        pxr::VtVec3fArray expectedScales;
        for (const auto& value : input.instances.targetUsdScales)
        {
            expectedScales.emplace_back(value[0], value[1], value[2]);
        }
        verifyAsset(
            output,
            projectedX,
            projectedY,
            origin,
            expectedPrototypeIndices,
            expectedIds,
            expectedOrientations,
            expectedScales,
            result.instancedWorldBoundsMetres
        );

        std::cout << "projected PointInstancer export fixture passed\n";
        exitCode = 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
    }

    cuCtxSetCurrent(nullptr);
    cuDevicePrimaryCtxRelease(cudaDevice);
    return exitCode;
}
