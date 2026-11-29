// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/mesh_tile_exporter.h>
#include <cugeo/proj/transform.hpp>

#include <cugeo/proj/proj.h>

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

void checkCugeoProj(cugeo_proj_error_code result, const cugeo_proj_error& error, const char* operation)
{
    if (result != CUGEO_PROJ_SUCCESS)
    {
        fail(std::string(operation) + ": " + error.message);
    }
}

cugeo_proj_buffer doubleBuffer(void* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer), 0, data, count * sizeof(double), 0, sizeof(double), count
    };
}

cugeo_proj_buffer idBuffer(void* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer),
        0,
        data,
        count * sizeof(std::int64_t),
        0,
        sizeof(std::int64_t),
        count,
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
        (!std::filesystem::is_regular_file(path) || !std::filesystem::remove(path, error)))
    {
        fail("could not remove prior mesh fixture output: " + error.message());
    }
    (void)cugeo_proj_usd::cleanupMeshTileTemporary(path.string());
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

void upload(
    DeviceStorage& device,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<std::int64_t>& ids
)
{
    checkCuda(cudaMemcpyAsync(
        device.x, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice, device.stream
    ), "cudaMemcpyAsync(mesh x)");
    checkCuda(cudaMemcpyAsync(
        device.y, y.data(), y.size() * sizeof(double), cudaMemcpyHostToDevice, device.stream
    ), "cudaMemcpyAsync(mesh y)");
    checkCuda(cudaMemcpyAsync(
        device.ids,
        ids.data(),
        ids.size() * sizeof(std::int64_t),
        cudaMemcpyHostToDevice,
        device.stream
    ), "cudaMemcpyAsync(mesh stable IDs)");
}

cugeo_proj_usd::DeviceMeshTile meshInput(
    DeviceStorage& device,
    std::size_t count,
    cugeo_proj_usd::MeshSourceOrientation orientation
)
{
    cugeo_proj_usd::DeviceMeshTile input;
    input.vertices.x = doubleBuffer(device.x, count);
    input.vertices.y = doubleBuffer(device.y, count);
    static thread_local cugeo_proj_buffer ids;
    ids = idBuffer(device.ids, count);
    input.vertices.ids = &ids;
    input.topology.faceVertexCounts = { 3 };
    input.topology.faceVertexIndices = { 0, 1, 2 };
    input.topology.sourceOrientation = orientation;
    input.topology.normalInterpolation = cugeo_proj_usd::MeshNormalInterpolation::vertex;
    input.topology.uvInterpolation = cugeo_proj_usd::MeshUvInterpolation::vertex;
    input.topology.textureCoordinates = {
        std::array<float, 2>{ 0.0f, 0.0f },
        std::array<float, 2>{ 1.0f, 0.0f },
        std::array<float, 2>{ 0.0f, 1.0f },
    };
    input.topology.materialSubsets = {
        cugeo_proj_usd::MeshFaceSubset{
            "Surface", { 0 }, { 0.25f, 0.5f, 0.2f }, 1.0f, 0.65f, 0.0f,
            cugeo_proj_usd::MeshMaterialSource::inlineOpenPbr, {}, {}
        },
    };
    input.topology.sourceFeatures.elementFeatureIds = { 7001 };
    input.topology.sourceFeatures.catalog = {
        cugeo_proj_usd::SourceFeature{
            7001,
            {
                { "building", "yes" },
                { "name", "Projected surface fixture" },
            }
        },
    };
    return input;
}

cugeo_proj_usd::MeshTileOptions meshOptions(
    const std::filesystem::path& output,
    const char* root,
    const std::array<double, 3>& origin
)
{
    cugeo_proj_usd::MeshTileOptions options;
    options.outputPath = output.string();
    options.defaultPrimName = root;
    options.meshPrimName = "ProjectedSurface";
    options.sourceLabel = "u4-projected-mesh-device-fixture";
    options.seamGroup = "u4-shared-edge";
    options.originPolicy = cugeo_proj_usd::OriginPolicy::explicitOrigin;
    options.originMetres = origin;
    options.maximumQuantizationErrorMetres = 0.001;
    options.collectTimings = true;
    return options;
}

void requireTimings(const cugeo_proj_usd::PointTileResult& result)
{
    const auto& t = result.timings;
    const std::array<double, 10> fields = {
        t.deviceSetupMilliseconds, t.projectionMilliseconds,
        t.representationMilliseconds, t.deviceToHostMilliseconds,
        t.authoringQueueWaitMilliseconds, t.usdAuthoringMilliseconds,
        t.usdcSaveMilliseconds, t.publicationMilliseconds,
        t.durabilityMilliseconds, t.totalMilliseconds,
    };
    if (!std::all_of(fields.begin(), fields.end(), [](double value) {
            return std::isfinite(value) && value >= 0.0;
        }) || t.totalMilliseconds == 0.0)
    {
        fail("mesh export timings are incomplete");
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
        constexpr std::size_t count = 3;
        const std::filesystem::path outputA = std::filesystem::absolute(argv[1]);
        const std::filesystem::path outputB = outputA.parent_path() /
            (outputA.stem().string() + "-neighbour.usdc");
        prepareOutput(outputA);
        prepareOutput(outputB);

        Handles handles;
        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_plan_options planOptions{
            sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
        };
        checkCugeoProj(
            cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error),
            error,
            "cugeo_proj_plan_create(mesh)"
        );
        checkCugeoProj(
            cugeo_proj_prepare_cuda(
                handles.plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
                handles.prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_prepare_cuda(mesh)"
        );
        checkCugeoProj(
            cugeo_proj_workspace_create_for_count(
                handles.prepared, count, 0, 0, nullptr,  handles.workspace.output(), &error
            ),
            error,
            "cugeo_proj_workspace_create_for_count(mesh)"
        );

        DeviceStorage device;
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.x), count * sizeof(double)),
                  "cudaMalloc(mesh x)");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.y), count * sizeof(double)),
                  "cudaMalloc(mesh y)");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.ids), count * sizeof(std::int64_t)),
                  "cudaMalloc(mesh ids)");
        checkCuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags(mesh)");

        const std::vector<double> xA{ 2.999, 3.0, 3.0 };
        const std::vector<double> yA{ 0.0, 0.0, 0.001 };
        const std::vector<std::int64_t> idsA{ 10, 11, 12 };
        const std::vector<double> xB{ 3.0, 3.001, 3.0 };
        const std::vector<double> yB{ 0.0, 0.001, 0.001 };
        const std::vector<std::int64_t> idsB{ 11, 13, 12 };

        std::vector<double> allX = xA;
        std::vector<double> allY = yA;
        allX.insert(allX.end(), xB.begin(), xB.end());
        allY.insert(allY.end(), yB.begin(), yB.end());
        std::vector<double> projectedX(allX.size());
        std::vector<double> projectedY(allY.size());
        std::vector<std::uint8_t> statuses(allX.size());
        cugeo_proj_transform_io hostIo{};
        hostIo.abi_size = sizeof(hostIo);
        hostIo.x = doubleBuffer(allX.data(), allX.size());
        hostIo.y = doubleBuffer(allY.data(), allY.size());
        hostIo.out_x = doubleBuffer(projectedX.data(), projectedX.size());
        hostIo.out_y = doubleBuffer(projectedY.data(), projectedY.size());
        hostIo.status = statusBuffer(statuses.data(), statuses.size());
        checkCugeoProj(
            cugeo_proj_transform_host(handles.plan, &hostIo, 0, 0, nullptr,  &error),
            error,
            "cugeo_proj_transform_host(mesh oracle)"
        );
        if (!std::all_of(statuses.begin(), statuses.end(), [](std::uint8_t status) {
                return status == CUGEO_PROJ_ROW_OK;
            }))
        {
            fail("mesh host oracle rejected valid fixture coordinates");
        }
        const auto [minX, maxX] = std::minmax_element(projectedX.begin(), projectedX.end());
        const auto [minY, maxY] = std::minmax_element(projectedY.begin(), projectedY.end());
        const std::array<double, 3> commonOrigin{
            *minX + (*maxX - *minX) * 0.5,
            *minY + (*maxY - *minY) * 0.5,
            0.0,
        };

        cugeo_proj_usd::MeshTileExporter exporter(
            reinterpret_cast<std::uintptr_t>(context), count
        );
        upload(device, xA, yA, idsA);
        const auto inputA = meshInput(
            device, count, cugeo_proj_usd::MeshSourceOrientation::rightHanded
        );
        const auto optionsA = meshOptions(outputA, "TileA", commonOrigin);
        const cugeo_proj_usd::MeshTileResult resultA = exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            inputA,
            reinterpret_cast<std::uintptr_t>(device.stream),
            optionsA
        );
        upload(device, xB, yB, idsB);
        const auto inputB = meshInput(
            device, count, cugeo_proj_usd::MeshSourceOrientation::leftHanded
        );
        const auto optionsB = meshOptions(outputB, "TileB", commonOrigin);
        const cugeo_proj_usd::MeshTileResult resultB = exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            inputB,
            reinterpret_cast<std::uintptr_t>(device.stream),
            optionsB
        );
        requireTimings(resultA.vertices);
        requireTimings(resultB.vertices);
        if (resultA.faceCount != 1 || resultB.faceCount != 1 ||
            resultA.vertices.authoredCount != count || resultB.vertices.authoredCount != count ||
            resultA.sourceWindingReversed || !resultB.sourceWindingReversed ||
            resultA.materialSubsetCount != 1 || resultB.materialSubsetCount != 1 ||
            resultA.sourceFeatureCount != 1 || resultB.sourceFeatureCount != 1)
        {
            fail("mesh export result does not describe topology and winding");
        }
        const cugeo_proj_usd::MeshSeamValidationResult seam =
            cugeo_proj_usd::validateMeshTileSeams({ outputA.string(), outputB.string() });
        if (seam.sharedVertexIdCount != 2 || seam.commonOriginMetres != commonOrigin)
        {
            fail("projected mesh seam contract was not preserved after reopen");
        }

        const pxr::UsdStageRefPtr stageB = pxr::UsdStage::Open(outputB.string());
        const pxr::UsdGeomMesh meshB(
            stageB ? stageB->GetPrimAtPath(pxr::SdfPath("/TileB/ProjectedSurface"))
                   : pxr::UsdPrim()
        );
        pxr::VtIntArray indices;
        pxr::VtInt64Array featureIds;
        const pxr::UsdGeomPrimvar featureIdPrimvar = meshB
            ? pxr::UsdGeomPrimvarsAPI(meshB.GetPrim()).GetPrimvar(
                  pxr::TfToken("cugeo_proj:sourceFeatureId")
              )
            : pxr::UsdGeomPrimvar();
        const pxr::VtValue metadataValue = stageB
            ? stageB->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"))
            : pxr::VtValue();
        bool metadataValid = false;
        if (metadataValue.IsHolding<pxr::VtDictionary>())
        {
            const pxr::VtDictionary& metadata =
                metadataValue.UncheckedGet<pxr::VtDictionary>();
            const auto schema = metadata.find("schema");
            const auto bindingCount = metadata.find("materialBindingCount");
            const auto materialModel = metadata.find("materialModel");
            const auto bindingPolicy = metadata.find("materialBindingPolicy");
            const auto externalCount = metadata.find(
                "externalMaterialReferenceCount"
            );
            const auto featurePolicy = metadata.find("sourceFeaturePolicy");
            const auto featureCount = metadata.find("sourceFeatureCount");
            const auto featureCatalogIds = metadata.find("sourceFeatureIds");
            const auto featureTagCounts = metadata.find("sourceFeatureTagCounts");
            const auto featureTagKeys = metadata.find("sourceFeatureTagKeys");
            const auto featureTagValues = metadata.find("sourceFeatureTagValues");
            metadataValid = schema != metadata.end() &&
                schema->second == pxr::VtValue(
                    std::string("cugeo.proj.usd.mesh-metadata.v1")
                ) && bindingCount != metadata.end() &&
                bindingCount->second == pxr::VtValue(std::int64_t{ 1 }) &&
                materialModel != metadata.end() &&
                materialModel->second == pxr::VtValue(
                    std::string("inline-openpbr-with-preview-fallback")
                ) && bindingPolicy != metadata.end() &&
                bindingPolicy->second == pxr::VtValue(
                    std::string("direct-all-purpose-per-subset")
                ) && externalCount != metadata.end() &&
                externalCount->second == pxr::VtValue(std::int64_t{ 0 }) &&
                featurePolicy != metadata.end() &&
                featurePolicy->second == pxr::VtValue(std::string(
                    "uniform-element-id-with-root-tag-catalog"
                )) && featureCount != metadata.end() &&
                featureCount->second == pxr::VtValue(std::int64_t{ 1 }) &&
                featureCatalogIds != metadata.end() &&
                featureCatalogIds->second == pxr::VtValue(
                    pxr::VtInt64Array({ 7001 })
                ) && featureTagCounts != metadata.end() &&
                featureTagCounts->second == pxr::VtValue(
                    pxr::VtIntArray({ 2 })
                ) && featureTagKeys != metadata.end() &&
                featureTagKeys->second == pxr::VtValue(pxr::VtStringArray({
                    "building", "name"
                })) && featureTagValues != metadata.end() &&
                featureTagValues->second == pxr::VtValue(pxr::VtStringArray({
                    "yes", "Projected surface fixture"
                }));
        }
        if (!meshB || !meshB.GetFaceVertexIndicesAttr().Get(&indices) ||
            indices != pxr::VtIntArray({ 2, 1, 0 }) ||
            !featureIdPrimvar ||
            featureIdPrimvar.GetInterpolation() != pxr::UsdGeomTokens->uniform ||
            !featureIdPrimvar.Get(&featureIds) ||
            featureIds != pxr::VtInt64Array({ 7001 }) ||
            !metadataValid)
        {
            fail("reopened left-handed mesh does not have normalized winding or metadata");
        }

        cugeo_proj_usd::MeshTileOptions invalidOptions = optionsA;
        invalidOptions.outputPath = (
            outputA.parent_path() / (outputA.stem().string() + "-invalid.usdc")
        ).string();
        invalidOptions.seamGroup.clear();
        prepareOutput(invalidOptions.outputPath);
        cugeo_proj_usd::DeviceMeshTile missingIds = inputA;
        missingIds.vertices.ids = nullptr;
        bool rejectedMissingIds = false;
        try
        {
            (void)exporter.exportTile(
                handles.plan,
                handles.prepared,
                handles.workspace,
                missingIds,
                reinterpret_cast<std::uintptr_t>(device.stream),
                invalidOptions
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedMissingIds = true;
        }
        if (!rejectedMissingIds || std::filesystem::exists(invalidOptions.outputPath))
        {
            fail("mesh exporter accepted missing stable IDs or published a failed asset");
        }

        std::puts("U4 projected mesh device fixture passed");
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
