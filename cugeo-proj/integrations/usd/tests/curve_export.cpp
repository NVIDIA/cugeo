// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/curve_tile_exporter.h>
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
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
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
        (!std::filesystem::is_regular_file(path) || !std::filesystem::remove(path, error)))
    {
        fail("could not remove prior curve fixture output: " + error.message());
    }
    (void)cugeo_proj_usd::cleanupCurveTileTemporary(path.string());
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

cugeo_proj_usd::DeviceCurveTile curveInput(
    DeviceStorage& device,
    cugeo_proj_buffer& ids,
    std::size_t count,
    const cugeo_proj_usd::HostCurveTopology& topology
)
{
    cugeo_proj_usd::DeviceCurveTile input;
    input.controlPoints.x = doubleBuffer(device.x, count);
    input.controlPoints.y = doubleBuffer(device.y, count);
    ids = idBuffer(device.ids, count);
    input.controlPoints.ids = &ids;
    input.topology = topology;
    return input;
}

cugeo_proj_usd::CurveTileOptions curveOptions(
    const std::filesystem::path& output,
    const char* root,
    const char* curves,
    const std::array<double, 3>& origin
)
{
    cugeo_proj_usd::CurveTileOptions options;
    options.outputPath = output.string();
    options.defaultPrimName = root;
    options.curvePrimName = curves;
    options.sourceLabel = "u4-projected-curves-device-fixture";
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
        fail("curve export timings are incomplete");
    }
}

void verifyAsset(
    const std::filesystem::path& path,
    const pxr::SdfPath& curvePath,
    const std::vector<double>& projectedX,
    const std::vector<double>& projectedY,
    const std::array<double, 3>& origin,
    const pxr::TfToken& expectedType,
    const pxr::TfToken& expectedBasis,
    const pxr::TfToken& expectedWrap,
    std::size_t expectedCurves,
    const pxr::VtFloatArray& expectedWidths,
    const pxr::TfToken& expectedWidthsInterpolation,
    const pxr::VtVec3fArray& expectedNormals,
    const pxr::TfToken& expectedNormalsInterpolation,
    const pxr::VtInt64Array& expectedIds,
    const cugeo_proj_usd::HostFeatureMetadata& expectedFeatures
)
{
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(path.string());
    const pxr::UsdGeomBasisCurves curves(
        stage ? stage->GetPrimAtPath(curvePath) : pxr::UsdPrim()
    );
    if (!stage || !curves)
    {
        fail("persisted projected curve asset could not be reopened");
    }
    const pxr::GfVec3d reopenedOrigin =
        usdex::core::getLocalTransform(stage->GetDefaultPrim()).GetTranslation();
    if (reopenedOrigin != pxr::GfVec3d(origin[0], origin[1], origin[2]))
    {
        fail("persisted curve origin differs from the requested fp64 origin");
    }

    pxr::VtIntArray counts;
    pxr::VtVec3fArray points;
    pxr::TfToken type;
    pxr::TfToken basis;
    pxr::TfToken wrap;
    if (!curves.GetCurveVertexCountsAttr().Get(&counts) ||
        !curves.GetPointsAttr().Get(&points) ||
        !curves.GetTypeAttr().Get(&type) ||
        !curves.GetWrapAttr().Get(&wrap) || type != expectedType ||
        wrap != expectedWrap || counts.size() != expectedCurves ||
        points.size() != projectedX.size())
    {
        fail("persisted projected curve topology is inconsistent");
    }
    if (expectedType == pxr::UsdGeomTokens->cubic &&
        (!curves.GetBasisAttr().Get(&basis) || basis != expectedBasis))
    {
        fail("persisted projected cubic basis is inconsistent");
    }
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const double reconstructedX = origin[0] + static_cast<double>(points[index][0]);
        const double reconstructedY = origin[1] + static_cast<double>(points[index][1]);
        if (std::hypot(
                reconstructedX - projectedX[index],
                reconstructedY - projectedY[index]
            ) > 0.001 || origin[2] + static_cast<double>(points[index][2]) != 0.0)
        {
            fail("projected curve coordinate reconstruction exceeded its contract");
        }
    }

    const pxr::UsdGeomPrimvarsAPI primvars(curves.GetPrim());
    pxr::VtFloatArray widths;
    const pxr::UsdGeomPrimvar widthsPrimvar = primvars.GetPrimvar(
        pxr::UsdGeomTokens->widths
    );
    if (!widthsPrimvar || widthsPrimvar.GetInterpolation() != expectedWidthsInterpolation ||
        !widthsPrimvar.Get(&widths) || widths != expectedWidths)
    {
        fail("persisted projected curve widths are inconsistent");
    }
    const pxr::UsdGeomPrimvar normalPrimvar = primvars.GetPrimvar(
        pxr::UsdGeomTokens->normals
    );
    if (expectedNormals.empty())
    {
        if (normalPrimvar && normalPrimvar.HasAuthoredValue())
        {
            fail("tube curve unexpectedly acquired ribbon normals");
        }
    }
    else
    {
        pxr::VtVec3fArray normals;
        if (!normalPrimvar ||
            normalPrimvar.GetInterpolation() != expectedNormalsInterpolation ||
            !normalPrimvar.Get(&normals) || normals != expectedNormals)
        {
            fail("persisted projected ribbon normals are inconsistent");
        }
    }
    pxr::VtInt64Array ids;
    const pxr::UsdGeomPrimvar idPrimvar = primvars.GetPrimvar(
        pxr::TfToken("cugeo_proj:sourceControlPointId")
    );
    if (!idPrimvar || idPrimvar.GetInterpolation() != pxr::UsdGeomTokens->vertex ||
        !idPrimvar.Get(&ids) || ids != expectedIds)
    {
        fail("persisted projected stable control-point IDs are inconsistent");
    }
    pxr::VtInt64Array expectedElementFeatureIds(
        expectedFeatures.elementFeatureIds.begin(),
        expectedFeatures.elementFeatureIds.end()
    );
    pxr::VtInt64Array featureIds;
    const pxr::UsdGeomPrimvar featureIdPrimvar = primvars.GetPrimvar(
        pxr::TfToken("cugeo_proj:sourceFeatureId")
    );
    if (!featureIdPrimvar ||
        featureIdPrimvar.GetInterpolation() != pxr::UsdGeomTokens->uniform ||
        !featureIdPrimvar.Get(&featureIds) ||
        featureIds != expectedElementFeatureIds)
    {
        fail("persisted projected curve feature IDs are inconsistent");
    }

    pxr::VtInt64Array expectedCatalogIds;
    pxr::VtIntArray expectedTagCounts;
    pxr::VtStringArray expectedTagKeys;
    pxr::VtStringArray expectedTagValues;
    for (const cugeo_proj_usd::SourceFeature& feature : expectedFeatures.catalog)
    {
        expectedCatalogIds.push_back(feature.id);
        expectedTagCounts.push_back(static_cast<int>(feature.tags.size()));
        for (const auto& [key, value] : feature.tags)
        {
            expectedTagKeys.push_back(key);
            expectedTagValues.push_back(value);
        }
    }

    const pxr::VtValue metadataValue = stage->GetDefaultPrim().GetCustomDataByKey(
        pxr::TfToken("cugeo_proj")
    );
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("projected curve metadata dictionary is missing");
    }
    const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto schema = metadata.find("schema");
    const auto geometryMode = metadata.find("geometryMode");
    const auto invalidPolicy = metadata.find("invalidRowPolicy");
    const auto stableId = metadata.find("stableControlPointIdPrimvar");
    const auto featurePolicy = metadata.find("sourceFeaturePolicy");
    const auto featureCount = metadata.find("sourceFeatureCount");
    const auto featureCatalogIds = metadata.find("sourceFeatureIds");
    const auto featureTagCounts = metadata.find("sourceFeatureTagCounts");
    const auto featureTagKeys = metadata.find("sourceFeatureTagKeys");
    const auto featureTagValues = metadata.find("sourceFeatureTagValues");
    if (schema == metadata.end() ||
        schema->second != pxr::VtValue(std::string("cugeo.proj.usd.curve-metadata.v1")) ||
        geometryMode == metadata.end() ||
        geometryMode->second != pxr::VtValue(std::string("basis-curves")) ||
        invalidPolicy == metadata.end() ||
        invalidPolicy->second != pxr::VtValue(std::string("reject")) ||
        stableId == metadata.end() ||
        stableId->second != pxr::VtValue(
            std::string("primvars:cugeo_proj:sourceControlPointId")
        ) || featurePolicy == metadata.end() ||
        featurePolicy->second != pxr::VtValue(std::string(
            "uniform-element-id-with-root-tag-catalog"
        )) || featureCount == metadata.end() ||
        featureCount->second != pxr::VtValue(static_cast<std::int64_t>(
            expectedFeatures.catalog.size()
        )) || featureCatalogIds == metadata.end() ||
        featureCatalogIds->second != pxr::VtValue(expectedCatalogIds) ||
        featureTagCounts == metadata.end() ||
        featureTagCounts->second != pxr::VtValue(expectedTagCounts) ||
        featureTagKeys == metadata.end() ||
        featureTagKeys->second != pxr::VtValue(expectedTagKeys) ||
        featureTagValues == metadata.end() ||
        featureTagValues->second != pxr::VtValue(expectedTagValues))
    {
        fail("projected curve metadata contract is inconsistent");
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
        constexpr std::size_t count = 7;
        const std::filesystem::path linearOutput = std::filesystem::absolute(argv[1]);
        const std::filesystem::path cubicOutput = linearOutput.parent_path() /
            (linearOutput.stem().string() + "-cubic.usdc");
        prepareOutput(linearOutput);
        prepareOutput(cubicOutput);

        Handles handles;
        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_plan_options planOptions{
            sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
        };
        checkCugeoProj(
            cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error),
            error,
            "cugeo_proj_plan_create(curves)"
        );
        checkCugeoProj(
            cugeo_proj_prepare_cuda(
                handles.plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
                handles.prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_prepare_cuda(curves)"
        );
        checkCugeoProj(
            cugeo_proj_workspace_create_for_count(
                handles.prepared, count, 0, 0, nullptr,  handles.workspace.output(), &error
            ),
            error,
            "cugeo_proj_workspace_create_for_count(curves)"
        );

        DeviceStorage device;
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.x), count * sizeof(double)),
                  "cudaMalloc(curve x)");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.y), count * sizeof(double)),
                  "cudaMalloc(curve y)");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&device.ids), count * sizeof(std::int64_t)),
                  "cudaMalloc(curve ids)");
        checkCuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags(curves)");

        const std::vector<double> longitude{
            2.9970, 2.9980, 2.9990, 3.0000, 3.0010, 3.0020, 3.0030
        };
        const std::vector<double> latitude{
            0.0000, 0.0006, 0.0002, 0.0008, 0.0003, 0.0009, 0.0004
        };
        const std::vector<std::int64_t> sourceIds{
            900, 901, 902, 903, 904, 905, 906
        };
        checkCuda(cudaMemcpyAsync(
            device.x, longitude.data(), count * sizeof(double),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(curve x)");
        checkCuda(cudaMemcpyAsync(
            device.y, latitude.data(), count * sizeof(double),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(curve y)");
        checkCuda(cudaMemcpyAsync(
            device.ids, sourceIds.data(), count * sizeof(std::int64_t),
            cudaMemcpyHostToDevice, device.stream
        ), "cudaMemcpyAsync(curve IDs)");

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
            "cugeo_proj_transform_host(curve oracle)"
        );
        if (!std::all_of(statuses.begin(), statuses.end(), [](std::uint8_t status) {
                return status == CUGEO_PROJ_ROW_OK;
            }))
        {
            fail("curve host oracle rejected valid fixture coordinates");
        }
        const auto [minX, maxX] = std::minmax_element(projectedX.begin(), projectedX.end());
        const auto [minY, maxY] = std::minmax_element(projectedY.begin(), projectedY.end());
        const std::array<double, 3> origin{
            *minX + (*maxX - *minX) * 0.5,
            *minY + (*maxY - *minY) * 0.5,
            0.0,
        };

        cugeo_proj_usd::HostCurveTopology linearTopology;
        linearTopology.curveVertexCounts = { 4, 3 };
        linearTopology.type = cugeo_proj_usd::CurveType::linear;
        linearTopology.basis = cugeo_proj_usd::CurveBasis::none;
        linearTopology.wrap = cugeo_proj_usd::CurveWrap::nonperiodic;
        linearTopology.widths.interpolation =
            cugeo_proj_usd::CurvePrimvarInterpolation::vertex;
        linearTopology.widths.metres = {
            0.4f, 0.4f, 0.5f, 0.5f, 0.3f, 0.3f, 0.3f
        };
        linearTopology.sourceFeatures.elementFeatureIds = { 8101, 8101 };
        linearTopology.sourceFeatures.catalog = {
            cugeo_proj_usd::SourceFeature{
                8101,
                {
                    { "highway", "primary" },
                    { "name", "Projected roads fixture" },
                }
            },
        };

        cugeo_proj_usd::HostCurveTopology cubicTopology;
        cubicTopology.curveVertexCounts = { 7 };
        cubicTopology.type = cugeo_proj_usd::CurveType::cubic;
        cubicTopology.basis = cugeo_proj_usd::CurveBasis::bezier;
        cubicTopology.wrap = cugeo_proj_usd::CurveWrap::nonperiodic;
        cubicTopology.widths.interpolation =
            cugeo_proj_usd::CurvePrimvarInterpolation::varying;
        cubicTopology.widths.metres = { 0.2f, 0.35f, 0.2f };
        cubicTopology.ribbonNormals.interpolation =
            cugeo_proj_usd::CurvePrimvarInterpolation::vertex;
        cubicTopology.ribbonNormals.targetUsdNormals.assign(
            count, std::array<float, 3>{ 0.0f, 0.0f, 1.0f }
        );
        cubicTopology.sourceFeatures.elementFeatureIds = { 8201 };
        cubicTopology.sourceFeatures.catalog = {
            cugeo_proj_usd::SourceFeature{
                8201,
                {
                    { "name", "Projected Bezier fixture" },
                    { "railway", "tram" },
                }
            },
        };

        cugeo_proj_buffer idsDescriptor{};
        cugeo_proj_usd::DeviceCurveTile linearInput = curveInput(
            device, idsDescriptor, count, linearTopology
        );
        cugeo_proj_usd::CurveTileExporter exporter(
            reinterpret_cast<std::uintptr_t>(context), count
        );
        auto linearOptions = curveOptions(
            linearOutput, "LinearTile", "ProjectedRoads", origin
        );

        cugeo_proj_usd::DeviceCurveTile invalidInput = linearInput;
        invalidInput.topology.curveVertexCounts = { 2 };
        bool invalidRejected = false;
        try
        {
            (void)exporter.exportTile(
                handles.plan,
                handles.prepared,
                handles.workspace,
                invalidInput,
                reinterpret_cast<std::uintptr_t>(device.stream),
                linearOptions
            );
        }
        catch (const std::invalid_argument&)
        {
            invalidRejected = true;
        }
        if (!invalidRejected || std::filesystem::exists(linearOutput))
        {
            fail("invalid curve topology was not rejected before publication");
        }

        const cugeo_proj_usd::CurveTileResult linearResult = exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            linearInput,
            reinterpret_cast<std::uintptr_t>(device.stream),
            linearOptions
        );
        cugeo_proj_usd::DeviceCurveTile cubicInput = curveInput(
            device, idsDescriptor, count, cubicTopology
        );
        const auto cubicOptions = curveOptions(
            cubicOutput, "CubicTile", "ProjectedBezier", origin
        );
        const cugeo_proj_usd::CurveTileResult cubicResult = exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            cubicInput,
            reinterpret_cast<std::uintptr_t>(device.stream),
            cubicOptions
        );
        requireTimings(linearResult.controlPoints);
        requireTimings(cubicResult.controlPoints);
        if (linearResult.curveCount != 2 || linearResult.curveType != "linear" ||
            linearResult.basis != "none" || linearResult.widthsInterpolation != "vertex" ||
            linearResult.ribbonNormalsInterpolation != "none" ||
            cubicResult.curveCount != 1 || cubicResult.curveType != "cubic" ||
            cubicResult.basis != "bezier" || cubicResult.widthsInterpolation != "varying" ||
            cubicResult.ribbonNormalsInterpolation != "vertex" ||
            linearResult.controlPoints.authoredCount != count ||
            cubicResult.controlPoints.authoredCount != count ||
            linearResult.sourceFeatureCount != 1 ||
            cubicResult.sourceFeatureCount != 1)
        {
            fail("curve export results do not describe the requested schema semantics");
        }

        const pxr::VtInt64Array expectedIds(sourceIds.begin(), sourceIds.end());
        verifyAsset(
            linearOutput,
            pxr::SdfPath("/LinearTile/ProjectedRoads"),
            projectedX,
            projectedY,
            origin,
            pxr::UsdGeomTokens->linear,
            pxr::TfToken(),
            pxr::UsdGeomTokens->nonperiodic,
            2,
            pxr::VtFloatArray(linearTopology.widths.metres.begin(), linearTopology.widths.metres.end()),
            pxr::UsdGeomTokens->vertex,
            {},
            {},
            expectedIds,
            linearTopology.sourceFeatures
        );
        const pxr::VtVec3fArray expectedNormals(
            count, pxr::GfVec3f(0.0f, 0.0f, 1.0f)
        );
        verifyAsset(
            cubicOutput,
            pxr::SdfPath("/CubicTile/ProjectedBezier"),
            projectedX,
            projectedY,
            origin,
            pxr::UsdGeomTokens->cubic,
            pxr::UsdGeomTokens->bezier,
            pxr::UsdGeomTokens->nonperiodic,
            1,
            pxr::VtFloatArray(cubicTopology.widths.metres.begin(), cubicTopology.widths.metres.end()),
            pxr::UsdGeomTokens->varying,
            expectedNormals,
            pxr::UsdGeomTokens->vertex,
            expectedIds,
            cubicTopology.sourceFeatures
        );

        std::cout << "projected curve export fixture passed\n";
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
