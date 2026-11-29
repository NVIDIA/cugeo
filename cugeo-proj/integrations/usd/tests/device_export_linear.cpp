// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_export_support.h"

#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/point_tile_pipeline.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/transform.hpp>

#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/points.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace
{

using namespace cugeo_proj_usd_test;

struct PipelineResources
{
    CUcontext context = nullptr;
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    std::array<cugeo::proj::detail::workspace_handle, 3> workspaces{};
    std::array<double*, 3> x{};
    std::array<double*, 3> y{};
    std::array<cudaStream_t, 3> streams{};

    ~PipelineResources()
    {
        CUcontext current = nullptr;
        bool pushed = false;
        if (context != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
        {
            pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
        }
        for (std::size_t index = 0; index < streams.size(); ++index)
        {
            cudaStreamDestroy(streams[index]);
            cudaFree(y[index]);
            cudaFree(x[index]);
        }
        if (pushed)
        {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }
};

void runPipelineCase(
    CUcontext context,
    const std::vector<double>& longitude,
    const std::vector<double>& latitude,
    const std::filesystem::path& outputDirectory
)
{
    const std::size_t count = longitude.size();
    auto resources = std::make_shared<PipelineResources>();
    resources->context = context;
    cugeo_proj_error error{ sizeof(error), 0, {} };
    cugeo_proj_plan_options planOptions{
        sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
    };
    checkCugeoProj(
        cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  resources->plan.output(), &error),
        error,
        "cugeo_proj_plan_create(pipeline)"
    );
    checkCugeoProj(
        cugeo_proj_prepare_cuda(
            resources->plan,
            reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
            resources->prepared.output(),
            &error
        ),
        error,
        "cugeo_proj_prepare_cuda(pipeline)"
    );
    for (std::size_t index = 0; index < resources->streams.size(); ++index)
    {
        checkCugeoProj(
            cugeo_proj_workspace_create_for_count(
                resources->prepared, count, 0, 0, nullptr,  resources->workspaces[index].output(), &error
            ),
            error,
            "cugeo_proj_workspace_create_for_count(pipeline)"
        );
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&resources->x[index]), count * sizeof(double)
            ),
            "cudaMalloc(pipeline x)"
        );
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&resources->y[index]), count * sizeof(double)
            ),
            "cudaMalloc(pipeline y)"
        );
        checkCuda(
            cudaStreamCreateWithFlags(&resources->streams[index], cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(pipeline)"
        );
        checkCuda(
            cudaMemcpyAsync(
                resources->x[index],
                longitude.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                resources->streams[index]
            ),
            "cudaMemcpyAsync(pipeline x)"
        );
        checkCuda(
            cudaMemcpyAsync(
                resources->y[index],
                latitude.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                resources->streams[index]
            ),
            "cudaMemcpyAsync(pipeline y)"
        );
    }

    bool rejectedSlotCount = false;
    try
    {
        cugeo_proj_usd::PointTilePipeline invalidPipeline(
            reinterpret_cast<std::uintptr_t>(context), count, 1
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedSlotCount = true;
    }
    if (!rejectedSlotCount)
    {
        fail("U2 pipeline accepted an unbounded-policy slot count");
    }

    cugeo_proj_usd::PointTilePipeline pipeline(
        reinterpret_cast<std::uintptr_t>(context), count, 2
    );
    if (pipeline.slotCount() != 2 || pipeline.capacityPerSlot() != count)
    {
        fail("U2 pipeline does not report its bounded staging capacity");
    }
    bool rejectedUnowned = false;
    try
    {
        cugeo_proj_usd::DevicePointTile dummy;
        cugeo_proj_usd::PointTileOptions dummyOptions;
        (void)pipeline.submitTile(
            resources->plan,
            resources->prepared,
            resources->workspaces[0],
            dummy,
            reinterpret_cast<std::uintptr_t>(resources->streams[0]),
            dummyOptions,
            nullptr
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedUnowned = true;
    }
    if (!rejectedUnowned)
    {
        fail("U2 pipeline accepted borrowed CUDA resources without an owner");
    }

    const auto makeInput = [&](std::size_t index) {
        cugeo_proj_usd::DevicePointTile input;
        input.x = buffer(resources->x[index], count);
        input.y = buffer(resources->y[index], count);
        return input;
    };
    const auto makeOptions = [&](const std::string& suffix, const std::string& root) {
        cugeo_proj_usd::PointTileOptions options;
        options.outputPath = (outputDirectory / suffix).string();
        options.defaultPrimName = root;
        options.pointPrimName = "Points";
        options.sourceLabel = "u2-bounded-pipeline-fixture";
        options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
        options.maximumQuantizationErrorMetres = 0.001;
        options.collectTimings = true;
        options.publicationDurability =
            cugeo_proj_usd::PublicationDurability::dataAndDirectory;
        prepareOutput(options.outputPath);
        return options;
    };

    const cugeo_proj_usd::PointTileOptions optionsA = makeOptions(
        "cugeo-proj-usd-u2-pipeline-a.usdc", "PipelineTileA"
    );
    const cugeo_proj_usd::PointTileOptions optionsB = makeOptions(
        "cugeo-proj-usd-u2-pipeline-b.usdc", "PipelineTileB"
    );
    const cugeo_proj_usd::PointTileOptions optionsC = makeOptions(
        "cugeo-proj-usd-u2-pipeline-c.usdc", "PipelineTileC"
    );
    cugeo_proj_usd::PointTileExportTicket ticketA = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[0],
        makeInput(0),
        reinterpret_cast<std::uintptr_t>(resources->streams[0]),
        optionsA,
        resources
    );
    cugeo_proj_usd::PointTileExportTicket ticketB = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[1],
        makeInput(1),
        reinterpret_cast<std::uintptr_t>(resources->streams[1]),
        optionsB,
        resources
    );
    // The third submission cannot enter the two-slot pipeline until one of the
    // first two exports has fully released a staging slot.
    cugeo_proj_usd::PointTileExportTicket ticketC = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[2],
        makeInput(2),
        reinterpret_cast<std::uintptr_t>(resources->streams[2]),
        optionsC,
        resources
    );
    ticketA.waitForDeviceCopy();
    ticketB.waitForDeviceCopy();
    ticketC.waitForDeviceCopy();
    if (!ticketA.isDeviceCopyComplete() || !ticketB.isDeviceCopyComplete() ||
        !ticketC.isDeviceCopyComplete())
    {
        fail("U2 pipeline did not expose device-copy completion");
    }
    const cugeo_proj_usd::PointTileResult resultA = ticketA.wait();
    const cugeo_proj_usd::PointTileResult resultB = ticketB.wait();
    const cugeo_proj_usd::PointTileResult resultC = ticketC.wait();
    const double completionLatencyA = ticketA.completionLatencyMilliseconds();
    requireTimings(resultA, "pipeline result A");
    requireTimings(resultB, "pipeline result B");
    requireTimings(resultC, "pipeline result C");
    if (!ticketA.isComplete() || !ticketB.isComplete() || !ticketC.isComplete() ||
        !std::isfinite(completionLatencyA) || completionLatencyA <= 0.0 ||
        resultA.authoredCount != count || resultB.authoredCount != count ||
        resultC.authoredCount != count || !resultA.publicationDurable ||
        !resultB.publicationDurable || !resultC.publicationDurable ||
        !pxr::UsdStage::Open(resultA.outputPath) ||
        !pxr::UsdStage::Open(resultB.outputPath) || !pxr::UsdStage::Open(resultC.outputPath))
    {
        fail("U2 pipeline did not persist both independently staged exports");
    }

    cugeo_proj_usd::PointTileOptions failureOptions = makeOptions(
        "cugeo-proj-usd-u2-pipeline-failure.usdc", "PipelineFailure"
    );
    failureOptions.pointPrimName = "invalid point name";
    cugeo_proj_usd::PointTileExportTicket failureTicket = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[0],
        makeInput(0),
        reinterpret_cast<std::uintptr_t>(resources->streams[0]),
        failureOptions,
        resources
    );
    bool observedDeviceFailure = false;
    try
    {
        failureTicket.waitForDeviceCopy();
    }
    catch (const std::invalid_argument&)
    {
        observedDeviceFailure = true;
    }
    if (!observedDeviceFailure)
    {
        fail("U2 pipeline did not surface a pre-device failure through the device state");
    }

    cugeo_proj_usd::PointTileOptions postDeviceFailureOptions = makeOptions(
        "cugeo-proj-usd-u2-pipeline-post-device-failure.usdc",
        "PipelinePostDeviceFailure"
    );
    postDeviceFailureOptions.maximumQuantizationErrorMetres = 0.0;
    cugeo_proj_usd::PointTileExportTicket postDeviceFailureTicket = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[0],
        makeInput(0),
        reinterpret_cast<std::uintptr_t>(resources->streams[0]),
        postDeviceFailureOptions,
        resources
    );
    postDeviceFailureTicket.waitForDeviceCopy();
    bool observedPersistenceFailure = false;
    try
    {
        (void)postDeviceFailureTicket.wait();
    }
    catch (const std::runtime_error&)
    {
        observedPersistenceFailure = true;
    }
    if (!observedPersistenceFailure)
    {
        fail("U2 pipeline did not separate device success from export failure");
    }

    const cugeo_proj_usd::PointTileOptions reuseOptions = makeOptions(
        "cugeo-proj-usd-u2-pipeline-reuse.usdc", "PipelineReuse"
    );
    cugeo_proj_usd::PointTileExportTicket reuseTicket = pipeline.submitTile(
        resources->plan,
        resources->prepared,
        resources->workspaces[1],
        makeInput(1),
        reinterpret_cast<std::uintptr_t>(resources->streams[1]),
        reuseOptions,
        resources
    );
    std::weak_ptr<PipelineResources> retainedResources = resources;
    resources.reset();
    const cugeo_proj_usd::PointTileResult reuseResult = reuseTicket.wait();
    requireTimings(reuseResult, "pipeline reuse result");
    if (reuseResult.authoredCount != count || !reuseResult.publicationDurable ||
        !pxr::UsdStage::Open(reuseResult.outputPath))
    {
        fail("U2 pipeline did not safely reuse a slot after failure");
    }
    bool flushReportedFailure = false;
    try
    {
        pipeline.flush();
    }
    catch (const std::invalid_argument&)
    {
        flushReportedFailure = true;
    }
    if (!flushReportedFailure || !retainedResources.expired())
    {
        fail("U2 pipeline did not drain ownership or preserve its background failure");
    }
}

void runLinearExportCase(
    cugeo_proj_usd::PointTileExporter& exporter,
    CUcontext context,
    DeviceStorage& device,
    const std::string& sourceCrs,
    const std::string& targetCrs,
    const std::vector<double>& sourceX,
    const std::vector<double>& sourceY,
    const std::filesystem::path& outputPath,
    const std::string& rootName,
    const std::string& sourceLabel,
    double targetUnitToMetre,
    const std::string& explainNeedle
)
{
    if (sourceX.empty() || sourceX.size() != sourceY.size())
    {
        fail("invalid linear export fixture dimensions");
    }
    const std::size_t count = sourceX.size();
    CuprojHandles handles;
    cugeo_proj_error error{ sizeof(error), 0, {} };
    cugeo_proj_crs_plan_options planOptions{
        sizeof(planOptions),
        sourceCrs.c_str(),
        targetCrs.c_str(),
        2,
        1,
        0,
        0,
        0,
    };
    checkCugeoProj(
        cugeo_proj_plan_create_crs(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error),
        error,
        "cugeo_proj_plan_create_crs(linear USD case)"
    );
    std::vector<double> referenceX(count);
    std::vector<double> referenceY(count);
    std::vector<std::uint8_t> referenceStatus(count);
    cugeo_proj_transform_io hostIo{};
    hostIo.abi_size = sizeof(hostIo);
    hostIo.x = buffer(const_cast<double*>(sourceX.data()), count);
    hostIo.y = buffer(const_cast<double*>(sourceY.data()), count);
    hostIo.out_x = buffer(referenceX.data(), count);
    hostIo.out_y = buffer(referenceY.data(), count);
    hostIo.status = statuses(referenceStatus.data(), count);
    checkCugeoProj(
        cugeo_proj_transform_host(handles.plan, &hostIo, 0, 0, nullptr,  &error),
        error,
        "cugeo_proj_transform_host(linear USD oracle)"
    );
    if (!std::all_of(referenceStatus.begin(), referenceStatus.end(), [](std::uint8_t value) {
            return value == CUGEO_PROJ_ROW_OK;
        }))
    {
        fail("linear USD oracle rejected an all-valid fixture");
    }
    checkCuda(
        cudaMemcpyAsync(
            device.x,
            sourceX.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            device.stream
        ),
        "cudaMemcpyAsync(linear source x)"
    );
    checkCuda(
        cudaMemcpyAsync(
            device.y,
            sourceY.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            device.stream
        ),
        "cudaMemcpyAsync(linear source y)"
    );
    checkCugeoProj(
        cugeo_proj_prepare_cuda(
            handles.plan,
            reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
            handles.prepared.output(),
            &error
        ),
        error,
        "cugeo_proj_prepare_cuda(linear USD case)"
    );
    checkCugeoProj(
        cugeo_proj_workspace_create_for_count(
            handles.prepared, count, 0, 0, nullptr,  handles.workspace.output(), &error
        ),
        error,
        "cugeo_proj_workspace_create_for_count(linear USD case)"
    );

    cugeo_proj_usd::DevicePointTile input;
    input.x = buffer(device.x, count);
    input.y = buffer(device.y, count);
    cugeo_proj_usd::PointTileOptions options;
    options.outputPath = outputPath.string();
    options.defaultPrimName = rootName;
    options.pointPrimName = "Points";
    options.sourceLabel = sourceLabel;
    options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    options.maximumQuantizationErrorMetres = 0.001;
    options.collectTimings = true;
    prepareOutput(outputPath);
    const cugeo_proj_usd::PointTileResult result = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        input,
        reinterpret_cast<std::uintptr_t>(device.stream),
        options
    );
    requireTimings(result, "linear export result");
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(result.outputPath);
    const pxr::UsdPrim root = stage ? stage->GetDefaultPrim() : pxr::UsdPrim();
    const pxr::UsdGeomPoints points(
        stage
            ? stage->GetPrimAtPath(
                  pxr::SdfPath::AbsoluteRootPath()
                      .AppendChild(pxr::TfToken(rootName))
                      .AppendChild(pxr::TfToken("Points"))
              )
            : pxr::UsdPrim()
    );
    pxr::VtVec3fArray localPoints;
    if (!root || !points || !points.GetPointsAttr().Get(&localPoints) ||
        localPoints.size() != count)
    {
        fail("reopened linear USD case is incomplete");
    }
    const pxr::GfVec3d origin = usdex::core::getLocalTransform(root).GetTranslation();
    for (std::size_t index = 0; index < count; ++index)
    {
        const double expectedX = referenceX[index] * targetUnitToMetre;
        const double expectedY = referenceY[index] * targetUnitToMetre;
        if (std::hypot(
                origin[0] + localPoints[index][0] - expectedX,
                origin[1] + localPoints[index][1] - expectedY
            ) > options.maximumQuantizationErrorMetres ||
            origin[2] + localPoints[index][2] != 0.0)
        {
            fail("linear USD reconstruction exceeds its representation contract");
        }
    }
    const pxr::VtValue metadataValue = root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("linear USD case has no canonical metadata");
    }
    const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto xUnit = metadata.find("targetXUnitToMetre");
    const auto yUnit = metadata.find("targetYUnitToMetre");
    const auto explain = metadata.find("planExplain");
    if (xUnit == metadata.end() || !xUnit->second.IsHolding<double>() ||
        xUnit->second.UncheckedGet<double>() != targetUnitToMetre ||
        yUnit == metadata.end() || !yUnit->second.IsHolding<double>() ||
        yUnit->second.UncheckedGet<double>() != targetUnitToMetre ||
        explain == metadata.end() || !explain->second.IsHolding<std::string>() ||
        explain->second.UncheckedGet<std::string>().find(explainNeedle) == std::string::npos)
    {
        fail("linear USD metadata does not preserve target units or operation identity");
    }
}

void runLinearCases(CUcontext context, const char* outputArgument)
{
    const std::vector<double> longitude = { 2.999, 3.0, 3.001, 3.002 };
    const std::vector<double> latitude = { 0.0, 0.001, 0.002, 0.003 };
    const std::size_t count = longitude.size();

    CuprojHandles handles;
    cugeo_proj_error error{ sizeof(error), 0, {} };
    cugeo_proj_plan_options planOptions{
        sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
    };
    checkCugeoProj(
        cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error), error, "cugeo_proj_plan_create"
    );

    std::vector<double> referenceX(count);
    std::vector<double> referenceY(count);
    std::vector<std::uint8_t> referenceStatus(count);
    cugeo_proj_transform_io hostIo{};
    hostIo.abi_size = sizeof(hostIo);
    hostIo.x = buffer(const_cast<double*>(longitude.data()), count);
    hostIo.y = buffer(const_cast<double*>(latitude.data()), count);
    hostIo.out_x = buffer(referenceX.data(), count);
    hostIo.out_y = buffer(referenceY.data(), count);
    hostIo.status = statuses(referenceStatus.data(), count);
    checkCugeoProj(
        cugeo_proj_transform_host(handles.plan, &hostIo, 0, 0, nullptr,  &error), error, "cugeo_proj_transform_host"
    );
    if (!std::all_of(referenceStatus.begin(), referenceStatus.end(), [](std::uint8_t value) {
            return value == CUGEO_PROJ_ROW_OK;
        }))
    {
        fail("host oracle unexpectedly rejected the U1 fixture");
    }

    const auto [minimumX, maximumX] = std::minmax_element(referenceX.begin(), referenceX.end());
    const auto [minimumY, maximumY] = std::minmax_element(referenceY.begin(), referenceY.end());
    const std::array<double, 3> origin = {
        *minimumX + (*maximumX - *minimumX) * 0.5,
        *minimumY + (*maximumY - *minimumY) * 0.5,
        0.0,
    };

    DeviceStorage deviceStorage;
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&deviceStorage.x), count * sizeof(double)),
        "cudaMalloc(x)"
    );
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&deviceStorage.y), count * sizeof(double)),
        "cudaMalloc(y)"
    );
    checkCuda(
        cudaStreamCreateWithFlags(&deviceStorage.stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.x,
            longitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(x)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.y,
            latitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(y)"
    );

    checkCugeoProj(
        cugeo_proj_prepare_cuda(
            handles.plan, reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,  handles.prepared.output(), &error
        ),
        error,
        "cugeo_proj_prepare_cuda"
    );
    checkCugeoProj(
        cugeo_proj_workspace_create(handles.prepared, 0, 0, nullptr,  handles.workspace.output(), &error),
        error,
        "cugeo_proj_workspace_create"
    );

    cugeo_proj_usd::PointTileExporter exporter(
        reinterpret_cast<std::uintptr_t>(context), count
    );
    cugeo_proj_usd::DevicePointTile input;
    input.x = buffer(deviceStorage.x, count);
    input.y = buffer(deviceStorage.y, count);
    cugeo_proj_usd::PointTileOptions options;
    options.outputPath = std::filesystem::absolute(outputArgument).string();
    options.defaultPrimName = "ProjectedTile";
    options.pointPrimName = "SurveyPoints";
    options.sourceLabel = "u1-wgs84-utm31n-fixture";
    options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    options.maximumQuantizationErrorMetres = 0.001;
    options.collectTimings = true;
    options.publicationDurability =
        cugeo_proj_usd::PublicationDurability::dataAndDirectory;
    prepareOutput(options.outputPath);

    const std::filesystem::path outputDirectory =
        std::filesystem::path(options.outputPath).parent_path();

    cugeo_proj_usd::DevicePointTile emptyInput;
    emptyInput.x = buffer(deviceStorage.x, 0);
    emptyInput.y = buffer(deviceStorage.y, 0);
    cugeo_proj_usd::PointTileOptions emptyOptions = options;
    emptyOptions.outputPath = (outputDirectory /
        "cugeo-proj-usd-u1-empty-rejected.usdc").string();
    prepareOutput(emptyOptions.outputPath);
    bool rejectedEmpty = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            emptyInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            emptyOptions
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedEmpty = true;
    }
    if (!rejectedEmpty)
    {
        fail("point tile export accepted an empty input");
    }
    requireNoPointTileArtifacts(emptyOptions.outputPath, "empty-input rejection");

    cugeo_proj_usd::PointTileOptions badExtensionOptions = options;
    badExtensionOptions.outputPath = (outputDirectory /
        "cugeo-proj-usd-u1-invalid-extension.usd").string();
    std::error_code badExtensionCleanupError;
    if (std::filesystem::exists(badExtensionOptions.outputPath) &&
        !std::filesystem::remove(
            badExtensionOptions.outputPath,
            badExtensionCleanupError
        ))
    {
        fail(
            "could not remove prior invalid-extension output: " +
            badExtensionCleanupError.message()
        );
    }
    bool rejectedBadExtension = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            input,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            badExtensionOptions
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedBadExtension = true;
    }
    if (!rejectedBadExtension ||
        std::filesystem::exists(badExtensionOptions.outputPath))
    {
        fail("point tile export accepted a non-USDC output path");
    }

    cugeo_proj_usd::DevicePointTile onePointInput;
    onePointInput.x = buffer(deviceStorage.x, 1);
    onePointInput.y = buffer(deviceStorage.y, 1);
    cugeo_proj_usd::PointTileOptions onePointOptions = options;
    onePointOptions.outputPath = (outputDirectory /
        "cugeo-proj-usd-u1-one-point.usdc").string();
    onePointOptions.defaultPrimName = "OnePointTile";
    onePointOptions.pointPrimName = "SolePoint";
    onePointOptions.sourceLabel = "u1-one-point-boundary-fixture";
    prepareOutput(onePointOptions.outputPath);
    const cugeo_proj_usd::PointTileResult onePointResult = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        onePointInput,
        reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
        onePointOptions
    );
    const pxr::UsdStageRefPtr onePointStage = pxr::UsdStage::Open(
        onePointResult.outputPath
    );
    const pxr::UsdGeomPoints onePointPrim(
        onePointStage
            ? onePointStage->GetPrimAtPath(
                  pxr::SdfPath("/OnePointTile/SolePoint")
              )
            : pxr::UsdPrim()
    );
    pxr::VtVec3fArray onePointLocal;
    const pxr::GfVec3d onePointOrigin = onePointStage
        ? usdex::core::getLocalTransform(
              onePointStage->GetDefaultPrim()
          ).GetTranslation()
        : pxr::GfVec3d();
    if (onePointResult.sourceCount != 1 || onePointResult.authoredCount != 1 ||
        onePointResult.failedCount != 0 || onePointResult.idsAuthored ||
        !onePointPrim ||
        !onePointPrim.GetPointsAttr().Get(&onePointLocal) ||
        onePointLocal.size() != 1)
    {
        fail("one-point export did not persist exactly one point");
    }
    const double onePointReconstructionError = std::hypot(
        onePointOrigin[0] + onePointLocal[0][0] - referenceX[0],
        onePointOrigin[1] + onePointLocal[0][1] - referenceY[0]
    );
    if (onePointLocal[0] != pxr::GfVec3f(0.0f) ||
        onePointReconstructionError > onePointOptions.maximumQuantizationErrorMetres ||
        onePointOrigin[2] != 0.0)
    {
        fail("one-point export exceeded its rebased representation contract");
    }

    cugeo_proj_usd::DevicePointTile wrappedDescriptor = input;
    wrappedDescriptor.x.offset_bytes =
        std::numeric_limits<std::size_t>::max() - (alignof(double) - 1);
    bool rejectedWrappedDescriptor = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            wrappedDescriptor,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            options
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedWrappedDescriptor = true;
    }
    if (!rejectedWrappedDescriptor)
    {
        fail("point tile export accepted a descriptor with a wrapped byte range");
    }

    const cugeo_proj_usd::PointTileResult result = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        input,
        reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
        options
    );
    requireTimings(result, "U1 projected result");
    if (result.sourceCount != count || result.authoredCount != count || result.failedCount != 0 ||
        !result.publicationDurable ||
        result.maximumHorizontalQuantizationErrorMetres > options.maximumQuantizationErrorMetres ||
        result.maximumVerticalQuantizationErrorMetres != 0.0 ||
        std::hypot(
            result.originMetres[0] - origin[0], result.originMetres[1] - origin[1]
        ) > 1e-9 ||
        result.originMetres[2] != origin[2])
    {
        fail("the U1 export result violates the all-valid automatic-origin contract");
    }

    pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(result.outputPath);
    if (!stage)
    {
        fail("the U1 test could not reopen the exported stage");
    }
    const pxr::UsdPrim root = stage->GetDefaultPrim();
    const pxr::UsdGeomPoints points(stage->GetPrimAtPath(
        pxr::SdfPath("/ProjectedTile/SurveyPoints")
    ));
    if (!root || !points)
    {
        fail("the reopened U1 hierarchy is incomplete");
    }
    const pxr::GfVec3d reopenedOrigin =
        usdex::core::getLocalTransform(root).GetTranslation();
    pxr::VtVec3fArray localPoints;
    if (!points.GetPointsAttr().Get(&localPoints) || localPoints.size() != count)
    {
        fail("the reopened U1 point array is missing or has the wrong count");
    }
    for (std::size_t index = 0; index < count; ++index)
    {
        const double reconstructedX = reopenedOrigin[0] + localPoints[index][0];
        const double reconstructedY = reopenedOrigin[1] + localPoints[index][1];
        const double errorMetres = std::hypot(
            reconstructedX - referenceX[index], reconstructedY - referenceY[index]
        );
        if (errorMetres > options.maximumQuantizationErrorMetres)
        {
            fail("reopened USD coordinates exceed the requested representation bound");
        }
    }

    const pxr::VtValue metadataValue =
        root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("the canonical cugeo_proj metadata dictionary is absent");
    }
    const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto explain = metadata.find("planExplain");
    const auto schema = metadata.find("schema");
    const auto crsMode = metadata.find("crsSchemaMode");
    const auto originPolicy = metadata.find("originPolicy");
    const auto xUnit = metadata.find("targetXUnitToMetre");
    const auto yUnit = metadata.find("targetYUnitToMetre");
    const auto storage = metadata.find("hostArrayStorage");
    if (schema == metadata.end() || !schema->second.IsHolding<std::string>() ||
        schema->second.UncheckedGet<std::string>() != "cugeo.proj.usd.metadata.v1" ||
        crsMode == metadata.end() || !crsMode->second.IsHolding<std::string>() ||
        crsMode->second.UncheckedGet<std::string>() != "disabled" ||
        explain == metadata.end() || !explain->second.IsHolding<std::string>() ||
        explain->second.UncheckedGet<std::string>().find("semantic_fingerprint") == std::string::npos ||
        explain->second.UncheckedGet<std::string>().find("EPSG:32631") == std::string::npos ||
        originPolicy == metadata.end() || !originPolicy->second.IsHolding<std::string>() ||
        originPolicy->second.UncheckedGet<std::string>() != "bounds-centre" ||
        xUnit == metadata.end() || !xUnit->second.IsHolding<double>() ||
        xUnit->second.UncheckedGet<double>() != 1.0 ||
        yUnit == metadata.end() || !yUnit->second.IsHolding<double>() ||
        yUnit->second.UncheckedGet<double>() != 1.0 ||
        storage == metadata.end() || !storage->second.IsHolding<std::string>() ||
        storage->second.UncheckedGet<std::string>() != "pinned-foreign-vtarray")
    {
        fail("the canonical metadata does not preserve the prepared operation identity");
    }
    if (stage->GetPrimAtPath(pxr::SdfPath("/CRS")))
    {
        fail("the unbound U1 fallback unexpectedly authored a CRS prim");
    }

    runPipelineCase(
        context,
        longitude,
        latitude,
        std::filesystem::path(options.outputPath).parent_path()
    );

    bool rejectedExisting = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            input,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            options
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedExisting = true;
    }
    if (!rejectedExisting)
    {
        fail("point tile export did not fail closed on an existing output");
    }

    cugeo_proj_usd::PointTileOptions resumeOptions = options;
    resumeOptions.existingAssetPolicy =
        cugeo_proj_usd::ExistingAssetPolicy::verifyAndReuse;
    const cugeo_proj_usd::PointTileResult resumed = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        input,
        reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
        resumeOptions
    );
    if (!resumed.reusedExisting || resumed.outputPath != result.outputPath)
    {
        fail("point tile verified resume did not reuse the exact existing asset");
    }
    cugeo_proj_usd::PointTileOptions replaceOptions = options;
    replaceOptions.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
    const cugeo_proj_usd::PointTileResult replaced = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        input,
        reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
        replaceOptions
    );
    if (replaced.reusedExisting || replaced.outputPath != result.outputPath)
    {
        fail("explicit point tile replacement did not publish a fresh asset");
    }

    runLinearExportCase(
        exporter,
        context,
        deviceStorage,
        "EPSG:32631",
        "EPSG:3857",
        referenceX,
        referenceY,
        std::filesystem::path(options.outputPath).parent_path() /
            "cugeo-proj-usd-u1-composed.usdc",
        "ComposedTile",
        "u1-utm31n-to-web-mercator-composition",
        1.0,
        "composition"
    );
    const std::string internationalFootLcc =
        "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 "
        "+x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs";
    runLinearExportCase(
        exporter,
        context,
        deviceStorage,
        "EPSG:4326",
        internationalFootLcc,
        { -90.0003, -90.0001, -89.9999, -89.9997 },
        { 34.9997, 34.9999, 35.0001, 35.0003 },
        std::filesystem::path(options.outputPath).parent_path() /
            "cugeo-proj-usd-u1-nonmetre.usdc",
        "NonMetreTile",
        "u1-international-foot-lcc",
        0.3048,
        "custom-lcc-1sp-north-international-foot"
    );

    requireNoTemporaryPointAssets(outputDirectory);
    std::cout << "cugeo_proj_usd_version=" << cugeo_proj_usd::version() << '\n'
              << "points=" << result.authoredCount << '\n'
              << "max_horizontal_quantization_error_metres="
              << result.maximumHorizontalQuantizationErrorMetres << '\n'
              << "asset=" << result.outputPath << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    return runDeviceExportTest(
        argc, argv, "expected one output .usdc path", "linear device export", runLinearCases
    );
}
