// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/PointPacking.h"

#include <cugeo/proj/proj.h>
#include <cugeo/proj/transform.hpp>

#include <usdex/core/AssetStructure.h>
#include <usdex/core/Core.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/PointsAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/js/json.h>
#include <pxr/base/js/value.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/vt/array.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/utsname.h>
#endif

namespace
{

constexpr std::array<const char*, 4> kModeNames{
    "ordinary-preprojected",
    "foreign-preprojected",
    "pageable-end-to-end",
    "pinned-end-to-end",
};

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
        fail(
            std::string(operation) + ": " +
            (error.message[0] == '\0' ? "cugeo-proj error without diagnostic" : error.message)
        );
    }
}

std::size_t positiveSize(const char* text, const char* name)
{
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (text[0] == '\0' || end == nullptr || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max())
    {
        fail(std::string(name) + " must be a positive integer");
    }
    return static_cast<std::size_t>(parsed);
}

std::string jsonString(const std::string& value)
{
    std::ostringstream result;
    result << '"';
    for (const unsigned char character : value)
    {
        switch (character)
        {
        case '"': result << "\\\""; break;
        case '\\': result << "\\\\"; break;
        case '\n': result << "\\n"; break;
        case '\r': result << "\\r"; break;
        case '\t': result << "\\t"; break;
        default:
            if (character < 0x20)
            {
                result << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<unsigned int>(character) << std::dec;
            }
            else
            {
                result << static_cast<char>(character);
            }
        }
    }
    result << '"';
    return result.str();
}

cugeo_proj_buffer doubleBuffer(double* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer), 0, data, count * sizeof(double), 0, sizeof(double), count
    };
}

cugeo_proj_status_buffer statusBuffer(std::uint8_t* data, std::size_t count)
{
    return cugeo_proj_status_buffer{
        sizeof(cugeo_proj_status_buffer),
        0,
        data,
        count * sizeof(std::uint8_t),
        0,
        sizeof(std::uint8_t),
        count,
    };
}

template <typename T>
std::string explain(
    const T* object,
    cugeo_proj_error_code (*function)(
        const T*, char*, std::size_t, std::size_t*, cugeo_proj_error*
    ),
    const char* operation
)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(function(object, nullptr, 0, &required, &error), error, operation);
    std::vector<char> text(required);
    checkCugeoProj(
        function(object, text.data(), text.size(), &required, &error), error, operation
    );
    return std::string(text.data());
}

std::uint64_t fnv1aBytes(const void* data, std::size_t size)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0; index < size; ++index)
    {
        hash ^= bytes[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::uint64_t fnv1aFile(const std::filesystem::path& path)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
    {
        fail("could not hash benchmark output");
    }
    std::array<unsigned char, 64 * 1024> buffer{};
    while (stream)
    {
        stream.read(
            reinterpret_cast<char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size())
        );
        for (std::streamsize index = 0; index < stream.gcount(); ++index)
        {
            hash ^= buffer[static_cast<std::size_t>(index)];
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

std::string hexadecimal(std::uint64_t value)
{
    std::ostringstream result;
    result << std::hex << std::setw(16) << std::setfill('0') << value;
    return result.str();
}

double elapsedMilliseconds(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
}

double eventMilliseconds(cudaEvent_t start, cudaEvent_t end)
{
    float value = 0.0f;
    checkCuda(cudaEventElapsedTime(&value, start, end), "cudaEventElapsedTime");
    return static_cast<double>(value);
}

struct LocalCoordinates
{
    pxr::GfVec3d origin;
    std::vector<pxr::GfVec3f> points;
};

LocalCoordinates makeLocal(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<std::uint8_t>& statuses
)
{
    if (x.empty() || x.size() != y.size() || x.size() != statuses.size())
    {
        fail("projected host buffers have inconsistent sizes");
    }
    double minimumX = std::numeric_limits<double>::infinity();
    double minimumY = std::numeric_limits<double>::infinity();
    double maximumX = -std::numeric_limits<double>::infinity();
    double maximumY = -std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < x.size(); ++index)
    {
        if (statuses[index] != CUGEO_PROJ_ROW_OK || !std::isfinite(x[index]) ||
            !std::isfinite(y[index]))
        {
            fail("baseline corpus produced an unsuccessful projection row");
        }
        minimumX = std::min(minimumX, x[index]);
        minimumY = std::min(minimumY, y[index]);
        maximumX = std::max(maximumX, x[index]);
        maximumY = std::max(maximumY, y[index]);
    }
    LocalCoordinates result;
    result.origin = pxr::GfVec3d(
        minimumX + (maximumX - minimumX) * 0.5,
        minimumY + (maximumY - minimumY) * 0.5,
        0.0
    );
    result.points.resize(x.size());
    for (std::size_t index = 0; index < x.size(); ++index)
    {
        result.points[index] = pxr::GfVec3f(
            static_cast<float>(x[index] - result.origin[0]),
            static_cast<float>(y[index] - result.origin[1]),
            0.0f
        );
    }
    return result;
}

struct PinnedPointBlock
{
    explicit PinnedPointBlock(std::size_t count)
    {
        checkCuda(
            cudaHostAlloc(
                reinterpret_cast<void**>(&data),
                count * sizeof(pxr::GfVec3f),
                cudaHostAllocPortable
            ),
            "cudaHostAlloc(point strategy points)"
        );
    }

    ~PinnedPointBlock()
    {
        cudaFreeHost(data);
    }

    pxr::GfVec3f* data = nullptr;
    std::atomic<bool> leased{ false };
};

class PinnedPointSource final : public pxr::Vt_ArrayForeignDataSource
{
public:
    explicit PinnedPointSource(std::shared_ptr<PinnedPointBlock> block)
        : pxr::Vt_ArrayForeignDataSource(&detached), block(std::move(block))
    {
        if (this->block->leased.exchange(true, std::memory_order_acq_rel))
        {
            fail("pinned point block already has a foreign-array lease");
        }
    }

private:
    static void detached(pxr::Vt_ArrayForeignDataSource* source)
    {
        auto* self = static_cast<PinnedPointSource*>(source);
        self->block->leased.store(false, std::memory_order_release);
        delete self;
    }

    std::shared_ptr<PinnedPointBlock> block;
};

struct Measurement
{
    double wallMilliseconds = 0.0;
    double projectionMilliseconds = 0.0;
    double transferMilliseconds = 0.0;
    double representationMilliseconds = 0.0;
    double vtArrayConstructionMilliseconds = 0.0;
    double usdAuthoringMilliseconds = 0.0;
    double usdcSaveMilliseconds = 0.0;
    double reopenMilliseconds = 0.0;
    std::uintmax_t outputBytes = 0;
    std::uint64_t outputHash = 0;
};

struct Resources
{
    CUcontext context = nullptr;
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    cugeo::proj::detail::workspace_handle workspace;
    cudaStream_t stream = nullptr;
    cudaEvent_t projectionStart = nullptr;
    cudaEvent_t projectionEnd = nullptr;
    cudaEvent_t representationStart = nullptr;
    cudaEvent_t representationEnd = nullptr;
    cudaEvent_t transferEnd = nullptr;
    double* inputX = nullptr;
    double* inputY = nullptr;
    double* projectedX = nullptr;
    double* projectedY = nullptr;
    std::uint8_t* statuses = nullptr;
    std::uint32_t* validFlags = nullptr;
    cugeo_proj_usd::detail::PackSummary* deviceSummary = nullptr;
    double* deviceOrigin = nullptr;
    float* devicePackedPoints = nullptr;
    cugeo_proj_usd::detail::PackSummary* hostSummary = nullptr;
    double* hostOrigin = nullptr;
    std::shared_ptr<PinnedPointBlock> pinnedPoints;
    std::vector<double> pageableX;
    std::vector<double> pageableY;
    std::vector<std::uint8_t> pageableStatuses;

    explicit Resources(std::size_t rows)
        : pinnedPoints(std::make_shared<PinnedPointBlock>(rows)),
          pageableX(rows),
          pageableY(rows),
          pageableStatuses(rows)
    {
    }

    ~Resources()
    {
        CUcontext current = nullptr;
        bool pushed = false;
        if (context != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
        {
            pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
        }
        cudaEventDestroy(transferEnd);
        cudaEventDestroy(representationEnd);
        cudaEventDestroy(representationStart);
        cudaEventDestroy(projectionEnd);
        cudaEventDestroy(projectionStart);
        cudaStreamDestroy(stream);
        cudaFreeHost(hostOrigin);
        cudaFreeHost(hostSummary);
        cudaFree(devicePackedPoints);
        cudaFree(deviceOrigin);
        cudaFree(deviceSummary);
        cudaFree(validFlags);
        cudaFree(statuses);
        cudaFree(projectedY);
        cudaFree(projectedX);
        cudaFree(inputY);
        cudaFree(inputX);
        if (pushed)
        {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }
};

void enqueueProjection(Resources& resources, std::size_t rows, Measurement* measurement)
{
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = doubleBuffer(resources.inputX, rows);
    io.y = doubleBuffer(resources.inputY, rows);
    io.out_x = doubleBuffer(resources.projectedX, rows);
    io.out_y = doubleBuffer(resources.projectedY, rows);
    io.status = statusBuffer(resources.statuses, rows);
    checkCuda(
        cudaEventRecord(resources.projectionStart, resources.stream),
        "cudaEventRecord(projection start)"
    );
    cugeo_proj_error error{ sizeof(error), 0, {} };
    cugeo_proj_execution* execution = nullptr;
    checkCugeoProj(
        cugeo_proj_enqueue(
            resources.prepared,
            resources.workspace,
            &io,
            reinterpret_cast<std::uintptr_t>(resources.stream),
            &execution,
            &error
        ),
        error,
        "cugeo_proj_enqueue(point strategy)"
    );
    auto executionOwner = cugeo::proj::borrowed_execution::adopt(execution);
    checkCuda(
        cudaEventRecord(resources.projectionEnd, resources.stream),
        "cudaEventRecord(projection end)"
    );
    executionOwner.wait();
    if (measurement != nullptr)
    {
        checkCuda(
            cudaEventSynchronize(resources.projectionEnd),
            "cudaEventSynchronize(projection end)"
        );
        measurement->projectionMilliseconds = eventMilliseconds(
            resources.projectionStart, resources.projectionEnd
        );
    }
}

Measurement authorPoints(
    const std::filesystem::path& path,
    const pxr::GfVec3d& origin,
    const std::vector<pxr::GfVec3f>* ownedPoints,
    const std::shared_ptr<PinnedPointBlock>& pinnedPoints,
    std::size_t count,
    Measurement measurement
)
{
    const auto wallStart = std::chrono::steady_clock::now();
    std::error_code removeError;
    (void)std::filesystem::remove(path, removeError);
    if (removeError)
    {
        fail("could not replace point-strategy benchmark output: " + removeError.message());
    }
    const auto arrayStart = std::chrono::steady_clock::now();
    pxr::VtVec3fArray points;
    if (ownedPoints != nullptr)
    {
        points.resize(count);
        std::copy_n(ownedPoints->data(), count, points.data());
    }
    else
    {
        auto* source = new PinnedPointSource(pinnedPoints);
        points = pxr::VtVec3fArray(source, pinnedPoints->data, count);
    }
    measurement.vtArrayConstructionMilliseconds = elapsedMilliseconds(arrayStart);

    pxr::TfErrorMark errorMark;
    const auto authoringStart = std::chrono::steady_clock::now();
    constexpr const char* authoringMetadata =
        "cugeo-proj-usd point strategy benchmark; identical minimal point payload";
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        "World",
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        authoringMetadata
    );
    if (!stage)
    {
        fail("Exchange failed to create point-strategy stage");
    }
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, pxr::SdfPath("/World"));
    pxr::GfMatrix4d transform(1.0);
    transform.SetTranslate(origin);
    if (!root || !usdex::core::setLocalTransform(root, transform))
    {
        fail("Exchange failed to author point-strategy origin");
    }
    usdex::core::NameCache names;
    const pxr::TfToken pointName = names.getPrimName(root.GetPrim(), "Points");
    const pxr::UsdGeomPoints pointCloud = usdex::core::definePointCloud(
        root.GetPrim(), pointName.GetString(), points
    );
    if (!pointCloud || !usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        fail("Exchange failed to author point-strategy point cloud");
    }
    measurement.usdAuthoringMilliseconds = elapsedMilliseconds(authoringStart);
    const auto saveStart = std::chrono::steady_clock::now();
    usdex::core::saveStage(
        stage,
        authoringMetadata,
        "cugeo-proj point strategy benchmark output"
    );
    measurement.usdcSaveMilliseconds = elapsedMilliseconds(saveStart);
    if (!errorMark.IsClean())
    {
        fail("OpenUSD reported an error during point-strategy authoring");
    }
    stage.Reset();
    points = pxr::VtVec3fArray();
    if (pinnedPoints && pinnedPoints->leased.load(std::memory_order_acquire))
    {
        fail("OpenUSD retained the pinned point array after stage release");
    }
    const auto reopenStart = std::chrono::steady_clock::now();
    stage = pxr::UsdStage::Open(path.string());
    if (!stage)
    {
        fail("point-strategy output could not be reopened");
    }
    measurement.reopenMilliseconds = elapsedMilliseconds(reopenStart);
    measurement.wallMilliseconds = elapsedMilliseconds(wallStart);
    measurement.outputBytes = std::filesystem::file_size(path);
    measurement.outputHash = fnv1aFile(path);
    return measurement;
}

Measurement runOrdinaryPreprojected(
    Resources&,
    const LocalCoordinates& reference,
    const std::filesystem::path& output
)
{
    return authorPoints(
        output, reference.origin, &reference.points, nullptr, reference.points.size(), {}
    );
}

Measurement runForeignPreprojected(
    Resources& resources,
    const LocalCoordinates& reference,
    const std::filesystem::path& output
)
{
    return authorPoints(
        output,
        reference.origin,
        nullptr,
        resources.pinnedPoints,
        reference.points.size(),
        {}
    );
}

Measurement runPageableEndToEnd(
    Resources& resources,
    const LocalCoordinates&,
    const std::filesystem::path& output
)
{
    Measurement measurement;
    const auto wallStart = std::chrono::steady_clock::now();
    const std::size_t rows = resources.pageableX.size();
    enqueueProjection(resources, rows, &measurement);
    const auto transferStart = std::chrono::steady_clock::now();
    checkCuda(
        cudaMemcpyAsync(
            resources.pageableX.data(),
            resources.projectedX,
            rows * sizeof(double),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(pageable projected x)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.pageableY.data(),
            resources.projectedY,
            rows * sizeof(double),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(pageable projected y)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.pageableStatuses.data(),
            resources.statuses,
            rows * sizeof(std::uint8_t),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(pageable statuses)"
    );
    checkCuda(cudaStreamSynchronize(resources.stream), "cudaStreamSynchronize(pageable copy)");
    measurement.transferMilliseconds = elapsedMilliseconds(transferStart);
    const auto representationStart = std::chrono::steady_clock::now();
    const LocalCoordinates local = makeLocal(
        resources.pageableX, resources.pageableY, resources.pageableStatuses
    );
    measurement.representationMilliseconds = elapsedMilliseconds(representationStart);
    measurement = authorPoints(
        output, local.origin, &local.points, nullptr, rows, measurement
    );
    measurement.wallMilliseconds = elapsedMilliseconds(wallStart);
    return measurement;
}

Measurement runPinnedEndToEnd(
    Resources& resources,
    const LocalCoordinates&,
    const std::filesystem::path& output
)
{
    Measurement measurement;
    const auto wallStart = std::chrono::steady_clock::now();
    const std::size_t rows = resources.pageableX.size();
    enqueueProjection(resources, rows, &measurement);
    resources.hostSummary->failedRows = 0;
    resources.hostSummary->successfulRows = 0;
    resources.hostSummary->representationFailures = 0;
    resources.hostSummary->worldMin[0] = std::numeric_limits<double>::infinity();
    resources.hostSummary->worldMin[1] = std::numeric_limits<double>::infinity();
    resources.hostSummary->worldMin[2] = std::numeric_limits<double>::infinity();
    resources.hostSummary->worldMax[0] = -std::numeric_limits<double>::infinity();
    resources.hostSummary->worldMax[1] = -std::numeric_limits<double>::infinity();
    resources.hostSummary->worldMax[2] = -std::numeric_limits<double>::infinity();
    resources.hostSummary->maximumHorizontalError = 0.0;
    resources.hostSummary->maximumVerticalError = 0.0;
    checkCuda(
        cudaEventRecord(resources.representationStart, resources.stream),
        "cudaEventRecord(representation start)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.deviceSummary,
            resources.hostSummary,
            sizeof(*resources.hostSummary),
            cudaMemcpyHostToDevice,
            resources.stream
        ),
        "cudaMemcpyAsync(strategy summary host-to-device)"
    );
    checkCuda(
        cugeo_proj_usd::detail::launchBounds(
            resources.projectedX,
            resources.projectedY,
            resources.statuses,
            nullptr,
            false,
            1.0,
            1.0,
            resources.validFlags,
            resources.deviceSummary,
            rows,
            resources.stream
        ),
        "launchBounds(point strategy)"
    );
    checkCuda(
        cugeo_proj_usd::detail::launchBoundsCentreOrigin(
            resources.deviceSummary, resources.deviceOrigin, resources.stream
        ),
        "launchBoundsCentreOrigin(point strategy)"
    );
    cugeo_proj_usd::detail::PackLocalFrame frame{};
    frame.localAxisWorldRows[0] = 1.0;
    frame.localAxisWorldRows[4] = 1.0;
    frame.localAxisWorldRows[8] = 1.0;
    checkCuda(
        cugeo_proj_usd::detail::launchPack(
            resources.projectedX,
            resources.projectedY,
            nullptr,
            false,
            1.0,
            1.0,
            resources.deviceOrigin,
            frame,
            resources.validFlags,
            nullptr,
            false,
            nullptr,
            resources.devicePackedPoints,
            nullptr,
            resources.deviceSummary,
            rows,
            resources.stream
        ),
        "launchPack(point strategy)"
    );
    checkCuda(
        cudaEventRecord(resources.representationEnd, resources.stream),
        "cudaEventRecord(representation end)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.pinnedPoints->data,
            resources.devicePackedPoints,
            rows * sizeof(pxr::GfVec3f),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(strategy packed points)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.hostSummary,
            resources.deviceSummary,
            sizeof(*resources.hostSummary),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(strategy summary device-to-host)"
    );
    checkCuda(
        cudaMemcpyAsync(
            resources.hostOrigin,
            resources.deviceOrigin,
            3 * sizeof(double),
            cudaMemcpyDeviceToHost,
            resources.stream
        ),
        "cudaMemcpyAsync(strategy origin device-to-host)"
    );
    checkCuda(
        cudaEventRecord(resources.transferEnd, resources.stream),
        "cudaEventRecord(transfer end)"
    );
    checkCuda(cudaEventSynchronize(resources.transferEnd), "cudaEventSynchronize(transfer end)");
    measurement.representationMilliseconds = eventMilliseconds(
        resources.representationStart, resources.representationEnd
    );
    measurement.transferMilliseconds = eventMilliseconds(
        resources.representationEnd, resources.transferEnd
    );
    if (resources.hostSummary->failedRows != 0 ||
        resources.hostSummary->successfulRows != rows ||
        resources.hostSummary->representationFailures != 0)
    {
        fail("pinned strategy violated the all-valid representation contract");
    }
    const pxr::GfVec3d origin(
        resources.hostOrigin[0], resources.hostOrigin[1], resources.hostOrigin[2]
    );
    measurement = authorPoints(
        output, origin, nullptr, resources.pinnedPoints, rows, measurement
    );
    measurement.wallMilliseconds = elapsedMilliseconds(wallStart);
    return measurement;
}

using Runner = Measurement (*)(
    Resources&, const LocalCoordinates&, const std::filesystem::path&
);

constexpr std::array<Runner, 4> kRunners{
    &runOrdinaryPreprojected,
    &runForeignPreprojected,
    &runPageableEndToEnd,
    &runPinnedEndToEnd,
};

std::filesystem::path outputFor(
    const std::filesystem::path& root, std::size_t mode
)
{
    return root / kModeNames[mode] / "points.usdc";
}

void requireEquivalent(
    const std::filesystem::path& root,
    const std::array<Measurement, 4>& measurements
)
{
    const std::uintmax_t expectedBytes = measurements[0].outputBytes;
    const std::uint64_t expectedHash = measurements[0].outputHash;
    if (expectedBytes == 0)
    {
        fail("point-strategy benchmark produced an empty output");
    }
    for (std::size_t mode = 1; mode < kModeNames.size(); ++mode)
    {
        if (measurements[mode].outputBytes != expectedBytes ||
            measurements[mode].outputHash != expectedHash)
        {
            fail("point-strategy modes did not produce byte-identical USDC");
        }
        std::ifstream expected(outputFor(root, 0), std::ios::binary);
        std::ifstream observed(outputFor(root, mode), std::ios::binary);
        if (!std::equal(
                std::istreambuf_iterator<char>(expected),
                std::istreambuf_iterator<char>(),
                std::istreambuf_iterator<char>(observed)
            ))
        {
            fail("point-strategy hash collision or byte mismatch");
        }
    }
}

void writeMeasurement(std::ostream& output, const Measurement& value)
{
    output << std::setprecision(17)
           << "{\"wall_ms\":" << value.wallMilliseconds
           << ",\"projection_ms\":" << value.projectionMilliseconds
           << ",\"transfer_ms\":" << value.transferMilliseconds
           << ",\"representation_ms\":" << value.representationMilliseconds
           << ",\"vt_array_construction_ms\":" << value.vtArrayConstructionMilliseconds
           << ",\"usd_authoring_ms\":" << value.usdAuthoringMilliseconds
           << ",\"usdc_save_ms\":" << value.usdcSaveMilliseconds
           << ",\"reopen_ms\":" << value.reopenMilliseconds
           << ",\"output_bytes\":" << value.outputBytes
           << ",\"output_fnv1a64\":" << jsonString(hexadecimal(value.outputHash))
           << '}';
}

double percentile(std::vector<double> values, double probability)
{
    std::sort(values.begin(), values.end());
    const std::size_t index = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::ceil(probability * values.size())) - 1
    );
    return values[index];
}

void emitSummary(
    const char* schema,
    const std::array<std::vector<double>, 4>& walls,
    std::size_t rows,
    std::uintmax_t outputBytes,
    std::uint64_t outputHash
)
{
    std::cout << "{\"schema\":" << jsonString(schema)
              << ",\"kind\":\"summary\",\"modes\":{";
    for (std::size_t mode = 0; mode < kModeNames.size(); ++mode)
    {
        if (mode != 0)
        {
            std::cout << ',';
        }
        const double median = percentile(walls[mode], 0.5);
        const double p975 = percentile(walls[mode], 0.975);
        std::cout << jsonString(kModeNames[mode]) << ":{\"median_ms\":"
                  << std::setprecision(17) << median << ",\"p97_5_ms\":" << p975
                  << ",\"median_points_per_second\":"
                  << static_cast<double>(rows) * 1000.0 / median << '}';
    }
    const double ordinaryMedian = percentile(walls[0], 0.5);
    const double foreignMedian = percentile(walls[1], 0.5);
    const double pageableMedian = percentile(walls[2], 0.5);
    const double pinnedMedian = percentile(walls[3], 0.5);
    const double ordinaryP975 = percentile(walls[0], 0.975);
    const double foreignP975 = percentile(walls[1], 0.975);
    const double pageableP975 = percentile(walls[2], 0.975);
    const double pinnedP975 = percentile(walls[3], 0.975);
    std::cout << "},\"median_ratio_foreign_over_ordinary\":"
              << foreignMedian / ordinaryMedian
              << ",\"p97_5_ratio_foreign_over_ordinary\":"
              << foreignP975 / ordinaryP975
              << ",\"median_ratio_pinned_over_pageable\":"
              << pinnedMedian / pageableMedian
              << ",\"p97_5_ratio_pinned_over_pageable\":"
              << pinnedP975 / pageableP975
              << ",\"output_bytes\":" << outputBytes
              << ",\"output_fnv1a64\":" << jsonString(hexadecimal(outputHash))
              << "}\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: " << argv[0]
                  << " OUTPUT_ROOT ROWS WARMUPS SAMPLES\n";
        return 2;
    }
    try
    {
        const std::filesystem::path outputRoot = std::filesystem::absolute(argv[1]);
        const std::size_t rows = positiveSize(argv[2], "ROWS");
        const std::size_t warmups = positiveSize(argv[3], "WARMUPS");
        const std::size_t samples = positiveSize(argv[4], "SAMPLES");
        const char* schema = "cugeo.proj.usd.point-strategy-benchmark.v1";
        if (rows > std::numeric_limits<std::uint32_t>::max())
        {
            fail("ROWS exceeds the adapter's uint32 capacity");
        }
        for (const char* mode : kModeNames)
        {
            std::filesystem::create_directories(outputRoot / mode);
        }
        const auto unavailable = [schema](const char* reason) {
            std::cout << "{\"schema\":" << jsonString(schema)
                      << ",\"kind\":\"unavailable\",\"reason\":"
                      << jsonString(reason) << "}\n";
            return 77;
        };
        if (cuInit(0) != CUDA_SUCCESS)
        {
            return unavailable("CUDA driver initialization failed");
        }
        int deviceCount = 0;
        if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0)
        {
            return unavailable("no CUDA device");
        }
        CUdevice device = 0;
        CUcontext context = nullptr;
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS)
        {
            return unavailable("CUDA primary context unavailable");
        }
        if (cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS)
        {
            return unavailable("CUDA primary context unavailable");
        }
        if (cuCtxSetCurrent(context) != CUDA_SUCCESS)
        {
            cuDevicePrimaryCtxRelease(device);
            return unavailable("CUDA primary context unavailable");
        }

        int exitCode = 1;
        try
        {
            Resources resources(rows);
            resources.context = context;
            cugeo_proj_error error{ sizeof(error), 0, {} };
            cugeo_proj_plan_options options{
                sizeof(options), 4326, 32631, 2, 1, 0, 0, 0
            };
            checkCugeoProj(
                cugeo_proj_plan_create(&options, 0, 0, nullptr,  resources.plan.output(), &error),
                error,
                "cugeo_proj_plan_create(point strategy)"
            );
            checkCugeoProj(
                cugeo_proj_prepare_cuda(
                    resources.plan,
                    reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
                    resources.prepared.output(),
                    &error
                ),
                error,
                "cugeo_proj_prepare_cuda(point strategy)"
            );
            checkCugeoProj(
                cugeo_proj_workspace_create_for_count(
                    resources.prepared, rows, 0, 0, nullptr,  resources.workspace.output(), &error
                ),
                error,
                "cugeo_proj_workspace_create_for_count(point strategy)"
            );
            checkCuda(
                cudaStreamCreateWithFlags(&resources.stream, cudaStreamNonBlocking),
                "cudaStreamCreateWithFlags(point strategy)"
            );
            checkCuda(cudaEventCreate(&resources.projectionStart), "cudaEventCreate");
            checkCuda(cudaEventCreate(&resources.projectionEnd), "cudaEventCreate");
            checkCuda(cudaEventCreate(&resources.representationStart), "cudaEventCreate");
            checkCuda(cudaEventCreate(&resources.representationEnd), "cudaEventCreate");
            checkCuda(cudaEventCreate(&resources.transferEnd), "cudaEventCreate");
            checkCuda(
                cudaMalloc(reinterpret_cast<void**>(&resources.inputX), rows * sizeof(double)),
                "cudaMalloc(input x)"
            );
            checkCuda(
                cudaMalloc(reinterpret_cast<void**>(&resources.inputY), rows * sizeof(double)),
                "cudaMalloc(input y)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.projectedX), rows * sizeof(double)
                ),
                "cudaMalloc(projected x)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.projectedY), rows * sizeof(double)
                ),
                "cudaMalloc(projected y)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.statuses),
                    rows * sizeof(std::uint8_t)
                ),
                "cudaMalloc(statuses)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.validFlags),
                    rows * sizeof(std::uint32_t)
                ),
                "cudaMalloc(valid flags)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.deviceSummary),
                    sizeof(*resources.deviceSummary)
                ),
                "cudaMalloc(summary)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.deviceOrigin), 3 * sizeof(double)
                ),
                "cudaMalloc(origin)"
            );
            checkCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&resources.devicePackedPoints),
                    rows * sizeof(pxr::GfVec3f)
                ),
                "cudaMalloc(packed points)"
            );
            checkCuda(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&resources.hostSummary),
                    sizeof(*resources.hostSummary),
                    cudaHostAllocPortable
                ),
                "cudaHostAlloc(summary)"
            );
            checkCuda(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&resources.hostOrigin),
                    3 * sizeof(double),
                    cudaHostAllocPortable
                ),
                "cudaHostAlloc(origin)"
            );

            std::vector<double> longitude(rows);
            std::vector<double> latitude(rows);
            for (std::size_t index = 0; index < rows; ++index)
            {
                const std::size_t column = index % 4096;
                const std::size_t row = (index / 4096) % 4096;
                longitude[index] = 2.95 + static_cast<double>(column) * 0.00002;
                latitude[index] = 48.80 + static_cast<double>(row) * 0.00002;
            }
            checkCuda(
                cudaMemcpyAsync(
                    resources.inputX,
                    longitude.data(),
                    rows * sizeof(double),
                    cudaMemcpyHostToDevice,
                    resources.stream
                ),
                "cudaMemcpyAsync(input x)"
            );
            checkCuda(
                cudaMemcpyAsync(
                    resources.inputY,
                    latitude.data(),
                    rows * sizeof(double),
                    cudaMemcpyHostToDevice,
                    resources.stream
                ),
                "cudaMemcpyAsync(input y)"
            );
            checkCuda(cudaStreamSynchronize(resources.stream), "cudaStreamSynchronize(input)");

            enqueueProjection(resources, rows, nullptr);
            checkCuda(
                cudaMemcpy(
                    resources.pageableX.data(),
                    resources.projectedX,
                    rows * sizeof(double),
                    cudaMemcpyDeviceToHost
                ),
                "cudaMemcpy(reference x)"
            );
            checkCuda(
                cudaMemcpy(
                    resources.pageableY.data(),
                    resources.projectedY,
                    rows * sizeof(double),
                    cudaMemcpyDeviceToHost
                ),
                "cudaMemcpy(reference y)"
            );
            checkCuda(
                cudaMemcpy(
                    resources.pageableStatuses.data(),
                    resources.statuses,
                    rows * sizeof(std::uint8_t),
                    cudaMemcpyDeviceToHost
                ),
                "cudaMemcpy(reference statuses)"
            );
            const LocalCoordinates reference = makeLocal(
                resources.pageableX, resources.pageableY, resources.pageableStatuses
            );
            std::copy(
                reference.points.begin(),
                reference.points.end(),
                resources.pinnedPoints->data
            );
            const std::string planExplain = explain(
                resources.plan.get(), cugeo_proj_plan_explain, "cugeo_proj_plan_explain(point strategy)"
            );
            const std::string preparedExplain = explain(
                resources.prepared.get(),
                cugeo_proj_prepared_explain,
                "cugeo_proj_prepared_explain(point strategy)"
            );
            const bool releaseSamplingFloorMet =
                warmups >= 20 && samples >= 102 && samples % 2 == 0;
            const bool manifestMatchesArchitectures =
                CUGEO_PROJ_USD_ADAPTER_MANIFEST_MATCHES_ARCHITECTURES != 0;
            const char* powerClockEnvironment = std::getenv(
                "CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS"
            );
            const std::string powerClockControls =
                powerClockEnvironment == nullptr || powerClockEnvironment[0] == '\0'
                ? "unrecorded"
                : powerClockEnvironment;
            if (!releaseSamplingFloorMet)
            {
                fail("formal point-strategy benchmark requires 20 warmups and 102 even samples");
            }
            if (!manifestMatchesArchitectures)
            {
                fail("formal point-strategy benchmark architecture set differs from manifest");
            }
            if (powerClockControls == "unrecorded")
            {
                fail("formal point-strategy benchmark requires recorded power/clock controls");
            }
#if defined(__linux__)
            utsname host{};
            const std::string hostIdentity = uname(&host) == 0
                ? std::string(host.nodename) + " " + host.sysname + " " + host.release +
                    " " + host.machine
                : "unavailable";
#else
            const std::string hostIdentity = "unavailable";
#endif
            cudaDeviceProp properties{};
            checkCuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
            int driverVersion = 0;
            int runtimeVersion = 0;
            checkCuda(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion");
            checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");
            const std::uint64_t corpusHash = fnv1aBytes(
                longitude.data(), longitude.size() * sizeof(double)
            ) ^ fnv1aBytes(latitude.data(), latitude.size() * sizeof(double));
            std::cout << "{\"schema\":" << jsonString(schema)
                      << ",\"kind\":\"identity\""
                      << ",\"cugeo_proj_version\":" << jsonString(cugeo_proj_version())
                      << ",\"usd_exchange_version\":" << jsonString(usdex::core::version())
                      << ",\"openusd_pxr_version\":" << PXR_VERSION
                      << ",\"benchmark_source_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_POINT_STRATEGY_BENCHMARK_SOURCE_SHA256)
                      << ",\"benchmark_schema_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_POINT_STRATEGY_BENCHMARK_SCHEMA_SHA256)
                      << ",\"adapter_cuda_manifest_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256)
                      << ",\"adapter_cuda_source_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_SOURCE_SHA256)
                      << ",\"adapter_cuda_header_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_HEADER_SHA256)
                      << ",\"adapter_cuda_architectures\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_ARCHITECTURES)
                      << ",\"adapter_manifest_matches_architectures\":"
                      << (manifestMatchesArchitectures ? "true" : "false")
                      << ",\"plan_explain\":" << jsonString(planExplain)
                      << ",\"prepared_explain\":" << jsonString(preparedExplain)
                      << ",\"gpu\":" << jsonString(properties.name)
                      << ",\"compute_capability\":"
                      << jsonString(
                             std::to_string(properties.major) + "." +
                             std::to_string(properties.minor)
                         )
                      << ",\"driver_version\":" << driverVersion
                      << ",\"runtime_version\":" << runtimeVersion
                      << ",\"cuda_toolkit_macro\":" << CUDART_VERSION
                      << ",\"host_compiler\":" << jsonString(__VERSION__)
                      << ",\"host\":" << jsonString(hostIdentity)
                      << ",\"power_clock_controls\":"
                      << jsonString(powerClockControls)
                      << ",\"rows\":" << rows
                      << ",\"warmups\":" << warmups
                      << ",\"samples_per_mode\":" << samples
                      << ",\"release_sampling_floor_met\":"
                      << (releaseSamplingFloorMet ? "true" : "false")
                      << ",\"source_crs\":\"EPSG:4326\""
                         ",\"target_crs\":\"EPSG:32631\""
                         ",\"dtype\":\"float64-soa-input/float32-aos-usd\""
                         ",\"validity\":\"all-valid\""
                      << ",\"rotation\":\"four-mode-cyclic-v1\""
                         ",\"corpus\":\"deterministic-zone31-grid-v1\""
                         ",\"corpus_digest_algorithm\":\"xor-fnv1a64-double-soa\""
                         ",\"corpus_fnv1a64\":"
                      << jsonString(hexadecimal(corpusHash))
                      << ",\"preparation_included\":false"
                         ",\"timed_boundary\":\"device-resident-or-preprojected-through-reopen\""
                         ",\"stream_count\":1"
                         ",\"output_materialization_included\":true"
                         ",\"output_encoding\":\"usdc\""
                         ",\"modes\":["
                      << jsonString(kModeNames[0]) << ',' << jsonString(kModeNames[1])
                      << ',' << jsonString(kModeNames[2]) << ','
                      << jsonString(kModeNames[3]) << "]}\n";

            for (std::size_t warmup = 0; warmup < warmups; ++warmup)
            {
                std::array<Measurement, 4> round{};
                for (std::size_t position = 0; position < kModeNames.size(); ++position)
                {
                    const std::size_t mode = (warmup + position) % kModeNames.size();
                    round[mode] = kRunners[mode](
                        resources, reference, outputFor(outputRoot, mode)
                    );
                }
                requireEquivalent(outputRoot, round);
            }

            std::array<std::vector<double>, 4> walls;
            for (auto& values : walls)
            {
                values.reserve(samples);
            }
            std::uintmax_t outputBytes = 0;
            std::uint64_t outputHash = 0;
            for (std::size_t sample = 0; sample < samples; ++sample)
            {
                std::array<Measurement, 4> round{};
                std::array<std::size_t, 4> order{};
                for (std::size_t position = 0; position < kModeNames.size(); ++position)
                {
                    const std::size_t mode = (sample + position) % kModeNames.size();
                    order[position] = mode;
                    round[mode] = kRunners[mode](
                        resources, reference, outputFor(outputRoot, mode)
                    );
                }
                requireEquivalent(outputRoot, round);
                if (outputBytes != 0 &&
                    (round[0].outputBytes != outputBytes || round[0].outputHash != outputHash))
                {
                    fail("point-strategy output changed between samples");
                }
                outputBytes = round[0].outputBytes;
                outputHash = round[0].outputHash;
                std::cout << "{\"schema\":" << jsonString(schema)
                          << ",\"kind\":\"sample\",\"index\":" << sample
                          << ",\"order\":[";
                for (std::size_t position = 0; position < order.size(); ++position)
                {
                    if (position != 0)
                    {
                        std::cout << ',';
                    }
                    std::cout << jsonString(kModeNames[order[position]]);
                }
                std::cout << "],\"measurements\":{";
                for (std::size_t mode = 0; mode < kModeNames.size(); ++mode)
                {
                    if (mode != 0)
                    {
                        std::cout << ',';
                    }
                    std::cout << jsonString(kModeNames[mode]) << ':';
                    writeMeasurement(std::cout, round[mode]);
                    walls[mode].push_back(round[mode].wallMilliseconds);
                }
                std::cout << "},\"outputs_byte_identical\":true}\n";
            }
            emitSummary(schema, walls, rows, outputBytes, outputHash);
            exitCode = 0;
        }
        catch (...)
        {
            cuCtxSetCurrent(nullptr);
            cuDevicePrimaryCtxRelease(device);
            throw;
        }
        cuCtxSetCurrent(nullptr);
        cuDevicePrimaryCtxRelease(device);
        return exitCode;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cugeo-proj-usd point strategy benchmark failure: " << error.what()
                  << '\n';
        return 1;
    }
}
