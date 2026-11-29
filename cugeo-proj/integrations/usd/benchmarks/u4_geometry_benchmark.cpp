// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/curve_tile_exporter.h>
#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>
#include <cugeo_proj_usd/mesh_tile_exporter.h>
#include <cugeo_proj_usd/point_instancer_tile_exporter.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/transform.hpp>
#include <cugeo/proj/geocentric.h>

#include "geometry/EllipsoidPatchTessellation.h"
#include "UsdValidation.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/Core.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/tf/token.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

#ifndef CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256
#define CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256 "unbound"
#endif

#ifndef CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256
#define CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256 "unbound"
#endif

namespace
{

using Clock = std::chrono::steady_clock;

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

std::size_t positiveSize(const char* value, const char* name)
{
    std::size_t consumed = 0;
    const unsigned long long parsed = std::stoull(value, &consumed);
    if (consumed == 0 || value[consumed] != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max())
    {
        fail(std::string(name) + " must be a positive integer");
    }
    return static_cast<std::size_t>(parsed);
}

std::string jsonString(const std::string& value)
{
    std::ostringstream output;
    output << '"';
    for (const unsigned char byte : value)
    {
        switch (byte)
        {
        case '"':
            output << "\\\"";
            break;
        case '\\':
            output << "\\\\";
            break;
        case '\b':
            output << "\\b";
            break;
        case '\f':
            output << "\\f";
            break;
        case '\n':
            output << "\\n";
            break;
        case '\r':
            output << "\\r";
            break;
        case '\t':
            output << "\\t";
            break;
        default:
            if (byte < 0x20)
            {
                output << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                       << static_cast<unsigned int>(byte) << std::dec;
            }
            else
            {
                output << static_cast<char>(byte);
            }
        }
    }
    output << '"';
    return output.str();
}

std::string planExplain(const cugeo_proj_plan* plan)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(
        cugeo_proj_plan_explain(plan, nullptr, 0, &required, &error),
        error,
        "cugeo_proj_plan_explain(U4 benchmark size)"
    );
    std::vector<char> buffer(required);
    checkCugeoProj(
        cugeo_proj_plan_explain(plan, buffer.data(), buffer.size(), &required, &error),
        error,
        "cugeo_proj_plan_explain(U4 benchmark)"
    );
    return std::string(buffer.data());
}

std::string preparedExplain(const cugeo_proj_prepared* prepared)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(
        cugeo_proj_prepared_explain(prepared, nullptr, 0, &required, &error),
        error,
        "cugeo_proj_prepared_explain(U4 benchmark size)"
    );
    std::vector<char> buffer(required);
    checkCugeoProj(
        cugeo_proj_prepared_explain(
            prepared, buffer.data(), buffer.size(), &required, &error
        ),
        error,
        "cugeo_proj_prepared_explain(U4 benchmark)"
    );
    return std::string(buffer.data());
}

std::string geocentricPlanExplain(const cugeo_proj_geocentric_plan_v1& plan)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(
        cugeo_proj_geocentric_plan_explain_v1(
            &plan, nullptr, 0, &required, &error
        ),
        error,
        "cugeo_proj_geocentric_plan_explain_v1(U4 benchmark size)"
    );
    std::vector<char> buffer(required);
    checkCugeoProj(
        cugeo_proj_geocentric_plan_explain_v1(
            &plan, buffer.data(), buffer.size(), &required, &error
        ),
        error,
        "cugeo_proj_geocentric_plan_explain_v1(U4 benchmark)"
    );
    return std::string(buffer.data());
}

std::string geocentricPreparedExplain(
    const cugeo_proj_geocentric_prepared_v1* prepared
)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(
        cugeo_proj_geocentric_prepared_explain_v1(
            prepared, nullptr, 0, &required, &error
        ),
        error,
        "cugeo_proj_geocentric_prepared_explain_v1(U4 benchmark size)"
    );
    std::vector<char> buffer(required);
    checkCugeoProj(
        cugeo_proj_geocentric_prepared_explain_v1(
            prepared, buffer.data(), buffer.size(), &required, &error
        ),
        error,
        "cugeo_proj_geocentric_prepared_explain_v1(U4 benchmark)"
    );
    return std::string(buffer.data());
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

std::uint64_t fnv1aFile(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        fail("could not hash benchmark output: " + path.string());
    }
    std::uint64_t hash = UINT64_C(14695981039346656037);
    std::array<char, 64 * 1024> bytes{};
    while (input)
    {
        input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        const std::streamsize count = input.gcount();
        for (std::streamsize index = 0; index < count; ++index)
        {
            hash ^= static_cast<unsigned char>(bytes[static_cast<std::size_t>(index)]);
            hash *= UINT64_C(1099511628211);
        }
    }
    if (!input.eof())
    {
        fail("could not finish hashing benchmark output: " + path.string());
    }
    return hash;
}

std::string hexadecimal(std::uint64_t value)
{
    std::ostringstream output;
    output << std::hex << std::setw(16) << std::setfill('0') << value;
    return output.str();
}

double elapsedMilliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

cugeo_proj_usd::PublicationDurability durabilityPolicy(const std::string& value)
{
    if (value == "none")
    {
        return cugeo_proj_usd::PublicationDurability::none;
    }
    if (value == "data-and-directory")
    {
        return cugeo_proj_usd::PublicationDurability::dataAndDirectory;
    }
    fail("durability must be none or data-and-directory");
}

bool strictValidationPolicy(const std::string& value)
{
    if (value == "disabled")
    {
        return false;
    }
    if (value == "strict")
    {
        return true;
    }
    fail("validation must be disabled or strict");
}

struct StorageIdentity
{
    std::string filesystemType;
    std::string device;
};

std::uint64_t hostPeakRssBytes()
{
#if defined(__linux__)
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss < 0)
    {
        fail("could not inspect U4 benchmark process peak RSS");
    }
    return static_cast<std::uint64_t>(usage.ru_maxrss) * UINT64_C(1024);
#else
    fail("peak RSS measurement is implemented only on Linux");
#endif
}

StorageIdentity storageIdentity(const std::filesystem::path& path)
{
#if defined(__linux__)
    struct stat metadata{};
    struct statfs filesystem{};
    if (::stat(path.c_str(), &metadata) != 0 ||
        ::statfs(path.c_str(), &filesystem) != 0)
    {
        fail("could not inspect U4 benchmark output storage identity");
    }
    std::ostringstream filesystemType;
    filesystemType << "0x" << std::hex
                   << static_cast<unsigned long long>(filesystem.f_type);
    std::ostringstream device;
    device << major(metadata.st_dev) << ':' << minor(metadata.st_dev);
    return { filesystemType.str(), device.str() };
#else
    (void)path;
    return { "unavailable", "unavailable" };
#endif
}

class DeviceProcessMemoryTracker
{
public:
    DeviceProcessMemoryTracker() = default;

    ~DeviceProcessMemoryTracker()
    {
#if defined(__linux__)
        close();
#endif
    }

    DeviceProcessMemoryTracker(const DeviceProcessMemoryTracker&) = delete;
    DeviceProcessMemoryTracker& operator=(const DeviceProcessMemoryTracker&) = delete;

    void initialize(int cudaDeviceOrdinal)
    {
#if defined(__linux__)
        library = ::dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr)
        {
            return;
        }
        init = resolve<InitFunction>("nvmlInit_v2");
        shutdown = resolve<ShutdownFunction>("nvmlShutdown");
        getDevice = resolve<GetDeviceFunction>("nvmlDeviceGetHandleByPciBusId_v2");
        getProcesses = resolve<GetProcessesFunction>(
            "nvmlDeviceGetComputeRunningProcesses_v3"
        );
        if (init == nullptr || shutdown == nullptr || getDevice == nullptr ||
            getProcesses == nullptr || init() != NVML_SUCCESS)
        {
            close();
            return;
        }
        initialized = true;
        char pciBusId[32]{};
        if (cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), cudaDeviceOrdinal) !=
                cudaSuccess ||
            getDevice(pciBusId, &device) != NVML_SUCCESS)
        {
            close();
            return;
        }
        std::uint64_t bytes = 0;
        if (!query(bytes))
        {
            close();
            return;
        }
        peakBytes = bytes;
        measuring = true;
#else
        (void)cudaDeviceOrdinal;
#endif
    }

    void sample()
    {
#if defined(__linux__)
        if (!measuring)
        {
            return;
        }
        std::uint64_t bytes = 0;
        if (!query(bytes))
        {
            fail("NVML could not sample the U4 benchmark process GPU memory");
        }
        peakBytes = std::max(peakBytes, bytes);
#endif
    }

    bool available() const noexcept
    {
#if defined(__linux__)
        return measuring;
#else
        return false;
#endif
    }

    const char* method() const noexcept
    {
        return available()
            ? "nvml-v3-compute-process-boundary-maximum-preallocated-no-enqueue-allocation"
            : "unavailable";
    }

    std::optional<std::uint64_t> peak() const noexcept
    {
        return available() ? std::optional<std::uint64_t>(peakBytes) : std::nullopt;
    }

private:
#if defined(__linux__)
    using InitFunction = nvmlReturn_t (*)();
    using ShutdownFunction = nvmlReturn_t (*)();
    using GetDeviceFunction = nvmlReturn_t (*)(const char*, nvmlDevice_t*);
    using GetProcessesFunction =
        nvmlReturn_t (*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*);

    template <typename Function>
    Function resolve(const char* name) const noexcept
    {
        return reinterpret_cast<Function>(::dlsym(library, name));
    }

    bool query(std::uint64_t& bytes) const
    {
        unsigned int count = 0;
        nvmlReturn_t result = getProcesses(device, &count, nullptr);
        if (result == NVML_SUCCESS && count == 0)
        {
            return false;
        }
        if (result != NVML_ERROR_INSUFFICIENT_SIZE)
        {
            return false;
        }
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            std::vector<nvmlProcessInfo_t> processes(count + 8);
            count = static_cast<unsigned int>(processes.size());
            result = getProcesses(device, &count, processes.data());
            if (result == NVML_ERROR_INSUFFICIENT_SIZE)
            {
                continue;
            }
            if (result != NVML_SUCCESS)
            {
                return false;
            }
            for (unsigned int index = 0; index < count; ++index)
            {
                if (processes[index].pid != static_cast<unsigned int>(::getpid()))
                {
                    continue;
                }
                if (processes[index].usedGpuMemory ==
                    static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE))
                {
                    return false;
                }
                bytes = static_cast<std::uint64_t>(processes[index].usedGpuMemory);
                return true;
            }
            return false;
        }
        return false;
    }

    void close() noexcept
    {
        measuring = false;
        if (initialized && shutdown != nullptr)
        {
            (void)shutdown();
        }
        initialized = false;
        if (library != nullptr)
        {
            (void)::dlclose(library);
            library = nullptr;
        }
    }

    void* library = nullptr;
    InitFunction init = nullptr;
    ShutdownFunction shutdown = nullptr;
    GetDeviceFunction getDevice = nullptr;
    GetProcessesFunction getProcesses = nullptr;
    nvmlDevice_t device = nullptr;
    bool initialized = false;
    bool measuring = false;
#endif
    std::uint64_t peakBytes = 0;
};

struct MemoryTracker
{
    explicit MemoryTracker(int cudaDeviceOrdinal)
        : hostPeakRssBaselineBytes(hostPeakRssBytes())
    {
        checkCuda(
            cudaMemGetInfo(&deviceFreeBaselineBytes, &deviceTotalBytes),
            "cudaMemGetInfo(U4 benchmark baseline)"
        );
        deviceMinimumFreeBytes = deviceFreeBaselineBytes;
        deviceProcess.initialize(cudaDeviceOrdinal);
    }

    void sample()
    {
        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        checkCuda(
            cudaMemGetInfo(&freeBytes, &totalBytes),
            "cudaMemGetInfo(U4 benchmark sample)"
        );
        if (totalBytes != deviceTotalBytes)
        {
            fail("CUDA total memory changed during U4 benchmark sampling");
        }
        deviceMinimumFreeBytes = std::min(deviceMinimumFreeBytes, freeBytes);
        deviceProcess.sample();
    }

    std::uint64_t hostPeakRssBaselineBytes = 0;
    std::size_t deviceFreeBaselineBytes = 0;
    std::size_t deviceTotalBytes = 0;
    std::size_t deviceMinimumFreeBytes = 0;
    DeviceProcessMemoryTracker deviceProcess;
};

struct ProjectedResources
{
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    cugeo::proj::detail::workspace_handle workspace;
    double* x = nullptr;
    double* y = nullptr;
    std::int64_t* ids = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<double> longitude;
    std::vector<double> latitude;
    std::vector<std::int64_t> sourceIds;
    cugeo_proj_buffer idDescriptor{};

    ~ProjectedResources()
    {
        if (stream != nullptr)
        {
            (void)cudaStreamDestroy(stream);
        }
        (void)cudaFree(ids);
        (void)cudaFree(y);
        (void)cudaFree(x);
    }

    void initialize(CUcontext context, std::size_t side)
    {
        const std::size_t count = side * side;
        longitude.resize(count);
        latitude.resize(count);
        sourceIds.resize(count);
        for (std::size_t row = 0; row < side; ++row)
        {
            for (std::size_t column = 0; column < side; ++column)
            {
                const std::size_t index = row * side + column;
                longitude[index] = 2.95 + static_cast<double>(column) * 0.0002;
                latitude[index] = 48.80 + static_cast<double>(row) * 0.0002;
                sourceIds[index] = static_cast<std::int64_t>(index + 1);
            }
        }

        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_plan_options options{
            sizeof(options), 4326, 32631, 2, 1, 0, 0, 0
        };
        checkCugeoProj(
            cugeo_proj_plan_create(&options, 0, 0, nullptr,  plan.output(), &error),
            error,
            "cugeo_proj_plan_create(U4 benchmark)"
        );
        checkCugeoProj(
            cugeo_proj_prepare_cuda(
                plan, reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,  prepared.output(), &error
            ),
            error,
            "cugeo_proj_prepare_cuda(U4 benchmark)"
        );
        checkCugeoProj(
            cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  workspace.output(), &error),
            error,
            "cugeo_proj_workspace_create_for_count(U4 benchmark)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&x), count * sizeof(double)),
            "cudaMalloc(U4 benchmark x)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&y), count * sizeof(double)),
            "cudaMalloc(U4 benchmark y)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&ids), count * sizeof(std::int64_t)),
            "cudaMalloc(U4 benchmark ids)"
        );
        checkCuda(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(U4 benchmark)"
        );
        checkCuda(
            cudaMemcpyAsync(
                x,
                longitude.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                stream
            ),
            "cudaMemcpyAsync(U4 benchmark x)"
        );
        checkCuda(
            cudaMemcpyAsync(
                y,
                latitude.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                stream
            ),
            "cudaMemcpyAsync(U4 benchmark y)"
        );
        checkCuda(
            cudaMemcpyAsync(
                ids,
                sourceIds.data(),
                count * sizeof(std::int64_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "cudaMemcpyAsync(U4 benchmark ids)"
        );
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(U4 input)");
        idDescriptor = idBuffer(ids, count);
    }

    cugeo_proj_usd::DevicePointTile pointTile() const
    {
        cugeo_proj_usd::DevicePointTile result;
        result.x = doubleBuffer(x, longitude.size());
        result.y = doubleBuffer(y, latitude.size());
        result.ids = &idDescriptor;
        return result;
    }
};

struct GeocentricResources
{
    cugeo_proj_geocentric_plan_v1 plan{};
    cugeo::proj::detail::geocentric_prepared_handle prepared;
    cugeo::proj::detail::geocentric_workspace_handle workspace;
    cudaStream_t stream = nullptr;

    ~GeocentricResources()
    {
        if (stream != nullptr)
        {
            (void)cudaStreamDestroy(stream);
        }
    }

    void initialize(CUcontext context, std::size_t maximumRows)
    {
        cugeo_proj_error error{ sizeof(error), 0, {} };
        cugeo_proj_geocentric_plan_options_v1 options{
            sizeof(options),
            CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
            CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
            2,
            1,
            0,
            0,
            0,
        };
        checkCugeoProj(
            cugeo_proj_geocentric_plan_create_v1(&options, &plan, &error),
            error,
            "cugeo_proj_geocentric_plan_create_v1(U4 benchmark)"
        );
        checkCugeoProj(
            cugeo_proj_geocentric_prepare_cuda(
                &plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr,
                prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_geocentric_prepare_cuda(U4 benchmark)"
        );
        checkCugeoProj(
            cugeo_proj_geocentric_workspace_create_for_count_v1(
                prepared, maximumRows, workspace.output(), &error
            ),
            error,
            "cugeo_proj_geocentric_workspace_create_for_count_v1(U4 benchmark)"
        );
        checkCuda(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(U4 geocentric benchmark)"
        );
    }
};

cugeo_proj_usd::HostMeshTopology meshTopology(std::size_t side)
{
    cugeo_proj_usd::HostMeshTopology result;
    result.normalInterpolation = cugeo_proj_usd::MeshNormalInterpolation::vertex;
    const std::size_t faceCount = (side - 1) * (side - 1) * 2;
    result.faceVertexCounts.assign(faceCount, 3);
    result.faceVertexIndices.reserve(faceCount * 3);
    for (std::size_t row = 0; row + 1 < side; ++row)
    {
        for (std::size_t column = 0; column + 1 < side; ++column)
        {
            const int lowerLeft = static_cast<int>(row * side + column);
            const int lowerRight = lowerLeft + 1;
            const int upperLeft = static_cast<int>((row + 1) * side + column);
            const int upperRight = upperLeft + 1;
            result.faceVertexIndices.insert(
                result.faceVertexIndices.end(),
                { lowerLeft, lowerRight, upperRight, lowerLeft, upperRight, upperLeft }
            );
        }
    }
    return result;
}

cugeo_proj_usd::HostCurveTopology curveTopology(std::size_t side)
{
    cugeo_proj_usd::HostCurveTopology result;
    result.curveVertexCounts.assign(side, static_cast<int>(side));
    result.type = cugeo_proj_usd::CurveType::linear;
    result.basis = cugeo_proj_usd::CurveBasis::none;
    result.wrap = cugeo_proj_usd::CurveWrap::nonperiodic;
    return result;
}

void createPrototype(const std::filesystem::path& path)
{
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        "Prototype",
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        "cugeo-proj-usd U4 geometry benchmark prototype"
    );
    if (!stage)
    {
        fail("could not create U4 benchmark prototype stage");
    }
    const pxr::SdfPath rootPath("/Prototype");
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    const pxr::UsdGeomCube cube = pxr::UsdGeomCube::Define(
        stage, rootPath.AppendChild(pxr::TfToken("Geometry"))
    );
    if (!root || !cube || !cube.CreateSizeAttr().Set(2.0) ||
        !usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        fail("could not author U4 benchmark prototype");
    }
    usdex::core::saveStage(
        stage,
        "cugeo-proj-usd U4 geometry benchmark prototype",
        "external prototype for U4 point-instancer benchmark"
    );
}

struct ModeMeasurement
{
    double wallMilliseconds = 0.0;
    cugeo_proj_usd::PointTileResult::Timings stages;
    std::size_t coordinateCount = 0;
    std::size_t primitiveCount = 0;
    std::uintmax_t outputBytes = 0;
    std::uint64_t outputFnv1a64 = 0;
};

struct ExpectedOutput
{
    bool initialized = false;
    std::uintmax_t bytes = 0;
    std::uint64_t fnv1a64 = 0;
};

void requireStableOutput(const ModeMeasurement& value, ExpectedOutput& expected)
{
    if (!expected.initialized)
    {
        expected = { true, value.outputBytes, value.outputFnv1a64 };
        return;
    }
    if (value.outputBytes != expected.bytes || value.outputFnv1a64 != expected.fnv1a64)
    {
        fail("U4 benchmark output changed between repeated samples");
    }
}

void finishMeasurement(
    ModeMeasurement& measurement,
    const std::filesystem::path& output,
    Clock::time_point start,
    const cugeo_proj_usd::detail::StrictUsdValidator* validator
)
{
    if (validator != nullptr)
    {
        validator->validate(output);
    }
    measurement.wallMilliseconds = elapsedMilliseconds(start);
    measurement.outputBytes = std::filesystem::file_size(output);
    measurement.outputFnv1a64 = fnv1aFile(output);
}

struct Benchmark
{
    Benchmark(
        CUcontext context,
        const std::filesystem::path& outputDirectory,
        std::size_t side,
        cugeo_proj_usd::PublicationDurability durability,
        const cugeo_proj_usd::detail::StrictUsdValidator* validator
    )
        : outputDirectory(outputDirectory),
          side(side),
          count(side * side),
          durability(durability),
          validator(validator),
          meshExporter(reinterpret_cast<std::uintptr_t>(context), count),
          curveExporter(reinterpret_cast<std::uintptr_t>(context), count),
          instancerExporter(reinterpret_cast<std::uintptr_t>(context), count),
          patchExporter(reinterpret_cast<std::uintptr_t>(context), count)
    {
        projected.initialize(context, side);
        meshInput.vertices = projected.pointTile();
        meshInput.topology = meshTopology(side);
        curveInput.controlPoints = projected.pointTile();
        curveInput.topology = curveTopology(side);
        instancerInput.positions = projected.pointTile();
        const std::filesystem::path prototype = outputDirectory / "prototype.usdc";
        createPrototype(prototype);
        instancerInput.instances.prototypes = {
            cugeo_proj_usd::PointInstancerPrototype{
                "UnitCube", prototype.string(), "/Prototype"
            },
        };
        instancerInput.instances.prototypeIndices.assign(count, 0);

        patchRegion = { 2.5, 48.5, 3.5, 49.5, false };
        patchTessellation = cugeo_proj_usd::detail::tessellateEllipsoidPatch(
            patchRegion, 0.5, 20260915, count
        );
        geocentric.initialize(context, patchTessellation.longitudesDegrees.size());
    }

    ModeMeasurement runMesh()
    {
        const std::filesystem::path output = outputDirectory / "mesh.usdc";
        cugeo_proj_usd::MeshTileOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "MeshTile";
        options.meshPrimName = "Surface";
        options.sourceLabel = "cugeo-proj-usd-u4-geometry-benchmark-v1";
        options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
        options.collectTimings = true;
        options.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        options.publicationDurability = durability;
        const Clock::time_point start = Clock::now();
        const cugeo_proj_usd::MeshTileResult result = meshExporter.exportTile(
            projected.plan,
            projected.prepared,
            projected.workspace,
            meshInput,
            reinterpret_cast<std::uintptr_t>(projected.stream),
            options
        );
        if (result.vertices.authoredCount != count ||
            result.faceCount != meshInput.topology.faceVertexCounts.size())
        {
            fail("U4 mesh benchmark result violated its geometry contract");
        }
        ModeMeasurement measurement;
        measurement.stages = result.vertices.timings;
        measurement.coordinateCount = result.vertices.authoredCount;
        measurement.primitiveCount = result.faceCount;
        finishMeasurement(measurement, output, start, validator);
        return measurement;
    }

    ModeMeasurement runCurves()
    {
        const std::filesystem::path output = outputDirectory / "curves.usdc";
        cugeo_proj_usd::CurveTileOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "CurveTile";
        options.curvePrimName = "Paths";
        options.sourceLabel = "cugeo-proj-usd-u4-geometry-benchmark-v1";
        options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
        options.collectTimings = true;
        options.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        options.publicationDurability = durability;
        const Clock::time_point start = Clock::now();
        const cugeo_proj_usd::CurveTileResult result = curveExporter.exportTile(
            projected.plan,
            projected.prepared,
            projected.workspace,
            curveInput,
            reinterpret_cast<std::uintptr_t>(projected.stream),
            options
        );
        if (result.controlPoints.authoredCount != count || result.curveCount != side)
        {
            fail("U4 curve benchmark result violated its geometry contract");
        }
        ModeMeasurement measurement;
        measurement.stages = result.controlPoints.timings;
        measurement.coordinateCount = result.controlPoints.authoredCount;
        measurement.primitiveCount = result.curveCount;
        finishMeasurement(measurement, output, start, validator);
        return measurement;
    }

    ModeMeasurement runPointInstancer()
    {
        const std::filesystem::path output = outputDirectory / "point-instancer.usdc";
        cugeo_proj_usd::PointInstancerTileOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "InstanceTile";
        options.instancerPrimName = "Instances";
        options.sourceLabel = "cugeo-proj-usd-u4-geometry-benchmark-v1";
        options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
        options.collectTimings = true;
        options.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        options.publicationDurability = durability;
        const Clock::time_point start = Clock::now();
        const cugeo_proj_usd::PointInstancerTileResult result =
            instancerExporter.exportTile(
                projected.plan,
                projected.prepared,
                projected.workspace,
                instancerInput,
                reinterpret_cast<std::uintptr_t>(projected.stream),
                options
            );
        if (result.positions.authoredCount != count || result.prototypeCount != 1)
        {
            fail("U4 point-instancer benchmark result violated its geometry contract");
        }
        ModeMeasurement measurement;
        measurement.stages = result.positions.timings;
        measurement.coordinateCount = result.positions.authoredCount;
        measurement.primitiveCount = result.positions.authoredCount;
        finishMeasurement(measurement, output, start, validator);
        return measurement;
    }

    ModeMeasurement runEllipsoidPatch()
    {
        const std::filesystem::path output = outputDirectory / "ellipsoid-patch.usdc";
        cugeo_proj_usd::EllipsoidPatchOptions options;
        options.outputPath = output.string();
        options.defaultPrimName = "EarthTile";
        options.meshPrimName = "Patch";
        options.sourceLabel = "cugeo-proj-usd-u4-geometry-benchmark-v1";
        options.maximumChordErrorMetres = 0.5;
        options.maximumQuantizationErrorMetres = 0.01;
        options.stableIdNamespace = 20260915;
        options.collectTimings = true;
        options.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        options.publicationDurability = durability;
        const Clock::time_point start = Clock::now();
        const cugeo_proj_usd::EllipsoidPatchResult result = patchExporter.exportPatch(
            geocentric.plan,
            geocentric.prepared,
            geocentric.workspace,
            patchRegion,
            reinterpret_cast<std::uintptr_t>(geocentric.stream),
            options
        );
        if (result.mesh.vertices.authoredCount !=
                patchTessellation.longitudesDegrees.size() ||
            result.mesh.faceCount != patchTessellation.topology.faceVertexCounts.size())
        {
            fail("U4 ellipsoid benchmark result violated its geometry contract");
        }
        ModeMeasurement measurement;
        measurement.stages = result.mesh.vertices.timings;
        measurement.coordinateCount = result.mesh.vertices.authoredCount;
        measurement.primitiveCount = result.mesh.faceCount;
        finishMeasurement(measurement, output, start, validator);
        return measurement;
    }

    ModeMeasurement run(std::size_t mode)
    {
        switch (mode)
        {
        case 0:
            return runMesh();
        case 1:
            return runCurves();
        case 2:
            return runPointInstancer();
        case 3:
            return runEllipsoidPatch();
        default:
            fail("unknown U4 benchmark mode");
        }
    }

    static const char* modeName(std::size_t mode)
    {
        static constexpr std::array<const char*, 4> names{
            "mesh", "curves", "point-instancer", "ellipsoid-patch"
        };
        return names.at(mode);
    }

    std::filesystem::path outputDirectory;
    std::size_t side = 0;
    std::size_t count = 0;
    cugeo_proj_usd::PublicationDurability durability;
    const cugeo_proj_usd::detail::StrictUsdValidator* validator = nullptr;
    ProjectedResources projected;
    GeocentricResources geocentric;
    cugeo_proj_usd::DeviceMeshTile meshInput;
    cugeo_proj_usd::DeviceCurveTile curveInput;
    cugeo_proj_usd::DevicePointInstancerTile instancerInput;
    cugeo_proj_usd::EllipsoidPatchRegion patchRegion;
    cugeo_proj_usd::detail::EllipsoidPatchTessellation patchTessellation;
    cugeo_proj_usd::MeshTileExporter meshExporter;
    cugeo_proj_usd::CurveTileExporter curveExporter;
    cugeo_proj_usd::PointInstancerTileExporter instancerExporter;
    cugeo_proj_usd::EllipsoidPatchExporter patchExporter;
};

void writeMeasurement(
    const char* schema,
    std::size_t index,
    std::size_t order,
    std::size_t mode,
    const ModeMeasurement& value
)
{
    const auto& timing = value.stages;
    std::cout << std::setprecision(17)
              << "{\"schema\":" << jsonString(schema) << ','
              << "\"kind\":\"sample\",\"index\":"
              << index << ",\"order\":" << order << ",\"mode\":"
              << jsonString(Benchmark::modeName(mode))
              << ",\"wall_ms\":" << value.wallMilliseconds
              << ",\"coordinate_count\":" << value.coordinateCount
              << ",\"primitive_count\":" << value.primitiveCount
              << ",\"output_bytes\":" << value.outputBytes
              << ",\"output_fnv1a64\":" << jsonString(hexadecimal(value.outputFnv1a64))
              << ",\"device_setup_ms\":" << timing.deviceSetupMilliseconds
              << ",\"projection_ms\":" << timing.projectionMilliseconds
              << ",\"representation_ms\":" << timing.representationMilliseconds
              << ",\"device_to_host_ms\":" << timing.deviceToHostMilliseconds
              << ",\"authoring_queue_wait_ms\":"
              << timing.authoringQueueWaitMilliseconds
              << ",\"usd_authoring_ms\":" << timing.usdAuthoringMilliseconds
              << ",\"usdc_save_ms\":" << timing.usdcSaveMilliseconds
              << ",\"publication_ms\":" << timing.publicationMilliseconds
              << ",\"durability_ms\":" << timing.durabilityMilliseconds
              << ",\"exporter_total_ms\":" << timing.totalMilliseconds << "}\n";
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

void writeSummary(
    const char* schema,
    std::size_t mode,
    const std::vector<ModeMeasurement>& samples
)
{
    std::vector<double> wall;
    wall.reserve(samples.size());
    for (const ModeMeasurement& sample : samples)
    {
        wall.push_back(sample.wallMilliseconds);
    }
    const double median = percentile(wall, 0.5);
    const double p975 = percentile(wall, 0.975);
    const ModeMeasurement& shape = samples.front();
    std::cout << std::setprecision(17)
              << "{\"schema\":" << jsonString(schema) << ','
              << "\"kind\":\"summary\",\"mode\":"
              << jsonString(Benchmark::modeName(mode))
              << ",\"samples\":" << samples.size()
              << ",\"median_wall_ms\":" << median
              << ",\"p97_5_wall_ms\":" << p975
              << ",\"median_coordinates_per_second\":"
              << static_cast<double>(shape.coordinateCount) * 1000.0 / median
              << ",\"median_output_bytes_per_second\":"
              << static_cast<double>(shape.outputBytes) * 1000.0 / median
              << ",\"coordinate_count\":" << shape.coordinateCount
              << ",\"primitive_count\":" << shape.primitiveCount
              << ",\"output_bytes\":" << shape.outputBytes
              << ",\"output_fnv1a64\":" << jsonString(hexadecimal(shape.outputFnv1a64))
              << "}\n";
}

void writeMemorySummary(const char* schema, const MemoryTracker& memory)
{
    const std::uint64_t hostPeak = hostPeakRssBytes();
    if (hostPeak < memory.hostPeakRssBaselineBytes ||
        memory.deviceMinimumFreeBytes > memory.deviceFreeBaselineBytes)
    {
        fail("U4 benchmark memory observations contradict their baselines");
    }
    const std::optional<std::uint64_t> processPeak = memory.deviceProcess.peak();
    std::cout << "{\"schema\":" << jsonString(schema)
              << ",\"kind\":\"memory-summary\",\"host_peak_rss_bytes\":"
              << hostPeak << ",\"host_peak_rss_delta_bytes\":"
              << hostPeak - memory.hostPeakRssBaselineBytes
              << ",\"device_lane_min_free_bytes\":"
              << memory.deviceMinimumFreeBytes
              << ",\"device_lane_free_delta_bytes\":"
              << memory.deviceFreeBaselineBytes - memory.deviceMinimumFreeBytes;
    if (processPeak.has_value())
    {
        std::cout << ",\"device_process_peak_bytes\":" << *processPeak;
    }
    std::cout << "}\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 5 || argc > 7)
    {
        std::cerr << "usage: " << argv[0]
                  << " OUTPUT_DIR SQUARE_ROWS WARMUPS SAMPLES"
                     " [none|data-and-directory] [disabled|strict]\n";
        return 2;
    }
    try
    {
        const std::filesystem::path outputDirectory =
            std::filesystem::absolute(argv[1]);
        const std::size_t rows = positiveSize(argv[2], "SQUARE_ROWS");
        const std::size_t side = static_cast<std::size_t>(
            std::llround(std::sqrt(static_cast<double>(rows)))
        );
        if (side < 2 || side > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            side * side != rows)
        {
            fail("SQUARE_ROWS must be a perfect square with side at least two");
        }
        const std::size_t warmups = positiveSize(argv[3], "WARMUPS");
        const std::size_t sampleCount = positiveSize(argv[4], "SAMPLES");
        const cugeo_proj_usd::PublicationDurability durability = argc >= 6
            ? durabilityPolicy(argv[5])
            : cugeo_proj_usd::PublicationDurability::none;
        const bool strict = argc >= 7 ? strictValidationPolicy(argv[6]) : false;
        const char* recordSchema = "cugeo.proj.usd.u4-geometry-benchmark.v1";
        const bool releaseSamplingFloorMet =
            warmups >= 20 && sampleCount >= 102 && sampleCount % 2 == 0;
        std::filesystem::create_directories(outputDirectory);

        if (cuInit(0) != CUDA_SUCCESS)
        {
            std::cout << "{\"schema\":" << jsonString(recordSchema)
                      << ",\"kind\":\"unavailable\","
                         "\"reason\":\"CUDA driver initialization failed\"}\n";
            return 77;
        }
        int deviceCount = 0;
        if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0)
        {
            std::cout << "{\"schema\":" << jsonString(recordSchema)
                      << ",\"kind\":\"unavailable\",\"reason\":\"no CUDA device\"}\n";
            return 77;
        }
        CUdevice device = 0;
        CUcontext context = nullptr;
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
            cuCtxSetCurrent(context) != CUDA_SUCCESS)
        {
            std::cout << "{\"schema\":" << jsonString(recordSchema)
                      << ",\"kind\":\"unavailable\","
                         "\"reason\":\"CUDA primary context unavailable\"}\n";
            return 77;
        }

        int exitCode = 1;
        try
        {
            MemoryTracker memory(0);
            std::unique_ptr<cugeo_proj_usd::detail::StrictUsdValidator> validator;
            if (strict)
            {
                validator = std::make_unique<cugeo_proj_usd::detail::StrictUsdValidator>();
            }
            Benchmark benchmark(
                context,
                outputDirectory,
                side,
                durability,
                validator.get()
            );
            memory.sample();
            const StorageIdentity storage = storageIdentity(outputDirectory);

            cudaDeviceProp deviceProperties{};
            checkCuda(
                cudaGetDeviceProperties(&deviceProperties, 0),
                "cudaGetDeviceProperties(U4 benchmark)"
            );
            int driverVersion = 0;
            int runtimeVersion = 0;
            checkCuda(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion");
            checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");
            const char* powerClock = std::getenv(
                "CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS"
            );
            std::cout
                << "{\"schema\":" << jsonString(recordSchema) << ','
                << "\"kind\":\"identity\",\"benchmark_source_sha256\":"
                << jsonString(CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256)
                << ",\"adapter_cuda_manifest_sha256\":"
                << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256)
                << ",\"cugeo_proj_version\":" << jsonString(cugeo_proj_version())
                << ",\"usd_exchange_version\":" << jsonString(usdex::core::version())
                << ",\"openusd_pxr_version\":" << PXR_VERSION
                << ",\"gpu\":" << jsonString(deviceProperties.name)
                << ",\"compute_capability\":"
                << jsonString(
                       std::to_string(deviceProperties.major) + "." +
                       std::to_string(deviceProperties.minor)
                   )
                << ",\"driver_version\":" << driverVersion
                << ",\"runtime_version\":" << runtimeVersion
                << ",\"cuda_toolkit_macro\":" << CUDART_VERSION
                << ",\"host_compiler\":" << jsonString(__VERSION__)
                << ",\"power_clock_controls\":"
                << jsonString(
                       powerClock == nullptr || powerClock[0] == '\0'
                           ? "unrecorded"
                           : powerClock
                   )
                << ",\"rows\":" << rows << ",\"side\":" << side
                << ",\"warmups\":" << warmups
                << ",\"samples_per_mode\":" << sampleCount
                << ",\"release_sampling_floor_met\":"
                << (releaseSamplingFloorMet ? "true" : "false")
                << ",\"dtype\":\"float64-soa\",\"validity\":\"all-valid\","
                   "\"source_crs\":\"EPSG:4326\",\"target_crs\":\"EPSG:32631\","
                   "\"corpus\":\"zone31-grid-plus-wgs84-ellipsoid-patch-v1\","
                   "\"planning_allocation_input_transfer_included\":false,"
                   "\"output_materialization_included\":true,"
                   "\"output_encoding\":\"usdc\",\"stream_count\":2,"
                   "\"writer_concurrency\":1,\"output_root\":"
                << jsonString(outputDirectory.string()) << ','
                << "\"output_filesystem_type\":"
                << jsonString(storage.filesystemType)
                << ",\"output_device\":" << jsonString(storage.device)
                << ",\"host_peak_memory_measured\":true,"
                   "\"device_process_peak_memory_measured\":"
                << (memory.deviceProcess.available() ? "true" : "false")
                << ",\"device_process_peak_memory_method\":"
                << jsonString(memory.deviceProcess.method())
                << ",\"device_memory_observation_scope\":"
                   "\"lane-global-free-memory\","
                   "\"memory_measurement_method\":"
                   "\"linux-getrusage-maxrss-and-cuda-meminfo-boundary-minimum\","
                   "\"host_peak_rss_baseline_bytes\":"
                << memory.hostPeakRssBaselineBytes
                << ",\"device_free_baseline_bytes\":"
                << memory.deviceFreeBaselineBytes
                << ",\"device_total_memory_bytes\":" << memory.deviceTotalBytes
                << ','
                << "\"plan_explain\":"
                << jsonString(planExplain(benchmark.projected.plan))
                << ",\"prepared_explain\":"
                << jsonString(preparedExplain(benchmark.projected.prepared))
                << ",\"geocentric_plan_explain\":"
                << jsonString(geocentricPlanExplain(benchmark.geocentric.plan))
                << ",\"geocentric_prepared_explain\":"
                << jsonString(
                       geocentricPreparedExplain(benchmark.geocentric.prepared)
                   )
                << ",\"timed_boundary\":"
                << jsonString(
                       strict
                           ? "device-resident-export-through-strict-validation"
                           : "device-resident-export-through-reopen"
                   )
                << ",\"storage_sync_policy\":"
                << jsonString(
                       durability == cugeo_proj_usd::PublicationDurability::dataAndDirectory
                           ? "fsync-data-and-directory"
                           : "save-and-reopen-no-fsync"
                   )
                << ",\"validation_policy\":"
                << jsonString(strict ? "all-openusd-validators-strict" : "disabled")
                << ",\"validation_rule_count\":"
                << (validator == nullptr ? 0 : validator->profile().ruleCount)
                << ",\"validation_rules_fnv1a64\":"
                << jsonString(
                       validator == nullptr
                           ? "none"
                           : validator->profile().sortedRuleNamesFnv1a64
                   )
                << "}\n";

            std::array<ExpectedOutput, 4> expected;
            for (std::size_t warmup = 0; warmup < warmups; ++warmup)
            {
                for (std::size_t order = 0; order < 4; ++order)
                {
                    const std::size_t mode = (warmup + order) % 4;
                    requireStableOutput(benchmark.run(mode), expected[mode]);
                }
                memory.sample();
            }

            std::array<std::vector<ModeMeasurement>, 4> samples;
            for (std::size_t index = 0; index < sampleCount; ++index)
            {
                for (std::size_t order = 0; order < 4; ++order)
                {
                    const std::size_t mode = (index + order) % 4;
                    ModeMeasurement measurement = benchmark.run(mode);
                    requireStableOutput(measurement, expected[mode]);
                    samples[mode].push_back(measurement);
                    writeMeasurement(recordSchema, index, order, mode, measurement);
                }
                memory.sample();
            }
            for (std::size_t mode = 0; mode < 4; ++mode)
            {
                writeSummary(recordSchema, mode, samples[mode]);
            }
            writeMemorySummary(recordSchema, memory);
            exitCode = 0;
        }
        catch (...)
        {
            (void)cuCtxSetCurrent(nullptr);
            (void)cuDevicePrimaryCtxRelease(device);
            throw;
        }
        (void)cuCtxSetCurrent(nullptr);
        (void)cuDevicePrimaryCtxRelease(device);
        return exitCode;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cugeo-proj-usd U4 geometry benchmark failure: " << error.what() << '\n';
        return 1;
    }
}
