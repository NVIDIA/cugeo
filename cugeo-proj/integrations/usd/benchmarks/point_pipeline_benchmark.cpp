// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/point_tile_pipeline.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/transform.hpp>

#include "UsdValidation.h"

#include <usdex/core/Core.h>

#include <pxr/pxr.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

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
#include <nvml.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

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
        fail(
            std::string(operation) + ": " +
            (error.message[0] == '\0' ? "cugeo-proj error without diagnostic" : error.message)
        );
    }
}

cugeo_proj_buffer buffer(double* data, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer),
        0,
        data,
        count * sizeof(double),
        0,
        sizeof(double),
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

std::string jsonString(const std::string& value)
{
    std::ostringstream result;
    result << '"';
    for (const unsigned char character : value)
    {
        switch (character)
        {
        case '"':
            result << "\\\"";
            break;
        case '\\':
            result << "\\\\";
            break;
        case '\b':
            result << "\\b";
            break;
        case '\f':
            result << "\\f";
            break;
        case '\n':
            result << "\\n";
            break;
        case '\r':
            result << "\\r";
            break;
        case '\t':
            result << "\\t";
            break;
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

std::uint64_t fnv1a(const std::vector<double>& x, const std::vector<double>& y)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    const auto add = [&hash](const std::vector<double>& values) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
        for (std::size_t index = 0; index < values.size() * sizeof(double); ++index)
        {
            hash ^= bytes[index];
            hash *= UINT64_C(1099511628211);
        }
    };
    add(x);
    add(y);
    return hash;
}

std::string hexadecimal(std::uint64_t value)
{
    std::ostringstream result;
    result << std::hex << std::setw(16) << std::setfill('0') << value;
    return result.str();
}

bool filesEqual(const std::filesystem::path& left, const std::filesystem::path& right)
{
    if (std::filesystem::file_size(left) != std::filesystem::file_size(right))
    {
        return false;
    }
    std::ifstream a(left, std::ios::binary);
    std::ifstream b(right, std::ios::binary);
    std::array<char, 64 * 1024> aBuffer{};
    std::array<char, 64 * 1024> bBuffer{};
    while (a && b)
    {
        a.read(aBuffer.data(), static_cast<std::streamsize>(aBuffer.size()));
        b.read(bBuffer.data(), static_cast<std::streamsize>(bBuffer.size()));
        if (a.gcount() != b.gcount() ||
            !std::equal(aBuffer.begin(), aBuffer.begin() + a.gcount(), bBuffer.begin()))
        {
            return false;
        }
    }
    return a.eof() && b.eof();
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

cugeo_proj_usd::PublicationDurability durabilityPolicy(const char* text)
{
    const std::string value(text);
    if (value == "none")
    {
        return cugeo_proj_usd::PublicationDurability::none;
    }
    if (value == "data-and-directory")
    {
        return cugeo_proj_usd::PublicationDurability::dataAndDirectory;
    }
    fail("STORAGE_SYNC_POLICY must be 'none' or 'data-and-directory'");
}

enum class ValidationPolicy
{
    disabled,
    strict,
};

ValidationPolicy validationPolicy(const char* text)
{
    const std::string value(text);
    if (value == "disabled")
    {
        return ValidationPolicy::disabled;
    }
    if (value == "strict")
    {
        return ValidationPolicy::strict;
    }
    fail("VALIDATION_POLICY must be 'disabled' or 'strict'");
}

struct SlotResources
{
    cugeo::proj::detail::workspace_handle workspace;
    double* x = nullptr;
    double* y = nullptr;
    cudaStream_t stream = nullptr;
};

struct BenchmarkResources
{
    CUcontext context = nullptr;
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    std::array<SlotResources, 2> slots{};

    ~BenchmarkResources()
    {
        CUcontext current = nullptr;
        bool pushed = false;
        if (context != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
        {
            pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
        }
        for (SlotResources& slot : slots)
        {
            cudaStreamDestroy(slot.stream);
            cudaFree(slot.y);
            cudaFree(slot.x);
        }
        if (pushed)
        {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }
};

struct BatchMeasurement
{
    double wallMilliseconds = 0.0;
    double firstSubmittedTileMilliseconds = 0.0;
    double deviceSetupMilliseconds = 0.0;
    double projectionMilliseconds = 0.0;
    double representationMilliseconds = 0.0;
    double deviceToHostMilliseconds = 0.0;
    double authoringQueueWaitMilliseconds = 0.0;
    double usdAuthoringMilliseconds = 0.0;
    double usdcSaveMilliseconds = 0.0;
    double publicationMilliseconds = 0.0;
    double durabilityMilliseconds = 0.0;
    double validationMilliseconds = 0.0;
    std::uintmax_t outputBytes = 0;
};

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
        fail("could not inspect benchmark process peak RSS");
    }
    return static_cast<std::uint64_t>(usage.ru_maxrss) * UINT64_C(1024);
#else
    fail("peak RSS measurement is implemented only on Linux");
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
        std::uint64_t initialBytes = 0;
        if (!query(initialBytes))
        {
            close();
            return;
        }
        peakBytes = initialBytes;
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
            fail("NVML could not sample this benchmark process's GPU memory");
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
            "cudaMemGetInfo(benchmark baseline)"
        );
        deviceMinimumFreeBytes = deviceFreeBaselineBytes;
        deviceProcess.initialize(cudaDeviceOrdinal);
    }

    void sample()
    {
        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        checkCuda(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo(benchmark sample)");
        if (totalBytes != deviceTotalBytes)
        {
            fail("CUDA total memory changed during benchmark sampling");
        }
        deviceMinimumFreeBytes = std::min(deviceMinimumFreeBytes, freeBytes);
        deviceProcess.sample();
    }

    bool deviceProcessPeakAvailable() const noexcept
    {
        return deviceProcess.available();
    }

    const char* deviceProcessPeakMethod() const noexcept
    {
        return deviceProcess.method();
    }

    std::optional<std::uint64_t> deviceProcessPeakBytes() const noexcept
    {
        return deviceProcess.peak();
    }

    std::uint64_t hostPeakRssBaselineBytes = 0;
    std::size_t deviceFreeBaselineBytes = 0;
    std::size_t deviceTotalBytes = 0;
    std::size_t deviceMinimumFreeBytes = 0;
    DeviceProcessMemoryTracker deviceProcess;
};

std::string powerClockControls()
{
    const char* value = std::getenv("CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS");
    return value == nullptr || value[0] == '\0' ? "unrecorded" : value;
}

StorageIdentity storageIdentity(const std::filesystem::path& path)
{
#if defined(__linux__)
    struct stat metadata{};
    struct statfs filesystem{};
    if (::stat(path.c_str(), &metadata) != 0 || ::statfs(path.c_str(), &filesystem) != 0)
    {
        fail("could not inspect benchmark output storage identity");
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

void addResult(BatchMeasurement& batch, const cugeo_proj_usd::PointTileResult& result)
{
    const auto& timings = result.timings;
    batch.deviceSetupMilliseconds += timings.deviceSetupMilliseconds;
    batch.projectionMilliseconds += timings.projectionMilliseconds;
    batch.representationMilliseconds += timings.representationMilliseconds;
    batch.deviceToHostMilliseconds += timings.deviceToHostMilliseconds;
    batch.authoringQueueWaitMilliseconds += timings.authoringQueueWaitMilliseconds;
    batch.usdAuthoringMilliseconds += timings.usdAuthoringMilliseconds;
    batch.usdcSaveMilliseconds += timings.usdcSaveMilliseconds;
    batch.publicationMilliseconds += timings.publicationMilliseconds;
    batch.durabilityMilliseconds += timings.durabilityMilliseconds;
    batch.outputBytes += std::filesystem::file_size(result.outputPath);
}

cugeo_proj_usd::PointTileOptions optionsFor(
    const std::filesystem::path& directory,
    std::size_t tile,
    cugeo_proj_usd::PublicationDurability durability =
        cugeo_proj_usd::PublicationDurability::none
)
{
    std::ostringstream name;
    name << "tile-" << std::setw(6) << std::setfill('0') << tile << ".usdc";
    cugeo_proj_usd::PointTileOptions options;
    options.outputPath = (directory / name.str()).string();
    options.defaultPrimName = "Tile";
    options.pointPrimName = "Points";
    options.sourceLabel = "cugeo-proj-usd-point-pipeline-benchmark-v1";
    options.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    options.maximumQuantizationErrorMetres = 0.001;
    options.collectTimings = true;
    options.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
    options.publicationDurability = durability;
    return options;
}

cugeo_proj_usd::DevicePointTile inputFor(const SlotResources& slot, std::size_t rows)
{
    cugeo_proj_usd::DevicePointTile input;
    input.x = buffer(slot.x, rows);
    input.y = buffer(slot.y, rows);
    return input;
}

void validateOutputs(
    BatchMeasurement& measurement,
    const cugeo_proj_usd::detail::StrictUsdValidator* validator,
    const std::filesystem::path& directory,
    std::size_t tileCount
)
{
    if (validator == nullptr)
    {
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t tile = 0; tile < tileCount; ++tile)
    {
        validator->validate(
            optionsFor(directory, tile).outputPath
        );
    }
    measurement.validationMilliseconds += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
}

BatchMeasurement runSerial(
    cugeo_proj_usd::PointTileExporter& exporter,
    const std::shared_ptr<BenchmarkResources>& resources,
    const std::filesystem::path& directory,
    std::size_t rows,
    std::size_t tileCount,
    cugeo_proj_usd::PublicationDurability durability,
    const cugeo_proj_usd::detail::StrictUsdValidator* validator
)
{
    BatchMeasurement measurement;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t tile = 0; tile < tileCount; ++tile)
    {
        const SlotResources& slot = resources->slots[0];
        const cugeo_proj_usd::PointTileResult result = exporter.exportTile(
            resources->plan,
            resources->prepared,
            slot.workspace,
            inputFor(slot, rows),
            reinterpret_cast<std::uintptr_t>(slot.stream),
            optionsFor(directory, tile, durability)
        );
        if (result.authoredCount != rows || result.failedCount != 0)
        {
            fail("serial benchmark export violated the all-valid contract");
        }
        if (result.publicationDurable !=
            (durability == cugeo_proj_usd::PublicationDurability::dataAndDirectory))
        {
            fail("serial benchmark export contradicted its durability policy");
        }
        addResult(measurement, result);
        if (tile == 0)
        {
            measurement.firstSubmittedTileMilliseconds =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start
                ).count();
        }
    }
    validateOutputs(measurement, validator, directory, tileCount);
    measurement.wallMilliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
    return measurement;
}

BatchMeasurement runPipeline(
    cugeo_proj_usd::PointTilePipeline& pipeline,
    const std::shared_ptr<BenchmarkResources>& resources,
    const std::filesystem::path& directory,
    std::size_t rows,
    std::size_t tileCount,
    cugeo_proj_usd::PublicationDurability durability,
    const cugeo_proj_usd::detail::StrictUsdValidator* validator
)
{
    BatchMeasurement measurement;
    std::vector<cugeo_proj_usd::PointTileExportTicket> tickets;
    tickets.reserve(tileCount);
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t tile = 0; tile < tileCount; ++tile)
    {
        const std::size_t resourceIndex = tile % resources->slots.size();
        if (tile >= resources->slots.size())
        {
            tickets[tile - resources->slots.size()].waitForDeviceCopy();
        }
        const SlotResources& slot = resources->slots[resourceIndex];
        tickets.push_back(pipeline.submitTile(
            resources->plan,
            resources->prepared,
            slot.workspace,
            inputFor(slot, rows),
            reinterpret_cast<std::uintptr_t>(slot.stream),
            optionsFor(directory, tile, durability),
            resources
        ));
    }
    for (std::size_t tile = 0; tile < tickets.size(); ++tile)
    {
        const cugeo_proj_usd::PointTileResult result = tickets[tile].wait();
        if (result.authoredCount != rows || result.failedCount != 0)
        {
            fail("pipeline benchmark export violated the all-valid contract");
        }
        if (result.publicationDurable !=
            (durability == cugeo_proj_usd::PublicationDurability::dataAndDirectory))
        {
            fail("pipeline benchmark export contradicted its durability policy");
        }
        addResult(measurement, result);
        if (tile == 0)
        {
            measurement.firstSubmittedTileMilliseconds =
                tickets[tile].completionLatencyMilliseconds();
        }
    }
    pipeline.flush();
    validateOutputs(measurement, validator, directory, tileCount);
    measurement.wallMilliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
    return measurement;
}

void requireEquivalent(
    const std::filesystem::path& serialDirectory,
    const std::filesystem::path& pipelineDirectory,
    std::size_t tileCount
)
{
    for (std::size_t tile = 0; tile < tileCount; ++tile)
    {
        const std::filesystem::path serial = optionsFor(serialDirectory, tile).outputPath;
        const std::filesystem::path pipeline = optionsFor(pipelineDirectory, tile).outputPath;
        if (!filesEqual(serial, pipeline))
        {
            fail("serial and overlapped pipeline assets are not byte-identical");
        }
    }
}

void writeMeasurement(std::ostream& output, const BatchMeasurement& value)
{
    output << std::setprecision(17)
           << "{\"wall_ms\":" << value.wallMilliseconds
           << ",\"first_submitted_tile_ms\":" << value.firstSubmittedTileMilliseconds
           << ",\"device_setup_ms_sum\":" << value.deviceSetupMilliseconds
           << ",\"projection_ms_sum\":" << value.projectionMilliseconds
           << ",\"representation_ms_sum\":" << value.representationMilliseconds
           << ",\"device_to_host_ms_sum\":" << value.deviceToHostMilliseconds
           << ",\"authoring_queue_wait_ms_sum\":" << value.authoringQueueWaitMilliseconds
           << ",\"usd_authoring_ms_sum\":" << value.usdAuthoringMilliseconds
           << ",\"usdc_save_ms_sum\":" << value.usdcSaveMilliseconds
           << ",\"publication_ms_sum\":" << value.publicationMilliseconds
           << ",\"durability_ms_sum\":" << value.durabilityMilliseconds
           << ",\"validation_ms_sum\":" << value.validationMilliseconds
           << ",\"output_bytes\":" << value.outputBytes << '}';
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
    const std::vector<double>& serial,
    const std::vector<double>& pipeline,
    const std::vector<double>& serialFirstTile,
    const std::vector<double>& pipelineFirstTile,
    std::size_t rows,
    std::size_t tiles,
    std::uintmax_t outputBytes,
    const MemoryTracker& memory
)
{
    const double serialMedian = percentile(serial, 0.5);
    const double pipelineMedian = percentile(pipeline, 0.5);
    const double serialP975 = percentile(serial, 0.975);
    const double pipelineP975 = percentile(pipeline, 0.975);
    const double points = static_cast<double>(rows) * static_cast<double>(tiles);
    const double serialFirstTileMedian = percentile(serialFirstTile, 0.5);
    const double pipelineFirstTileMedian = percentile(pipelineFirstTile, 0.5);
    const std::uint64_t hostPeakBytes = hostPeakRssBytes();
    const std::optional<std::uint64_t> deviceProcessPeak =
        memory.deviceProcessPeakBytes();
    if (hostPeakBytes < memory.hostPeakRssBaselineBytes ||
        memory.deviceMinimumFreeBytes > memory.deviceFreeBaselineBytes)
    {
        fail("peak memory measurements contradict their baselines");
    }
    std::cout << std::setprecision(17)
              << "{\"schema\":" << jsonString(schema) << ','
              << "\"kind\":\"summary\",\"serial_median_ms\":"
              << serialMedian << ",\"pipeline_median_ms\":" << pipelineMedian
              << ",\"median_ratio_pipeline_over_serial\":"
              << pipelineMedian / serialMedian
              << ",\"serial_p97_5_ms\":" << serialP975
              << ",\"pipeline_p97_5_ms\":" << pipelineP975
              << ",\"marginal_p97_5_ratio_pipeline_over_serial\":"
              << pipelineP975 / serialP975
              << ",\"serial_median_points_per_second\":"
              << points * 1000.0 / serialMedian
              << ",\"pipeline_median_points_per_second\":"
              << points * 1000.0 / pipelineMedian
              << ",\"serial_median_output_bytes_per_second\":"
              << static_cast<double>(outputBytes) * 1000.0 / serialMedian
              << ",\"pipeline_median_output_bytes_per_second\":"
              << static_cast<double>(outputBytes) * 1000.0 / pipelineMedian
              << ",\"serial_median_first_submitted_tile_ms\":"
              << serialFirstTileMedian
              << ",\"pipeline_median_first_submitted_tile_ms\":"
              << pipelineFirstTileMedian
              << ",\"output_bytes_per_batch\":" << outputBytes
              << ",\"output_bytes_per_point\":"
              << static_cast<double>(outputBytes) / points
              << ",\"host_peak_rss_bytes\":" << hostPeakBytes
              << ",\"host_peak_rss_delta_bytes\":"
              << hostPeakBytes - memory.hostPeakRssBaselineBytes
              << ",\"device_lane_min_free_bytes\":"
              << memory.deviceMinimumFreeBytes
              << ",\"device_lane_free_delta_bytes\":"
              << memory.deviceFreeBaselineBytes - memory.deviceMinimumFreeBytes
              << (deviceProcessPeak.has_value()
                      ? ",\"device_process_peak_bytes\":" +
                            std::to_string(*deviceProcessPeak)
                      : std::string())
              << "}\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 6 || argc > 8)
    {
        std::cerr << "usage: " << argv[0]
                  << " OUTPUT_DIR ROWS TILES WARMUPS EVEN_SAMPLES"
                     " [none|data-and-directory] [disabled|strict]\n";
        return 2;
    }
    try
    {
        const std::filesystem::path outputRoot = std::filesystem::absolute(argv[1]);
        const std::size_t rows = positiveSize(argv[2], "ROWS");
        const std::size_t tiles = positiveSize(argv[3], "TILES");
        const std::size_t warmups = positiveSize(argv[4], "WARMUPS");
        const std::size_t samples = positiveSize(argv[5], "EVEN_SAMPLES");
        const cugeo_proj_usd::PublicationDurability durability = argc >= 7
            ? durabilityPolicy(argv[6])
            : cugeo_proj_usd::PublicationDurability::none;
        const ValidationPolicy requestedValidation = argc >= 8
            ? validationPolicy(argv[7])
            : ValidationPolicy::disabled;
        const char* benchmarkSchema = "cugeo.proj.usd.point-pipeline-benchmark.v1";
        const char* validationPolicyName = requestedValidation == ValidationPolicy::strict
            ? "all-openusd-validators-strict"
            : "disabled";
        const char* storageSyncPolicy =
            durability == cugeo_proj_usd::PublicationDurability::dataAndDirectory
            ? "fsync-data-and-directory"
            : "save-and-reopen-no-fsync";
        if ((samples % 2) != 0)
        {
            fail("EVEN_SAMPLES must be even so A/B launch order is balanced");
        }
        std::filesystem::create_directories(outputRoot / "serial");
        std::filesystem::create_directories(outputRoot / "pipeline");
        const StorageIdentity outputStorage = storageIdentity(outputRoot);
        const auto unavailable =
            [benchmarkSchema, storageSyncPolicy, validationPolicyName](const char* reason) {
            std::cout << "{\"schema\":" << jsonString(benchmarkSchema) << ','
                      << "\"kind\":\"unavailable\",\"reason\":"
                      << jsonString(reason) << ",\"storage_sync_policy\":"
                      << jsonString(storageSyncPolicy) << ",\"validation_policy\":"
                      << jsonString(validationPolicyName) << "}\n";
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
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS)
        {
            return unavailable("CUDA primary context unavailable");
        }
        if (cuCtxSetCurrent(context) != CUDA_SUCCESS)
        {
            cuDevicePrimaryCtxRelease(device);
            return unavailable("CUDA primary context unavailable");
        }

        MemoryTracker memory(0);

        int exitCode = 1;
        try
        {
            std::vector<double> longitude(rows);
            std::vector<double> latitude(rows);
            for (std::size_t index = 0; index < rows; ++index)
            {
                const std::size_t column = index % 4096;
                const std::size_t row = (index / 4096) % 4096;
                longitude[index] = 2.95 + static_cast<double>(column) * 0.00002;
                latitude[index] = 48.80 + static_cast<double>(row) * 0.00002;
            }

            const auto preparationStart = std::chrono::steady_clock::now();
            auto resources = std::make_shared<BenchmarkResources>();
            resources->context = context;
            cugeo_proj_error error{ sizeof(error), 0, {} };
            cugeo_proj_plan_options planOptions{
                sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
            };
            checkCugeoProj(
                cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  resources->plan.output(), &error),
                error,
                "cugeo_proj_plan_create(benchmark)"
            );
            checkCugeoProj(
                cugeo_proj_prepare_cuda(
                    resources->plan,
                    reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,
                    resources->prepared.output(),
                    &error
                ),
                error,
                "cugeo_proj_prepare_cuda(benchmark)"
            );
            for (SlotResources& slot : resources->slots)
            {
                checkCugeoProj(
                    cugeo_proj_workspace_create_for_count(
                        resources->prepared, rows, 0, 0, nullptr,  slot.workspace.output(), &error
                    ),
                    error,
                    "cugeo_proj_workspace_create_for_count(benchmark)"
                );
                checkCuda(
                    cudaMalloc(reinterpret_cast<void**>(&slot.x), rows * sizeof(double)),
                    "cudaMalloc(benchmark x)"
                );
                checkCuda(
                    cudaMalloc(reinterpret_cast<void**>(&slot.y), rows * sizeof(double)),
                    "cudaMalloc(benchmark y)"
                );
                checkCuda(
                    cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags(benchmark)"
                );
                checkCuda(
                    cudaMemcpyAsync(
                        slot.x,
                        longitude.data(),
                        rows * sizeof(double),
                        cudaMemcpyHostToDevice,
                        slot.stream
                    ),
                    "cudaMemcpyAsync(benchmark x)"
                );
                checkCuda(
                    cudaMemcpyAsync(
                        slot.y,
                        latitude.data(),
                        rows * sizeof(double),
                        cudaMemcpyHostToDevice,
                        slot.stream
                    ),
                    "cudaMemcpyAsync(benchmark y)"
                );
                checkCuda(cudaStreamSynchronize(slot.stream), "cudaStreamSynchronize(input)");
            }
            cugeo_proj_usd::PointTileExporter serialExporter(
                reinterpret_cast<std::uintptr_t>(context), rows
            );
            cugeo_proj_usd::PointTilePipeline pipeline(
                reinterpret_cast<std::uintptr_t>(context), rows, 2
            );
            std::unique_ptr<cugeo_proj_usd::detail::StrictUsdValidator> validator;
            if (requestedValidation == ValidationPolicy::strict)
            {
                validator = std::make_unique<cugeo_proj_usd::detail::StrictUsdValidator>();
            }
            const std::size_t validationRuleCount =
                validator == nullptr ? 0 : validator->profile().ruleCount;
            const std::string validationRuleDigest = validator == nullptr
                ? "none"
                : validator->profile().sortedRuleNamesFnv1a64;
            const double preparationMilliseconds =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - preparationStart
                ).count();
            memory.sample();

            cudaDeviceProp properties{};
            checkCuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
            int driverVersion = 0;
            int runtimeVersion = 0;
            checkCuda(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion");
            checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");
            const std::string planExplain = explain(
                resources->plan.get(),
                cugeo_proj_plan_explain,
                "cugeo_proj_plan_explain(benchmark)"
            );
            const std::string preparedExplain = explain(
                resources->prepared.get(),
                cugeo_proj_prepared_explain,
                "cugeo_proj_prepared_explain(benchmark)"
            );
            const bool releaseSamplingFloorMet = warmups >= 20 && samples >= 102;
            const bool adapterManifestMatchesArchitectures =
                CUGEO_PROJ_USD_ADAPTER_MANIFEST_MATCHES_ARCHITECTURES != 0;
            const std::string recordedPowerClockControls = powerClockControls();
#if defined(__linux__)
            utsname host{};
            const std::string hostIdentity = uname(&host) == 0
                ? std::string(host.nodename) + " " + host.sysname + " " + host.release +
                    " " + host.machine
                : "unavailable";
#else
            const std::string hostIdentity = "unavailable";
#endif
            std::cout << std::setprecision(17)
                      << "{\"schema\":" << jsonString(benchmarkSchema) << ','
                      << "\"kind\":\"identity\",\"release_sampling_floor_met\":"
                      << (releaseSamplingFloorMet ? "true" : "false")
                      << ",\"cugeo_proj_version\":" << jsonString(cugeo_proj_version())
                      << ",\"adapter_version\":" << jsonString(cugeo_proj_usd::version())
                      << ",\"adapter_cuda_artifact_id\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_ARTIFACT_ID)
                      << ",\"adapter_cuda_architectures\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_ARCHITECTURES)
                      << ",\"adapter_cuda_source_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_SOURCE_SHA256)
                      << ",\"adapter_cuda_header_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_HEADER_SHA256)
                      << ",\"adapter_cuda_manifest_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256)
                      << ",\"benchmark_source_sha256\":"
                      << jsonString(CUGEO_PROJ_USD_BENCHMARK_SOURCE_SHA256)
                      << ",\"adapter_manifest_matches_architectures\":"
                      << (adapterManifestMatchesArchitectures ? "true" : "false")
                      << ",\"usd_exchange_version\":"
                      << jsonString(usdex::core::version())
                      << ",\"openusd_pxr_version\":" << PXR_VERSION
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
                      << jsonString(recordedPowerClockControls)
                      << ",\"rows_per_tile\":" << rows
                      << ",\"tiles_per_batch\":" << tiles
                      << ",\"warmups\":" << warmups
                      << ",\"paired_samples\":" << samples
                      << ",\"dtype\":\"float64-soa\",\"validity\":\"all-valid\","
                         "\"corpus\":\"deterministic-zone31-grid-v1\","
                         "\"corpus_digest_algorithm\":\"fnv1a64\","
                         "\"corpus_fnv1a64\":"
                      << jsonString(hexadecimal(fnv1a(longitude, latitude)))
                      << ",\"timed_boundary\":"
                      << jsonString(
                             validator == nullptr
                                 ? "device-resident-export-through-reopen"
                                 : "device-resident-export-through-strict-validation"
                         )
                      << ",\"first_submitted_tile_boundary\":"
                         "\"device-resident-export-through-reopen\","
                         "\"planning_allocation_input_transfer_included\":false,"
                         "\"output_materialization_included\":true,"
                         "\"validation_enabled\":"
                      << (validator == nullptr ? "false" : "true")
                      << ",\"validation_policy\":" << jsonString(validationPolicyName)
                      << ",\"validation_rule_count\":" << validationRuleCount
                      << ",\"validation_rules_digest_algorithm\":"
                      << jsonString(validator == nullptr ? "none" : "fnv1a64")
                      << ",\"validation_rules_fnv1a64\":"
                      << jsonString(validationRuleDigest)
                      << ",\"validation_timing_included\":"
                      << (validator == nullptr ? "false" : "true")
                      << ",\"stream_count\":2,"
                         "\"output_encoding\":\"usdc\","
                         "\"storage_sync_policy\":"
                      << jsonString(storageSyncPolicy) << ','
                      << "\"durability_timing_included\":"
                      << (durability == cugeo_proj_usd::PublicationDurability::dataAndDirectory
                              ? "true"
                              : "false")
                      << ','
                      << "\"pinned_allocation_policy\":\"cudaHostAllocPortable-foreign-vtarray\","
                         "\"writer_concurrency\":1,"
                         "\"host_peak_memory_measured\":true,"
                         "\"device_process_peak_memory_measured\":"
                      << (memory.deviceProcessPeakAvailable() ? "true" : "false")
                      << ",\"device_process_peak_memory_method\":"
                      << jsonString(memory.deviceProcessPeakMethod()) << ','
                      << "\"device_memory_observation_scope\":\"lane-global-free-memory\","
                         "\"memory_measurement_method\":"
                         "\"linux-getrusage-maxrss-and-cuda-meminfo-boundary-minimum\","
                         "\"host_peak_rss_baseline_bytes\":"
                      << memory.hostPeakRssBaselineBytes
                      << ",\"device_free_baseline_bytes\":"
                      << memory.deviceFreeBaselineBytes
                      << ",\"device_total_memory_bytes\":"
                      << memory.deviceTotalBytes << ','
                      << "\"serial_strategy\":\"single-pinned-foreign-vtarray-slot\","
                         "\"pipeline_strategy\":\"two-pinned-foreign-vtarray-slots-serialized-writer\","
                         "\"output_root\":"
                      << jsonString(outputRoot.string())
                      << ",\"output_filesystem_type\":"
                      << jsonString(outputStorage.filesystemType)
                      << ",\"output_device\":" << jsonString(outputStorage.device)
                      << ","
                         "\"preparation_ms\":"
                      << preparationMilliseconds << "}\n";

            for (std::size_t warmup = 0; warmup < warmups; ++warmup)
            {
                if ((warmup % 2) == 0)
                {
                    (void)runSerial(
                        serialExporter,
                        resources,
                        outputRoot / "serial",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                    (void)runPipeline(
                        pipeline,
                        resources,
                        outputRoot / "pipeline",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                }
                else
                {
                    (void)runPipeline(
                        pipeline,
                        resources,
                        outputRoot / "pipeline",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                    (void)runSerial(
                        serialExporter,
                        resources,
                        outputRoot / "serial",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                }
                requireEquivalent(
                    outputRoot / "serial", outputRoot / "pipeline", tiles
                );
                memory.sample();
            }

            std::vector<double> serialWall;
            std::vector<double> pipelineWall;
            std::vector<double> serialFirstTile;
            std::vector<double> pipelineFirstTile;
            serialWall.reserve(samples);
            pipelineWall.reserve(samples);
            serialFirstTile.reserve(samples);
            pipelineFirstTile.reserve(samples);
            std::uintmax_t outputBytes = 0;
            for (std::size_t sample = 0; sample < samples; ++sample)
            {
                BatchMeasurement serial;
                BatchMeasurement overlapped;
                const bool serialFirst = (sample % 2) == 0;
                if (serialFirst)
                {
                    serial = runSerial(
                        serialExporter,
                        resources,
                        outputRoot / "serial",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                    overlapped = runPipeline(
                        pipeline,
                        resources,
                        outputRoot / "pipeline",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                }
                else
                {
                    overlapped = runPipeline(
                        pipeline,
                        resources,
                        outputRoot / "pipeline",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                    serial = runSerial(
                        serialExporter,
                        resources,
                        outputRoot / "serial",
                        rows,
                        tiles,
                        durability,
                        validator.get()
                    );
                }
                requireEquivalent(
                    outputRoot / "serial", outputRoot / "pipeline", tiles
                );
                memory.sample();
                if (serial.outputBytes != overlapped.outputBytes || serial.outputBytes == 0)
                {
                    fail("benchmark strategies produced inconsistent output byte counts");
                }
                if (outputBytes != 0 && outputBytes != serial.outputBytes)
                {
                    fail("benchmark output byte count changed between paired samples");
                }
                outputBytes = serial.outputBytes;
                serialWall.push_back(serial.wallMilliseconds);
                pipelineWall.push_back(overlapped.wallMilliseconds);
                serialFirstTile.push_back(serial.firstSubmittedTileMilliseconds);
                pipelineFirstTile.push_back(overlapped.firstSubmittedTileMilliseconds);
                std::cout << "{\"schema\":" << jsonString(benchmarkSchema) << ','
                          << "\"kind\":\"paired-sample\",\"index\":"
                          << sample << ",\"first\":"
                          << jsonString(serialFirst ? "serial" : "pipeline")
                          << ",\"serial\":";
                writeMeasurement(std::cout, serial);
                std::cout << ",\"pipeline\":";
                writeMeasurement(std::cout, overlapped);
                std::cout << ",\"ratio_pipeline_over_serial\":"
                          << overlapped.wallMilliseconds / serial.wallMilliseconds
                          << ",\"outputs_byte_identical\":true}\n";
            }
            emitSummary(
                benchmarkSchema,
                serialWall,
                pipelineWall,
                serialFirstTile,
                pipelineFirstTile,
                rows,
                tiles,
                outputBytes,
                memory
            );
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
        std::cerr << "cugeo-proj-usd benchmark failure: " << error.what() << '\n';
        return 1;
    }
}
