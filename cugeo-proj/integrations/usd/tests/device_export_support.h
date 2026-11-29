// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/point_tile_exporter.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/transform.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace cugeo_proj_usd_test
{

[[noreturn]] inline void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

inline void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        fail(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

inline void checkCugeoProj(cugeo_proj_error_code result, const cugeo_proj_error& error, const char* operation)
{
    if (result != CUGEO_PROJ_SUCCESS)
    {
        fail(std::string(operation) + ": " + error.message);
    }
}

inline void prepareOutput(const std::filesystem::path& path)
{
    std::error_code error;
    if (std::filesystem::exists(path) &&
        (!std::filesystem::is_regular_file(path) || !std::filesystem::remove(path, error)))
    {
        fail("could not remove prior test output " + path.string() + ": " + error.message());
    }
    (void)cugeo_proj_usd::cleanupPointTileTemporary(path.string());
}

inline void requireNoPointTileArtifacts(
    const std::filesystem::path& output,
    const char* caseName
)
{
    const std::filesystem::path absolute = std::filesystem::absolute(output);
    const std::filesystem::path temporary = absolute.parent_path() /
        ("." + absolute.stem().string() + ".cugeo-proj-tile-tmp.usdc");
    const std::filesystem::path marker(temporary.string() + ".owner");
    if (std::filesystem::exists(absolute) || std::filesystem::exists(temporary) ||
        std::filesystem::exists(marker))
    {
        fail(std::string(caseName) + " left a published or temporary point asset");
    }
}

inline cugeo_proj_buffer buffer(void* data, std::size_t count)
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

inline cugeo_proj_buffer unusedBuffer()
{
    cugeo_proj_buffer result{};
    result.abi_size = sizeof(result);
    return result;
}

inline cugeo_proj_status_buffer statuses(std::uint8_t* data, std::size_t count)
{
    return cugeo_proj_status_buffer{
        sizeof(cugeo_proj_status_buffer),
        0,
        data,
        count,
        0,
        sizeof(std::uint8_t),
        count,
    };
}

inline void requireTimings(const cugeo_proj_usd::PointTileResult& result, const char* name)
{
    const auto& value = result.timings;
    const std::array<double, 10> fields = {
        value.deviceSetupMilliseconds,
        value.projectionMilliseconds,
        value.representationMilliseconds,
        value.deviceToHostMilliseconds,
        value.authoringQueueWaitMilliseconds,
        value.usdAuthoringMilliseconds,
        value.usdcSaveMilliseconds,
        value.publicationMilliseconds,
        value.durabilityMilliseconds,
        value.totalMilliseconds,
    };
    if (!std::all_of(fields.begin(), fields.end(), [](double field) {
            return std::isfinite(field) && field >= 0.0;
        }) || value.totalMilliseconds == 0.0)
    {
        fail(std::string(name) + " has invalid stage-separated timings");
    }
}

struct CuprojHandles
{
    cugeo::proj::detail::plan_handle plan;
    cugeo::proj::detail::prepared_handle prepared;
    cugeo::proj::detail::workspace_handle workspace;
};

struct DeviceStorage
{
    double* x = nullptr;
    double* y = nullptr;
    double* z = nullptr;
    std::uint8_t* validity = nullptr;
    std::int64_t* ids = nullptr;
    cudaStream_t stream = nullptr;

    ~DeviceStorage()
    {
        cudaStreamDestroy(stream);
        cudaFree(ids);
        cudaFree(validity);
        cudaFree(z);
        cudaFree(y);
        cudaFree(x);
    }
};

/// Allocates `count` doubles to `storage.x` and `storage.y` and creates a
/// non-blocking `storage.stream`; `storage` frees them. Throws
/// std::runtime_error on a CUDA error.
inline void allocateDeviceStorage(DeviceStorage& storage, std::size_t count)
{
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&storage.x), count * sizeof(double)),
        "cudaMalloc(x)"
    );
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&storage.y), count * sizeof(double)),
        "cudaMalloc(y)"
    );
    checkCuda(
        cudaStreamCreateWithFlags(&storage.stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags"
    );
}

/// Fails when `directory` holds a point tile publication temporary, a file
/// whose name contains `.cugeo-proj-tile-tmp`.
inline void requireNoTemporaryPointAssets(const std::filesystem::path& directory)
{
    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if (entry.path().filename().string().find(".cugeo-proj-tile-tmp") !=
            std::string::npos)
        {
            fail("atomic publication left a temporary USD asset behind");
        }
    }
}

/// Runs one device export test on the primary context of CUDA device 0.
///
/// `argv[1]` is the test's only argument; `body(context, argv[1])` runs with
/// that context current. Returns 0 when `body` returns and 1 when it throws,
/// after writing "cugeo-proj-usd <label> failure: <what>" to stderr. Returns 2
/// and writes `usage` to stderr on a wrong argument count. Returns 77, the
/// CTest skip code, and prints an UNTESTED line when the CUDA driver, a device
/// or the primary context is unavailable. The context is released before
/// return.
template <typename Body>
int runDeviceExportTest(
    int argc,
    char** argv,
    const char* usage,
    const char* label,
    Body body
)
{
    if (argc != 2)
    {
        std::cerr << usage << '\n';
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
        body(context, argv[1]);
        exitCode = 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cugeo-proj-usd " << label << " failure: " << error.what() << '\n';
    }

    cuCtxSetCurrent(nullptr);
    cuDevicePrimaryCtxRelease(device);
    return exitCode;
}

} // namespace cugeo_proj_usd_test
