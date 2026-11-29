// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_tile_pipeline.h>

#include <cuda.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cugeo_proj_usd
{
namespace
{

[[noreturn]] void throwDriver(CUresult result, const char* operation)
{
    const char* name = nullptr;
    const char* message = nullptr;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &message);
    throw std::runtime_error(
        std::string(operation) + ": " + (name == nullptr ? "CUDA_ERROR" : name) +
        (message == nullptr ? std::string() : std::string(" (") + message + ")")
    );
}

void checkDriver(CUresult result, const char* operation)
{
    if (result != CUDA_SUCCESS)
    {
        throwDriver(result, operation);
    }
}

class ScopedCudaContext
{
public:
    explicit ScopedCudaContext(CUcontext context)
    {
        checkDriver(cuCtxPushCurrent(context), "cuCtxPushCurrent(point tile worker)");
        pushed = true;
    }

    ~ScopedCudaContext()
    {
        if (pushed)
        {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }

    ScopedCudaContext(const ScopedCudaContext&) = delete;
    ScopedCudaContext& operator=(const ScopedCudaContext&) = delete;

private:
    bool pushed = false;
};

struct DevicePointTileSnapshot
{
    explicit DevicePointTileSnapshot(const DevicePointTile& input)
        : x(input.x), y(input.y)
    {
        if (input.inputValidity != nullptr)
        {
            inputValidity = *input.inputValidity;
            hasInputValidity = true;
        }
        if (input.z != nullptr)
        {
            z = *input.z;
            hasZ = true;
        }
        if (input.ids != nullptr)
        {
            ids = *input.ids;
            hasIds = true;
        }
    }

    DevicePointTile view() const
    {
        DevicePointTile result;
        result.x = x;
        result.y = y;
        result.inputValidity = hasInputValidity ? &inputValidity : nullptr;
        result.z = hasZ ? &z : nullptr;
        result.ids = hasIds ? &ids : nullptr;
        return result;
    }

    cugeo_proj_buffer x{};
    cugeo_proj_buffer y{};
    cugeo_proj_bitmap inputValidity{};
    cugeo_proj_buffer z{};
    cugeo_proj_buffer ids{};
    bool hasInputValidity = false;
    bool hasZ = false;
    bool hasIds = false;
};

} // namespace

class PointTileExportTicket::State
{
public:
    void markDeviceCopyComplete()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            deviceCopyComplete = true;
        }
        changed.notify_all();
    }

    void markComplete(PointTileResult value)
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            deviceCopyComplete = true;
            result = std::move(value);
            completedAt = Clock::now();
            complete = true;
        }
        changed.notify_all();
    }

    void markFailed(std::exception_ptr error)
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (!deviceCopyComplete)
            {
                deviceError = error;
                deviceCopyComplete = true;
            }
            finalError = error;
            completedAt = Clock::now();
            complete = true;
        }
        changed.notify_all();
    }

    bool pollDeviceCopy() const
    {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!deviceCopyComplete)
        {
            return false;
        }
        rethrow(deviceError);
        return true;
    }

    void waitDeviceCopy() const
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [this] { return deviceCopyComplete; });
        rethrow(deviceError);
    }

    bool pollComplete() const
    {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!complete)
        {
            return false;
        }
        rethrow(finalError);
        return true;
    }

    PointTileResult waitComplete() const
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [this] { return complete; });
        rethrow(finalError);
        return *result;
    }

    double completionLatencyMilliseconds() const
    {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!complete)
        {
            throw std::logic_error(
                "cannot inspect completion latency before point-tile export completion"
            );
        }
        rethrow(finalError);
        return std::chrono::duration<double, std::milli>(completedAt - submittedAt).count();
    }

private:
    using Clock = std::chrono::steady_clock;

    static void rethrow(const std::exception_ptr& error)
    {
        if (error)
        {
            std::rethrow_exception(error);
        }
    }

    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    bool deviceCopyComplete = false;
    bool complete = false;
    std::exception_ptr deviceError;
    std::exception_ptr finalError;
    std::optional<PointTileResult> result;
    const Clock::time_point submittedAt = Clock::now();
    Clock::time_point completedAt{};
};

PointTileExportTicket::PointTileExportTicket(std::shared_ptr<State> state) noexcept
    : m_state(std::move(state))
{
}

bool PointTileExportTicket::valid() const noexcept
{
    return static_cast<bool>(m_state);
}

bool PointTileExportTicket::isDeviceCopyComplete() const
{
    if (!m_state)
    {
        throw std::logic_error("cannot inspect an empty point-tile export ticket");
    }
    return m_state->pollDeviceCopy();
}

void PointTileExportTicket::waitForDeviceCopy() const
{
    if (!m_state)
    {
        throw std::logic_error("cannot wait on an empty point-tile export ticket");
    }
    m_state->waitDeviceCopy();
}

bool PointTileExportTicket::isComplete() const
{
    if (!m_state)
    {
        throw std::logic_error("cannot inspect an empty point-tile export ticket");
    }
    return m_state->pollComplete();
}

PointTileResult PointTileExportTicket::wait() const
{
    if (!m_state)
    {
        throw std::logic_error("cannot wait on an empty point-tile export ticket");
    }
    return m_state->waitComplete();
}

double PointTileExportTicket::completionLatencyMilliseconds() const
{
    if (!m_state)
    {
        throw std::logic_error(
            "cannot inspect completion latency for an empty point-tile export ticket"
        );
    }
    return m_state->completionLatencyMilliseconds();
}

class PointTilePipeline::Impl
{
public:
    enum class JobKind
    {
        projected,
        geocentric,
    };

    struct Job
    {
        JobKind kind = JobKind::projected;
        const cugeo_proj_plan* plan = nullptr;
        const cugeo_proj_prepared* prepared = nullptr;
        cugeo_proj_workspace* workspace = nullptr;
        cugeo_proj_geocentric_plan_v1 geocentricPlan{};
        const cugeo_proj_geocentric_prepared_v1* geocentricPrepared = nullptr;
        cugeo_proj_geocentric_workspace_v1* geocentricWorkspace = nullptr;
        DevicePointTileSnapshot input;
        std::uintptr_t stream = 0;
        PointTileOptions options;
        std::shared_ptr<const void> lifetimeOwner;
        std::shared_ptr<PointTileExportTicket::State> state;

        Job(
            JobKind kind,
            const DevicePointTile& input,
            PointTileOptions options,
            std::uintptr_t stream,
            std::shared_ptr<const void> lifetimeOwner,
            std::shared_ptr<PointTileExportTicket::State> state
        )
            : kind(kind),
              input(input),
              stream(stream),
              options(std::move(options)),
              lifetimeOwner(std::move(lifetimeOwner)),
              state(std::move(state))
        {
        }
    };

    Impl(
        std::uintptr_t cudaContextValue,
        std::size_t maximumRowsPerSlot,
        std::size_t slotCount
    )
        : context(reinterpret_cast<CUcontext>(cudaContextValue)),
          capacity(maximumRowsPerSlot),
          slots(slotCount)
    {
        if (context == nullptr || capacity == 0)
        {
            throw std::invalid_argument(
                "PointTilePipeline requires a CUDA context and positive per-slot capacity"
            );
        }
        if (slots != 2 && slots != 3)
        {
            throw std::invalid_argument("PointTilePipeline slot count must be two or three");
        }
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
        {
            throw std::invalid_argument(
                "PointTilePipeline CUDA context must be current during construction"
            );
        }

        exporters.reserve(slots);
        workers.reserve(slots);
        for (std::size_t index = 0; index < slots; ++index)
        {
            exporters.push_back(std::make_unique<PointTileExporter>(
                cudaContextValue, capacity
            ));
        }
        try
        {
            for (std::size_t index = 0; index < slots; ++index)
            {
                workers.emplace_back([this, index] { workerLoop(index); });
            }
        }
        catch (...)
        {
            {
                const std::lock_guard<std::mutex> lock(mutex);
                stopping = true;
            }
            workAvailable.notify_all();
            for (std::thread& worker : workers)
            {
                if (worker.joinable())
                {
                    worker.join();
                }
            }
            throw;
        }
    }

    ~Impl()
    {
        {
            std::unique_lock<std::mutex> lock(mutex);
            slotAvailable.wait(lock, [this] { return outstanding == 0; });
            stopping = true;
        }
        workAvailable.notify_all();
        for (std::thread& worker : workers)
        {
            if (worker.joinable())
            {
                worker.join();
            }
        }
    }

    std::shared_ptr<PointTileExportTicket::State> submitProjected(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        std::shared_ptr<const void> lifetimeOwner
    )
    {
        std::unique_lock<std::mutex> lock(mutex);
        slotAvailable.wait(lock, [this] { return stopping || outstanding < slots; });
        if (stopping)
        {
            throw std::logic_error("cannot submit to a stopping PointTilePipeline");
        }
        auto state = std::make_shared<PointTileExportTicket::State>();
        auto job = std::make_shared<Job>(
            JobKind::projected,
            input,
            options,
            stream,
            std::move(lifetimeOwner),
            state
        );
        job->plan = plan;
        job->prepared = prepared;
        job->workspace = workspace;
        ++outstanding;
        queue.push_back(std::move(job));
        lock.unlock();
        workAvailable.notify_one();
        return state;
    }

    std::shared_ptr<PointTileExportTicket::State> submitGeocentric(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        std::shared_ptr<const void> lifetimeOwner
    )
    {
        std::unique_lock<std::mutex> lock(mutex);
        slotAvailable.wait(lock, [this] { return stopping || outstanding < slots; });
        if (stopping)
        {
            throw std::logic_error("cannot submit to a stopping PointTilePipeline");
        }
        auto state = std::make_shared<PointTileExportTicket::State>();
        auto job = std::make_shared<Job>(
            JobKind::geocentric,
            input,
            options,
            stream,
            std::move(lifetimeOwner),
            state
        );
        job->geocentricPlan = plan;
        job->geocentricPrepared = prepared;
        job->geocentricWorkspace = workspace;
        ++outstanding;
        queue.push_back(std::move(job));
        lock.unlock();
        workAvailable.notify_one();
        return state;
    }

    void flush()
    {
        std::unique_lock<std::mutex> lock(mutex);
        slotAvailable.wait(lock, [this] { return outstanding == 0; });
        const std::exception_ptr error = firstFailure;
        lock.unlock();
        if (error)
        {
            std::rethrow_exception(error);
        }
    }

    std::size_t slotCount() const noexcept
    {
        return slots;
    }

    std::size_t capacityPerSlot() const noexcept
    {
        return capacity;
    }

private:
    void workerLoop(std::size_t slotIndex) noexcept
    {
        while (true)
        {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                workAvailable.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty())
                {
                    if (stopping)
                    {
                        return;
                    }
                    continue;
                }
                job = std::move(queue.front());
                queue.pop_front();
            }

            try
            {
                ScopedCudaContext currentContext(context);
                try
                {
                    const DevicePointTile input = job->input.view();
                    const auto deviceCopyComplete = [state = job->state] {
                        state->markDeviceCopyComplete();
                    };
                    PointTileResult result;
                    if (job->kind == JobKind::projected)
                    {
                        result = exporters[slotIndex]->exportTileWithCallbacks(
                            job->plan,
                            job->prepared,
                            job->workspace,
                            input,
                            job->stream,
                            job->options,
                            deviceCopyComplete,
                            job->lifetimeOwner
                        );
                    }
                    else
                    {
                        result = exporters[slotIndex]->exportGeocentricTileWithCallbacks(
                            job->geocentricPlan,
                            job->geocentricPrepared,
                            job->geocentricWorkspace,
                            input,
                            job->stream,
                            job->options,
                            deviceCopyComplete,
                            job->lifetimeOwner
                        );
                    }
                    job->state->markComplete(std::move(result));
                }
                catch (...)
                {
                    recordFailure(job, std::current_exception());
                }
                // Release the last retained owner, if any, while the job's CUDA
                // context is still current on this worker.
                job->lifetimeOwner.reset();
            }
            catch (...)
            {
                recordFailure(job, std::current_exception());
            }

            job.reset();
            {
                const std::lock_guard<std::mutex> lock(mutex);
                --outstanding;
            }
            slotAvailable.notify_all();
        }
    }

    void recordFailure(
        const std::shared_ptr<Job>& job,
        const std::exception_ptr& error
    ) noexcept
    {
        job->state->markFailed(error);
        const std::lock_guard<std::mutex> lock(mutex);
        if (!firstFailure)
        {
            firstFailure = error;
        }
    }

    CUcontext context = nullptr;
    std::size_t capacity = 0;
    std::size_t slots = 0;
    std::vector<std::unique_ptr<PointTileExporter>> exporters;
    std::vector<std::thread> workers;
    std::deque<std::shared_ptr<Job>> queue;
    std::mutex mutex;
    std::condition_variable workAvailable;
    std::condition_variable slotAvailable;
    std::size_t outstanding = 0;
    bool stopping = false;
    std::exception_ptr firstFailure;
};

PointTilePipeline::PointTilePipeline(
    std::uintptr_t cudaContext,
    std::size_t maximumRowsPerSlot,
    std::size_t slotCount
)
    : m_impl(std::make_unique<Impl>(cudaContext, maximumRowsPerSlot, slotCount))
{
}

PointTilePipeline::~PointTilePipeline() = default;

PointTileExportTicket PointTilePipeline::submitTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options,
    std::shared_ptr<const void> lifetimeOwner
)
{
    if (!lifetimeOwner)
    {
        throw std::invalid_argument("submitTile requires a non-null lifetimeOwner");
    }
    auto state = m_impl->submitProjected(
        plan,
        prepared,
        workspace,
        input,
        stream,
        options,
        std::move(lifetimeOwner)
    );
    return PointTileExportTicket(std::move(state));
}

PointTileExportTicket PointTilePipeline::submitGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options,
    std::shared_ptr<const void> lifetimeOwner
)
{
    if (!lifetimeOwner)
    {
        throw std::invalid_argument(
            "submitGeocentricTile requires a non-null lifetimeOwner"
        );
    }
    auto state = m_impl->submitGeocentric(
        plan,
        prepared,
        workspace,
        input,
        stream,
        options,
        std::move(lifetimeOwner)
    );
    return PointTileExportTicket(std::move(state));
}

void PointTilePipeline::flush()
{
    m_impl->flush();
}

std::size_t PointTilePipeline::slotCount() const noexcept
{
    return m_impl ? m_impl->slotCount() : 0;
}

std::size_t PointTilePipeline::capacityPerSlot() const noexcept
{
    return m_impl ? m_impl->capacityPerSlot() : 0;
}

} // namespace cugeo_proj_usd
