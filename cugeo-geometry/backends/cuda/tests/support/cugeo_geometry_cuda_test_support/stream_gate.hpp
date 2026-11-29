// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// hold() queues a host function; open() or destruction releases all holds
// without waiting for streams. Shared state outlives the gate until callbacks
// finish. Timeout starts on callback entry and sets expired() before release,
// turning deadlocks into failures. The callback makes no CUDA calls.
// open() and state queries are thread-safe.
#include <cuda_runtime_api.h>

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

namespace cugeo::geometry::cuda::test_support {

class StreamGate {
public:
    explicit StreamGate(std::chrono::milliseconds limit = std::chrono::seconds(10))
        : state_(std::make_shared<State>(limit)) {}
    explicit StreamGate(cudaStream_t stream, std::chrono::milliseconds limit = std::chrono::seconds(10))
        : StreamGate(limit) {
        const cudaError_t status = hold(stream);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("StreamGate: cudaLaunchHostFunc failed: ") +
                                     cudaGetErrorString(status));
    }
    StreamGate(const StreamGate&) = delete;
    StreamGate& operator=(const StreamGate&) = delete;
    ~StreamGate() { open(); }

    cudaError_t hold(cudaStream_t stream) noexcept {
        auto* keep = new (std::nothrow) std::shared_ptr<State>(state_);
        if (!keep) return cudaErrorMemoryAllocation;
        const cudaError_t status = cudaLaunchHostFunc(stream, &StreamGate::wait, keep);
        if (status != cudaSuccess) delete keep;
        return status;
    }
    void open() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->opened = true;
        state_->changed.notify_all();
    }
    bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds(5)) const {
        std::unique_lock<std::mutex> lock(state_->mutex);
        return state_->changed.wait_for(lock, timeout, [this] { return state_->entered; });
    }
    bool entered() const { return read([](const State& s) { return s.entered; }); }
    bool held() const { return read([](const State& s) { return s.holding > 0; }); }
    bool expired() const { return read([](const State& s) { return s.expired; }); }

private:
    struct State {
        explicit State(std::chrono::milliseconds value) : limit(value) {}
        const std::chrono::milliseconds limit;
        std::mutex mutex;
        std::condition_variable changed;
        bool entered = false, opened = false, expired = false;
        int holding = 0;
    };

    template <class Read>
    bool read(Read field) const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return field(*state_);
    }

    static void CUDART_CB wait(void* data) {
        const std::unique_ptr<std::shared_ptr<State>> keep(static_cast<std::shared_ptr<State>*>(data));
        State& state = **keep;
        std::unique_lock<std::mutex> lock(state.mutex);
        state.entered = true;
        ++state.holding;
        state.changed.notify_all();
        if (!state.changed.wait_for(lock, state.limit, [&state] { return state.opened; })) state.expired = true;
        --state.holding;
        state.changed.notify_all();
    }

    std::shared_ptr<State> state_;
};

class GateOpener {
public:
    GateOpener(StreamGate& gate, std::chrono::milliseconds deadline)
        : thread_([this, &gate, deadline] {
              std::unique_lock<std::mutex> lock(mutex_);
              changed_.wait_for(lock, deadline, [this] { return told_; });
              opened_ = true;
              gate.open();
          }) {}
    GateOpener(const GateOpener&) = delete;
    GateOpener& operator=(const GateOpener&) = delete;
    ~GateOpener() { open(); thread_.join(); }
    void open() {
        { std::lock_guard<std::mutex> lock(mutex_); told_ = true; }
        changed_.notify_all();
    }
    bool opened() const { std::lock_guard<std::mutex> lock(mutex_); return opened_; }
private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool told_ = false, opened_ = false;
    std::thread thread_;
};

}  // namespace cugeo::geometry::cuda::test_support
