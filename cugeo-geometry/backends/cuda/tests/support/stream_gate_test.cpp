// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cuda::test_support::StreamGate: work ordered after a
// held gate waits for open(), work on another stream does not, destruction
// opens the gate on every path (unwind included), a gate destroyed before
// its stream reaches it leaves the host function valid state, one gate holds
// several streams and lets a stream pass that reaches it after open(), and a
// gate left closed expires at its limit instead of hanging the stream.
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace {
using cugeo::geometry::cuda::test_support::StreamGate;
using namespace std::chrono_literals;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
void cuda(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
}

struct Stream {
    cudaStream_t value{};
    Stream() { cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Event {
    cudaEvent_t value{};
    Event() { cuda(cudaEventCreateWithFlags(&value, cudaEventDisableTiming), "event"); }
    ~Event() { cudaEventDestroy(value); }
};

// A write ordered after the gate reaches a consumer stream only after open();
// unordered work on the consumer finishes while the gate holds.
void orders_work_behind_it() {
    Stream producer, consumer;
    Event produced, unordered, consumed;
    std::uint32_t* device = nullptr;
    std::uint32_t* host = nullptr;
    cuda(cudaMalloc(&device, sizeof(*device)), "device word");
    cuda(cudaMallocHost(&host, sizeof(*host)), "host word");
    cuda(cudaMemsetAsync(device, 0, sizeof(*device), producer.value), "clear");
    cuda(cudaStreamSynchronize(producer.value), "clear");
    *host = 0;
    {
        StreamGate gate(producer.value, 60s);
        expect(gate.wait_entered(), "the stream reaches the gate");
        cuda(cudaMemsetAsync(device, 0x2A, sizeof(*device), producer.value), "gated write");
        cuda(cudaEventRecord(produced.value, producer.value), "produced");
        cuda(cudaEventRecord(unordered.value, consumer.value), "unordered");
        cuda(cudaStreamWaitEvent(consumer.value, produced.value, 0), "order consumer");
        cuda(cudaMemcpyAsync(host, device, sizeof(*device), cudaMemcpyDeviceToHost, consumer.value), "read");
        cuda(cudaEventRecord(consumed.value, consumer.value), "consumed");
        cuda(cudaEventSynchronize(unordered.value), "work not ordered after the gate finishes");
        std::this_thread::sleep_for(50ms);
        expect(gate.held(), "the gate holds until opened");
        expect(cudaEventQuery(consumed.value) == cudaErrorNotReady, "ordered work waits for the gate");
        gate.open();
        cuda(cudaEventSynchronize(consumed.value), "ordered work runs after open");
        expect(!gate.expired() && !gate.held(), "an opened gate neither expires nor holds");
    }
    expect(*host == 0x2A2A2A2Au, "the consumer reads the gated write");
    cuda(cudaFreeHost(host), "free host word");
    cuda(cudaFree(device), "free device word");
}

// Leaving scope opens the gate, on normal exit and on unwind. The limit is
// far beyond the ctest timeout, so only the destructor can drain the stream.
void destruction_opens() {
    Stream stream;
    {
        StreamGate gate(stream.value, 600s);
        expect(gate.wait_entered(), "entered before scope exit");
    }
    cuda(cudaStreamSynchronize(stream.value), "drained after scope exit");
    bool unwound = false;
    try {
        StreamGate gate(stream.value, 600s);
        expect(gate.wait_entered(), "entered before the throw");
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error&) {
        unwound = true;
    }
    expect(unwound, "the throw unwound the gate");
    cuda(cudaStreamSynchronize(stream.value), "drained after unwind");
}

// A gate queued behind another and destroyed before its stream reaches it:
// its host function still runs on valid state and returns at once.
void destroyed_before_reached() {
    Stream stream;
    StreamGate first(stream.value, 600s);
    expect(first.wait_entered(), "the first gate holds the stream");
    {
        StreamGate second(stream.value, 600s);
        expect(!second.entered(), "the second gate is not reached while the first holds");
    }
    first.open();
    cuda(cudaStreamSynchronize(stream.value), "both host functions return");
}

// A gate holds every stream given to hold() until one open(); a gate opened
// before a stream reaches it lets the stream pass.
void deferred_holds() {
    Stream first, second;
    Event first_done, second_done;
    StreamGate gate(600s);
    expect(!gate.entered(), "a gate without a hold is not entered");
    cuda(gate.hold(first.value), "hold the first stream");
    cuda(gate.hold(second.value), "hold the second stream");
    cuda(cudaEventRecord(first_done.value, first.value), "first done");
    cuda(cudaEventRecord(second_done.value, second.value), "second done");
    expect(gate.wait_entered(), "a held stream reaches the gate");
    std::this_thread::sleep_for(50ms);
    expect(cudaEventQuery(first_done.value) == cudaErrorNotReady &&
               cudaEventQuery(second_done.value) == cudaErrorNotReady,
           "both streams wait for the gate");
    gate.open();
    cuda(cudaEventSynchronize(first_done.value), "the first stream passes after open");
    cuda(cudaEventSynchronize(second_done.value), "the second stream passes after open");

    StreamGate opened(600s);
    opened.open();
    cuda(opened.hold(first.value), "hold after open");
    cuda(cudaStreamSynchronize(first.value), "a gate opened before it is reached lets the stream pass");
    expect(opened.entered() && !opened.expired(), "the opened gate was reached and did not expire");
}

// A gate nobody opens returns at its limit and reports expiry.
void expires_at_limit() {
    Stream stream;
    StreamGate gate(stream.value, 100ms);
    expect(gate.wait_entered(), "entered");
    cuda(cudaStreamSynchronize(stream.value), "the stream drains at the limit");
    expect(gate.expired() && !gate.held(), "an unopened gate expires");
}

}  // namespace

int main() {
    orders_work_behind_it();
    destruction_opens();
    destroyed_before_reached();
    deferred_holds();
    expires_at_limit();
    std::puts("stream gate: passed");
    return 0;
}
