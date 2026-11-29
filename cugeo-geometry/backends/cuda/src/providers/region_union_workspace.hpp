// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the region union engine's device memory as context buffers
// (ContextWorkspace) and the engine's failure reasons as diagnostic text,
// shared by the providers that run the engine (buffers, overlays, unary
// unions), with their output columns and launch counts.
// Does not own: the engine (device/region_union.h) or what a provider
// publishes.

#include "cuda_cpp_internal.hpp"

#include "../device/region_union.h"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {

// Engine memory as context buffers. Released scratch can be reused on this
// workspace's stream, after its queued readers. Unused buffers stay alive
// until the next download drains the stream: their frees are not stream-ordered.
class ContextWorkspace final : public region_union::Workspace {
  public:
    ContextWorkspace(Context* c, cugeo_geometry_cuda_stats* stats) : c_(c), stats_(stats), start_(c->owned) {
        stream = static_cast<cudaStream_t>(c->stream);
    }
    void* allocate(uint64_t bytes) override {
        bytes = std::max<uint64_t>(bytes, 1);
        auto best = retired_.end();
        for (auto at = retired_.begin(); at != retired_.end(); ++at)
            if ((*at)->logical_bytes >= bytes && (*at)->logical_bytes - bytes <= bytes &&
                (best == retired_.end() || (*at)->logical_bytes < (*best)->logical_bytes))
                best = at;
        std::unique_ptr<Buffer> buffer;
        if (best == retired_.end()) {
            buffer = std::make_unique<Buffer>(c_, bytes);
        } else {
            static_cast<void>(c_->budget_room());
            buffer = std::move(*best);
            retired_.erase(best);
        }
        void* address = buffer->address;
        live_.emplace(address, std::move(buffer));
        note_peak();
        return address;
    }
    void release(void* pointer) override {
        const auto found = live_.find(pointer);
        if (found == live_.end()) return;
        retired_.push_back(std::move(found->second));
        live_.erase(found);
    }
    [[noreturn]] void fail(cudaError_t status, const char* message) override {
        throw Failure(device_status(status), message);
    }
    void drain() override {
        synchronize(c_);
        retired_.clear();
    }
    bool exhausted(const std::exception& failure) const override {
        const auto* refused = dynamic_cast<const Failure*>(&failure);
        return refused && refused->status == CUGEO_GEOMETRY_CUDA_CAPACITY;
    }
    void download(void* host, const void* device, uint64_t bytes) override {
        cuda_cpp::download(c_, host, device, bytes);
        synchronize(c_);
        retired_.clear();
        stats_->d2h_bytes += bytes;
        ++stats_->scalar_reads;
    }
    // Bytes the output holds, which are not scratch.
    void output_allocated(uint64_t bytes) { output_ = bytes; }
    // The largest footprint the run's scratch held at once.
    uint64_t scratch_peak() const { return peak_; }

  private:
    void note_peak() {
        const uint64_t added = c_->owned > start_ ? c_->owned - start_ : 0;
        peak_ = std::max(peak_, added > output_ ? added - output_ : 0);
    }
    Context* c_;
    cugeo_geometry_cuda_stats* stats_;
    uint64_t start_, output_ = 0, peak_ = 0;
    std::unordered_map<void*, std::unique_ptr<Buffer>> live_;
    std::vector<std::unique_ptr<Buffer>> retired_;
};

// Adds a workspace's launch and primitive counts to the call's statistics,
// on every exit.
struct Counted {
    ContextWorkspace& workspace;
    cugeo_geometry_cuda_stats* stats;
    ~Counted() {
        stats->kernel_launches += workspace.launches;
        stats->primitive_calls += workspace.primitive_calls;
    }
};

// An engine output column of `rows` rows in a new buffer.
template<class Owner> inline region_union::Output allocate_output(Context* c, uint64_t rows,
                                            const region_union::Totals& totals,
                                            Owner& buffer) {
    Layout layout;
    const auto coordinates = layout.slot(mul(totals.vertices, 32));
    const auto states = layout.slot(rows), families = layout.slot(rows),
               dimensions = layout.slot(rows);
    const auto row_parts = layout.slot(mul(add(rows, 1), 8));
    const auto part_rings = layout.slot(mul(add(totals.parts, 1), 8));
    const auto ring_coordinates = layout.slot(mul(add(totals.rings, 1), 8));
    buffer = std::make_unique<Buffer>(c, layout.bytes);
    auto& b = *buffer;
    return {at<uint8_t>(b, states),         at<uint8_t>(b, families),
            at<uint8_t>(b, dimensions),     at<uint64_t>(b, row_parts),
            at<uint64_t>(b, part_rings),    at<uint64_t>(b, ring_coordinates),
            at<double>(b, coordinates)};
}

// Why the engine refused a row, for a diagnostic.
inline const char* failure_reason(uint32_t failure) {
    switch (failure) {
        case region_union::kNodingMismatch:
            return "its noded offset curves cross inside an edge";
        case region_union::kUnlinkedNode:
            return "its result edges do not alternate around a node";
        case region_union::kSeveralShells:
            return "a maximal edge ring holds more than one shell";
        case region_union::kUnassignedHole:
            return "no shell contains one of its holes";
        case region_union::kCollapsedRing:
            return "an edge ring has fewer than 4 points";
        case region_union::kNumericRange:
            return "an exact predicate left the binary64 range";
        case region_union::kInvalidOperand:
            return "an operand is not a valid polygon (its rings overlap, cross or touch, or a "
                   "hole lies outside its shell)";
        case region_union::kAreaMismatch:
            return "its result area is inconsistent with the operand areas";
        default:
            return "the union failed";
    }
}


}  // namespace cugeo_geometry_cuda::cuda_cpp
