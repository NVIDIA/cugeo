// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/point_tile_exporter.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo_proj_usd
{

// A shareable handle for one submitted export. Device-copy completion means
// the caller's input buffers, stream, prepared transform, and workspace are no
// longer used by GPU work. The pipeline nevertheless retains lifetimeOwner
// until USD persistence has either completed or failed.
class PointTileExportTicket
{
public:
    PointTileExportTicket() noexcept = default;

    bool valid() const noexcept;
    bool isDeviceCopyComplete() const;
    void waitForDeviceCopy() const;
    bool isComplete() const;
    PointTileResult wait() const;

    // Return submission-to-final-completion latency in milliseconds. The
    // export must already be complete; a failed export rethrows its error.
    double completionLatencyMilliseconds() const;

private:
    friend class PointTilePipeline;
    class State;

    explicit PointTileExportTicket(std::shared_ptr<State> state) noexcept;

    std::shared_ptr<State> m_state;
};

// A bounded two- or three-slot U2 pipeline. Each slot owns independent CUDA
// scratch, pinned host arrays, and a worker. CUDA projection/copy phases may
// overlap, while adapter-owned OpenUSD authoring and persistence is serialized.
//
// submit* blocks when every slot is occupied, providing bounded backpressure.
// lifetimeOwner is mandatory and must jointly retain every borrowed resource
// reachable through plan/prepared/workspace/input/stream. Descriptor structs
// themselves are snapshotted by value at submission.
class PointTilePipeline
{
public:
    PointTilePipeline(
        std::uintptr_t cudaContext,
        std::size_t maximumRowsPerSlot,
        std::size_t slotCount = 2
    );
    ~PointTilePipeline();

    PointTilePipeline(const PointTilePipeline&) = delete;
    PointTilePipeline& operator=(const PointTilePipeline&) = delete;
    PointTilePipeline(PointTilePipeline&&) = delete;
    PointTilePipeline& operator=(PointTilePipeline&&) = delete;

    PointTileExportTicket submitTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        std::shared_ptr<const void> lifetimeOwner
    );

    PointTileExportTicket submitGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        std::shared_ptr<const void> lifetimeOwner
    );

    // Wait for every accepted export. If any background export failed, rethrow
    // the first failure after the pipeline is drained.
    void flush();

    std::size_t slotCount() const noexcept;
    std::size_t capacityPerSlot() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace cugeo_proj_usd
