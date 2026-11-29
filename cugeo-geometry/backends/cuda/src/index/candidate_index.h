// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Provider-private candidate-index strategy seam. Strategies produce only a
// conservative stream of original build-row IDs; exact predicates and metrics
// remain in their existing cugeo-geometry-cuda authorities.

#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::index {

enum class CandidateIndexKind : std::uint32_t {
    Unpruned = 0,
    BinaryBvh = 1,
    PackedStr = 2,
    Quadtree = 3,
};

enum class CandidateOperationShape : std::uint32_t {
    EnvelopeOverlap = 1,
    ExpandedEnvelope = 2,
};

enum class CandidateFamilyShape : std::uint32_t {
    Point = 1,
    GeneralBounds = 2,
};

enum class CandidateDeclineReason : std::uint32_t {
    None = 0,
    Empty = 1,
    Nonfinite = 2,
    DegenerateExtent = 3,
    Shape = 6,
    Capacity = 7,
    Unavailable = 8,
    ConstructionFailed = 10,
    Cancelled = 11,
};

enum class CandidateStatus : std::uint32_t {
    Success = 0,
    Done = 1,
    BadView = 2,
    BadQuery = 3,
    Capacity = 4,
    DeviceError = 5,
    Cancelled = 6,
    // A bounded traversal slice consumed work but emitted no rows. The cursor
    // remains active so its caller can checkpoint cancellation before retry.
    Progress = 7,
};

struct CandidateBox {
    double xmin;
    double ymin;
    double xmax;
    double ymax;
};

struct CandidateOwnerIdentity {
    std::uint64_t geometry_hi = 0;
    std::uint64_t geometry_lo = 0;
    std::uint64_t row_domain_hi = 0;
    std::uint64_t row_domain_lo = 0;
};

bool same_owner(const CandidateOwnerIdentity&,
                const CandidateOwnerIdentity&) noexcept;

// The direct work one candidate-index call submitted: custom kernel
// launches, CUB primitive calls (each may launch several kernels), and
// device-to-host reads with their bytes. A batch cursor counts every
// primitive call it attempts except one execute refuses as
// CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID (executed, candidate_batch.cuh), so a call whose
// CUDA query or dispatch fails still counts; the packed STR build
// (check_primitive, packed_str_build.cuh) counts only the primitive calls
// that complete.
struct CandidateWork {
    std::uint64_t kernel_launches = 0;
    std::uint64_t primitive_calls = 0;
    std::uint64_t scalar_reads = 0;
    std::uint64_t d2h_bytes = 0;
};

struct CandidateBuildTelemetry {
    CandidateIndexKind selected = CandidateIndexKind::Unpruned;
    CandidateDeclineReason decline = CandidateDeclineReason::None;
    std::uint64_t view_generation = 0;
    std::uint64_t original_rows = 0;
    std::uint64_t active_rows = 0;
    std::uint64_t build_scratch_bytes = 0;
    std::uint64_t retained_bytes = 0;
    std::uint64_t build_peak_bytes = 0;
    std::uint64_t nodes = 0;
    std::uint64_t leaves = 0;
    std::uint64_t depth = 0;
    // What this build submitted, failed builds included.
    CandidateWork work{};
};

struct CandidateTraversalTelemetry {
    std::uint64_t visited_nodes = 0;
    std::uint64_t visited_leaves = 0;
    std::uint64_t candidate_rows = 0;
    std::uint64_t pages = 0;
    std::uint64_t capacity_retries = 0;
};

struct CandidateConsumerTelemetry {
    std::uint64_t refinement_rows = 0;
    std::uint64_t exact_match_rows = 0;
};

struct CandidateTelemetry {
    CandidateBuildTelemetry build{};
    CandidateTraversalTelemetry traversal{};
    CandidateConsumerTelemetry consumer{};
};

// Adds only cumulative counters. Immutable build facts must match exactly.
// False means overflow or an attempt to combine different immutable views.
bool accumulate_candidate_telemetry(CandidateTelemetry*,
                                    const CandidateTelemetry&) noexcept;

struct CandidateIndexView;

struct CandidateCursorRequirements {
    std::uint64_t bytes = 0;
    std::uint64_t alignment = 1;
};

// How one batch cursor schedules its traversal work. Every choice publishes
// the same pairs in the same order (the differential forces each one and
// switches between them mid-cursor); only throughput differs. Zero fields
// select the strategy's measured defaults, so a default-constructed schedule
// is the production policy. This is per-cursor state, never a process
// global.
enum class CandidateBatchWalk : std::uint32_t {
    Automatic = 0,
    Thread = 1,       // one thread per query
    Cooperative = 2,  // a strategy-sized lane group per query
};

// The largest power of two at most `lanes`, 0 for 0: the scale of resident
// lanes (multiprocessors × threads per multiprocessor, as batch::hardware
// in candidate_batch.cuh reads them) that packed STR's schedule, the quadtree
// directory's leaf limit, and the plain quadtree walk's cooperative limit
// (above its floor) and sort threshold are stated in, so devices of equal
// lanes get equal schedules.
inline constexpr std::uint64_t lane_scale(std::uint64_t lanes) noexcept {
    std::uint64_t scale = lanes ? 1 : 0;
    while (scale && scale <= lanes / 2) scale <<= 1;
    return scale;
}

struct CandidateBatchSchedule {
    CandidateBatchWalk walk = CandidateBatchWalk::Automatic;
    std::uint32_t reserved = 0;
    // Automatic only: pages whose chunk has at most this many queries use
    // the cooperative walk.
    std::uint64_t cooperative_limit = 0;
    // Chunks of at least this many queries are traversed in Morton order of
    // their centers; UINT64_MAX never sorts.
    std::uint64_t sort_threshold = 0;
};

// Which pairs a batch cursor publishes.
enum class CandidateBatchResult : std::uint32_t {
    // The strategy's candidate sequence: exactly what its single-query
    // cursor publishes for each query.
    Candidates = 0,
    // Point strategies with an attached point directory only: the subsequence
    // of Candidates whose point lies in the closed query box (exact
    // refinement fused into the traversal).
    ExactPoints = 1,
    // Point strategies with an attached point directory only: every point of
    // each directory cell the query box touches, in ascending Morton order
    // (a whole-cell superset of ExactPoints).
    CellSuperset = 2,
};

// How a batch cursor pages. Continuation: candidate_batch_cursor_next reads
// each page's size and continuation from the device. Planned: one plan per
// query range of at most candidate_batch_plan_limit queries reads the
// range's total once, and every page of the plan is then submitted without a
// device read (Candidates results only).
enum class CandidateBatchPaging : std::uint32_t {
    Continuation = 0,
    Planned = 1,
};

// The most queries one plan covers, and one continuation page's chunk: a
// planned cursor's storage holds one plan's starts, strategy state and
// active list, so it is bounded whatever the query count.
inline constexpr std::uint64_t candidate_batch_plan_limit =
    std::uint64_t{1} << 20;

// Many-query probe. `boxes` is caller-owned device memory holding `count`
// finite, ordered query boxes; it must stay alive and unmodified until the
// batch cursor is destroyed.
struct CandidateBatchQueries {
    const CandidateBox* boxes = nullptr;
    std::uint64_t count = 0;
    CandidateBatchSchedule schedule{};
    CandidateBatchResult result = CandidateBatchResult::Candidates;
    CandidateBatchPaging paging = CandidateBatchPaging::Continuation;
};

// One page of a plan: pairs [base, base + rows) of the `total` pairs the
// plan's queries from `first` concatenate, of which `selected` queries have
// candidates; `index` is the page's position in its plan. Every page but a
// plan's last holds the plan's capacity.
struct CandidateBatchPage {
    std::uint64_t first = 0;
    std::uint64_t selected = 0;
    std::uint64_t base = 0;
    std::uint64_t rows = 0;
    std::uint64_t index = 0;
    std::uint64_t total = 0;
};

// Exact resumable position of a batch cursor. The next page starts with the
// `skip`-th candidate (zero based, in single-query cursor order) of query
// `next_query`. `chunk` is a strategy scheduling hint only; it never changes
// which pairs are published or their order.
struct CandidateBatchContinuation {
    std::uint64_t next_query = 0;
    std::uint64_t skip = 0;
    std::uint64_t chunk = 0;
};

// Optional many-query extension of one strategy table. Batch output is the
// concatenation, in ascending query index, of exactly the candidate sequence
// the single-query cursor publishes for each query, as (query, row) pairs.
// `next` receives the committed continuation and replaces `*continuation`
// only when it returns Success, Done or Progress; every other status leaves
// it untouched. `initialize` and `next` add the work they submit to their
// CandidateWork, on failure too.
struct CandidateBatchOperations {
    // Writes the storage the cursor needs only on Success. Capacity: the
    // sizes overflow or a count is past the primitive's limits. BadView: the
    // view is invalid, or the primitive does not accept its device or
    // context. DeviceError: a query of the current device or context, or a
    // primitive size query, failed on CUDA.
    CandidateStatus (*requirements)(const CandidateIndexView&, std::uint64_t,
                                    CandidateBatchPaging,
                                    CandidateCursorRequirements*) noexcept;
    // Validates every query box on device before any page is published:
    // under Continuation paging with a read of the result, under Planned
    // paging without one (the first plan reads it).
    CandidateStatus (*initialize)(const CandidateIndexView&,
                                  CandidateBatchQueries, void*,
                                  std::uint64_t, void*,
                                  CandidateWork*) noexcept;
    CandidateStatus (*next)(const CandidateIndexView&, CandidateBatchQueries,
                            void*, std::uint64_t,
                            CandidateBatchContinuation*, std::uint64_t*,
                            std::uint64_t*, std::uint64_t, std::uint64_t*,
                            void*, CandidateWork*) noexcept;
    void (*destroy)(const CandidateIndexView&, void*, std::uint64_t,
                    void*) noexcept;
    // Planned paging; null when the strategy offers none. `plan` counts the
    // candidate sequence of each query of [first, first + count) on device
    // and reads their total into *total and the number of queries with
    // candidates into *selected (its one read: BadQuery when a query box
    // failed validation). `page` submits one page of the last plan
    // without reading the device and sets the caller's device word *fault
    // nonzero on a disagreement candidate_batch_cursor_page names.
    CandidateStatus (*plan)(const CandidateIndexView&, CandidateBatchQueries,
                            void*, std::uint64_t, std::uint64_t,
                            std::uint64_t, std::uint64_t*, std::uint64_t*,
                            void*, CandidateWork*) noexcept;
    CandidateStatus (*page)(const CandidateIndexView&, CandidateBatchQueries,
                            void*, std::uint64_t, const CandidateBatchPage&,
                            std::uint64_t*, std::uint64_t*, std::uint32_t*,
                            void*, CandidateWork*) noexcept;
};

// One immutable table belongs to one concrete strategy implementation. This
// is a per-view dispatch seam, not a process registry. Cursor storage is
// caller-owned and strategy-private so an STR stack and a quadtree path need
// not share a representation.
struct CandidateCursorOperations {
    CandidateCursorRequirements (*requirements)(
        const CandidateIndexView&) noexcept;
    CandidateStatus (*initialize)(const CandidateIndexView&, CandidateBox,
                                  void*, std::uint64_t, void*) noexcept;
    CandidateStatus (*next)(const CandidateIndexView&, void*, std::uint64_t,
                            std::uint64_t*, std::uint64_t, std::uint64_t*,
                            void*) noexcept;
    CandidateStatus (*telemetry)(const CandidateIndexView&, const void*,
                                 std::uint64_t, CandidateTelemetry*,
                                 void*) noexcept;
    void (*destroy)(const CandidateIndexView&, void*, std::uint64_t,
                    void*) noexcept;
    // Null when the strategy offers no many-query traversal.
    const CandidateBatchOperations* batch = nullptr;
};

struct CandidateViewLifetime {
    bool (*retain)(const CandidateIndexView&) noexcept;
    void (*release)(const CandidateIndexView&) noexcept;
};

// The view is immutable after publication. Lifetime hooks retain the complete
// payload owner, not merely the small host view object.
struct CandidateIndexView {
    CandidateIndexKind kind = CandidateIndexKind::Unpruned;
    CandidateOwnerIdentity owner{};
    std::uint64_t generation = 0;
    std::uint64_t original_rows = 0;
    std::uint64_t active_rows = 0;
    std::uint64_t retained_bytes = 0;
    const void* strategy_payload = nullptr;
    const CandidateCursorOperations* operations = nullptr;
    const CandidateViewLifetime* lifetime = nullptr;
};

enum class CandidateCursorState : std::uint32_t {
    Empty = 0,
    Active = 1,
    Done = 2,
    Terminal = 3,
};

// The common wrapper is the only continuation entry point. It authenticates
// and retains one snapshot at creation; next never accepts a replaceable view.
struct CandidateCursor {
    CandidateCursor() noexcept = default;
    CandidateCursor(const CandidateCursor&) = delete;
    CandidateCursor& operator=(const CandidateCursor&) = delete;
    CandidateCursor(CandidateCursor&&) noexcept;
    CandidateCursor& operator=(CandidateCursor&&) = delete;

    CandidateIndexView snapshot{};
    void* storage = nullptr;
    std::uint64_t storage_bytes = 0;
    CandidateCursorState state = CandidateCursorState::Empty;
    CandidateStatus terminal_status = CandidateStatus::BadView;
};

CandidateStatus create_candidate_cursor(
    const CandidateIndexView&, CandidateOwnerIdentity,
    std::uint64_t expected_generation, CandidateBox, void*, std::uint64_t,
    void*, CandidateCursor*) noexcept;
// output_count is required and is cleared on every rejected or failed call.
// A zero-capacity call is non-consuming and returns Capacity. Nonzero capacity
// requires output storage. Success must publish at least one row; Done may
// publish a final partial page or zero rows. Provider Capacity must be
// non-consuming and publish zero rows; it is the only retryable provider
// status that consumes no work. Progress publishes zero rows after consuming
// bounded traversal work and leaves the cursor active. Provider BadView and
// BadQuery are terminal after initialization.
CandidateStatus candidate_cursor_next(CandidateCursor*, std::uint64_t*,
                                      std::uint64_t, std::uint64_t*,
                                      void*) noexcept;
CandidateStatus candidate_cursor_telemetry(const CandidateCursor*,
                                           CandidateTelemetry*,
                                           void*) noexcept;
void destroy_candidate_cursor(CandidateCursor*, void*) noexcept;

// Many-query analogue of CandidateCursor over one retained snapshot. Paging
// states and statuses follow candidate_cursor_next exactly; each page is
// published into two parallel device arrays (query index, build row).
struct CandidateBatchCursor {
    CandidateBatchCursor() noexcept = default;
    CandidateBatchCursor(const CandidateBatchCursor&) = delete;
    CandidateBatchCursor& operator=(const CandidateBatchCursor&) = delete;
    CandidateBatchCursor(CandidateBatchCursor&&) noexcept;
    CandidateBatchCursor& operator=(CandidateBatchCursor&&) = delete;

    CandidateIndexView snapshot{};
    CandidateBatchQueries queries{};
    void* storage = nullptr;
    std::uint64_t storage_bytes = 0;
    CandidateBatchContinuation continuation{};
    std::uint64_t pages = 0;
    std::uint64_t candidate_rows = 0;
    // Planned paging: the last plan's first query, its queries with
    // candidates, page capacity, total pairs and pairs submitted.
    std::uint64_t plan_first = 0;
    std::uint64_t plan_selected = 0;
    std::uint64_t plan_capacity = 0;
    std::uint64_t plan_total = 0;
    std::uint64_t plan_submitted = 0;
    // Everything create and every next, plan and page submitted, failed
    // calls included.
    CandidateWork work{};
    CandidateCursorState state = CandidateCursorState::Empty;
    CandidateStatus terminal_status = CandidateStatus::BadView;
};

// The strategy's batch requirements query (CandidateBatchOperations). Success
// with {0, 0} when the view's strategy has no batch operations, or no planned
// paging when `paging` is Planned.
CandidateStatus candidate_batch_requirements(
    const CandidateIndexView&, std::uint64_t query_count,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept;
CandidateStatus create_candidate_batch_cursor(
    const CandidateIndexView&, CandidateOwnerIdentity,
    std::uint64_t expected_generation, CandidateBatchQueries, void*,
    std::uint64_t, void*, CandidateBatchCursor*) noexcept;
// Same page contract as candidate_cursor_next; both output arrays must hold
// `capacity` entries.
CandidateStatus candidate_batch_cursor_next(CandidateBatchCursor*,
                                            std::uint64_t* query_output,
                                            std::uint64_t* row_output,
                                            std::uint64_t capacity,
                                            std::uint64_t* output_count,
                                            void*) noexcept;
// Planned cursors only. Plans queries [first, first + count), count at most
// candidate_batch_plan_limit (BadQuery otherwise), in pages of `capacity`
// pairs, with one device read and synchronization, and returns the page
// count in *pages. A new plan replaces the last one, submitted or not; a
// plan of no pairs returns Done with *pages zero.
CandidateStatus candidate_batch_cursor_plan(CandidateBatchCursor*,
                                            std::uint64_t first,
                                            std::uint64_t count,
                                            std::uint64_t capacity,
                                            std::uint64_t* pages,
                                            void*) noexcept;
// Submits the next page of the last plan into both output arrays, which hold
// the plan's capacity, without reading the device: its pairs of query
// indices into the cursor's boxes and build rows, in the order
// candidate_batch_cursor_next publishes them. *output_count receives the
// page's pair count. Success while pages remain, Done for the last. The page
// sets the device word *fault nonzero, and its rows are unreliable, when a
// query it walks yields fewer candidates than planned for its slots on the
// page, more than its planned count (on the page holding its last planned
// slot), or when the straddling query's saved walk does not match the
// candidates published before it; queries planned with no candidates are not
// walked. Errors are terminal; BadQuery without a plan with pages remaining.
CandidateStatus candidate_batch_cursor_page(CandidateBatchCursor*,
                                            std::uint64_t* query_output,
                                            std::uint64_t* row_output,
                                            std::uint64_t* output_count,
                                            std::uint32_t* fault,
                                            void*) noexcept;
void destroy_candidate_batch_cursor(CandidateBatchCursor*, void*) noexcept;

}  // namespace cugeo_geometry_cuda::index
