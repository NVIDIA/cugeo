// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: region_union::run, the sequencing of the union on one stream: the
// noder takes the curves to noded edges (region_union_noder.cuh), each
// edge's depth is probed (and the probed edges handed to an observer), then
// the assembly links result edges into rings, places holes and writes
// polygons. Failing rows are recorded per row (RowStatus) at each failure
// check; the run then stops (OnFailure::kStop) or drops those rows and
// goes on, restarting the assembly when a check after the depths fails.
// The host reads only the sizes it must allocate by, each with the failure
// words of the checks made since the last read, in one download
// (segments/readback.h): every pass between a check and its read is safe on
// any row's data, and a check's failure is acted on before the sizes read
// with it are used.
// The noder is the run's (Options::noder): the floating noder, or the
// snap-rounding noder, which snaps the curves first.
// Does not own: the passes (region_union_{noder,snap,depth,propagate,rings,
// polygons,areas}.cu), running a column a range of rows at a time
// (region_union_ranges.cu), running failing rows again
// (region_union_renode.cu) or what a caller does with failing rows.
#include "region_union_noder.cuh"
#include "region_union_operand_sides.cuh"

#include "segments/readback.h"

#include <cassert>
#include <optional>
#include <vector>

namespace cugeo_geometry_cuda::region_union {
namespace {

using namespace detail;

struct NonzeroDirection {
    const int8_t* direction;
    __device__ bool operator()(uint64_t k) const { return direction[k] != 0; }
};
struct ShellRing {
    const Ring* rings;
    __device__ bool operator()(uint64_t r) const { return rings[r].hole == 0; }
};
struct FreeHole {
    const Ring* rings;
    const uint32_t* label_shells;
    __device__ bool operator()(uint64_t r) const {
        return rings[r].hole != 0 && label_shells[rings[r].max_label] == 0;
    }
};

// Readback words: the failure word of each check ((row << 4) | failure,
// all ones while no row failed it), then the counts read with them.
constexpr int kChecks = 0;    // words 0-6: assembly and paired-area checks
constexpr int kStages = 7;
constexpr int kCount = 7;     // the size a stage allocates by
constexpr int kTally = 8;     // rows whose depths propagate
constexpr int kImproper = 9;  // uncertified edges
constexpr int kFamily = 10;   // the output rows' CUGEO_GEOMETRY_CUDA_FAMILY_* bits, then those of the
                              // rows that are not NULL (the low, then the high half)
constexpr int kFree = 11;     // holes whose maximal ring has no shell
constexpr int kBlocks = 12;   // the noded edges' blocks
constexpr int kVertices = 13; // the output column's vertices
constexpr int kChunks = 14;   // the chunks of the rings classified by chunks
constexpr int kObserved = 15; // the edge observer's counts (kObservedCounts words)
static_assert(kChecks + kStages <= kCount && kChunks < kObserved &&
              kObserved + kObservedCounts <= segments::Readback::kWords);

__global__ void stopped_kernel(uint32_t* status, uint64_t rows, uint32_t stage) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(gridDim.x) * blockDim.x)
        if ((status[r] >> 8) > stage) status[r] = kRowOk;
}

class Runner {
  public:
    Runner(const Curves& in, const Selection& selection, Workspace& ws, OutputSink& sink,
           EdgeObserver* observer, const Options& options, OutputSink* failed_sink)
        : in_(in),
          selection_(selection),
          ws_(ws),
          sink_(sink),
          failed_sink_(failed_sink),
          observer_(observer),
          options_(options),
          max_points_(options.max_points < kIndexPoints ? options.max_points : kIndexPoints),
          arena_(ws),
          read_(ws) {}

    // The noding and the depths, then the edges selected and read with the
    // depths' check; the observer sees the probed edges of a run that
    // passed it.
    Result run() {
        result_.ranges = 1;
        row_status_ = sink_.row_status(in_.rows);
        if (row_status_ == nullptr) row_status_ = arena_.get<uint32_t>(in_.rows);
        if (step(read_.fill(kChecks, kStages, 0xff)) || step(read_.fill(kImproper, 1, 0)) ||
            (in_.rows && step(cudaMemsetAsync(row_status_, 0xff, in_.rows * sizeof(uint32_t),
                                              ws_.stream))) ||
            exceeds(in_.points) || node() || exceeds(runs_.points) || exceeds(runs_.lines) ||
            probe() || select_edges())
            return result_;
        const bool stopped = read();
        result_.depth.improper = read_[kImproper];
        if (stopped) return result_;
        // Rows dropped at the depths' check: their edges are no result edges.
        if (dropped_ && (select_edges() || read())) return result_;
        if (observe()) return result_;
        if (!assemble() && observing_) fetch();
        return result_;
    }

  private:
    bool step(int status) {
        if (status != 0 && result_.cuda_status == 0) result_.cuda_status = status;
        return result_.cuda_status != 0;
    }
    bool step(cudaError_t status) { return step(int(status)); }
    uint64_t* launches() { return &ws_.launches; }

    // Over the segment index's width (points, or noded edges, which the
    // sectors number in 31 bits): fewer rows at once (region_union_ranges.cu).
    bool exceeds(uint64_t count) {
        if (count <= max_points_ && in_.rows <= kIndexRows) return false;
        result_.exceeds_points = true;
        return true;
    }

    // Where the passes before the next failure check record failing rows.
    Failures failures() {
        assert(checks_ < uint32_t(kStages));
        return {read_.word(kChecks + checks_), row_status_, checks_ + 1};
    }
    // A failure check: the passes queued since the last one are its passes;
    // its failure word is read with the next sizes (read()).
    void check() { ++checks_; }

    // Reads the words, then settles the checks made since the last read in
    // order: the first one any row fails gives Result its lowest failure.
    // True when the run stops there (kStop), or when the assembly restarts
    // without the failing rows (kDropRows, a check after the depths).
    bool read() { return fetch() || settle(); }
    // One download of the words, the observer's counts among them while it
    // waits for them.
    bool fetch() {
        read_.fetch();
        if (!observing_) return false;
        observing_ = false;
        uint64_t counts[kObservedCounts];
        for (int i = 0; i < kObservedCounts; ++i) counts[i] = read_[kObserved + i];
        return step(observer_->counted(counts, ws_));
    }
    // read() on the words of the last fetch, for checks whose passes all ran
    // before it.
    bool settle() {
        dropped_ = false;
        while (settled_ < checks_) {
            const uint32_t stage = ++settled_;
            const uint64_t word = read_[kChecks + int(stage) - 1];
            if (word == kNone64) continue;
            if (result_.failure == kNone) {
                result_.failed_row = word >> 4;
                result_.failure = uint32_t(word & 15u);
                result_.failed_stage = stage;
            }
            const uint32_t last = checks_;
            settled_ = checks_;
            if (options_.on_failure == OnFailure::kStop) {
                // The run stops at `stage`: what the later checks found
                // (made, or queued ahead of their check) is not part of it.
                if (stage < uint32_t(kStages))
                    step(stop_statuses(row_status_, in_.rows, stage, ws_.stream, launches()));
                return true;
            }
            // Rows failing this check or a later one read with it are dropped
            // (each row's failures depend on that row alone). The words of
            // the later checks are cleared too: passes queued ahead of their
            // check may have written them, and the restart makes them again.
            if (step(read_.fill(kChecks + int(stage) - 1, kStages - int(stage) + 1, 0xff)) ||
                step(drop_rows(runs_, row_status_, direction_, ws_.stream, launches())))
                return true;
            dropped_ = true;
            return last > 1;
        }
        return false;
    }

    bool node() {
        auto* line_of = arena_.get<uint64_t>(in_.points);
        if (step(assign_lines(in_.curve_points, in_.curves, in_.points, line_of, ws_.stream,
                              launches())))
            return true;
        curves_ = {reinterpret_cast<const Point*>(in_.xy), in_.curve_points, in_.row_curves,
                   line_of, in_.rows, in_.curves, in_.points, in_.states};
        source_ = curves_;
        if (options_.noder == Noder::kSnapRounding) {
            Lines snapped;
            if (step(SnapRounder(options_).snap(curves_, arena_, snapped,
                                                            frame_unit_)))
                return true;
            curves_ = snapped;
            frame_.binary_unit = frame_unit_;
            if (exceeds(curves_.points)) return true;
        }
        NodedEdges edges;
        if (options_.noder == Noder::kTolerance) {
            if (step(noder_.node_tolerance(curves_, options_.tolerance, failures(), arena_,
                                            edges))) return true;
        } else if (options_.noder == Noder::kDecimal) {
            if (step(SnapRounder(options_).node_decimal(
                curves_, options_.decimal_scale, failures(), arena_, edges))) return true;
        } else if (step(noder_.node(curves_, frame_, arena_, edges))) return true;
        runs_ = edges.runs;
        run_curve_ = edges.run_curve;
        frame_ = edges.frame;
        return false;
    }

    // A floating attempt fails every row with noded edges that meet anywhere
    // but at an edge end both share before any depth is found: one depth per
    // edge holds only on a planar arrangement, and the probes need not meet
    // the contact. Weighted, that validation shares certification's index
    // and pass over the rows' segment pairs.
    // Depths propagate along certified edges (region_union_propagate.cu);
    // the rows that cannot propagate, and rows of at most
    // Options::ray_row_points points, take a ray per edge over their blocks.
    // The sectors around nodes are found before the segment tree is built,
    // so the two never hold memory at once, and the tree is released before
    // the blocks are built. The depths are check 1.
    bool probe() {
        direction_ = arena_.get<int8_t>(runs_.lines);
        observed_.depths = observer_ ? arena_.get<int8_t>(2 * runs_.lines) : nullptr;
        Scope depth(ws_);
        const bool floating = options_.noder == Noder::kFloating;
        if (selection_.composition == Composition::kOperandSides) {
            if (floating) {
                Scope validation(ws_);
                if (step(noder_.validate(curves_, {runs_, run_curve_, frame_}, failures(),
                                         validation)))
                    return true;
            }
            OperandSides labels;
            if (step(probe_operand_sides(in_, source_, {runs_, run_curve_, frame_},
                     selection_.operands, options_, depth, labels, direction_,
                     observed_.depths, failures()))) return true;
            if (!options_.strict) {
                row_lines_ = arena_.get<uint32_t>(in_.rows);
                if (step(count_result_lines(runs_, labels, row_lines_, ws_))) return true;
            }
            check();
            return false;
        }
        if (observer_) observed_.representative = arena_.get<uint64_t>(runs_.lines);
        auto* row_ok = depth.get<uint8_t>(in_.rows);
        auto& stats = result_.depth;
        const auto strategy = options_.depth;
        Sectors sectors;
        sectors.list = depth.get<uint64_t>(runs_.lines);
        // The edges' blocks, for rows that cast block rays, counted with the
        // tally (built only when such rows exist).
        RowBlocks blocks;
        blocks.row_blocks = depth.get<uint64_t>(in_.rows + 1);
        if (step(cudaMemsetAsync(direction_, 0, runs_.lines, ws_.stream)) ||
            (observed_.depths &&
             step(cudaMemsetAsync(observed_.depths, 0, 2 * runs_.lines, ws_.stream))) ||
            step(guard_rows(curves_, runs_, row_ok, ws_.stream, launches())) ||
            (strategy == DepthStrategy::kBlockRays &&
             step(cudaMemsetAsync(row_ok, 0, in_.rows, ws_.stream))) ||
            step(ray_rows(runs_, options_.ray_row_points, row_ok, ws_.stream, launches())) ||
            step(count_equal(row_ok, in_.rows, 1, read_.word(kTally), ws_.stream, launches())) ||
            step(list_propagating(runs_, row_ok, sectors.list, read_.word(kCount), ws_)) ||
            step(count_row_blocks(runs_, blocks, ws_)) ||
            step(read_.copy(kBlocks, blocks.row_blocks + in_.rows)))
            return true;
        read_.fetch();
        stats.block_rows = in_.rows - read_[kTally];
        sectors.count = read_[kCount];
        blocks.count = read_[kBlocks];
        if (step(sector_depths(runs_, run_curve_, in_.weights,
                               options_.sector_chunk_runs ? options_.sector_chunk_runs : 1, depth,
                               sectors)))
            return true;
        if (sectors.count || (floating && runs_.lines)) {
            Scope tree(ws_);
            SegmentIndex index;
            Certification certified{tree.get<uint8_t>(runs_.lines), read_.word(kImproper)};
            uint8_t* validated = floating ? tree.get<uint8_t>(in_.rows) : nullptr;
            if ((validated && step(noder_.validation_rows(curves_, validated, failures(), ws_))) ||
                step(build_segment_index(runs_, tree, index)) ||
                (!index.usable && step(cudaErrorInvalidValue)) ||
                step(noder_.certify({runs_, run_curve_, frame_}, index, row_ok, validated,
                                    failures(), certified, ws_)))
                return true;
            if (sectors.count &&
                ((strategy == DepthStrategy::kTreeRays &&
                  step(cudaMemsetAsync(certified.uncertified, 1, runs_.lines, ws_.stream))) ||
                 step(propagate_depths(runs_, index, sectors, options_.ray_warps, run_curve_,
                                       in_.weights, selection_.rule, certified.uncertified,
                                       direction_, observed_, failures(), ws_, stats))))
                return true;
        }
        if (stats.block_rows) {
            Scope rays(ws_);
            if (step(build_row_blocks(runs_, rays, blocks)) ||
                step(probe_runs(runs_, blocks.blocks, blocks.row_blocks, run_curve_,
                                in_.weights, selection_.rule, row_ok, direction_, observed_,
                                failures(), ws_.stream, launches())))
                return true;
        }
        check();
        return false;
    }

    // The observer sees every probed edge before rings are linked.
    bool observe() {
        if (!observer_) return false;
        ProbedEdges edges{reinterpret_cast<const double*>(runs_.xy), runs_.line_points,
                          runs_.row_lines, direction_, observed_.depths, runs_.rows, runs_.lines};
        edges.representative = observed_.representative;
        edges.run_curve = run_curve_;
        edges.weights = in_.weights;
        edges.unit = frame_unit_;
        observing_ = true;
        return step(read_.fill(kObserved, kObservedCounts, 0)) ||
               step(observer_->probed(edges, read_.word(kObserved), ws_));
    }

    // An assembly attempt's memory and its result edges (the runs with a
    // direction), counted into the readback.
    bool select_edges() {
        assembly_.emplace(ws_);
        edges_ = assembly_->get<uint64_t>(runs_.lines);
        return step(segments::select_indices(runs_.lines, NonzeroDirection{direction_}, edges_,
                                              read_.word(kCount), ws_));
    }

    // Rings, then polygons. A restart (kDropRows) follows a failing check
    // and passes it, as rows are independent: at most five weighted restarts,
    // or six paired restarts including the stage-7 operand-area check.
    bool assemble() {
        for (bool first = true;; first = false) {
            if (!first) {
                checks_ = settled_ = 1;
                if (select_edges() || read()) return true;
            }
            if (!(link() || rings() || polygons())) return false;
            if (result_.cuda_status != 0 || options_.on_failure == OnFailure::kStop) return true;
        }
    }

    // Checks 2 and 3; read with the rings' count.
    bool link() {
        auto& a = *assembly_;
        edge_count_ = read_[kCount];
        const uint64_t end_count = 2 * edge_count_;
        ends_ = a.get<End>(end_count);
        next_max_ = a.get<uint64_t>(edge_count_);
        max_label_ = a.get<uint64_t>(edge_count_);
        next_min_ = a.get<uint64_t>(edge_count_);
        min_label_ = a.get<uint64_t>(edge_count_);
        const auto bytes = edge_count_ * sizeof(uint64_t);
        if (step(write_ends(runs_, edges_, edge_count_, direction_, ends_, ws_.stream,
                            launches())) ||
            step(sort_ends(ends_, end_count, ws_)) ||
            step(cudaMemsetAsync(next_max_, 0xff, bytes, ws_.stream)) ||
            step(link_maximal(ends_, end_count, next_max_, failures(), ws_.stream, launches())))
            return true;
        check();
        if (step(cycle_labels(next_max_, edge_count_, max_label_, ws_)) ||
            step(cudaMemsetAsync(next_min_, 0xff, bytes, ws_.stream)) ||
            step(link_minimal(ends_, end_count, max_label_, next_min_, failures(), ws_.stream,
                              launches())))
            return true;
        check();
        return step(cycle_labels(next_min_, edge_count_, min_label_, ws_));
    }

    // Checks 4 and 5; the walk's read with the ring points and the chunks
    // of the rings classified by chunks, the ring records' with the shells'
    // count. The ordering policy picks each ring's start edge and the rings'
    // order (region_union_order.cu).
    bool rings() {
        auto& a = *assembly_;
        const auto ordering = options_.ordering;
        leaders_ = a.get<uint64_t>(edge_count_);
        auto* position = ordering == OrderingPolicy::kEdgeOrder ? nullptr
                                                                : a.get<uint64_t>(edge_count_);
        if (step(select_ring_starts(ordering, next_max_, max_label_, min_label_, edge_count_,
                                    position, leaders_, read_.word(kCount), ws_)) ||
            read())
            return true;
        ring_count_ = read_[kCount];
        auto* edge_offset = a.get<uint64_t>(edge_count_);
        ring_offsets_ = a.get<uint64_t>(ring_count_ + 1);
        auto* ring_of = a.get<uint64_t>(edge_count_);
        auto* chunked = a.get<uint8_t>(ring_count_);
        if (step(order_ring_starts(ordering, leaders_, ring_count_, max_label_, position,
                                   edge_count_, ws_)) ||
            step(read_.fill(kChunks, 1, 0)) ||
            step(walk_rings(runs_, edges_, leaders_, ring_count_, next_min_, min_label_,
                            edge_offset, ring_offsets_, chunked, read_.word(kChunks), ring_of,
                            edge_count_, failures(), ws_.stream, launches())))
            return true;
        check();
        if (step(exclusive_sum(ring_offsets_, ring_count_ + 1, ws_)) ||
            step(read_.copy(kCount, ring_offsets_ + ring_count_)) || read())
            return true;
        ring_points_ = read_[kCount];
        ring_xy_ = a.get<Point>(ring_points_);
        rings_ = a.get<Ring>(ring_count_);
        if (step(write_ring_points(runs_, edges_, edge_count_, direction_, min_label_, ring_of,
                                   leaders_, starts_at_second_point(ordering), ring_offsets_,
                                   edge_offset, ring_xy_, ws_)) ||
            step(classify_rings(runs_, edges_, leaders_, ring_count_, max_label_,
                                ring_offsets_, ring_xy_, chunked, read_[kChunks], rings_,
                                failures(), ws_)))
            return true;
        check();
        return false;
    }

    // Check 6, read with the shells, the free holes, the rows' families and
    // (for a column) the vertices. The passes up to the ring order run on
    // the shells' count still on the device, as if no hole were free, and
    // are read with check 5; free holes (holes whose maximal ring has no
    // shell) are then placed, the rings ordered again and read again.
    bool polygons() {
        auto& a = *assembly_;
        auto* shells = a.get<uint64_t>(ring_count_);
        auto* label_shells = a.get<uint32_t>(edge_count_);
        auto* label_shell = a.get<uint64_t>(edge_count_);
        auto* free_holes = a.get<uint64_t>(ring_count_);
        auto* row_shells = a.get<uint64_t>(in_.rows + 1);
        auto* key = a.get<uint64_t>(ring_count_);
        auto* order = a.get<uint64_t>(ring_count_);
        double* areas = sink_.row_areas(in_.rows);
        uint64_t* sizes = areas ? nullptr : a.get<uint64_t>(ring_count_ + 1);
        auto* family_mask = reinterpret_cast<uint32_t*>(read_.word(kFamily));
        // CUDA hosts are little-endian: the second half is the high one.
        auto* present_mask = family_mask + 1;
        // The ring order, and for a column the ring sizes and the vertices.
        const auto order_rings = [&] {
            return step(sort_rings(key, order, ring_count_, ws_)) ||
                   (sizes && (step(ring_sizes(rings_, order, ring_count_, sizes, ws_.stream,
                                              launches())) ||
                              step(exclusive_sum(sizes, ring_count_ + 1, ws_)) ||
                              step(read_.copy(kVertices, sizes + ring_count_))));
        };
        if (step(cudaMemsetAsync(label_shells, 0, edge_count_ * sizeof(uint32_t), ws_.stream)) ||
            step(label_rings(rings_, ring_count_, label_shells, label_shell, ws_.stream,
                             launches())) ||
            step(segments::select_indices(ring_count_, ShellRing{rings_}, shells,
                                          read_.word(kCount), ws_)) ||
            step(segments::select_indices(ring_count_, FreeHole{rings_, label_shells},
                                          free_holes, read_.word(kFree), ws_)) ||
            step(row_shell_offsets(rings_, shells, read_.word(kCount), in_.rows, row_shells,
                                   ws_.stream, launches())) ||
            step(read_.fill(kFamily, 1, 0)) ||
            step(row_families(row_shells, row_lines_, in_.states, in_.rows, family_mask,
                              present_mask, ws_.stream, launches())) ||
            step(hole_keys(rings_, ring_count_, label_shells, label_shell, options_.ordering,
                           key, failures(), ws_.stream, launches())) ||
            order_rings() || read())
            return true;
        const uint64_t shell_count = read_[kCount];
        const uint64_t free_count = read_[kFree];
        if (free_count) {
            if (step(place_free_holes(rings_, ring_xy_, ring_points_, shells, shell_count,
                                      row_shells, in_.rows, free_holes, free_count,
                                      options_.chunk_pairs, free_hole_key(options_.ordering),
                                      key, failures(), ws_)))
                return true;
            check();
            if (order_rings() || read()) return true;
        } else {
            check();
            if (settle()) return true;
        }
        // Snapped rows are assembled in their grids' units.
        if (frame_unit_ &&
            step(unscale_ring_points(rings_, ring_count_, ring_offsets_, ring_points_,
                                     frame_unit_, ring_xy_, ws_.stream, launches())))
            return true;
        if (frame_.decimal_scale &&
            step(unscale_decimal_ring_points(rings_, ring_count_, ring_offsets_, ring_points_,
                                               frame_.decimal_scale, ring_xy_, ws_)))
            return true;
        bool areas_written = false;
        if (selection_.composition == Composition::kOperandSides && options_.paired_area_check) {
            double* measured = areas ? areas : a.get<double>(in_.rows);
            auto* operands = a.get<double>(2 * in_.rows);
            if (step(write_areas(rings_, ring_xy_, order, ring_count_, shells, shell_count,
                                 row_shells, in_.rows, in_.states, row_status_, measured, ws_)) ||
                step(operand_areas(in_, selection_.operands, operands, ws_)) ||
                step(check_operand_areas(in_.rows, in_.states, row_status_, operands, measured,
                                          failures(), ws_))) return true;
            check();
            if (read()) return true;
            areas_written = areas != nullptr;
        }
        result_.family_mask = uint32_t(read_[kFamily]);
        result_.present_family_mask = uint32_t(read_[kFamily] >> 32);
        // Areas in place of the column: no ring offsets, and the vertices
        // the column would hold are the ring points.
        if (areas) {
            result_.totals = {shell_count, ring_count_, ring_points_};
            return !areas_written && step(write_areas(rings_, ring_xy_, order, ring_count_, shells, shell_count,
                                    row_shells, in_.rows, in_.states, row_status_, areas, ws_));
        }
        result_.totals = {shell_count, ring_count_, read_[kVertices]};
        // A run whose failing rows run again writes elsewhere until they have.
        OutputSink& column = failed_sink_ && result_.failure != kNone ? *failed_sink_ : sink_;
        const Output out = column.allocate(result_.totals);
        auto* part_of_ring = a.get<uint64_t>(ring_count_);
        return step(write_polygons(rings_, ring_xy_, order, ring_count_, sizes, shells,
                                   shell_count, row_shells, row_lines_, in_.rows, in_.states,
                                   row_status_, out, part_of_ring, ws_.stream, launches()));
    }

    const Curves& in_;
    Selection selection_;
    Workspace& ws_;
    OutputSink& sink_;
    OutputSink* failed_sink_;
    EdgeObserver* observer_;
    Options options_;
    uint64_t max_points_;
    FloatingNoder noder_{options_};
    Scope arena_;
    segments::Readback read_;
    std::optional<Scope> assembly_;  // one assembly attempt's memory
    Result result_;
    uint32_t* row_status_ = nullptr;
    uint32_t* row_lines_ = nullptr;  // operand-side union lines per row; null: none
    uint32_t checks_ = 0;   // failure checks made, in a fixed order
    uint32_t settled_ = 0;  // of them, those whose failure word was read
    bool dropped_ = false;  // the last read dropped rows (kDropRows)
    bool observing_ = false;  // the observer waits for its counts (fetch())
    Lines source_{}, curves_{}, runs_{};
    uint64_t* run_curve_ = nullptr;
    const int32_t* frame_unit_ = nullptr;  // per row, under the snap-rounding noder
    CoordinateFrame frame_{};
    int8_t* direction_ = nullptr;
    Observed observed_{};
    uint64_t* edges_ = nullptr;
    uint64_t edge_count_ = 0;
    End* ends_ = nullptr;
    uint64_t* next_max_ = nullptr;
    uint64_t* max_label_ = nullptr;
    uint64_t* next_min_ = nullptr;
    uint64_t* min_label_ = nullptr;
    uint64_t* leaders_ = nullptr;
    uint64_t ring_count_ = 0;
    uint64_t* ring_offsets_ = nullptr;
    uint64_t ring_points_ = 0;
    Point* ring_xy_ = nullptr;
    Ring* rings_ = nullptr;
};

}  // namespace

namespace detail {

int stop_statuses(uint32_t* status, uint64_t rows, uint32_t stage, cudaStream_t stream,
                  uint64_t* launches) {
    if (!rows) return 0;
    stopped_kernel<<<grid(rows), kThreads, 0, stream>>>(status, rows, stage);
    ++*launches;
    return int(cudaGetLastError());
}

Result run_once(const Curves& curves, const Selection& selection, Workspace& workspace, OutputSink& sink,
                EdgeObserver* observer, const Options& options, OutputSink* failed_sink) {
    return Runner(curves, selection, workspace, sink, observer, options, failed_sink).run();
}

}  // namespace detail

}  // namespace cugeo_geometry_cuda::region_union
