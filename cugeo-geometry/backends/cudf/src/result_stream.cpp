// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_stream.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cuda_status.hpp"
#include "device_memory_limit.hpp"
#include "execute_preflight.hpp"
#include "execution_binding.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "process_identity.hpp"
#include "program_records.hpp"
#include "result_handle.hpp"
#include "spatial_memory_snapshot.hpp"
#include "stage_executor.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values.hpp"

#include <cuda_runtime_api.h>
#include <rmm/error.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

std::atomic<ResultStreamTestHooks*> g_hooks{nullptr};

ResultStreamTestHooks* hooks() noexcept { return g_hooks.load(std::memory_order_acquire); }

// Synchronizes the retirement of a batch of `rows` rows, unless the test
// seam fails it with a real failed device allocation, which sets the CUDA
// last error as an exhausted synchronization does.
cudaError_t retire_sync(cudaStream_t stream, std::int64_t rows) noexcept {
  if (auto* test = hooks(); test != nullptr && rows != 0 && test->failed_retirements != 0) {
    --test->failed_retirements;
    void* unused{};
    return cudaMalloc(&unused, std::size_t{1} << 62);
  }
  return cudaStreamSynchronize(stream);
}

void quarantine_work(void* opaque) noexcept {
  auto* native = static_cast<NativeContextState*>(opaque);
  if (native != nullptr) native->quarantine_pending_work();
}

// Thrown into the execution by a close: unwinds it through the paths a
// failure takes, which retire and free its work.
struct Cancelled final {};

// The batches the caller still holds: counted when handed over, uncounted
// when each batch's result state is destroyed.
struct HeldBatches final {
  std::atomic<std::uint64_t> batches{0};
  std::atomic<std::uint64_t> bytes{0};
};

struct HeldTicket final {
  std::shared_ptr<HeldBatches> held;
  std::uint64_t bytes{};
  bool counted{};

  void count(std::uint64_t retained) noexcept {
    bytes = retained;
    held->batches.fetch_add(1, std::memory_order_acq_rel);
    held->bytes.fetch_add(retained, std::memory_order_acq_rel);
    counted = true;
  }

  static void destroy(void* value) noexcept {
    auto* ticket = static_cast<HeldTicket*>(value);
    if (ticket->counted) {
      ticket->held->bytes.fetch_sub(ticket->bytes, std::memory_order_acq_rel);
      ticket->held->batches.fetch_sub(1, std::memory_order_acq_rel);
    }
    delete ticket;
  }
};

struct Batch final {
  cugeo_geometry_cudf_result* result{};
  HeldTicket* ticket{};
  std::uint64_t bytes{};

  void release() noexcept {
    if (result != nullptr) result->release();
    result = nullptr;
    ticket = nullptr;
  }
};

// A failure of device memory, which a batch of fewer rows may avoid.
bool out_of_device_memory(std::exception_ptr const& error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (HostAllocationFailed const&) {
    return false;
  } catch (std::bad_alloc const&) {
    return true;
  } catch (memory_error const& failure) {
    return failure.code() == memory_error_code::capacity_exceeded;
  } catch (StatusError const& failure) {
    return failure.status() == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED ||
           failure.status() == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  } catch (...) {
    return false;
  }
}

}

// The execution of one result stream and its handoff. The producer thread
// runs run_stage_program with this object as its result sink; it runs only
// while the consumer waits inside next(), schema() or close()
// (producer_turn_), so the two never touch the execution at once.
class ResultStreamCore final : public stage::ResultSink {
 public:
  ResultStreamCore(cugeo_geometry_cudf_context* context, std::unique_ptr<AdmittedStageProgram> admitted,
                   std::uint64_t chunk_read_limit)
      : context_(context),
        native_(*static_cast<NativeContextState*>(context->native_state())),
        admitted_(std::move(admitted)),
        program_(admitted_->program),
        schema_(admitted_->schema),
        resource_(admitted_->resource),
        envelopes_(admitted_->preflight->envelopes()),
        request_{admitted_->preflight->contract(), admitted_->preflight->result_version(),
                 admitted_->preflight->result_owner(),
                 admitted_->preflight->row_domain_version(),
                 admitted_->preflight->row_domain_owner()},
        column_count_(admitted_->plan->fields_of(
                          admitted_->plan->stages().back().first_relation).size()),
        shape_(admitted_->stream_shape),
        limit_(chunk_read_limit),
        held_(std::make_shared<HeldBatches>()) {
    for (auto const& field : schema_->result_fields()) {
      from_rows_.push_back(result_srid_from_rows(field));
      rows_decide_srid_ = rows_decide_srid_ || from_rows_.back();
    }
    srids_.resize(from_rows_.size());
  }

  ResultStreamCore(ResultStreamCore const&) = delete;
  ResultStreamCore& operator=(ResultStreamCore const&) = delete;
  ~ResultStreamCore() override { close(); }

  cugeo_geometry_cudf_result* next() {
    std::unique_lock lock{mutex_};
    switch (state_) {
      case CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "closed result stream");
      case CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED: throw StatusError(error_, message_, reason_);
      case CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED: return nullptr;
      default: break;
    }
    run_producer(lock);
    if (handoff_.result != nullptr) {
      auto batch = std::exchange(handoff_, {});
      ++published_batches_;
      published_rows_ += handoff_rows_;
      return batch.result;
    }
    end(lock);
    return nullptr;
  }

  // The stream's schema as a zero-row result of the program's RESULT
  // columns, built before any stage runs, or, when a RESULT field's SRID is
  // its rows', once the published frames' non-NULL rows name every such
  // field's SRID (else at the end); the first call on an unstarted stream
  // starts the execution up to that point.
  [[nodiscard]] cugeo_geometry_cudf_result* schema() {
    std::unique_lock lock{mutex_};
    if (state_ == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "closed result stream");
    }
    if (schema_result_ == nullptr && state_ == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN) {
      schema_wanted_ = true;
      try {
        run_producer(lock);
      } catch (...) {
        schema_wanted_ = false;
        throw;
      }
      schema_wanted_ = false;
      if (schema_result_ == nullptr && handoff_.result == nullptr) end(lock);
    }
    if (schema_result_ == nullptr) {
      if (error_ != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(error_, message_, reason_);
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result stream: the execution built no schema");
    }
    return schema_result_;
  }

  void close() noexcept {
    std::unique_lock lock{mutex_};
    if (state_ == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED) return;
    if (thread_.joinable()) {
      cancel_ = true;
      producer_turn_ = true;
      changed_.notify_all();
      changed_.wait(lock, [&] { return !producer_turn_; });
      lock.unlock();
      thread_.join();
      lock.lock();
    }
    release_waiting();
    admitted_.reset();
    if (schema_result_ != nullptr) std::exchange(schema_result_, nullptr)->release();
    state_ = CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED;
  }

  [[nodiscard]] cugeo_geometry_cudf_result_stream_info info() const {
    std::lock_guard lock{mutex_};
    cugeo_geometry_cudf_result_stream_info info{};
    info.struct_size = sizeof(info);

    info.state = state_;
    info.error = error_;
    info.column_count = column_count_;
    info.contract = request_.contract;
    info.published_batches = published_batches_;
    info.published_rows = published_rows_;
    info.held_batches = held_->batches.load(std::memory_order_acquire);
    info.held_device_bytes = held_->bytes.load(std::memory_order_acquire);
    info.error_held_device_bytes = error_held_bytes_;
    return info;
  }

  void publish(stage::Env& env, stage::Frame const& input) override {
    auto frame = input;
    stage::resolve_fields(env, frame);
    agree(env, frame);
    ::cudf::size_type begin = 0;
    while (begin < frame.rows) {
      require_room();
      auto const remaining = static_cast<std::uint64_t>(frame.rows - begin);
      auto rows = first_rows(env, remaining);
      auto* const test = hooks();
      auto probing = bytes_per_row_ == 0 && rows < remaining &&
                     (test == nullptr || test->batch_rows == 0);
      Batch batch;
      for (;;) {
        try {
          batch = build_batch(env, frame, begin, static_cast<::cudf::size_type>(rows));
        } catch (...) {
          auto const error = std::current_exception();
          // A batch whose work could not be retired quarantined the context,
          // which admits no smaller batch.
          if (!out_of_device_memory(error) || native_.pending_work_quarantined()) throw;
          if (rows == 1) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                              "result stream: one row does not fit the device memory");
          }
          rows /= 2;
          probing = false;
          rebuilt();
          continue;
        }
        auto const per_row = std::max<std::uint64_t>(batch.bytes / rows, 1);
        auto const target = target_bytes(env);
        if (probing) {
          probing = false;
          auto const wanted = std::clamp<std::uint64_t>(target / per_row, 1, remaining);
          if (wanted > rows) {
            batch.release();
            rows = wanted;
            continue;
          }
        }
        if (limit_ != 0 && batch.bytes > limit_ && rows > 1) {
          batch.release();
          // Divided first, rounding the bytes per row up: rows * limit_
          // overflows for a large batch under a large limit.
          auto const rounded_per_row = (batch.bytes + rows - 1) / rows;
          rows = std::clamp<std::uint64_t>(limit_ / rounded_per_row, 1, rows - 1);
          rebuilt();
          continue;
        }
        bytes_per_row_ = per_row;
        break;
      }
      largest_batch_bytes_ = std::max(largest_batch_bytes_, batch.bytes);
      try {
        waiting_.push_back({batch, rows});
      } catch (...) {
        batch.release();
        throw;
      }
      if (srids_agreed()) hand_over_waiting(env, frame, begin);
      begin += static_cast<::cudf::size_type>(rows);
    }
  }

  void begin(stage::Env& env, stage::Frame const& empty) override {
    if (!rows_decide_srid_) fix_schema(env, empty, 0);
  }

  void finish(stage::Env& env, stage::Frame const& empty) override {
    if (handed_batches_ == 0 && waiting_.empty()) {
      auto batch = build_batch(env, empty, 0, 0);
      try {
        waiting_.push_back({batch, 0});
      } catch (...) {
        batch.release();
        throw;
      }
    }
    hand_over_waiting(env, empty, 0);
  }

  [[nodiscard]] std::uint64_t rows() const noexcept override { return produced_rows_; }

 private:
  // Gives the producer the turn, starting its thread on the first call, and
  // waits until it gives the turn back.
  void run_producer(std::unique_lock<std::mutex>& lock) {
    producer_turn_ = true;
    if (!thread_.joinable()) {
      try {
        thread_ = std::thread([this] { produce(); });
      } catch (...) {
        producer_turn_ = false;
        throw;
      }
    } else {
      changed_.notify_all();
    }
    changed_.wait(lock, [&] { return !producer_turn_; });
  }

  // After the producer returned: joins it and frees the execution; the
  // stream is FAILED with the producer's error, else ENDED.
  void end(std::unique_lock<std::mutex>& lock) {
    lock.unlock();
    thread_.join();
    lock.lock();
    release_waiting();
    admitted_.reset();
    if (error_ != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      state_ = CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED;
      throw StatusError(error_, message_, reason_);
    }
    state_ = CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED;
  }

  void produce() noexcept {
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    bool cancelled = false;
    auto const status = boundary(&diagnostic, [&] {
      try {
        (void)run_stage_program(*admitted_, real_native_result_ops(), this);
      } catch (Cancelled const&) {
        cancelled = true;
      }
    });
    if (auto* test = hooks(); test != nullptr) test->join_pages = join_pages_;
    std::lock_guard lock{mutex_};
    if (!cancelled && status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      error_ = status;
      reason_ = diagnostic.reason;
      message_ = diagnostic.message;
      if (status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) {
        error_held_bytes_ = held_->bytes.load(std::memory_order_acquire);
      }
    }
    producer_turn_ = false;
    changed_.notify_all();
  }

  [[nodiscard]] std::uint64_t target_bytes(stage::Env const& env) const noexcept {
    if (limit_ != 0) return limit_;
    if (shape_ == stage::ResultStreamShape::kSorted) return env.relational_budget_bytes / 4;
    return 0;
  }

  // The rows the next batch tries first: the test override, else as many as
  // the target bytes hold at the last batch's bytes per row, else a probe
  // that measures them, or every row when nothing bounds the batch.
  [[nodiscard]] std::uint64_t first_rows(stage::Env const& env,
                                         std::uint64_t remaining) const noexcept {
    constexpr std::uint64_t kProbeRows = 4096;
    if (auto* test = hooks(); test != nullptr && test->batch_rows != 0) {
      return std::min(test->batch_rows, remaining);
    }
    auto const target = target_bytes(env);
    if (target == 0) return remaining;
    if (bytes_per_row_ == 0) return std::min(kProbeRows, remaining);
    return std::clamp<std::uint64_t>(target / bytes_per_row_, 1, remaining);
  }

  void rebuilt() noexcept {
    if (auto* test = hooks(); test != nullptr) ++test->rebuilt_batches;
  }

  // Builds the schema once, from a zero-row slice of `frame` at `begin`,
  // whose geometry is the batch just built's, and gives the turn to a
  // consumer waiting for it.
  void fix_schema(stage::Env& env, stage::Frame const& frame, ::cudf::size_type begin) {
    if (schema_result_ != nullptr) return;
    auto schema = build(env, frame, begin, 0);
    bool wanted = false;
    {
      std::lock_guard lock{mutex_};
      schema_result_ = std::exchange(schema.result, nullptr);
      wanted = schema_wanted_;
    }
    if (wanted) yield_turn();
  }

  // A row-derived field's published frames agree on the SRID their non-NULL
  // rows carry; the schema and every batch publish it, 0 when none carries
  // one. Each frame is agreed before any of its batches is built, so only
  // the batches of frames whose rows of the field are all NULL wait for a
  // later frame (waiting_). The frame's proof is the only one: its batches
  // publish the agreed SRID without reading their rows' labels again
  // (stage::MixedGeometryEncoding::kWkb).
  void agree(stage::Env& env, stage::Frame const& frame) {
    for (std::size_t i = 0; i < from_rows_.size(); ++i) {
      if (!from_rows_[i]) continue;
      (void)srids_[i].fold(env, frame, frame.columns[i].geometry,
                           schema_->result_fields()[i].srid_source,
                           "streamed batches of a geometry column carry different SRIDs");
    }
  }

  // Whether every row-derived field's SRID is agreed, so the schema can be
  // built; until then batches wait (waiting_).
  [[nodiscard]] bool srids_agreed() const noexcept {
    for (std::size_t i = 0; i < from_rows_.size(); ++i) {
      if (from_rows_[i] && !srids_[i].srid().has_value()) return false;
    }
    return true;
  }

  // Fixes the schema (from `frame` at `begin`) and hands over the waiting
  // batches in order, each with the schema's SRIDs. A batch stays in
  // waiting_ until hand_over owns it, so a close at any turn releases it.
  void hand_over_waiting(stage::Env& env, stage::Frame const& frame, ::cudf::size_type begin) {
    fix_schema(env, frame, begin);
    while (!waiting_.empty()) {
      for (std::size_t i = 0; i < from_rows_.size(); ++i) {
        if (from_rows_[i]) {
          waiting_.front().first.result->state().restate_srid(i, published_srid(i));
        }
      }
      auto [batch, rows] = waiting_.front();
      waiting_.pop_front();
      hand_over(env, batch, rows);
    }
  }

  [[nodiscard]] std::int32_t published_srid(std::size_t field) const noexcept {
    return srids_[field].srid().value_or(0);
  }

  void release_waiting() noexcept {
    for (auto& [batch, rows] : waiting_) batch.release();
    waiting_.clear();
  }

  // Rows [begin, begin + rows) of `frame` as a published result under a
  // query reservation of its own: its columns are copied (or exported) from
  // the execution's frame, so the batch outlives the execution. A
  // GEOMETRY_GEOARROW_OR_WKB field is ISO WKB in every batch and in the
  // schema, which no later row can then contradict.
  Batch build(stage::Env& env, stage::Frame const& frame, ::cudf::size_type begin,
              ::cudf::size_type rows) {
    auto const whole = begin == 0 && rows == frame.rows;
    auto const slice = whole ? stage::Frame{} : stage::slice_relation(env, frame, begin, begin + rows);
    auto const& source = whole ? frame : slice;
    auto ownership = make_native_projection_auxiliary();
    ownership->configure_work_quarantine(quarantine_work, &native_);
    ownership->adopt_query(
        native_.admit_query(query_envelope{envelopes_[0], envelopes_[1], envelopes_[2]}),
        context_);
    ownership->query().transition(execution_stage::exact_evaluation);
    ownership->mark_work_may_be_enqueued();
    auto* ticket = new HeldTicket{held_};
    ownership->adopt_deferred_work(ticket, &HeldTicket::destroy);
    auto const before = spatial_memory(native_.spatial_context());
    try {
      auto columns = stage::result_columns(env, source, ownership->query().relational_resource(),
                                           stage::MixedGeometryEncoding::kWkb);
      for (std::size_t i = 0; i < from_rows_.size(); ++i) {
        if (from_rows_[i]) columns->columns[i].srid = published_srid(i);
      }
      require_cuda(retire_sync(env.stream.get(), rows), "retire result stream batch");
      ownership->mark_work_retired();
      ownership->adopt_columns(std::move(columns));
    } catch (...) {
      if (cuda_status(retire_sync(env.stream.get(), rows)) == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        ownership->mark_work_retired();
      }
      throw;
    }
    auto const after = spatial_memory(native_.spatial_context());
    ownership->adopt_binding(retain_program_binding(program_, resource_));
    ownership->charge_adopted_spatial(before, after, 0);
    ownership->query().transition(execution_stage::result);
    ownership->publish_result(native_.limited(envelopes_[3]));
    ownership->mark_work_may_be_enqueued();
    auto state = build_native_transformed_table_result_owned(
        context_, *schema_, request_, env.stream, resource_, real_native_result_ops(), {},
        std::move(ownership));
    auto const bytes = state->records().info().retained_device_bytes;
    return {create_result_handle(context_, std::move(state), resource_), ticket, bytes};
  }

  // build() of a batch, with the test seams' injected failures.
  Batch build_batch(stage::Env& env, stage::Frame const& frame, ::cudf::size_type begin,
                    ::cudf::size_type rows) {
    if (auto* test = hooks(); test != nullptr) {
      ++test->built_batches;
      if (test->fail_batch != 0 && test->fail_batch == handed_batches_ + 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result stream: injected batch failure");
      }
      if (test->out_of_memory_rows != 0 &&
          static_cast<std::uint64_t>(rows) >= test->out_of_memory_rows) {
        throw rmm::out_of_memory("result stream: injected device memory failure");
      }
    }
    return build(env, frame, begin, rows);
  }

  // The batches the caller holds, and those waiting for a field's SRID,
  // stay charged to the context's device memory: another batch is built only
  // if one as large as the largest built still fits beside them. The
  // refusal ends the stream.
  void require_room() {
    if (held_->batches.load(std::memory_order_acquire) == 0 && waiting_.empty()) return;
    invalidate_device_free_samples();
    if (native_.available_device_bytes() >= largest_batch_bytes_) return;
    if (!waiting_.empty()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "result stream: the batches held until a geometry column's SRID is "
                        "known (its rows so far are NULL) leave no device memory for the next "
                        "batch, which ends the stream");
    }
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "result stream: the batches still held leave no device memory for the "
                      "next batch, which ends the stream; release batches before calling "
                      "next() to keep room for the next one");
  }

  // Gives the turn to the consumer and waits for it back; the thread leaves
  // the context's host staging call meanwhile. Throws Cancelled after a
  // close.
  void yield_turn() {
    auto* scope = admitted_->scope;
    if (scope != nullptr) scope->pause_host_staging();
    bool cancel = false;
    {
      std::unique_lock lock{mutex_};
      producer_turn_ = false;
      changed_.notify_all();
      changed_.wait(lock, [&] { return producer_turn_; });
      cancel = cancel_;
    }
    if (scope != nullptr) scope->resume_host_staging();
    if (cancel) throw Cancelled{};
  }

  // Gives `batch` to the consumer waiting in next() and waits for its next
  // call.
  void hand_over(stage::Env& env, Batch& batch, std::uint64_t rows) {
    batch.ticket->count(batch.bytes);
    produced_rows_ += rows;
    auto const pages = env.spatial_join.pages + env.equi_join.pages + env.knn_join.pages;
    if (auto* test = hooks(); test != nullptr) {
      if (handed_batches_ == 0) test->join_pages_at_first_batch = pages;
      test->largest_batch_bytes = std::max(test->largest_batch_bytes, batch.bytes);
    }
    join_pages_ = pages;
    ++handed_batches_;
    {
      std::lock_guard lock{mutex_};
      handoff_ = std::exchange(batch, {});
      handoff_rows_ = rows;
    }
    yield_turn();
  }

  cugeo_geometry_cudf_context* context_;
  NativeContextState& native_;
  std::unique_ptr<AdmittedStageProgram> admitted_;
  cugeo_geometry_cudf_program* program_;
  ProgramExecutionSchema const* schema_;
  std::pmr::memory_resource* resource_;
  std::array<std::uint64_t, 4> envelopes_;
  NativeResultRequest request_;
  std::uint64_t column_count_;
  stage::ResultStreamShape shape_;
  std::uint64_t limit_;
  std::shared_ptr<HeldBatches> held_;
  bool rows_decide_srid_{};

  // Producer side.
  std::uint64_t bytes_per_row_{};
  std::uint64_t handed_batches_{};
  std::uint64_t produced_rows_{};
  std::uint64_t largest_batch_bytes_{};
  std::uint64_t join_pages_{};
  // Per result field: whether its metadata SRID comes from its rows,
  // and the SRID its batches agree on.
  std::vector<bool> from_rows_;
  std::vector<stage::SridAgreement> srids_;
  // Batches built and not yet handed over, in order: those of frames
  // published before every row-derived field's SRID was agreed (a field
  // without one has only NULL rows in them), then the batch just built.
  std::deque<std::pair<Batch, std::uint64_t>> waiting_;

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::thread thread_;
  bool producer_turn_{};
  bool cancel_{};
  bool schema_wanted_{};
  cugeo_geometry_cudf_result* schema_result_{};
  Batch handoff_;
  std::uint64_t handoff_rows_{};
  cugeo_geometry_cudf_result_stream_state state_{CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN};
  cugeo_geometry_cudf_status error_{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_diagnostic_reason reason_{CUGEO_GEOMETRY_CUDF_REASON_NONE};
  std::string message_;
  std::uint64_t error_held_bytes_{};
  std::uint64_t published_batches_{};
  std::uint64_t published_rows_{};
};

void set_result_stream_test_hooks(ResultStreamTestHooks* value) noexcept {
  g_hooks.store(value, std::memory_order_release);
}

cugeo_geometry_cudf_result_stream* create_result_stream(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                                          cugeo_geometry_cudf_execute_desc const* descriptor,
                                          std::uint64_t chunk_read_limit) {
  auto admitted = admit_stage_program(context, program, descriptor, nullptr, {}, true);
  auto core = std::make_unique<ResultStreamCore>(context, std::move(admitted), chunk_read_limit);
  return allocate_object<cugeo_geometry_cudf_result_stream>(context->memory_resource(), context,
                                              std::move(core));
}

cugeo_geometry_cudf_result* result_stream_next(cugeo_geometry_cudf_result_stream* stream) { return stream->core().next(); }

void result_stream_close(cugeo_geometry_cudf_result_stream* stream) { stream->core().close(); }

cugeo_geometry_cudf_result_stream_info result_stream_info(cugeo_geometry_cudf_result_stream* stream) {
  return stream->core().info();
}

cugeo_geometry_cudf_result* result_stream_schema(cugeo_geometry_cudf_result_stream* stream) {
  return stream->core().schema();
}

}

cugeo_geometry_cudf_result_stream::cugeo_geometry_cudf_result_stream(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    std::unique_ptr<cugeo::geometry::cudf::detail::ResultStreamCore> core)
    : RefCounted(resource), context_(context),
      creator_pid_(context == nullptr ? 0 : context->creator_pid()), core_(std::move(core)) {
  if (context_ == nullptr || core_ == nullptr) {
    throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result stream handle state");
  }
  context_->retain();
}

void cugeo_geometry_cudf_result_stream::destroy() noexcept {
  auto* retained_context = context_;
  auto* object_resource = resource();
  core_.reset();
  this->~cugeo_geometry_cudf_result_stream();
  object_resource->deallocate(this, sizeof(cugeo_geometry_cudf_result_stream), alignof(cugeo_geometry_cudf_result_stream));
  retained_context->release();
}
