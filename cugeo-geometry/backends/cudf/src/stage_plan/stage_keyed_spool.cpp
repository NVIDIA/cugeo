// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the keyed spool (see stage_keyed_spool.hpp): range hashing, the radix
// ordering and packed split, range re-splits, and the host spill and
// read-back. Does not own when to partition, split, spill or take
// (stage_spool_set.cpp), or what the rows mean or how they reduce.

#include "stage_plan/stage_keyed_spool.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "grouped_point_member_bucket.hpp"
#include "spill_store.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/hashing.hpp>
#include <cudf/search.hpp>
#include <cudf/unary.hpp>
#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <new>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

// Allocates from `upstream` and zeroes each allocation on its stream before
// returning it. libcudf 26.10.02 contiguous_split allocates its split
// metadata and packed buffers from the caller's resource and leaves bytes
// of both unwritten. It copies the metadata whole to the host, and a spill
// copies each packed buffer whole to the host; zeroed, both copies read only
// defined bytes. Deallocation forwards to `upstream`, which must outlive
// every allocation. Remove when the ctest
// cugeo_geometry_cudf_libcudf_defect_contiguous-split reports "libcudf no longer
// shows contiguous-split".
class ZeroingResource final {
 public:
  explicit ZeroingResource(rmm::device_async_resource_ref upstream) noexcept
      : upstream_{upstream} {}

  friend void get_property(ZeroingResource const&, ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(ZeroingResource const& left, ZeroingResource const& right) noexcept {
    return left.upstream_ == right.upstream_;
  }
  friend bool operator!=(ZeroingResource const& left, ZeroingResource const& right) noexcept {
    return !(left == right);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    auto* const pointer = upstream_.allocate(stream, bytes, alignment);
    if (auto const zeroed = cudaMemsetAsync(pointer, 0, bytes, stream.get()); zeroed != cudaSuccess) {
      upstream_.deallocate(stream, pointer, bytes, alignment);
      require_cuda(zeroed, "zero a spool allocation");
    }
    return pointer;
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    upstream_.deallocate(stream, pointer, bytes, alignment);
  }
  // Zeroed before it returns, so usable on any stream.
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    auto* const pointer = upstream_.allocate_sync(bytes, alignment);
    auto zeroed = cudaMemset(pointer, 0, bytes);
    if (zeroed == cudaSuccess) zeroed = cudaStreamSynchronize(cudaStreamLegacy);
    if (zeroed != cudaSuccess) {
      upstream_.deallocate_sync(pointer, bytes, alignment);
      require_cuda(zeroed, "zero a spool allocation");
    }
    return pointer;
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate_sync(pointer, bytes, alignment);
  }

 private:
  rmm::device_async_resource_ref upstream_;
};

namespace {

using TablePtr = std::unique_ptr<::cudf::table>;

constexpr auto kMaxRows = static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());
constexpr auto kAllHashes = std::numeric_limits<std::uint64_t>::max();
// The multiplier of grouped_point_member_bucket.
constexpr std::uint64_t kFibonacci = 0x9E3779B97F4A7C15ULL;

::cudf::table_view key_view(::cudf::table_view rows, std::size_t keys) {
  std::vector<::cudf::size_type> columns(keys);
  for (std::size_t k = 0; k < keys; ++k) columns[k] = static_cast<::cudf::size_type>(k);
  return rows.select(columns);
}

std::unique_ptr<::cudf::column> key_murmur(Env& env, ::cudf::table_view keys) {
  return ::cudf::hashing::murmurhash3_x86_32(keys, ::cudf::DEFAULT_HASH_SEED, env.stream, env.mr);
}

// Device buffers of `columns` (data and null mask, and their children's).
std::uint64_t buffers(::cudf::table_view columns) {
  std::uint64_t count = 0;
  auto const add = [&](auto const& self, ::cudf::column_view const& column) -> void {
    count += column.nullable() ? 2 : 1;
    for (::cudf::size_type i = 0; i < column.num_children(); ++i) self(self, column.child(i));
  };
  for (auto const& column : columns) add(add, column);
  return count;
}

// Room in `v` for `size` elements, the capacity at least doubling when it
// grows, so room reserved one step at a time costs amortized O(1) a step.
template <class T>
void reserve_at_least(std::vector<T>& v, std::size_t size) {
  if (v.capacity() < size) v.reserve(std::max(size, 2 * v.capacity()));
}

}

KeyedSpool::KeyedSpool(std::size_t key_count) : key_count_(key_count), ranges_(1) {}
KeyedSpool::KeyedSpool(KeyedSpool&&) noexcept = default;
KeyedSpool& KeyedSpool::operator=(KeyedSpool&&) noexcept = default;
KeyedSpool::~KeyedSpool() = default;

std::uint64_t KeyedSpool::first_hash(std::size_t range) const noexcept {
  auto const& target = ranges_[range];
  return target.depth == 0 ? 0 : target.prefix << (64U - target.depth);
}

std::uint64_t KeyedSpool::last_hash(std::size_t range) const noexcept {
  auto const& target = ranges_[range];
  return target.depth == 0 ? kAllHashes : first_hash(range) + (kAllHashes >> target.depth);
}

std::uint64_t KeyedSpool::rows(std::size_t range) const noexcept { return ranges_[range].rows; }
std::uint64_t KeyedSpool::bytes(std::size_t range) const noexcept { return ranges_[range].bytes; }
std::uint64_t KeyedSpool::resident_rows(std::size_t range) const noexcept {
  return ranges_[range].resident_rows;
}
std::uint64_t KeyedSpool::resident_bytes(std::size_t range) const noexcept {
  return ranges_[range].resident_bytes;
}
std::uint64_t KeyedSpool::resident_pieces(std::size_t range) const noexcept {
  return static_cast<std::uint64_t>(
      std::count_if(ranges_[range].pieces.begin(), ranges_[range].pieces.end(),
                    [](Piece const& piece) { return !piece.spilled; }));
}

std::uint64_t KeyedSpool::rows() const noexcept {
  std::uint64_t total = 0;
  for (auto const& range : ranges_) total += range.rows;
  return total;
}

std::uint64_t KeyedSpool::resident_bytes() const noexcept {
  std::uint64_t total = 0;
  for (auto const& range : ranges_) total += range.resident_bytes;
  return total;
}

void KeyedSpool::hold(Range& target, Piece piece) {
  auto const rows = piece.rows;
  auto const bytes = piece.bytes;
  auto const spilled = piece.spilled;
  target.pieces.push_back(std::move(piece));
  target.rows += rows;
  target.bytes += bytes;
  if (!spilled) {
    target.resident_rows += rows;
    target.resident_bytes += bytes;
  }
}

std::unique_ptr<::cudf::column> KeyedSpool::hashes(Env& env, ::cudf::table_view keys) {
  if (keys.num_columns() == 0) {
    return constant_column(::cudf::data_type{::cudf::type_id::UINT64}, 0, keys.num_rows(),
                           env.stream, env.mr);
  }
  // grouped_point_member_bucket's mix of the key's murmurhash3, in UINT64
  // arithmetic: a range is a run of its top bits.
  auto const murmur = key_murmur(env, keys);
  auto const wide = ::cudf::cast(murmur->view(), ::cudf::data_type{::cudf::type_id::UINT64}, env.stream,
                               env.mr);
  // A column operand: a scalar's validity would be read back per call.
  auto const multiplier = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, kFibonacci,
                                          wide->size(), env.stream, env.mr);
  return ::cudf::binary_operation(wide->view(), multiplier->view(), ::cudf::binary_operator::MUL,
                                ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, env.mr);
}

void KeyedSpool::route(Env& env, ::cudf::table_view rows, std::uint64_t parts, std::uint32_t depth,
                       std::vector<std::uint64_t> const& starts, std::uint64_t end,
                       std::vector<Piece>& out) const {
  HullSpan const span{env, &Env::Hulls::route_ns};
  auto const count = static_cast<std::uint64_t>(rows.num_rows());
  auto const buckets = std::size_t{1} << depth;
  out.clear();
  out.resize(starts.size());
  if (count == 0) return;
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->spool_route_rows != 0 && count > hooks->spool_route_rows) {
    throw rmm::out_of_memory{"injected routing failure"};
  }
  auto const murmur = key_murmur(env, key_view(rows, key_count_));
  auto const stream = reinterpret_cast<CUstream>(env.stream.get());
  std::uint64_t scratch_bytes{};
  if (auto const sized = query_grouped_point_member_bucket_scratch(count, depth, &scratch_bytes);
      sized != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(sized, "order spooled rows by range");
  }
  auto order = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows.num_rows(),
                                             ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  rmm::device_buffer offsets{(buckets + 1) * sizeof(std::uint64_t), env.stream, env.mr};
  {
    rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), env.stream, env.mr};
    // The murmurhash3 bits read as the INT32 label the bucket function mixes.
    auto const launched = launch_grouped_point_member_bucket_order(
        static_cast<std::int32_t const*>(murmur->view().head()), count, depth, scratch.data(),
        scratch_bytes, order->mutable_view().data<std::int32_t>(),
        static_cast<std::uint64_t*>(offsets.data()), stream);
    if (launched != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(launched, "order spooled rows by range");
  }
  std::vector<std::uint64_t> host(buckets + 1);
  require_cuda(cudaMemcpyAsync(host.data(), offsets.data(), offsets.size(),
                               cudaMemcpyDeviceToHost, env.stream.get()),
               "spooled range offsets");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "spooled range offsets");
  if (host.front() != 0 || host.back() != count || !std::is_sorted(host.begin(), host.end()) ||
      host[starts.front()] != 0 || host[end] != count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spooled range offsets");
  }
  auto const ordered = ::cudf::gather(rows, order->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                                    env.stream, env.mr);
  order.reset();
  std::vector<::cudf::size_type> splits;
  splits.reserve(starts.size() - 1);
  for (std::size_t i = 1; i < starts.size(); ++i) {
    splits.push_back(static_cast<::cudf::size_type>(host[starts[i]]));
  }
  auto const zeroing = std::make_shared<ZeroingResource>(env.mr);
  auto pieces = ::cudf::contiguous_split(ordered->view(), splits, env.stream, *zeroing);
  for (std::size_t i = 0; i < starts.size(); ++i) {
    auto const next = i + 1 < starts.size() ? starts[i + 1] : end;
    auto const piece_rows = host[next] - host[starts[i]];
    if (piece_rows == 0) continue;
    auto& piece = pieces[i];
    auto& held = out[i];
    held.view = piece.table;
    held.rows = piece_rows;
    held.parts = parts;
    held.bytes = piece.data.gpu_data != nullptr ? piece.data.gpu_data->size() : 0;
    held.packed = std::move(piece.data);
    held.zeroing = zeroing;
  }
}

KeyedSpool::Staged::Staged() = default;
KeyedSpool::Staged::Staged(Staged&&) noexcept = default;
KeyedSpool::Staged& KeyedSpool::Staged::operator=(Staged&&) noexcept = default;
KeyedSpool::Staged::~Staged() = default;

KeyedSpool::Staged KeyedSpool::stage(Env& env, ::cudf::table const& rows) {
  Staged staged;
  staged.layout_ = layout_;
  staged.source_ = &rows;
  staged.staged_ = true;
  if (rows.num_rows() != 0) {
    if (ranges_.size() == 1) {
      staged.parts_.emplace_back().push_back(whole_view(rows));
      staged.whole_ = true;
    } else {
      // Ranges are runs of buckets at the deepest range's depth.
      std::vector<std::uint64_t> starts;
      starts.reserve(ranges_.size());
      for (auto const& range : ranges_) {
        starts.push_back(range.prefix << (max_depth_ - range.depth));
      }
      route_halving(env, rows.view(), 1, max_depth_, starts, std::uint64_t{1} << max_depth_,
                    staged.parts_);
    }
    for (std::size_t r = 0; r < ranges_.size(); ++r) {
      std::size_t pieces = 0;
      for (auto const& part : staged.parts_) pieces += r < part.size() && part[r].rows != 0;
      if (pieces != 0) reserve_at_least(ranges_[r].pieces, ranges_[r].pieces.size() + pieces);
    }
  }
  if (auto* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->spool_stage_host_failures != 0) {
    --hooks->spool_stage_host_failures;
    throw std::bad_alloc{};
  }
  return staged;
}

void KeyedSpool::hold(Staged&& staged, TablePtr&& rows) {
  if (!staged.staged_ || staged.layout_ != layout_ || staged.source_ != rows.get()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spooled rows staged for other ranges");
  }
  if (rows == nullptr || rows->num_rows() == 0) return;
  // stage() reserved each range's room; a push_back that would allocate
  // could fail with some pieces held.
  for (std::size_t r = 0; r < ranges_.size(); ++r) {
    std::size_t pieces = 0;
    for (auto const& part : staged.parts_) pieces += r < part.size() && part[r].rows != 0;
    auto const& held = ranges_[r].pieces;
    if (held.capacity() - held.size() < pieces) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spooled rows staged without room");
    }
  }
  if (staged.whole_) {
    auto& piece = staged.parts_.front().front();
    piece.table = std::move(rows);
    hold(ranges_.front(), std::move(piece));
    return;
  }
  for (auto& pieces : staged.parts_) {
    for (std::size_t r = 0; r < pieces.size(); ++r) {
      if (pieces[r].rows != 0) hold(ranges_[r], std::move(pieces[r]));
    }
  }
  rows.reset();
}

void KeyedSpool::add(Env& env, TablePtr&& rows) {
  if (rows == nullptr || rows->num_rows() == 0) return;
  auto staged = stage(env, *rows);
  hold(std::move(staged), std::move(rows));
}

void KeyedSpool::route_halving(Env& env, ::cudf::table_view rows, std::uint64_t parts,
                               std::uint32_t depth, std::vector<std::uint64_t> const& starts,
                               std::uint64_t end, std::vector<std::vector<Piece>>& out) const {
  try {
    std::vector<Piece> pieces;
    route(env, rows, parts, depth, starts, end, pieces);
    out.push_back(std::move(pieces));
    return;
  } catch (rmm::out_of_memory const&) {
    if (rows.num_rows() < 2) throw;
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || rows.num_rows() < 2) throw;
  }
  ++env.hull.route_splits;
  auto const half = rows.num_rows() / 2;
  auto const halves = ::cudf::slice(rows, {0, half, half, rows.num_rows()});
  route_halving(env, halves[0], parts, depth, starts, end, out);
  route_halving(env, halves[1], parts, depth, starts, end, out);
}

static_assert(std::is_nothrow_move_constructible_v<::cudf::packed_columns> &&
              std::is_nothrow_move_assignable_v<::cudf::packed_columns>);

void KeyedSpool::split(Env& env, std::size_t range, std::uint32_t k) {
  split(env, std::vector<KeyedSpool*>{this}, range, k);
}

void KeyedSpool::split(Env& env, std::vector<KeyedSpool*> const& spools, std::size_t range,
                       std::uint32_t k) {
  HullSpan const span{env, &Env::Hulls::split_ns};
  std::vector<Shape> shapes;
  shapes.reserve(spools.size());
  for (auto* spool : spools) {
    if (spool->key_count_ == 0) return;
    auto const& old = spool->ranges_[range];
    k = std::min(k, kMaximumDepth - old.depth);
    shapes.push_back(
        {old.depth, old.prefix, old.marks, old.split_floor, spool->max_depth_, spool->layout_});
  }
  if (k == 0) return;
  std::size_t done = 0;
  try {
    for (; done < spools.size(); ++done) spools[done]->split_range(env, range, k);
  } catch (...) {
    while (done-- > 0) spools[done]->unsplit(range, k, shapes[done]);
    throw;
  }
}

void KeyedSpool::split_range(Env& env, std::size_t range, std::uint32_t k) {
  // The commit and the way back only move pieces and ranges.
  static_assert(std::is_nothrow_move_constructible_v<Piece> &&
                std::is_nothrow_move_assignable_v<Piece>);
  static_assert(std::is_nothrow_move_constructible_v<Range> &&
                std::is_nothrow_move_assignable_v<Range>);
  auto const count = std::size_t{1} << k;
  // The new ranges are then inserted without allocating.
  reserve_at_least(ranges_, ranges_.size() + count - 1);
  auto& old = ranges_[range];
  auto const depth = old.depth + k;
  std::vector<std::uint64_t> starts(count);
  for (std::size_t i = 0; i < count; ++i) starts[i] = (old.prefix << k) + i;
  auto const end = (old.prefix + 1) << k;
  // The parts of the pieces routed so far, in order, each with its new
  // range; old.pieces[0, next) are the emptied pieces they replace.
  struct Routed final {
    std::size_t part{};
    Piece piece;
  };
  std::vector<Routed> routed;
  std::size_t next = 0;
  // Back on a failure: the pieces not yet routed, then the routed parts,
  // all in the old range (its capacity holds them).
  auto const put_back = [&]() noexcept {
    old.pieces.erase(old.pieces.begin(), old.pieces.begin() + static_cast<std::ptrdiff_t>(next));
    for (auto& part : routed) hold(old, std::move(part.piece));
  };
  std::vector<Range> parts;
  try {
    for (; next < old.pieces.size(); ++next) {
      auto const& piece = old.pieces[next];
      std::unique_ptr<rmm::device_buffer> loaded;
      auto const view = piece.spilled ? read_back(env, piece, loaded) : piece.view;
      if (auto* hooks = stage_runtime_test_hooks();
          hooks != nullptr && hooks->split_fail_at != 0 && --hooks->split_fail_at == 0) {
        throw rmm::out_of_memory{"injected split failure"};
      }
      std::vector<std::vector<Piece>> halves;
      route_halving(env, view, piece.parts, depth, starts, end, halves);
      std::vector<Routed> made;
      for (auto& half : halves) {
        for (std::size_t i = 0; i < count; ++i) {
          if (half[i].rows == 0) continue;
          if (piece.spilled) spilled_at(half[i], append(env, half[i]));
          made.push_back({i, std::move(half[i])});
        }
      }
      reserve_at_least(routed, routed.size() + made.size());
      reserve_at_least(old.pieces, old.pieces.size() + routed.size() + made.size());
      // The piece leaves the range (freeing its device bytes); its parts
      // stand for it. The reserve may have moved the range's pieces.
      auto& gone = old.pieces[next];
      for (auto& part : made) {
        if (part.piece.spilled) {
          env.hull.spilled_rows += part.piece.rows;
          env.hull.spilled_bytes += part.piece.bytes;
        }
        routed.push_back(std::move(part));
      }
      old.rows -= gone.rows;
      old.bytes -= gone.bytes;
      if (!gone.spilled) {
        old.resident_rows -= gone.rows;
        old.resident_bytes -= gone.bytes;
      }
      gone = Piece{};
    }
    parts.resize(count);
    std::vector<std::size_t> held(count);
    for (auto const& part : routed) ++held[part.part];
    for (std::size_t i = 0; i < count; ++i) {
      parts[i].depth = depth;
      parts[i].prefix = starts[i];
      parts[i].marks.backoff = old.marks.backoff;
      // The first new range has room for every piece and keeps the spare
      // room stage() reserved in the old range, so unsplit() merges the split
      // back without allocating and rows staged before the split still hold.
      parts[i].pieces.reserve(
          i == 0 ? routed.size() + (old.pieces.capacity() - old.pieces.size()) : held[i]);
    }
  } catch (...) {
    put_back();
    ++env.hull.failed_spills;
    throw;
  }
  for (auto& part : routed) hold(parts[part.part], std::move(part.piece));
  // What a new range holds counts as reduced, so a split does not restart
  // the reductions the old range's threshold deferred.
  for (auto& part : parts) part.marks.held = part.resident_rows;
  auto const at = ranges_.begin() + static_cast<std::ptrdiff_t>(range);
  *at = std::move(parts.front());
  ranges_.insert(at + 1, std::make_move_iterator(parts.begin() + 1),
                 std::make_move_iterator(parts.end()));
  max_depth_ = std::max(max_depth_, depth);
  ++layout_;
}

void KeyedSpool::unsplit(std::size_t range, std::uint32_t k, Shape const& shape) noexcept {
  auto const count = std::size_t{1} << k;
  auto& whole = ranges_[range];
  for (auto r = range + 1; r < range + count; ++r) {
    for (auto& piece : ranges_[r].pieces) hold(whole, std::move(piece));
  }
  ranges_.erase(ranges_.begin() + static_cast<std::ptrdiff_t>(range + 1),
                ranges_.begin() + static_cast<std::ptrdiff_t>(range + count));
  whole.depth = shape.depth;
  whole.prefix = shape.prefix;
  whole.marks = shape.marks;
  whole.split_floor = shape.split_floor;
  max_depth_ = shape.max_depth;
  layout_ = shape.layout;
}

::cudf::table_view KeyedSpool::read_back(Env& env, Piece const& piece,
                                       std::unique_ptr<rmm::device_buffer>& buffer) const {
  HullSpan const span{env, &Env::Hulls::read_ns};
  env.hull.read_bytes += piece.bytes;
  buffer = std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(piece.bytes), env.stream,
                                                env.mr);
  std::vector<SpillStore::Segment> const segments{{piece.offset, piece.bytes, buffer->data()}};
  spill_->read(segments, env.stream);
  return ::cudf::unpack(piece.packed.metadata->data(),
                      static_cast<std::uint8_t const*>(buffer->data()));
}

std::uint64_t KeyedSpool::append(Env& env, Piece const& piece) {
  HullSpan const span{env, &Env::Hulls::spill_ns};
  if (spill_ == nullptr) spill_ = std::make_unique<SpillStore>();
  return spill_->append(piece.packed.gpu_data->data(), piece.packed.gpu_data->size(), env.stream);
}

void KeyedSpool::spilled_at(Piece& piece, std::uint64_t offset) noexcept {
  piece.bytes = piece.packed.gpu_data->size();
  piece.offset = offset;
  piece.packed.gpu_data.reset();
  piece.table.reset();
  piece.view = ::cudf::table_view{};
  piece.spilled = true;
}

std::vector<KeyedSpool::Piece> KeyedSpool::drop_resident(Range& target) {
  std::vector<Piece> kept;
  std::vector<Piece> taken;
  for (auto& piece : target.pieces) (piece.spilled ? kept : taken).push_back(std::move(piece));
  target.pieces = std::move(kept);
  target.rows -= target.resident_rows;
  target.bytes -= target.resident_bytes;
  target.resident_rows = target.resident_bytes = 0;
  return taken;
}

KeyedSpool::Resident KeyedSpool::resident(Env& env, std::vector<std::size_t> const& ranges) const {
  std::vector<::cudf::table_view> views;
  Resident out;
  for (auto const r : ranges) {
    for (auto const& piece : ranges_[r].pieces) {
      if (piece.spilled || piece.rows == 0) continue;
      views.push_back(piece.view);
      out.rows += piece.rows;
      out.bytes = piece.bytes;
    }
  }
  if (views.size() == 1) {
    out.view = views.front();
  } else if (!views.empty()) {
    out.owned = ::cudf::concatenate(views, env.stream, env.mr);
    out.view = out.owned->view();
    out.bytes = bytes_of(*out.owned);
  }
  return out;
}

void KeyedSpool::replace_resident(Env& env, std::vector<std::size_t> const& ranges,
                                  std::vector<TablePtr> parts) {
  if (ranges.empty()) return;
  auto const first = ranges.front();
  std::vector<std::vector<Piece>> routed;
  routed.reserve(parts.size());
  for (auto& part : parts) routed.push_back(pieces(env, first, ranges.back() + 1, std::move(part)));
  for (auto const r : ranges) static_cast<void>(drop_resident(ranges_[r]));
  for (auto& part : routed) {
    for (std::size_t i = 0; i < part.size(); ++i) {
      if (part[i].rows != 0) hold(ranges_[first + i], std::move(part[i]));
    }
  }
}

std::uint64_t KeyedSpool::bytes_of(::cudf::table const& rows) {
  return rows.alloc_size() + buffers(rows.view()) * rmm::CUDA_ALLOCATION_ALIGNMENT;
}

KeyedSpool::ResidentCursor KeyedSpool::resident_cursor(std::size_t range) const {
  ResidentCursor at;
  for (auto const& piece : ranges_[range].pieces) {
    if (!piece.spilled && piece.rows != 0) at.held.push_back(&piece);
  }
  return at;
}

void KeyedSpool::advance(ResidentCursor& at, std::uint64_t rows) noexcept {
  at.skip += rows;
  while (at.piece < at.held.size() && at.skip >= at.held[at.piece]->rows) {
    at.skip -= at.held[at.piece]->rows;
    ++at.piece;
  }
}

TablePtr KeyedSpool::copy_resident(Env& env, ResidentCursor const& at, Batch room) const {
  // A piece's bytes per row include its share of the buffer alignment, so
  // the estimate errs large for fixed-width rows. Variable-width rows wider
  // than their piece's average can make a copy far larger: one that passes
  // `room` is taken again, scaled down to one row, which may still pass it,
  // and one whose allocation the memory resource refuses (rmm::out_of_memory)
  // is taken again over half its rows.
  auto const& held = at.held;
  auto const copy = [&](std::uint64_t want) {
    std::vector<::cudf::table_view> slices;
    auto skip = at.skip;
    for (auto i = at.piece; i < held.size() && want != 0; ++i) {
      auto const* piece = held[i];
      auto const take = std::min(piece->rows - skip, want);
      auto const begin = static_cast<::cudf::size_type>(skip);
      auto const end = static_cast<::cudf::size_type>(skip + take);
      slices.push_back(::cudf::slice(piece->view, {begin, end}).front());
      want -= take;
      skip = 0;
    }
    return ::cudf::concatenate(slices, env.stream, env.mr);
  };
  auto const copy_or_halve = [&](std::uint64_t& want) {
    for (;;) {
      try {
        return copy(want);
      } catch (rmm::out_of_memory const&) {
        if (want == 1) throw;
        want /= 2;
      }
    }
  };
  std::uint64_t want = 0;
  {
    auto const overhead =
        held.empty() ? 0 : 2 * buffers(held.front()->view) * rmm::CUDA_ALLOCATION_ALIGNMENT;
    auto bytes_left = room.bytes > overhead ? room.bytes - overhead : 0;
    auto skip = at.skip;
    for (auto i = at.piece; i < held.size(); ++i) {
      auto const* piece = held[i];
      auto const available = piece->rows - skip;
      skip = 0;
      auto const per_row =
          std::max<std::uint64_t>((piece->bytes + piece->rows - 1) / piece->rows, 1);
      auto const fit = std::min(available, bytes_left / per_row);
      want += fit;
      bytes_left -= fit * per_row;
      if (fit < available) break;
    }
  }
  want = std::clamp<std::uint64_t>(want, 1,
                                   std::max<std::uint64_t>(std::min(room.rows, kMaxRows), 1));
  auto rows = copy_or_halve(want);
  while (want > 1 && bytes_of(*rows) > room.bytes) {
    auto const scaled = static_cast<std::uint64_t>(static_cast<double>(want) * 0.9 *
                                                   static_cast<double>(room.bytes) /
                                                   static_cast<double>(bytes_of(*rows)));
    want = std::clamp<std::uint64_t>(scaled, 1, want - 1);
    rows.reset();
    rows = copy_or_halve(want);
  }
  return rows;
}

std::optional<KeyedSpool::Reduction> KeyedSpool::reduce_resident(
    Env& env, std::vector<std::size_t> const& ranges, Reduce const& reduce, Counters counters,
    Batch batch) {
  try {
    std::uint64_t before = 0;
    std::uint64_t bytes = 0;
    for (auto const r : ranges) {
      before += ranges_[r].resident_rows;
      bytes += ranges_[r].resident_bytes;
    }
    if (before == 0) return Reduction{};
    std::vector<TablePtr> parts;
    std::uint64_t max_bytes = 0;
    std::uint64_t max_table_bytes = 0;
    auto const sliced = ranges.size() == 1 && (before > batch.rows || bytes > batch.bytes);
    if (sliced) {
      ++(env.hull.*counters.batched);
      auto at = resident_cursor(ranges.front());
      std::uint64_t from = 0;
      auto const next = [&](Batch room, bool& more) {
        auto rows = copy_resident(env, at, room);
        auto const taken = static_cast<std::uint64_t>(rows->num_rows());
        advance(at, taken);
        from += taken;
        more = from < before;
        return rows;
      };
      auto const fold_one = [&](TablePtr rows) {
        auto const bytes = bytes_of(*rows);
        if (static_cast<std::uint64_t>(rows->num_rows()) > batch.rows || bytes > batch.bytes) {
          ++(env.hull.*counters.skipped);
          return rows;
        }
        ++(env.hull.*counters.batches);
        max_bytes = std::max(max_bytes, bytes);
        return reduce(env, rows->view());
      };
      bool more = false;
      auto first = next(batch, more);
      parts = fold(env, std::move(first), more, batch, true, next, fold_one);
      parts.back() = fold_one(std::move(parts.back()));
      max_table_bytes = max_bytes;
    } else {
      auto rows = resident(env, ranges);
      max_bytes = bytes;
      max_table_bytes = rows.bytes;
      parts.push_back(reduce(env, rows.view));
    }
    auto const* hooks = stage_runtime_test_hooks();
    if (hooks != nullptr && hooks->hull_fail_reductions) {
      throw rmm::out_of_memory{"injected reduction failure"};
    }
    Reduction out{before, 0, sliced, max_bytes, max_table_bytes};
    for (auto const& part : parts) out.after += static_cast<std::uint64_t>(part->num_rows());
    // Parts that removed no row would only cut the range into more pieces.
    if (!sliced || out.after < out.before) replace_resident(env, ranges, std::move(parts));
    return out;
  } catch (rmm::out_of_memory const&) {
    ++env.hull.abandoned_reductions;
    return std::nullopt;
  } catch (StatusError const& error) {
    // The spatial SDK refuses an allocation past its capacity (the device's
    // free bytes) before making it: as for an out-of-memory, the rows are
    // as they were.
    if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) throw;
    ++env.hull.abandoned_reductions;
    return std::nullopt;
  }
}

std::vector<KeyedSpool::Piece> KeyedSpool::pieces(Env& env, std::size_t first, std::size_t last,
                                                  TablePtr rows) const {
  std::vector<Piece> out;
  if (rows == nullptr || rows->num_rows() == 0) return out;
  if (last - first == 1) {
    out.push_back(whole(std::move(rows)));
    return out;
  }
  // The ranges as runs of buckets at the deepest range's depth.
  std::vector<std::uint64_t> starts;
  starts.reserve(last - first);
  for (auto r = first; r < last; ++r) {
    starts.push_back(ranges_[r].prefix << (max_depth_ - ranges_[r].depth));
  }
  auto const& end_range = ranges_[last - 1];
  auto const end = (end_range.prefix + 1) << (max_depth_ - end_range.depth);
  route(env, rows->view(), 1, max_depth_, starts, end, out);
  return out;
}

KeyedSpool::Piece KeyedSpool::whole(TablePtr rows) {
  auto piece = whole_view(*rows);
  piece.table = std::move(rows);
  return piece;
}

KeyedSpool::Piece KeyedSpool::whole_view(::cudf::table const& rows) {
  Piece piece;
  piece.rows = static_cast<std::uint64_t>(rows.num_rows());
  piece.view = rows.view();
  // Each of its buffers is a device allocation of at least the allocation
  // alignment, which dominates a piece of a few rows.
  piece.bytes = rows.alloc_size() + buffers(piece.view) * rmm::CUDA_ALLOCATION_ALIGNMENT;
  return piece;
}

std::uint64_t KeyedSpool::spill(Env& env, std::size_t range, std::uint64_t blob_bytes) {
  auto& target = ranges_[range];
  if (target.resident_rows == 0) return 0;
  blob_bytes = std::max<std::uint64_t>(blob_bytes, 1);
  auto& pieces = target.pieces;
  // Every resident piece's rows are written to the host before any piece
  // leaves the range: a packed piece that fits a blob as it is (at an
  // offset), the others as new blobs.
  constexpr auto kNew = std::numeric_limits<std::size_t>::max();
  struct Written final {
    Piece blob;
    std::size_t source{kNew};
    std::uint64_t offset{};
  };
  std::vector<Written> written;
  auto const blob_of = [&](::cudf::table_view rows, std::uint64_t parts) {
    Piece blob;
    blob.zeroing = std::make_shared<ZeroingResource>(env.mr);
    blob.packed = ::cudf::pack(rows, env.stream, *blob.zeroing);
    blob.rows = static_cast<std::uint64_t>(rows.num_rows());
    blob.parts = parts;
    spilled_at(blob, append(env, blob));
    written.push_back({std::move(blob)});
  };
  // Consecutive resident pieces gathered into blobs of at most about
  // blob_bytes.
  std::vector<std::size_t> group;
  std::uint64_t group_bytes = 0;
  auto const flush = [&] {
    if (group.empty()) return;
    std::vector<::cudf::table_view> views;
    std::uint64_t parts = 0;
    for (auto const i : group) {
      views.push_back(pieces[i].view);
      parts += pieces[i].parts;
    }
    auto const rows = views.size() == 1 ? nullptr : ::cudf::concatenate(views, env.stream, env.mr);
    blob_of(rows != nullptr ? rows->view() : views.front(), parts);
    group.clear();
    group_bytes = 0;
  };
  std::vector<Piece> after;
  try {
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      auto const& piece = pieces[i];
      if (piece.spilled) continue;
      if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
        if (hooks->spill_fail_pieces != 0) {
          --hooks->spill_fail_pieces;
          throw rmm::out_of_memory{"injected spill failure"};
        }
        if (hooks->spill_fail_at != 0 && --hooks->spill_fail_at == 0) {
          throw rmm::out_of_memory{"injected spill failure"};
        }
      }
      if (piece.bytes <= blob_bytes) {
        if (piece.table == nullptr) {
          flush();
          written.push_back({Piece{}, i, append(env, piece)});
          continue;
        }
        if (!group.empty() && group_bytes + piece.bytes > blob_bytes) flush();
        group.push_back(i);
        group_bytes += piece.bytes;
        continue;
      }
      // A larger piece is written in slices.
      flush();
      auto const slices = std::min(piece.rows, (piece.bytes + blob_bytes - 1) / blob_bytes);
      for (std::uint64_t s = 0; s < slices; ++s) {
        if (auto* hooks = stage_runtime_test_hooks();
            s != 0 && hooks != nullptr && hooks->spill_fail_slice != 0 &&
            --hooks->spill_fail_slice == 0) {
          throw rmm::out_of_memory{"injected spill failure"};
        }
        auto const begin = static_cast<::cudf::size_type>(piece.rows * s / slices);
        auto const end = static_cast<::cudf::size_type>(piece.rows * (s + 1) / slices);
        blob_of(::cudf::slice(piece.view, {begin, end}).front(), piece.parts);
      }
    }
    flush();
    after.reserve(pieces.size() - resident_pieces(range) + written.size());
  } catch (...) {
    ++env.hull.failed_spills;
    throw;
  }
  // Then the range holds its spilled pieces, in order, and the new ones.
  for (auto& piece : pieces) {
    if (piece.spilled) after.push_back(std::move(piece));
  }
  std::uint64_t rows = 0;
  std::uint64_t bytes = 0;
  for (auto& out : written) {
    auto& piece = out.source == kNew ? out.blob : pieces[out.source];
    if (out.source != kNew) spilled_at(piece, out.offset);
    rows += piece.rows;
    bytes += piece.bytes;
    after.push_back(std::move(piece));
  }
  auto const freed = target.resident_bytes;
  target.pieces = std::move(after);
  target.bytes = target.bytes - freed + bytes;
  target.resident_rows = target.resident_bytes = 0;
  env.hull.spilled_rows += rows;
  env.hull.spilled_bytes += bytes;
  return freed;
}

KeyedSpool::Taken::Taken() = default;
KeyedSpool::Taken::Taken(Taken&&) noexcept = default;
KeyedSpool::Taken& KeyedSpool::Taken::operator=(Taken&&) noexcept = default;
KeyedSpool::Taken::~Taken() = default;

TablePtr KeyedSpool::Taken::release() {
  ::cudf::table const* rows = nullptr;
  if (concatenated_ != nullptr) {
    rows = concatenated_.get();
  } else if (sources_.size() - last_ == 1 && sources_.back().piece.table != nullptr) {
    rows = sources_.back().piece.table.get();
  } else {
    return nullptr;
  }
  // Built before anything moves: its host allocation is the only step that
  // can throw, and the move assignment and the moves below cannot.
  auto kept = rows->view();
  TablePtr owned =
      concatenated_ != nullptr ? std::move(concatenated_) : std::move(sources_.back().piece.table);
  sources_.clear();
  last_ = 0;
  view_ = std::move(kept);
  return owned;
}

bool KeyedSpool::Taken::releasable() const noexcept {
  return concatenated_ != nullptr ||
         (sources_.size() - last_ == 1 && sources_.back().piece.table != nullptr);
}

void KeyedSpool::Taken::absorb(Taken&& next) {
  sources_.reserve(sources_.size() + next.sources_.size());
  // The earlier takes' rows are no longer read: spilled pieces keep only
  // their host blobs.
  for (auto& source : sources_) {
    if (source.piece.spilled) {
      source.piece.packed.gpu_data.reset();
      source.piece.view = ::cudf::table_view{};
    }
  }
  last_ = sources_.size();
  for (auto& source : next.sources_) sources_.push_back(std::move(source));
  concatenated_ = std::move(next.concatenated_);
  view_ = next.view_;
  parts_ = next.parts_;
  more_ = next.more_;
  next = Taken{};
}

KeyedSpool::Taken KeyedSpool::take(Env& env, std::size_t first, std::size_t last, Batch batch) {
  Taken out;
  // The pieces to take, per range, chosen before anything moves.
  std::vector<std::pair<std::size_t, std::size_t>> chosen;
  std::uint64_t rows = 0;
  std::uint64_t bytes = 0;
  for (auto r = first; r < last; ++r) {
    auto const& range = ranges_[r];
    std::size_t used = 0;
    for (; used < range.pieces.size(); ++used) {
      auto const& piece = range.pieces[used];
      if ((!chosen.empty() || used != 0) &&
          (rows + piece.rows > batch.rows || bytes + piece.bytes > batch.bytes)) {
        break;
      }
      rows += piece.rows;
      bytes += piece.bytes;
    }
    if (used != 0) chosen.emplace_back(r, used);
    if (used < range.pieces.size()) {
      out.more_ = true;
      break;
    }
  }
  if (chosen.empty()) return out;
  if (rows > kMaxRows) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "spooled rows exceed a column");
  // Spilled pieces come back into device buffers, all in one read, while
  // the spool still holds them.
  std::vector<std::unique_ptr<rmm::device_buffer>> buffers;
  std::vector<SpillStore::Segment> segments;
  for (auto const& [r, used] : chosen) {
    for (std::size_t p = 0; p < used; ++p) {
      auto const& piece = ranges_[r].pieces[p];
      buffers.emplace_back();
      if (!piece.spilled) continue;
      buffers.back() = std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(piece.bytes),
                                                            env.stream, env.mr);
      segments.push_back({piece.offset, piece.bytes, buffers.back()->data()});
    }
  }
  if (!segments.empty()) {
    HullSpan const span{env, &Env::Hulls::read_ns};
    for (auto const& segment : segments) env.hull.read_bytes += segment.bytes;
    spill_->read(segments, env.stream);
  }
  // The spilled pieces' views are built while the spool still holds them
  // (they allocate on the host); then the pieces move out, which cannot
  // throw.
  std::vector<::cudf::table_view> unpacked;
  if (!segments.empty()) {
    unpacked.resize(buffers.size());
    std::size_t at = 0;
    for (auto const& [r, used] : chosen) {
      for (std::size_t p = 0; p < used; ++p, ++at) {
        auto const& piece = ranges_[r].pieces[p];
        if (piece.spilled) {
          unpacked[at] = ::cudf::unpack(piece.packed.metadata->data(),
                                      static_cast<std::uint8_t const*>(buffers[at]->data()));
        }
      }
    }
  }
  out.sources_.reserve(buffers.size());
  std::size_t next = 0;
  for (auto const& [r, used] : chosen) {
    auto& range = ranges_[r];
    for (std::size_t p = 0; p < used; ++p) {
      auto& piece = range.pieces[p];
      range.rows -= piece.rows;
      range.bytes -= piece.bytes;
      if (piece.spilled) {
        piece.packed.gpu_data = std::move(buffers[next]);
        piece.view = std::move(unpacked[next]);
      } else {
        range.resident_rows -= piece.rows;
        range.resident_bytes -= piece.bytes;
      }
      ++next;
      out.parts_ += piece.parts;
      out.sources_.push_back({r, std::move(piece)});
    }
    range.pieces.erase(range.pieces.begin(), range.pieces.begin() + static_cast<std::ptrdiff_t>(used));
  }
  try {
    if (out.sources_.size() == 1) {
      out.view_ = out.sources_.front().piece.view;
      return out;
    }
    std::vector<::cudf::table_view> views;
    for (auto const& source : out.sources_) views.push_back(source.piece.view);
    out.concatenated_ = ::cudf::concatenate(views, env.stream, env.mr);
    out.view_ = out.concatenated_->view();
  } catch (...) {
    restore(std::move(out));
    throw;
  }
  for (auto& source : out.sources_) {
    if (source.piece.spilled) {
      source.piece.packed.gpu_data.reset();
      source.piece.view = ::cudf::table_view{};
    }
  }
  return out;
}

TablePtr KeyedSpool::take(Env& env, std::size_t first, std::size_t last, Batch batch, bool& more,
                          std::size_t* pieces) {
  auto taken = take(env, first, last, batch);
  more = taken.more();
  if (pieces != nullptr) *pieces = taken.parts();
  if (taken.empty()) return nullptr;
  try {
    if (auto owned = taken.release(); owned != nullptr) return owned;
    return std::make_unique<::cudf::table>(taken.view(), env.stream, env.mr);
  } catch (...) {
    restore(std::move(taken));
    throw;
  }
}

void KeyedSpool::restore(Taken&& taken) noexcept {
  for (auto source = taken.sources_.rbegin(); source != taken.sources_.rend(); ++source) {
    auto& piece = source->piece;
    if (piece.rows == 0) continue;
    if (piece.spilled) {
      piece.packed.gpu_data.reset();
      piece.view = ::cudf::table_view{};
    }
    auto& range = ranges_[source->range];
    range.rows += piece.rows;
    range.bytes += piece.bytes;
    if (!piece.spilled) {
      range.resident_rows += piece.rows;
      range.resident_bytes += piece.bytes;
    }
    range.pieces.insert(range.pieces.begin(), std::move(piece));
  }
  taken = Taken{};
}

}
