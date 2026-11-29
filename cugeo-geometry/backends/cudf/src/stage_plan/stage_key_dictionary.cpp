// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns group key tuple labelling (see stage_key_dictionary.hpp).

#include "stage_plan/stage_key_dictionary.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_ordered_float8.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// The same storage: the same owner, or for a borrowed view the same extent
// of the same buffer. A held owner keeps its storage from being reused.
bool same_source(Column const& a, Column const& b) {
  if (a.owned != nullptr || b.owned != nullptr) return a.owned == b.owned;
  return a.view.type() == b.view.type() && a.view.head() == b.view.head() &&
         a.view.size() == b.view.size() && a.view.offset() == b.view.offset() &&
         a.view.null_mask() == b.view.null_mask();
}

// The map every key is lazily gathered through, nullptr when they differ or
// one is not lazy.
std::shared_ptr<::cudf::column> shared_map(std::vector<Column> const& keys) {
  std::shared_ptr<::cudf::column> map;
  for (auto const& key : keys) {
    if (key.kind != Column::Kind::kValue || key.lazy == nullptr) return nullptr;
    if (map == nullptr) map = key.lazy->map;
    if (key.lazy->map != map) return nullptr;
  }
  return map;
}

// Device bytes of `view`'s values: fixed-width values, string characters
// and children (offsets included), null masks left out; a sliced view
// counts its children whole. Reads a strings column's character count (a
// host synchronization).
std::uint64_t value_bytes(Env& env, ::cudf::column_view const& view) {
  std::uint64_t bytes = 0;
  if (::cudf::is_fixed_width(view.type())) {
    bytes += ::cudf::size_of(view.type()) * static_cast<std::uint64_t>(view.size());
  }
  if (view.type().id() == ::cudf::type_id::STRING) {
    bytes += static_cast<std::uint64_t>(::cudf::strings_column_view{view}.chars_size(env.stream));
  }
  for (auto child = view.child_begin(); child != view.child_end(); ++child) {
    bytes += value_bytes(env, *child);
  }
  return bytes;
}

// Whether labelling every row of `rows` at once fits the device memory a
// join page may plan on (Env::page_bytes): the dictionary's copy of the
// distinct tuples (at most the rows' bytes) and, per row, its label, its
// position among the new rows, the distinct hash set and its indices, and
// the new level's index.
bool labelling_fits(Env& env, std::vector<::cudf::column_view> const& rows) {
  constexpr std::uint64_t kBytesPerRow = 48;
  std::uint64_t bytes = kBytesPerRow * static_cast<std::uint64_t>(rows.front().size());
  for (auto const& column : rows) bytes += value_bytes(env, column);
  return bytes <= env.page_bytes();
}

// Device bytes a resident tuple's index entry is planned at: the distinct
// hash join's slot (hash and row) at its load factor.
constexpr std::uint64_t kIndexBytesPerTuple = 16;

}  // namespace

KeyDictionary::KeyDictionary(std::vector<::cudf::data_type> const& types) : types_(types) {}

bool KeyDictionary::own_values(std::vector<Column> const& keys) const {
  if (values_.empty()) return false;
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (!same_source(keys[k].lazy->source, values(k))) return false;
  }
  return true;
}

void KeyDictionary::collapse(Env& env) {
  if (!values_.empty()) return;
  auto tuples = levels_.tuples(env);
  if (tuples.empty()) {
    for (auto const type : types_) tuples.emplace_back(::cudf::make_empty_column(type).release());
  }
  values_ = std::move(tuples);
  levels_ = KeyLevels{};
}

Column KeyDictionary::values(std::size_t key) const {
  if (values_.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "group key dictionary values before collapse");
  }
  Column value;
  value.kind = Column::Kind::kValue;
  value.owned = values_.at(key);
  value.view = value.owned->view();
  return value;
}

std::shared_ptr<::cudf::column> KeyDictionary::labels(Env& env, std::vector<Column> const& keys,
                                                    ::cudf::size_type rows) {
  if (keys.size() != types_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "group key dictionary arity");
  }
  if (auto const map = shared_map(keys); map != nullptr) {
    if (own_values(keys)) {
      ++env.hull.label_mapped;
      return map;
    }
    if (!values_.empty()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "group key dictionary labelled after collapse");
    }
    auto const from_source = [&] {
      if (source_.empty()) return false;
      for (std::size_t k = 0; k < keys.size(); ++k) {
        if (!same_source(keys[k].lazy->source, source_[k])) return false;
      }
      return true;
    };
    if (!from_source()) {
      source_.clear();
      source_labels_.reset();
      std::vector<Column> sources;
      std::vector<::cudf::column_view> views;
      for (auto const& key : keys) {
        sources.push_back(key.lazy->source);
        views.push_back(key.lazy->source.view);
      }
      source_ = std::move(sources);
      // source_ is kept before labelling, so a source whose labelling does
      // not fit, or fails, is looked up page by page from then on.
      if (labelling_fits(env, views)) {
        try {
          source_labels_ = insert(env, ::cudf::table_view{views});
        } catch (Unresident const&) {
        }
      }
    }
    if (source_labels_ != nullptr) {
      ++env.hull.label_mapped;
      auto labels = cudf_compat::gather(::cudf::table_view{{source_labels_->view()}}, map->view(),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
      return std::shared_ptr<::cudf::column>(std::move(labels->release().front()).release());
    }
  }
  if (!values_.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "group key dictionary labelled after collapse");
  }
  ++env.hull.label_lookups;
  std::vector<std::shared_ptr<::cudf::column>> keep(keys.size());
  std::vector<::cudf::column_view> views;
  for (std::size_t k = 0; k < keys.size(); ++k) {
    views.push_back(as_column(env, keys[k], rows, keep[k]));
  }
  return insert(env, ::cudf::table_view{views});
}

std::shared_ptr<::cudf::column> KeyDictionary::insert(Env& env, ::cudf::table_view rows) {
  auto const count = rows.num_rows();
  auto const labelled = [&](rmm::device_uvector<std::int32_t>&& ids) {
    return std::make_shared<::cudf::column>(std::move(ids), rmm::device_buffer{}, 0);
  };
  auto ids = levels_.probe(env, rows);
  if (count == 0) return labelled(std::move(ids));
  rmm::device_uvector<std::int32_t> positions(static_cast<std::size_t>(count), env.stream, env.mr);
  // The insert's one host read: the new rows' count sizes their gather.
  auto const unknown =
      number_new_groups(ids.data(), count, levels_.size(), positions.data(), env.stream, env.mr);
  ++env.hull.label_host_reads;
  if (unknown == 0) return labelled(std::move(ids));
  ::cudf::column_view const at{::cudf::data_type{::cudf::type_id::INT32}, unknown, positions.data(),
                             nullptr, 0};
  auto unseen = cudf_compat::gather(rows, at, ::cudf::out_of_bounds_policy::DONT_CHECK,
                                    ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr,
                                    env.mr);
  auto const first =
      ::cudf::distinct_indices(unseen->view(), ::cudf::duplicate_keep_option::KEEP_ANY,
                             ::cudf::null_equality::EQUAL, ::cudf::nan_equality::ALL_EQUAL,
                             env.stream, env.mr);
  auto fresh = cudf_compat::gather(unseen->view(), first->view(),
                                   ::cudf::out_of_bounds_policy::DONT_CHECK,
                                   ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr,
                                   env.mr);
  unseen.reset();
  auto const tuples =
      static_cast<std::uint64_t>(size()) + static_cast<std::uint64_t>(fresh->num_rows());
  if (tuples > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
                      "group key dictionary: more distinct key tuples than INT32 labels");
  }
  if (levels_.bytes() + fresh->alloc_size() + kIndexBytesPerTuple * tuples > env.page_bytes()) {
    throw Unresident{};
  }
  auto next = levels_;
  KeyLevels::Counts counts;
  next.append(env, std::move(fresh), counts);
  auto relabelled = next.probe(env, rows);
  levels_ = std::move(next);
  env.hull.label_indexed += counts.indexed;
  env.hull.label_levels_built += 1 + counts.merges;
  env.hull.label_tuples = std::max(env.hull.label_tuples, static_cast<std::uint64_t>(size()));
  return labelled(std::move(relabelled));
}

}  // namespace cugeo::geometry::cudf::detail::stage
