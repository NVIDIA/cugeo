// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fused row-local chains (docs/implementation/consumer-demand-adr.md, "Fused
// segments"), formed by native admission. Pure CPU.
//
// A chain is the FILTER and PROJECT stages between a READ and its consumer
// over single-consumer, non-materialized edges, without parameter
// qualifications, none delivering partial groups in place of its rows (that
// stage's strategy is an owner call, which ends the chain;
// delivers_partial_groups), into a keyless AGGREGATE (kReduce) or a TOP_K
// above 0 (kTopK). A chain into any other consumer forms no segment and runs
// DEFAULT. The chain runs as one segment per frame of the READ: its
// FILTERs narrow a row selection instead of compacting the frame, its
// PROJECTs evaluate only the items a later condition, a later demanded
// item or the consumer reads, and the consumer takes the narrowed rows.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class StagePlan;

enum class SegmentEnd : std::uint8_t {
  kReduce,  // a keyless AGGREGATE folds the selected rows
  kTopK,    // a TOP_K selects its candidates from the selected rows' keys
};

struct FusedChain final {
  std::size_t producer{};
  // The FILTER and PROJECT stages in order.
  std::vector<std::size_t> stages;
  std::size_t consumer{};
  SegmentEnd end{};
  // Per entry of `stages`: for a PROJECT, whether each item is read by a
  // later condition, a later demanded item or the consumer; empty for a
  // FILTER.
  std::vector<std::vector<bool>> demanded;
  // Whether the last PROJECT's items no one demands read only fields its
  // input holds over the selected rows (a READ field, or a demanded item of
  // the PROJECT before it), so a TOP_K evaluates them over that input at its
  // candidates instead of evaluating the chain's PROJECTs again.
  bool last_input_holds_items{};
};

// Every chain of `plan` that forms a segment.
[[nodiscard]] std::vector<FusedChain> form_chains(StagePlan const& plan);

// "<first stage>-<last stage>:<end>" ("<stage>:<end>" for one stage), the
// form the strategy pin and the query profile print.
[[nodiscard]] std::string segment_label(FusedChain const& chain);

}
