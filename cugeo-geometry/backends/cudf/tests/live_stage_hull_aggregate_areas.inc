// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The `grouped_areas` section of live_stage_hull_aggregate_test.cpp (included
// there, after the pool sections).

namespace {

// Each area's binary64 bits (0 for a NULL area, whose payload is
// unspecified), so -0.0 and +0.0 differ.
struct HullAreas final {
  std::vector<std::uint64_t> bits;
  std::vector<bool> valid;
  bool operator==(HullAreas const&) const = default;
};

HullAreas hull_areas_of(std::vector<std::optional<double>> const& areas) {
  HullAreas out;
  for (auto const& area : areas) {
    out.bits.push_back(area.has_value() ? std::bit_cast<std::uint64_t>(*area) : 0);
    out.valid.push_back(area.has_value());
  }
  return out;
}

HullAreas download_areas(::cudf::column_view areas, cudaStream_t stream) {
  HullAreas out;
  auto const rows = static_cast<std::size_t>(areas.size());
  out.bits.resize(rows);
  CHECK(cudaMemcpyAsync(out.bits.data(), areas.data<double>(), rows * sizeof(double),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess,
        "download hull areas");
  std::vector<::cudf::bitmask_type> mask(
      static_cast<std::size_t>(::cudf::num_bitmask_words(areas.size())));
  if (areas.nullable()) {
    CHECK(areas.offset() == 0, "hull areas at an offset");
    CHECK(cudaMemcpyAsync(mask.data(), areas.null_mask(), mask.size() * sizeof(mask[0]),
                          cudaMemcpyDeviceToHost, stream) == cudaSuccess,
          "download hull area validity");
  }
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "hull area download");
  for (std::size_t row = 0; row < rows; ++row) {
    out.valid.push_back(!areas.nullable() || ((mask[row / 32] >> (row % 32)) & 1u) != 0);
    if (!out.valid.back()) out.bits[row] = 0;
  }
  return out;
}

// grouped_hull_areas as the reading stage calls it (no spool set): each
// group's exact area over sliced offsets, members without a group, NULL,
// EMPTY and an area beyond binary64; with the SDK refusing every call of
// more than one group over more than one member row
// (StageRuntimeTestHooks::hull_area_rows), the call splits by halves of its
// groups down to single groups, as many times as `splits`.
void grouped_areas(Context& context) {
  CurrentContext current(context.cuda());
  cudaStream_t raw{};
  CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) == cudaSuccess, "stream");
  auto const stream = ::cuda::stream_ref{raw};
  auto const mr = rmm::mr::get_current_device_resource_ref();

  StageProgramBuilder builder;
  hp_groups()(builder);
  auto const& program = builder.finish();
  stage::StagePlan const plan{program};
  cugeo::geometry::cudf::detail::ProgramExecutionSchema const schema{std::pmr::new_delete_resource(),
                                                            program};

  auto const upload = [&](::cudf::data_type type, void const* host, std::size_t rows) {
    auto column = ::cudf::make_fixed_width_column(type, static_cast<::cudf::size_type>(rows),
                                                ::cudf::mask_state::UNALLOCATED, stream, mr);
    CHECK(cudaMemcpyAsync(column->mutable_view().head(), host, rows * ::cudf::size_of(type),
                          cudaMemcpyHostToDevice, raw) == cudaSuccess,
          "upload");
    CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "upload");
    return column;
  };
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_area_rows = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  struct Case final {
    char const* name;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<std::uint8_t> state;
    // The offsets are bounds[1, bounds.size() - 1).
    std::vector<std::uint64_t> bounds;
    std::vector<std::optional<double>> areas;
    std::uint64_t splits;
  };
  auto constexpr kValid = CUGEO_GEOMETRY_CUDA_NONEMPTY;
  auto constexpr kMax = std::numeric_limits<double>::max();
  std::vector<Case> const cases{
      {"five groups over sliced offsets",
       {0, 1, 1, 0, 0.5, 0, 4, 0, 0, 0, 10, 12, 12, 10},
       {0, 0, 1, 1, 0.5, 0, 0, 3, 0, 0, 10, 10, 12, 12},
       {kValid, kValid, kValid, kValid, kValid, kValid, kValid, kValid, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY,
        kValid, kValid, kValid, kValid},
       // Bounds 0 5 8 9 10 14 behind a leading and a trailing out-of-range bound.
       {7, 0, 5, 8, 9, 10, 14, 3},
       {1.0, 6.0, std::nullopt, 0.0, 4.0},
       4},
      {"two trailing groups without members",
       {0, 4, 0},
       {0, 0, 3},
       {kValid, kValid, kValid},
       {9, 0, 3, 3, 3, 9},
       {6.0, std::nullopt, std::nullopt},
       1},
      // The first hull's exact area is DBL_MAX^2 (base 2 DBL_MAX, height DBL_MAX, halved), beyond
      // the largest finite binary64: +inf, never NaN, and the second group is unaffected.
      {"an area beyond binary64",
       {-kMax, kMax, kMax, 0, 2, 0},
       {0, 0, kMax, 0, 0, 2},
       {kValid, kValid, kValid, kValid, kValid, kValid},
       {9, 0, 3, 6, 9},
       {std::numeric_limits<double>::infinity(), 2.0},
       1},
  };
  for (auto const& c : cases) {
    auto const xs = upload(::cudf::data_type{::cudf::type_id::FLOAT64}, c.x.data(), c.x.size());
    auto const ys = upload(::cudf::data_type{::cudf::type_id::FLOAT64}, c.y.data(), c.y.size());
    auto const states =
        upload(::cudf::data_type{::cudf::type_id::UINT8}, c.state.data(), c.state.size());
    auto const stored =
        upload(::cudf::data_type{::cudf::type_id::UINT64}, c.bounds.data(), c.bounds.size());
    std::vector<std::int32_t> const labels(c.state.size(),0);
    auto const srids=upload(::cudf::data_type{::cudf::type_id::INT32},labels.data(),labels.size());
    ::cudf::table_view const members{{xs->view(), ys->view(), states->view(),srids->view()}};
    auto const last = static_cast<::cudf::size_type>(c.bounds.size() - 1);
    auto const offsets = ::cudf::slice(stored->view(), {1, last}, stream).front();
    CHECK(offsets.offset() == 1 && offsets.size() == last - 1, "%s: sliced offsets view",
          c.name);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    stage::Env env{plan, schema, stream, mr, {},
                   cugeo::geometry::cudf::detail::RetainedLeases{
                       cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
    env.spatial = context.spatial;
    env.cuda_context = context.cuda();
    env.device_ordinal = 0;
    auto const areas = stage::grouped_hull_areas(env, 0, members, offsets);
    CHECK(download_areas(areas->view(), raw) == hull_areas_of(c.areas),
          "%s: grouped hull areas differ from the exact areas", c.name);
    CHECK(env.hull.area_splits == c.splits, "%s: grouped hull areas split %llu times", c.name,
          static_cast<unsigned long long>(env.hull.area_splits));
    g_checks += 2;
  }
  stage::set_stage_runtime_test_hooks(nullptr);
  CHECK(cudaStreamDestroy(raw) == cudaSuccess, "stream destroy");
}

}
