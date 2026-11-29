// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "query_resource_owner.hpp"
#include "stage_plan/stage_row_family_read.hpp"

#include <cugeo_geometry_cudf_interop_test_support/host_allocation.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <rmm/mr/callback_memory_resource.hpp>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <string_view>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
namespace stage = cugeo::geometry::cudf::detail::stage;
using cugeo::geometry::cudf::detail::ProviderDeviceLeaseOwner;
using cugeo::geometry::cudf::detail::QueryResourceOwner;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo_geometry_cudf_interop_test_support::host_allocation::fail_allocations;

struct Observed final {
  bool parent_live{};
  unsigned allocations{}, deallocations{}, parent_destructions{};
};

// The coordinator accepts this upstream boundary; its real reservation,
// accounting gate and resource adaptors still allocate and retire each block.
struct Parent final {
  Observed& observed;
  rmm::mr::callback_memory_resource upstream;

  explicit Parent(Observed& state)
      : observed(state), upstream{
          [](std::size_t n, ::cuda::stream_ref, void* opaque) {
            auto& o = *static_cast<Observed*>(opaque);
            assert(o.parent_live);
            auto* p = ::operator new(n, std::align_val_t{256});
            ++o.allocations;
            return p;
          },
          [](void* p, std::size_t, ::cuda::stream_ref, void* opaque) {
            auto& o = *static_cast<Observed*>(opaque);
            assert(o.parent_live);
            ::operator delete(p, std::align_val_t{256});
            ++o.deallocations;
          }, &state, &state} {
    observed.parent_live = true;
  }
  ~Parent() {
    assert(observed.allocations == observed.deallocations);
    observed.parent_live = false;
    ++observed.parent_destructions;
  }
};

struct Block final {
  rmm::device_async_resource_ref mr;
  std::uint8_t* data;
  explicit Block(rmm::device_async_resource_ref resource)
      : mr(resource), data(static_cast<std::uint8_t*>(mr.allocate(
          ::cuda::stream_ref{cudaStream_t{}}, 256, 256))) {}
  ~Block() { mr.deallocate(::cuda::stream_ref{cudaStream_t{}}, data, 256, 256); }
};
struct Scratch final { std::shared_ptr<Block> rows, gathered; };
struct Pending final {
  std::uint8_t* destination{};
  std::uint8_t const* row{}, *values{};
  bool fails{true};
  unsigned completed{};
  std::uint8_t observed{};
};

cugeo_geometry_cuda_status release(cugeo_geometry_cuda_device_lease* token, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto* p = reinterpret_cast<Pending*>(token);
  if (p->fails) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  *p->destination = p->values[*p->row];
  p->observed = *p->destination;
  ++p->completed;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

void failed_release_outlives_outer_query_and_parent(bool destroy_coordinator) {
  Observed observed;
  Pending pending;
  interop::lease_retainer retained(release);
  interop::lease_retainer::account account(retained);
  std::weak_ptr<QueryResourceOwner> query_weak;
  auto coordinator = std::make_unique<cugeo::geometry::cudf::memory_coordinator>(
      cugeo::geometry::cudf::bootstrap_envelope{1u << 20});
  interop::lease_ops<cugeo_geometry_cuda_device_lease> ops{nullptr,
      [](void*, cugeo_geometry_cuda_device_lease* p, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return release(p, diagnostic);
      }};
  {
    auto parent = std::make_shared<Parent>(observed);
    auto owner = std::make_shared<QueryResourceOwner>(parent, coordinator->admit(
        cugeo::geometry::cudf::query_envelope{0, 0, 4096},
        cugeo::geometry::cudf::rmm_upstream_resource{parent->upstream}));
    query_weak = owner;
    auto const mr = owner->query.relational_resource();
    {
      ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> lease{ops, account.quarantine()};
      bool original = false;
      try {
        (void)stage::read_row_family(lease, owner, Scratch{},
            [&](Scratch& scratch) {
              scratch.rows = std::make_shared<Block>(mr);
              scratch.rows->data[0] = 1;
            },
            [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic*) noexcept {
              *out = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&pending);
              return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
            },
            [&](std::uint8_t& destination, Scratch& scratch) {
              scratch.gathered = std::make_shared<Block>(mr);
              scratch.gathered->data[0] = 1;
              scratch.gathered->data[1] = 3;
              pending.destination = &destination;
              pending.row = scratch.rows->data;
              pending.values = scratch.gathered->data;
              fail_allocations = true;
            });
      } catch (StatusError const& e) {
        original = e.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
                   std::string_view(e.what()) == "release geometry storage";
      }
      fail_allocations = false;
      assert(original && retained.size() == 1);
    }
    assert(account.forget() == 1 && account.size() == 0 && retained.size() == 1);
    // The executor has established stream completion and drops its normal
    // query/context handles. The failed token still owns its charged scratch.
    assert(!owner->query.relational_telemetry().fully_retired);
  }
  if (destroy_coordinator) coordinator.reset();
  assert(!query_weak.expired() && observed.parent_live);
  assert(observed.allocations != 0 && observed.deallocations == 0);
  fail_allocations = true;
  bool allocation_refused = false;
  try { (void)retained.retry(); } catch (std::bad_alloc const&) { allocation_refused = true; }
  fail_allocations = false;
  assert(allocation_refused && pending.completed == 0);
  assert(retained.retry() == 1);
  assert(retained.size() == 1 && !query_weak.expired());
  pending.fails = false;
  assert(retained.retry() == 0);
  assert(pending.completed == 1 && pending.observed == 3);
  assert(retained.size() == 0 && query_weak.expired());
  assert(observed.allocations == observed.deallocations);
  assert(!observed.parent_live && observed.parent_destructions == 1);
  if (coordinator) assert(coordinator->telemetry().live_queries == 0);
  assert(retained.retry() == 0);
  assert(pending.completed == 1);
}
}

int main() {
  failed_release_outlives_outer_query_and_parent(false);
  std::puts("PASS failed release retains real query resource through outer teardown and retry");
  failed_release_outlives_outer_query_and_parent(true);
  std::puts("PASS parent allocator and query accounting outlive context-side cleanup");
}
