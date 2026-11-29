// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cudf::test::FailingResource
// (tests/support/failing_resource.hpp): `never` refuses nothing; Refuse::once
// refuses exactly the chosen request; Refuse::from_then_on refuses it and
// every later one; fail_next() refuses the next request once; requests(),
// refusals(), outstanding() and outstanding_bytes() count what happened; a
// deallocation that matches no live allocation aborts; a resource equals only
// itself.
#include "failing_resource.hpp"
#include "self_test.hpp"

#include <cstddef>
#include <cstdio>
#include <new>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::aborts;
using cugeo::geometry::cudf::test::expect;
using cugeo::geometry::cudf::test::FailingResource;

// Requests `count` allocations of `bytes`; true for each one that was served.
std::vector<bool> serve(FailingResource& resource, std::size_t count, std::size_t bytes = 16)
{
  std::vector<bool> served;
  std::vector<void*> held;
  for (std::size_t index = 0; index < count; ++index) {
    try {
      held.push_back(resource.allocate(bytes, alignof(std::max_align_t)));
      served.push_back(true);
    } catch (std::bad_alloc const&) {
      served.push_back(false);
    }
  }
  for (void* pointer : held) resource.deallocate(pointer, bytes, alignof(std::max_align_t));
  return served;
}

void never_refuses()
{
  FailingResource resource;
  expect(serve(resource, 64) == std::vector<bool>(64, true), "never: every request is served");
  expect(resource.requests() == 64 && resource.refusals() == 0, "never: 64 requests, no refusal");
}

void refuses_once()
{
  FailingResource resource(2);
  expect(serve(resource, 5) == std::vector<bool>{true, true, false, true, true},
         "once: only request 2 is refused");
  expect(resource.requests() == 5 && resource.refusals() == 1, "once: one refusal in five requests");
}

void refuses_from_then_on()
{
  FailingResource resource(2, FailingResource::Refuse::from_then_on);
  expect(serve(resource, 5) == std::vector<bool>{true, true, false, false, false},
         "from_then_on: request 2 and every later one are refused");
  expect(resource.refusals() == 3, "from_then_on: three refusals");
  FailingResource first(0, FailingResource::Refuse::from_then_on);
  expect(serve(first, 3) == std::vector<bool>(3, false), "from_then_on at 0 refuses everything");
}

void fail_next_refuses_one()
{
  FailingResource resource;
  expect(serve(resource, 3) == std::vector<bool>(3, true), "fail_next: served before");
  resource.fail_next();
  expect(serve(resource, 3) == std::vector<bool>{false, true, true}, "fail_next: only the next request");
  expect(resource.requests() == 6 && resource.refusals() == 1, "fail_next: one refusal");
}

void counts_outstanding_allocations()
{
  FailingResource resource;
  void* a = resource.allocate(24, 8);
  void* b = resource.allocate(40, 8);
  expect(resource.outstanding() == 2 && resource.outstanding_bytes() == 64, "two allocations, 64 bytes");
  resource.deallocate(a, 24, 8);
  expect(resource.outstanding() == 1 && resource.outstanding_bytes() == 40, "one left after a release");
  resource.deallocate(b, 40, 8);
  expect(resource.outstanding() == 0 && resource.outstanding_bytes() == 0, "all returned");
  FailingResource other;
  expect(resource.is_equal(resource) && !resource.is_equal(other), "equal only to itself");
}

void mismatched_deallocation_aborts()
{
  aborts([] {
    FailingResource resource;
    void* pointer = std::pmr::new_delete_resource()->allocate(8, 8);
    resource.deallocate(pointer, 8, 8);
  }, "a deallocation with nothing outstanding aborts");
  aborts([] {
    FailingResource resource;
    void* pointer = resource.allocate(8, 8);
    resource.deallocate(pointer, 16, 8);
  }, "a deallocation of more bytes than are outstanding aborts");
}

}

int main()
{
  never_refuses();
  refuses_once();
  refuses_from_then_on();
  fail_next_refuses_one();
  counts_outstanding_allocations();
  mismatched_deallocation_aborts();
  std::puts("failing resource: passed");
  return 0;
}
