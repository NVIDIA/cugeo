// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <Python.h>
#include <arrow/c/abi.h>
#include <atomic>
#include <cstdint>
#include <new>
#include <thread>
#include <vector>

static_assert(sizeof(ArrowDeviceArray) == 128);
struct Child {
  ArrowArray* array;
  void (*release)(ArrowArray*);
  void* private_data;
};
struct Owner {
  ArrowDeviceArray original;
  std::vector<Child> children;
};
std::atomic<std::uint64_t> created{}, released{}, detached{}, gil_releases{}, child_releases{}, uncleared{}, private_not_cleared{};

void child_release(ArrowArray* array) {
  if (!PyGILState_Check()) ++uncleared;
  auto state = static_cast<Child*>(array->private_data);
  auto callback = state->release;
  array->private_data = state->private_data;
  array->release = callback;
  callback(array);
  ++child_releases;
}

Owner* observe(ArrowDeviceArray* root) noexcept {
  if (!root || !root->array.release) return nullptr;
  auto owner = new (std::nothrow) Owner{};
  if (!owner) return nullptr;
  try {
    owner->children.reserve(root->array.n_children);
    for (std::int64_t i = 0; i < root->array.n_children; ++i) {
      auto child = root->array.children[i];
      if (!child || !child->release) { delete owner; return nullptr; }
      owner->children.push_back({child, child->release, child->private_data});
    }
  } catch (...) { delete owner; return nullptr; }
  owner->original = *root;
  for (auto& child : owner->children) {
    child.array->private_data = &child;
    child.array->release = child_release;
  }
  ++created;
  return owner;
}

void invoke(Owner* owner, ArrowArray* array) {
  if (!PyGILState_Check()) ++detached;
  auto gil = PyGILState_Ensure();
  if (PyGILState_Check()) ++gil_releases;
  array->release(array);
  if (array->release) ++uncleared;
  if (array->private_data) ++private_not_cleared;
  ++released;
  PyGILState_Release(gil);
  delete owner;
}
void capsule_release(ArrowArray* array) {
  auto owner = static_cast<Owner*>(array->private_data);
  array->release = owner->original.array.release;
  array->private_data = owner->original.array.private_data;
  invoke(owner, array);
}
extern "C" int owner_bridge_observe(ArrowDeviceArray* root) noexcept {
  auto owner = observe(root);
  if (!owner) return 0;
  root->array.private_data = owner;
  root->array.release = capsule_release;
  return 1;
}
extern "C" void* owner_bridge_move(ArrowDeviceArray* root) noexcept {
  auto owner = observe(root);
  if (owner) root->array.release = nullptr;
  return owner;
}
void retire(Owner* owner) { invoke(owner, &owner->original.array); }
extern "C" void owner_bridge_release(void* pointer, int thread) {
  auto owner = static_cast<Owner*>(pointer);
  if (thread) std::thread([owner] { retire(owner); }).join();
  else retire(owner);
}
extern "C" void owner_bridge_stats(std::uint64_t* out) {
  out[0] = created; out[1] = released; out[2] = detached;
  out[3] = gil_releases; out[4] = child_releases; out[5] = uncleared; out[6] = private_not_cleared;
}
