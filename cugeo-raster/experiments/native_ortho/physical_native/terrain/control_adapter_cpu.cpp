// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand CPU fixture at the caller-selected terrain DSO boundary. Payloads
// are host nodes; native shared_ptr leases and admission use the production helper.
#include "adapter.h"
#include "resource_accounting.h"
#include <cstdio>
#include <vector>

namespace {
using namespace cugeo_terrain_resources;
struct BudgetOwner { uintptr_t context; std::shared_ptr<Budget> value; };
struct Tile {
  Charge charge;
  std::vector<double> nodes;
  std::vector<std::shared_ptr<Tile>> parts;
  uintptr_t context;
  explicit Tile(uintptr_t c, std::shared_ptr<Budget> budget = {})
      : charge(std::move(budget)), context(c) {}
};
struct Handle { std::shared_ptr<Tile> tile; };
template <class F> int boundary(char *error, size_t size, F body) {
  if (error && size) *error = 0;
  try { body(); return 0; }
  catch (int status) {
    if (error && size) std::snprintf(error, size, "CPU control refusal");
    return status;
  } catch (const std::bad_alloc &) { return 3; }
}
void require(bool valid) { if (!valid) throw 1; }
}

extern "C" int cugeo_terrain_budget_create(uintptr_t context, size_t capacity,
    void **out, char *error, size_t size) {
  if (out) *out = nullptr;
  return boundary(error, size, [&] {
    require(context && out);
    *out = new BudgetOwner{context, std::make_shared<Budget>(capacity)};
  });
}
extern "C" int cugeo_terrain_budget_close(void *owner, char *error, size_t size) {
  return boundary(error, size, [&] { delete static_cast<BudgetOwner *>(owner); });
}
extern "C" int cugeo_terrain_budget_info(void *owner, size_t *out, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(owner && out);
    static_cast<BudgetOwner *>(owner)->value->info(out);
  });
}
extern "C" int cugeo_terrain_build_retained(void *owner, uintptr_t context, uintptr_t stream,
    const CugeoTerrainTile *tiles, size_t count, void **out, char *error, size_t size) {
  if (out) *out = nullptr;
  return boundary(error, size, [&] {
    require(owner && out && tiles && count == 1 && stream > 2);
    auto budget = static_cast<BudgetOwner *>(owner);
    require(context == budget->context && tiles->size == 1 && tiles->raw);
    auto tile = std::make_shared<Tile>(context, budget->value);
    tile->nodes.assign(tiles->raw, tiles->raw + 1);
    if (!tile->charge.resize(tile->nodes.capacity() * sizeof(double))) throw 3;
    *out = new Handle{std::move(tile)};
  });
}
extern "C" int cugeo_terrain_assemble(uintptr_t context, uintptr_t stream,
    void *const *tiles, size_t count, void **out, char *error, size_t size) {
  if (out) *out = nullptr;
  return boundary(error, size, [&] {
    require(tiles && count && out && stream > 2);
    auto atlas = std::make_shared<Tile>(context);
    for (size_t i = 0; i < count; ++i) {
      require(tiles[i]);
      auto &tile = static_cast<Handle *>(tiles[i])->tile;
      require(tile->context == context && !tile->nodes.empty());
      atlas->parts.push_back(tile);
    }
    *out = new Handle{std::move(atlas)};
  });
}
extern "C" int cugeo_terrain_atlas_bytes(void *owner, size_t *out, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(owner && out);
    auto &tile = static_cast<Handle *>(owner)->tile;
    out[0] = tile->nodes.capacity() * sizeof(double); out[1] = 0;
  });
}
extern "C" int cugeo_terrain_tile_leases(void *owner, size_t *out, char *error, size_t size) {
  if (out) *out = 0;
  return boundary(error, size, [&] {
    require(owner && out);
    auto &tile = static_cast<Handle *>(owner)->tile;
    require(!tile->nodes.empty());
    *out = external_leases(tile);
  });
}
extern "C" int cugeo_terrain_close(void *owner, char *error, size_t size) {
  return boundary(error, size, [&] { delete static_cast<Handle *>(owner); });
}
extern "C" int cugeo_terrain_control_lease(void *owner, void **out, char *error, size_t size) {
  if (out) *out = nullptr;
  return boundary(error, size, [&] {
    require(owner && out);
    *out = new Handle{static_cast<Handle *>(owner)->tile};
  });
}
extern "C" int cugeo_terrain_control_value(void *owner, double *out, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(owner && out);
    auto &atlas = static_cast<Handle *>(owner)->tile;
    require(!atlas->parts.empty());
    *out = atlas->parts[0]->nodes.at(0);
  });
}
extern "C" int cugeo_terrain_build(uintptr_t, uintptr_t, const CugeoTerrainTile *, size_t,
    void **out, char *, size_t) { if (out) *out = nullptr; return 2; }
extern "C" int cugeo_terrain_compute(void *, uintptr_t, const double *, size_t,
    const double *, size_t, const double *, size_t, size_t, uint64_t, uint64_t,
    void **out, char *, size_t) { if (out) *out = nullptr; return 2; }
extern "C" int cugeo_terrain_query(void *, int *out, char *, size_t) { if (out) *out = 0; return 2; }
extern "C" int cugeo_terrain_wait(void *, char *, size_t) { return 2; }
extern "C" int cugeo_terrain_execution_close(void *, char *, size_t) { return 2; }

// NativeError mirrors the private physical boundary consumed by Native.call.
struct NativeError { size_t size; int32_t kind; unsigned char message[768]; };
extern "C" int cugeo_local_physical_control_status(int status, NativeError *error) {
  if (!error || error->size != sizeof(NativeError)) return 1;
  error->kind = status;
  std::snprintf(reinterpret_cast<char *>(error->message), sizeof(error->message), "CPU control refusal");
  return status;
}
extern "C" int cugeo_local_physical_control_admit(size_t capacity, size_t requested, NativeError *error) {
  auto budget = std::make_shared<Budget>(capacity);
  Charge charge(budget);
  return cugeo_local_physical_control_status(!requested ? 1 : charge.resize(requested) ? 0 : 3, error);
}
