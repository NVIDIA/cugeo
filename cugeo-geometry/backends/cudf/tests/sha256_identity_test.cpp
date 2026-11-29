// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "identity.hpp"
#include "sha256.hpp"
#include "identity-fixture-pins.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace {

using cugeo::geometry::cudf::detail::IdentityComponentMaterial;
using cugeo::geometry::cudf::detail::IdentityProperty;
using cugeo::geometry::cudf::detail::Sha256;
using cugeo::geometry::cudf::detail::Sha256Digest;

[[nodiscard]] std::string hex(const Sha256Digest& digest) {
  const auto encoded = cugeo::geometry::cudf::detail::encode_sha256_hex(digest);
  return {encoded.data(), encoded.size()};
}

void expect_hash(std::string_view input, std::string_view expected) {
  assert(hex(Sha256::hash(input)) == expected);
}

void sha256_vectors() {
  expect_hash("", "e3b0c44298fc1c149afbf4c8996fb924"
                  "27ae41e4649b934ca495991b7852b855");
  expect_hash("abc", "ba7816bf8f01cfea414140de5dae2223"
                     "b00361a396177a9cb410ff61f20015ad");
  expect_hash("abcdbcdecdefdefgefghfghighijhijk"
              "ijkljklmklmnlmnomnopnopq",
              "248d6a61d20638b8e5c026930c3e6039"
              "a33ce45964ff2167f6ecedd419db06c1");

  const std::string million(1'000'000, 'a');
  expect_hash(million, "cdc76e5c9914fb9281a1c7e284d73e67"
                       "f1809a48a497200e046d39ccc7112cd0");

  std::array<std::byte, 65> boundary{};
  for (std::size_t index = 0; index < boundary.size(); ++index) {
    boundary[index] = static_cast<std::byte>(index);
  }
  constexpr std::array<std::string_view, 5> boundary_hashes{
      "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59",
      "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562",
      "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488",
      "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108",
      "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"};
  constexpr std::array<std::size_t, 5> boundary_sizes{55, 56, 63, 64, 65};
  for (std::size_t index = 0; index < boundary_sizes.size(); ++index) {
    assert(hex(Sha256::hash(
               std::span<const std::byte>(boundary).first(boundary_sizes[index]))) ==
           boundary_hashes[index]);
  }

  Sha256 streaming;
  const std::string_view text = "the quick brown fox jumps over the lazy dog";
  for (const char value : text) {
    streaming.update(std::string_view(&value, 1));
  }
  assert(hex(streaming.digest()) ==
         "05c6e08f1d9fdafa03147fcb8f82f124"
         "c76d2f70e3d989dc8aadb5e7d7450bec");
  // digest() snapshots state and does not prevent later streaming updates.
  streaming.update(".");
  assert(hex(streaming.digest()) ==
         "18e8d559417db8a93707c11b11bb90b5"
         "6638049a5994006ed4b2705e4d86587f");

  Sha256 pointer_api;
  pointer_api.update(text.data(), text.size());
  const cugeo_geometry_cudf_digest256 finished = pointer_api.finish();
  const Sha256Digest expected = Sha256::hash(text);
  assert(std::memcmp(finished.bytes, expected.data(), expected.size()) == 0);
}

void component_vector() {
  constexpr std::array<IdentityProperty, 6> properties{{
      {"library.realpath", "756e617661696c61626c65"},
      {"library.sha256", "756e617661696c61626c65"},
      {"cmake.file_count", "30"},
      {"cmake.tree_sha256", "756e617661696c61626c65"},
      {"include.file_count", "30"},
      {"include.tree_sha256", "756e617661696c61626c65"},
  }};
  const IdentityComponentMaterial component{
      1, "libcudf", "unavailable", properties,
      "77f4b06e351fbd41abbde9aa9226f414b6d9da89e3bb18fd917cfd1cd03f0a29"};
  Sha256Digest digest{};
  assert(cugeo::geometry::cudf::detail::compute_component_digest(component, digest));
  assert(hex(digest) == component.configured_digest_hex);

  auto bad = properties;
  bad[2].value_hex = "3";
  const IdentityComponentMaterial malformed{1, "libcudf", "unavailable", bad,
                                             {}};
  assert(!cugeo::geometry::cudf::detail::compute_component_digest(malformed, digest));
  bad = properties;
  bad[2].value_hex = "c0af";
  const IdentityComponentMaterial malformed_utf8{
      1, "libcudf", "unavailable", bad, {}};
  assert(!cugeo::geometry::cudf::detail::compute_component_digest(malformed_utf8,
                                                          digest));
}

void complete_vector() {
  constexpr std::array<std::string_view, 10> names{
      "libcudf",      "rmm",          "cccl",          "cuda-runtime",
      "cuda-toolkit", "cugeo-geometry-cuda", "compiler-abi",  "architecture",
      "patch-manifest", "source-closure"};
  const std::array schemas{
      cugeo::geometry::cudf::detail::build_component_schema(CUGEO_GEOMETRY_CUDF_BUILD_COMPILER_ABI),
      cugeo::geometry::cudf::detail::build_component_schema(CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE),
      cugeo::geometry::cudf::detail::build_component_schema(CUGEO_GEOMETRY_CUDF_BUILD_PATCH_MANIFEST),
      cugeo::geometry::cudf::detail::build_component_schema(CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE)};
  const std::array<std::string_view, 10> versions{
      "unavailable", "unavailable", "unavailable", "unavailable", "unavailable",
      "unavailable",
      {schemas[0].data(), 64}, {schemas[1].data(), 64},
      {schemas[2].data(), 64}, {schemas[3].data(), 64}};
  constexpr auto digests = identity_fixture::complete_vector_digests;

  std::array<cugeo_geometry_cudf_build_component, 10> components{};
  for (std::size_t index = 0; index < components.size(); ++index) {
    auto& component = components[index];
    component.struct_size = sizeof(cugeo_geometry_cudf_build_component);

    component.component_kind = static_cast<std::uint32_t>(index + 1);
    component.name = {reinterpret_cast<const std::uint8_t*>(names[index].data()),
                      names[index].size()};
    component.version = {
        reinterpret_cast<const std::uint8_t*>(versions[index].data()),
        versions[index].size()};
    Sha256Digest digest{};
    assert(cugeo::geometry::cudf::detail::decode_sha256_hex(digests[index], digest));
    std::memcpy(component.identity.bytes, digest.data(), digest.size());
  }
  Sha256Digest complete{};
  assert(cugeo::geometry::cudf::detail::compute_complete_identity_digest(components,
                                                                 complete));
  assert(hex(complete) == identity_fixture::complete_vector_digest);

  for (std::size_t index = 6; index < components.size(); ++index) {
    const auto saved = components[index].version;
    constexpr std::array<std::string_view, 3> hostile{
        "", "unknown", "0000000000000000000000000000000000000000000000000000000000000000"};
    for (const auto value : hostile) {
      components[index].version = {
          reinterpret_cast<const std::uint8_t*>(value.data()), value.size()};
      assert(!cugeo::geometry::cudf::detail::compute_complete_identity_digest(components, complete));
    }
    components[index].version = saved;
  }
  components[1].component_kind = 1;
  assert(!cugeo::geometry::cudf::detail::compute_complete_identity_digest(components,
                                                                  complete));
}

void monotonic_identity() {
  const cugeo_geometry_cudf_identity first =
      cugeo::geometry::cudf::detail::next_monotonic_identity();
  const cugeo_geometry_cudf_identity second =
      cugeo::geometry::cudf::detail::next_monotonic_identity();
  assert(first.hi != 0 && first.lo != 0);
  assert(second.hi == first.hi && second.lo == first.lo + 1);
}

}

int main() {
  sha256_vectors();
  component_vector();
  complete_vector();
  monotonic_identity();
  return 0;
}
