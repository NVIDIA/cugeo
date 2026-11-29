// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "identity.hpp"

#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <exception>
#include <limits>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::string_view kComponentDomain =
    "spatial-cudf/build-component\n";
constexpr std::string_view kCompleteDomain =
    "spatial-cudf/complete-backend\n";
constexpr std::array<std::string_view, kBuildInputComponentCount>
    kComponentNames{"libcudf",       "rmm",          "cccl",
                    "cuda-runtime",  "cuda-toolkit", "cugeo-geometry-cuda",
                    "compiler-abi",  "architecture", "patch-manifest",
                    "source-closure"};
constexpr std::array<std::string_view, 6> kLibraryProperties{
    "library.realpath",    "library.sha256",   "cmake.file_count",
    "cmake.tree_sha256",   "include.file_count", "include.tree_sha256"};
constexpr std::array<std::string_view, 4> kCcclProperties{
    "cmake.file_count", "cmake.tree_sha256", "include.file_count",
    "include.tree_sha256"};
constexpr std::array<std::string_view, 6> kCudaRuntimeProperties{
    "cudart.realpath", "cudart.soname", "cudart.sha256",
    "cuda_driver_link.realpath", "cuda_driver_link.soname",
    "cuda_driver_link.sha256"};
constexpr std::array<std::string_view, 5> kCudaToolkitProperties{
    "root.realpath", "nvcc.realpath", "nvcc.sha256", "include.file_count",
    "include.tree_sha256"};
constexpr std::array<std::string_view, 6> kCugeoGeometryCudaProperties{
    "library.realpath", "library.soname", "library.sha256", "api.sha256",
    "include.file_count", "include.tree_sha256"};
constexpr std::array<std::string_view, 39> kCompilerProperties{
    "c.realpath", "c.id", "c.version", "c.sha256",
    "cxx.realpath", "cxx.id", "cxx.version", "cxx.sha256",
    "cuda.realpath", "cuda.id", "cuda.version", "cuda.sha256",
    "cuda_host.realpath", "cuda_host.id", "cuda_host.version",
    "cuda_host.sha256", "linker.realpath", "linker.sha256", "ar.realpath",
    "ar.sha256", "ranlib.realpath", "ranlib.sha256", "c_launcher.command",
    "c_launcher.realpath", "c_launcher.sha256", "cxx_launcher.command",
    "cxx_launcher.realpath", "cxx_launcher.sha256", "cuda_launcher.command",
    "cuda_launcher.realpath", "cuda_launcher.sha256", "cmake.realpath",
    "cmake.version", "cmake.sha256", "toolchain.realpath",
    "toolchain.sha256", "sysroot.general", "sysroot.compile", "sysroot.link"};
constexpr std::array<std::string_view, 26> kArchitectureProperties{
    "system", "processor", "generator", "build_type", "c.flags",
    "cxx.flags", "cuda.flags", "shared_linker.flags", "cxx.standard",
    "cxx.extensions", "hidden_visibility", "cuda.architectures",
    "option.descriptor_validation_only", "option.build_probes",
    "option.build_tests", "strict_temporary_routing",
    "option.with_cugeo_proj", "cugeo_proj.version",
    "cugeo_proj.library.realpath", "cugeo_proj.library.soname",
    "cugeo_proj.library.sha256", "cugeo_proj.include.file_count",
    "cugeo_proj.include.tree_sha256", "geography_crs.enabled",
    "geography_crs.library_sha256", "geography_crs.api_sha256"};
constexpr std::array<std::string_view, 9> kSourceProperties{
    "api.sha256", "arrow.sha256", "native_dependency_verifier.sha256",
    "source_inventory_verifier.sha256", "velox_validator.sha256", "spatial_capabilities.sha256",
    "nanoarrow_archive.sha256", "source.file_count", "source.tree_sha256"};
[[nodiscard]] constexpr bool is_lower_hex(char value) noexcept {
  return (value >= '0' && value <= '9') ||
         (value >= 'a' && value <= 'f');
}

[[nodiscard]] constexpr std::uint8_t hex_value(char value) noexcept {
  return static_cast<std::uint8_t>(value <= '9' ? value - '0'
                                                : value - 'a' + 10);
}

[[nodiscard]] bool is_ascii_key(std::string_view key) noexcept {
  if (key.empty()) {
    return false;
  }
  for (const unsigned char value : key) {
    const bool allowed = (value >= 'a' && value <= 'z') ||
                         (value >= '0' && value <= '9') || value == '.' ||
                         value == '_' || value == '-';
    if (!allowed) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool is_hex_bytes(std::string_view encoded) noexcept {
  if ((encoded.size() & 1U) != 0U) {
    return false;
  }
  for (const char value : encoded) {
    if (!is_lower_hex(value)) {
      return false;
    }
  }
  return true;
}

template <class ByteAt>
[[nodiscard]] bool is_valid_utf8_bytes(std::size_t size,
                                       ByteAt byte_at) noexcept {
  std::size_t index = 0;
  while (index < size) {
    const std::uint8_t first = byte_at(index++);
    if (first <= 0x7fU) {
      continue;
    }
    std::size_t continuation_count = 0;
    std::uint8_t second_min = 0x80U;
    std::uint8_t second_max = 0xbfU;
    if (first >= 0xc2U && first <= 0xdfU) {
      continuation_count = 1;
    } else if (first >= 0xe0U && first <= 0xefU) {
      continuation_count = 2;
      if (first == 0xe0U) second_min = 0xa0U;
      if (first == 0xedU) second_max = 0x9fU;
    } else if (first >= 0xf0U && first <= 0xf4U) {
      continuation_count = 3;
      if (first == 0xf0U) second_min = 0x90U;
      if (first == 0xf4U) second_max = 0x8fU;
    } else {
      return false;
    }
    if (continuation_count > size - index) {
      return false;
    }
    const std::uint8_t second = byte_at(index++);
    if (second < second_min || second > second_max) {
      return false;
    }
    for (std::size_t continuation = 1; continuation < continuation_count;
         ++continuation) {
      const std::uint8_t value = byte_at(index++);
      if (value < 0x80U || value > 0xbfU) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool is_valid_utf8(std::string_view value) noexcept {
  return is_valid_utf8_bytes(value.size(), [&](std::size_t index) {
    return static_cast<std::uint8_t>(
        static_cast<unsigned char>(value[index]));
  });
}

[[nodiscard]] bool is_valid_utf8_hex(std::string_view encoded) noexcept {
  if (!is_hex_bytes(encoded)) {
    return false;
  }
  return is_valid_utf8_bytes(encoded.size() / 2U, [&](std::size_t index) {
    return static_cast<std::uint8_t>(
        (hex_value(encoded[index * 2U]) << 4U) |
        hex_value(encoded[index * 2U + 1U]));
  });
}

template <std::size_t Size>
[[nodiscard]] bool has_exact_keys(
    std::span<const IdentityProperty> properties,
    const std::array<std::string_view, Size>& expected) noexcept {
  if (properties.size() != expected.size()) {
    return false;
  }
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (properties[index].key != expected[index]) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool decode_canonical_decimal(std::string_view encoded,
                                            std::uint64_t& output) noexcept {
  output = 0;
  if (!is_hex_bytes(encoded) || encoded.empty()) {
    return false;
  }
  bool first = true;
  for (std::size_t index = 0; index < encoded.size(); index += 2) {
    const std::uint8_t byte = static_cast<std::uint8_t>(
        (hex_value(encoded[index]) << 4U) | hex_value(encoded[index + 1]));
    if (byte < static_cast<std::uint8_t>('0') ||
        byte > static_cast<std::uint8_t>('9') ||
        (first && byte == static_cast<std::uint8_t>('0') &&
         encoded.size() != 2)) {
      return false;
    }
    first = false;
    const std::uint64_t digit = byte - static_cast<std::uint8_t>('0');
    if (output > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
      return false;
    }
    output = output * 10U + digit;
  }
  return true;
}

[[nodiscard]] bool patch_key_matches(std::string_view actual,
                                     std::uint64_t index,
                                     std::string_view suffix) noexcept {
  std::array<char, 64> expected{};
  constexpr std::string_view prefix = "patch.";
  std::memcpy(expected.data(), prefix.data(), prefix.size());
  const auto decimal = std::to_chars(expected.data() + prefix.size(),
                                     expected.data() + expected.size(), index);
  if (decimal.ec != std::errc{} ||
      static_cast<std::size_t>(expected.data() + expected.size() - decimal.ptr) <
          suffix.size()) {
    return false;
  }
  std::memcpy(decimal.ptr, suffix.data(), suffix.size());
  return actual == std::string_view(
                       expected.data(),
                       static_cast<std::size_t>(decimal.ptr - expected.data()) +
                           suffix.size());
}

[[nodiscard]] bool validate_patch_properties(
    std::span<const IdentityProperty> properties) noexcept {
  if (properties.size() < 2 ||
      properties[0].key != "candidate_manifest.sha256" ||
      properties[1].key != "patch.count") {
    return false;
  }
  std::uint64_t patch_count = 0;
  if (!decode_canonical_decimal(properties[1].value_hex, patch_count) ||
      patch_count > (std::numeric_limits<std::size_t>::max() - 2U) / 3U ||
      properties.size() != 2U + static_cast<std::size_t>(patch_count) * 3U) {
    return false;
  }
  for (std::uint64_t index = 0; index < patch_count; ++index) {
    const std::size_t offset = 2U + static_cast<std::size_t>(index) * 3U;
    if (!patch_key_matches(properties[offset].key, index, ".order") ||
        !patch_key_matches(properties[offset + 1].key, index, ".id") ||
        !patch_key_matches(properties[offset + 2].key, index, ".sha256")) {
      return false;
    }
    std::uint64_t order = 0;
    if (!decode_canonical_decimal(properties[offset].value_hex, order) ||
        order != index + 1U) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool has_exact_property_schema(
    const IdentityComponentMaterial& component) noexcept {
  switch (component.kind) {
    case CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF:
    case CUGEO_GEOMETRY_CUDF_BUILD_RMM:
      return has_exact_keys(component.properties, kLibraryProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_CCCL:
      return has_exact_keys(component.properties, kCcclProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_CUDA_RUNTIME:
      return has_exact_keys(component.properties, kCudaRuntimeProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_CUDA_TOOLKIT:
      return has_exact_keys(component.properties, kCudaToolkitProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_CUDA_SDK:
      return has_exact_keys(component.properties, kCugeoGeometryCudaProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_COMPILER_ABI:
      return has_exact_keys(component.properties, kCompilerProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE:
      return has_exact_keys(component.properties, kArchitectureProperties);
    case CUGEO_GEOMETRY_CUDF_BUILD_PATCH_MANIFEST:
      return validate_patch_properties(component.properties);
    case CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE:
      return has_exact_keys(component.properties, kSourceProperties);
    default:
      return false;
  }
}

void update_decimal(Sha256& hash, std::uint64_t value) noexcept {
  std::array<char, 20> buffer{};
  const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                                    value);
  if (result.ec != std::errc{}) {
    std::terminate();
  }
  hash.update(std::string_view(buffer.data(),
                               static_cast<std::size_t>(result.ptr - buffer.data())));
}

void update_bytes_as_hex(Sha256& hash, std::string_view value) noexcept {
  constexpr std::string_view kHex = "0123456789abcdef";
  std::array<char, 256> buffer{};
  std::size_t used = 0;
  for (const unsigned char byte : value) {
    if (used + 2 > buffer.size()) {
      hash.update(std::string_view(buffer.data(), used));
      used = 0;
    }
    buffer[used++] = kHex[byte >> 4U];
    buffer[used++] = kHex[byte & 0x0fU];
  }
  hash.update(std::string_view(buffer.data(), used));
}

[[nodiscard]] bool bytes_view(const cugeo_geometry_cudf_bytes& bytes,
                              std::string_view& output) noexcept {
  if (bytes.size > static_cast<std::uint64_t>(
                       std::numeric_limits<std::size_t>::max())) {
    return false;
  }
  if (bytes.size != 0 && bytes.data == nullptr) {
    return false;
  }
  if (bytes.size == 0) {
    output = {};
    return true;
  }
  output = std::string_view(reinterpret_cast<const char*>(bytes.data),
                            static_cast<std::size_t>(bytes.size));
  return true;
}

[[nodiscard]] std::uint64_t process_namespace(const void* anchor) noexcept {
#if defined(_WIN32)
  const std::uint64_t process_id = static_cast<std::uint64_t>(_getpid());
#else
  const std::uint64_t process_id = static_cast<std::uint64_t>(getpid());
#endif
  std::uint64_t value = process_id ^
                        static_cast<std::uint64_t>(
                            reinterpret_cast<std::uintptr_t>(anchor));
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  value ^= value >> 31U;
  return value == 0 ? 1 : value;
}

void update_digest_as_hex(Sha256& hash,
                          const cugeo_geometry_cudf_digest256& digest) noexcept {
  Sha256Digest array{};
  std::memcpy(array.data(), digest.bytes, array.size());
  const auto encoded = encode_sha256_hex(array);
  hash.update(std::string_view(encoded.data(), encoded.size()));
}

}

bool decode_sha256_hex(std::string_view encoded,
                       Sha256Digest& output) noexcept {
  if (encoded.size() != output.size() * 2 || !is_hex_bytes(encoded)) {
    output.fill(0);
    return false;
  }
  for (std::size_t index = 0; index < output.size(); ++index) {
    output[index] = static_cast<std::uint8_t>(
        (hex_value(encoded[index * 2]) << 4U) |
        hex_value(encoded[index * 2 + 1]));
  }
  return true;
}

std::array<char, 64> encode_sha256_hex(const Sha256Digest& digest) noexcept {
  constexpr std::string_view kHex = "0123456789abcdef";
  std::array<char, 64> output{};
  for (std::size_t index = 0; index < digest.size(); ++index) {
    output[index * 2] = kHex[digest[index] >> 4U];
    output[index * 2 + 1] = kHex[digest[index] & 0x0fU];
  }
  return output;
}

bool compute_component_digest(const IdentityComponentMaterial& component,
                              Sha256Digest& output) noexcept {
  output.fill(0);
  if (component.kind == 0 || component.name.empty()) {
    return false;
  }
  for (const unsigned char value : component.name) {
    if (value < 0x21U || value > 0x7eU || value == ':' || value == '=') {
      return false;
    }
  }
  if (!is_valid_utf8(component.version)) {
    return false;
  }
  for (const auto& property : component.properties) {
    if (!is_ascii_key(property.key) ||
        !is_valid_utf8_hex(property.value_hex)) {
      return false;
    }
  }

  Sha256 hash;
  hash.update(kComponentDomain);
  hash.update("kind=");
  update_decimal(hash, component.kind);
  hash.update("\nname=");
  hash.update(component.name);
  hash.update("\nversion=");
  update_bytes_as_hex(hash, component.version);
  hash.update("\nproperty-count=");
  update_decimal(hash, component.properties.size());
  hash.update("\n");
  for (const auto& property : component.properties) {
    hash.update(property.key);
    hash.update("=");
    hash.update(property.value_hex);
    hash.update("\n");
  }
  output = hash.digest();
  return true;
}

bool compute_complete_identity_digest(
    std::span<const cugeo_geometry_cudf_build_component> components,
    Sha256Digest& output) noexcept {
  output.fill(0);
  if (components.size() != kBuildInputComponentCount) {
    return false;
  }

  Sha256 hash;
  hash.update(kCompleteDomain);
  hash.update("abi=2\ncomponent-count=");
  update_decimal(hash, components.size());
  hash.update("\n");
  for (std::size_t index = 0; index < components.size(); ++index) {
    const auto& component = components[index];
    std::string_view name;
    std::string_view version;
    if (component.struct_size != sizeof(cugeo_geometry_cudf_build_component) ||
        component.component_kind != index + CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF ||
        component.reserved0 != 0 ||
        !bytes_view(component.name, name) || !bytes_view(component.version, version) ||
        name != kComponentNames[index] || !is_valid_utf8(version)) {
      return false;
    }
    if (index >= 6) {
      const auto schema = build_component_schema(component.component_kind);
      if (version != std::string_view(schema.data(), schema.size())) return false;
    }
    for (const std::uint64_t reserved : component.reserved) {
      if (reserved != 0) {
        return false;
      }
    }
    hash.update("component=");
    update_decimal(hash, component.component_kind);
    hash.update(":");
    hash.update(name);
    hash.update(":");
    update_bytes_as_hex(hash, version);
    hash.update(":");
    update_digest_as_hex(hash, component.identity);
    hash.update("\n");
  }
  output = hash.digest();
  return true;
}

bool validate_component_sequence(
    std::span<const IdentityComponentMaterial> components) noexcept {
  if (components.size() != kComponentNames.size()) {
    return false;
  }
  for (std::size_t index = 0; index < components.size(); ++index) {
    if (components[index].kind != index + CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF ||
        components[index].name != kComponentNames[index] ||
        components[index].version.empty() ||
        (index >= 6 && [&] {
          const auto schema = build_component_schema(components[index].kind);
          return components[index].version != std::string_view(schema.data(), schema.size());
        }()) ||
        !has_exact_property_schema(components[index])) {
      return false;
    }
  }
  return true;
}

std::array<char, 64> build_component_schema(std::uint32_t kind) noexcept {
  Sha256 hash;
  hash.update("spatial-cudf/build-component-schema\nencoding=ascii-lf;counts=canonical-decimal-u32;values=utf8-lowerhex\nkind=");
  update_decimal(hash, kind);
  hash.update("\nname=");
  if (kind < CUGEO_GEOMETRY_CUDF_BUILD_COMPILER_ABI || kind > CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE) {
    return {};
  }
  hash.update(kComponentNames[kind - 1]);
  hash.update("\n");
  auto add = [&hash](std::span<const std::string_view> keys) {
    for (const auto key : keys) {
      hash.update("property=");
      hash.update(key);
      hash.update("\n");
    }
  };
  switch (kind) {
    case CUGEO_GEOMETRY_CUDF_BUILD_COMPILER_ABI: add(kCompilerProperties); break;
    case CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE: add(kArchitectureProperties); break;
    case CUGEO_GEOMETRY_CUDF_BUILD_PATCH_MANIFEST: {
      constexpr std::array<std::string_view, 5> keys{
          "candidate_manifest.sha256", "patch.count", "patch.<i>.order",
          "patch.<i>.id", "patch.<i>.sha256"};
      add(keys);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE:
      add(kSourceProperties);
      hash.update("source.tree=backends/cudf,backends/cudf-interop,common/metadata,"
                  "backends/velox/tools/prepare-velox.py,tools/native/prebuilt_package_manifest.py,"
                  "backends/cuda/cmake/CudaArchitectures.cmake,"
                  "crates/plan/src/*.rs,crates/plan/examples/semantic_identities/*.rs,"
                  "crates/plan/examples/semantic_identities.rs,crates/plan/Cargo.toml,"
                  "Cargo.toml,Cargo.lock,rust-toolchain.toml\n");
      break;
  }
  return encode_sha256_hex(hash.digest());
}

cugeo_geometry_cudf_identity next_monotonic_identity() noexcept {
  static std::atomic<std::uint64_t> next{1};
  static const std::uint64_t namespace_id = process_namespace(&next);
  std::uint64_t current = next.load(std::memory_order_relaxed);
  while (true) {
    if (current == std::numeric_limits<std::uint64_t>::max()) {
      std::terminate();
    }
    if (next.compare_exchange_weak(current, current + 1,
                                   std::memory_order_relaxed,
                                   std::memory_order_relaxed)) {
      return cugeo_geometry_cudf_identity{namespace_id, current};
    }
  }
}

cugeo_geometry_cudf_identity next_identity() noexcept { return next_monotonic_identity(); }

}
