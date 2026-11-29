// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// dlopen loader and instance lifecycle for the exact nvTIFF extension.
// Part of nvimgcodec.cpp's translation unit; uses its ABI records,
// constants, io_common helpers and nvimgcodec/sha256.hpp.

namespace {

nvimgcodecStatus_t load_explicit_nvtiff_module(
    const char *extension_path, void **module,
    nvimgcodecExtensionDesc_t *description,
    CugeoRasterNvImageCodecModuleIdentity *identity, char *error,
    size_t error_capacity) noexcept {
  if (module == nullptr || description == nullptr || identity == nullptr ||
      extension_path == nullptr || extension_path[0] == '\0') {
    set_detail_error(error, error_capacity,
                     "explicit nvTIFF extension directory is required: %s",
                     extension_path);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  *module = nullptr;
  *identity = {};
  *description = {NVIMGCODEC_STRUCTURE_TYPE_EXTENSION_DESC,
                  sizeof(nvimgcodecExtensionDesc_t), nullptr};
  char module_path[4096]{};
  const int path_length = std::snprintf(module_path, sizeof(module_path),
                                        "%s/%s", extension_path,
                                        kNvTiffModuleName);
  if (path_length < 0 || static_cast<size_t>(path_length) >= sizeof(module_path)) {
    set_detail_error(error, error_capacity,
                     "explicit nvTIFF extension path is too long: %s",
                     extension_path);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  char requested_path[sizeof(identity->canonical_path)]{};
  if (realpath(module_path, requested_path) == nullptr) {
    set_detail_error(error, error_capacity,
                     "resolve exact nvTIFF extension module failed: %s",
                     std::strerror(errno));
    return NVIMGCODEC_STATUS_MISSED_DEPENDENCIES;
  }
  dlerror();
  *module = dlopen(requested_path, RTLD_NOW | RTLD_LOCAL);
  if (*module == nullptr) {
    set_detail_error(error, error_capacity,
                     "load exact nvTIFF extension module failed: %s",
                     dlerror());
    return NVIMGCODEC_STATUS_MISSED_DEPENDENCIES;
  }
  dlerror();
  void *entry_symbol = dlsym(*module, "nvimgcodecExtensionModuleEntry");
  auto entry =
      reinterpret_cast<nvimgcodecExtensionModuleEntryFunc_t>(entry_symbol);
  const char *symbol_error = dlerror();
  if (entry == nullptr || symbol_error != nullptr) {
    set_detail_error(error, error_capacity,
                     "resolve nvTIFF extension entry failed: %s", symbol_error);
    if (dlclose(*module) != 0) std::abort();
    *module = nullptr;
    return NVIMGCODEC_STATUS_MISSED_DEPENDENCIES;
  }
  Dl_info loaded_info{};
  char loaded_path[sizeof(identity->canonical_path)]{};
  if (dladdr(entry_symbol, &loaded_info) == 0 || loaded_info.dli_fname == nullptr ||
      realpath(loaded_info.dli_fname, loaded_path) == nullptr ||
      std::strcmp(requested_path, loaded_path) != 0) {
    if (error != nullptr && error_capacity != 0)
      std::snprintf(error, error_capacity,
                    "reject exact nvTIFF extension module identity: requested "
                    "%.1800s, loaded %.1800s",
                    requested_path,
                    loaded_info.dli_fname == nullptr ? "unknown"
                                                    : loaded_info.dli_fname);
    if (dlclose(*module) != 0) std::abort();
    *module = nullptr;
    return NVIMGCODEC_STATUS_MISSED_DEPENDENCIES;
  }
  nvimgcodecStatus_t status = entry(description);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecExtensionModuleEntry", status);
    if (dlclose(*module) != 0) std::abort();
    *module = nullptr;
    return status;
  }
  const bool exact_descriptor =
      description->struct_type == NVIMGCODEC_STRUCTURE_TYPE_EXTENSION_DESC &&
      description->struct_size == sizeof(nvimgcodecExtensionDesc_t) &&
      description->struct_next == nullptr && description->id != nullptr &&
      std::strcmp(description->id, kNvTiffExtensionId) == 0 &&
      description->version == kExpectedNvImageCodecVersion &&
      description->ext_api_version == kExpectedNvImageCodecVersion &&
      description->create != nullptr && description->destroy != nullptr;
  if (!exact_descriptor) {
    if (error != nullptr && error_capacity != 0)
      std::snprintf(
          error, error_capacity,
          "reject nvTIFF extension descriptor: expected id=%s version=%u "
          "api=%u, observed id=%s version=%u api=%u type=%d size=%zu",
          kNvTiffExtensionId, kExpectedNvImageCodecVersion,
          kExpectedNvImageCodecVersion,
          description->id == nullptr ? "null" : description->id,
          description->version, description->ext_api_version,
          static_cast<int>(description->struct_type), description->struct_size);
    if (dlclose(*module) != 0) std::abort();
    *module = nullptr;
    return NVIMGCODEC_STATUS_EXTENSION_INVALID_PARAMETER;
  }
  if (!sha256_file(loaded_path, identity->sha256, error, error_capacity)) {
    if (dlclose(*module) != 0) std::abort();
    *module = nullptr;
    return NVIMGCODEC_STATUS_MISSED_DEPENDENCIES;
  }
  std::snprintf(identity->canonical_path, sizeof(identity->canonical_path),
                "%s", loaded_path);
  identity->extension_version = description->version;
  identity->extension_api_version = description->ext_api_version;
  return NVIMGCODEC_STATUS_SUCCESS;
}

void destroy_explicit_nvtiff_instance(nvimgcodecInstance_t instance,
                                      nvimgcodecExtension_t extension,
                                      void *module) noexcept;

nvimgcodecStatus_t create_explicit_nvtiff_instance(
    const char *extension_path, nvimgcodecInstance_t *instance,
    nvimgcodecExtension_t *extension, void **module,
    CugeoRasterNvImageCodecModuleIdentity *identity, char *error,
    size_t error_capacity) noexcept {
  if (instance == nullptr || extension == nullptr || module == nullptr ||
      identity == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  *instance = nullptr;
  *extension = nullptr;
  *module = nullptr;
  *identity = {};
  nvimgcodecProperties_t properties{NVIMGCODEC_STRUCTURE_TYPE_PROPERTIES,
                                     sizeof(nvimgcodecProperties_t), nullptr};
  nvimgcodecStatus_t status = nvimgcodecGetProperties(&properties);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecGetProperties", status);
    return status;
  }
  if (properties.version != kExpectedNvImageCodecVersion) {
    if (error != nullptr && error_capacity != 0)
      std::snprintf(error, error_capacity,
                    "reject nvImageCodec runtime version: expected %u, observed %u",
                    kExpectedNvImageCodecVersion, properties.version);
    return NVIMGCODEC_STATUS_EXTENSION_INVALID_PARAMETER;
  }
  nvimgcodecExtensionDesc_t description{
      NVIMGCODEC_STRUCTURE_TYPE_EXTENSION_DESC,
      sizeof(nvimgcodecExtensionDesc_t), nullptr};
  status = load_explicit_nvtiff_module(extension_path, module, &description,
                                       identity, error, error_capacity);
  if (status != NVIMGCODEC_STATUS_SUCCESS) return status;
  identity->runtime_version = properties.version;
  nvimgcodecInstanceCreateInfo_t create_info{
      NVIMGCODEC_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      sizeof(nvimgcodecInstanceCreateInfo_t), nullptr};
  create_info.load_builtin_modules = 1;
  create_info.load_extension_modules = 0;
  create_info.extension_modules_path = nullptr;
  create_info.create_debug_messenger = 1;
  create_info.message_severity = NVIMGCODEC_DEBUG_MESSAGE_SEVERITY_DEFAULT;
  create_info.message_category = NVIMGCODEC_DEBUG_MESSAGE_CATEGORY_ALL;
  status = nvimgcodecInstanceCreate(instance, &create_info);
  if (status == NVIMGCODEC_STATUS_SUCCESS)
    status = nvimgcodecExtensionCreate(*instance, extension, &description);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      *instance == nullptr
                          ? "nvimgcodecInstanceCreate"
                          : "nvimgcodecExtensionCreate(nvtiff_extension)",
                      status);
    destroy_explicit_nvtiff_instance(*instance, *extension, *module);
    *extension = nullptr;
    *instance = nullptr;
    *module = nullptr;
  }
  return status;
}

void destroy_explicit_nvtiff_instance(nvimgcodecInstance_t instance,
                                      nvimgcodecExtension_t extension,
                                      void *module) noexcept {
  if (extension != nullptr &&
      nvimgcodecExtensionDestroy(extension) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  if (instance != nullptr &&
      nvimgcodecInstanceDestroy(instance) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  if (module != nullptr && dlclose(module) != 0) std::abort();
}

}  // namespace
