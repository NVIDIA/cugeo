// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Residency and runtime-closure contract for every CUDA image a cugeo-geometry-cudf
// host loads (libcugeo_geometry_cudf, the test-support module, and their DT_NEEDED
// closure: libcugeo_geometry_cuda, libcudf, librmm).
//
// 1. No image may be unmapped by dlclose. CUDA 13.1's shared runtime keeps
//    stale registrations for never-used kernels of an unloaded image; a later
//    image at the same address then faults or spins on its first kernel
//    lookup. That was the
//    exact_public_mixed_result_survives_callers_and_arrow_libcudf_lifetimes
//    hang. See backends/cuda/README.md "Image residency".
// 2. libcugeo_geometry_cudf and the support module register their kernels with the
//    one shared libcudart that libcugeo_geometry_cuda uses: they need libcudart.so.*,
//    import __cudaRegisterFatBinary from it, and embed no static runtime.
//    (libcudf and librmm embed their own private static runtimes; that is
//    RAPIDS' choice and outside this contract.)
//
// This executable deliberately does not link CUDA, so the only runtime it
// observes is the one the images select themselves.
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;

void fail(std::string const& message) {
  std::fprintf(stderr, "FAIL %s\n", message.c_str());
  ++failures;
}

// Read-only mapping of one ELF file (libcudf alone is hundreds of MiB).
struct Elf {
  char const* data = nullptr;
  std::size_t size = 0;
  explicit Elf(std::string const& path) {
    int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    struct stat info {};
    if (::fstat(fd, &info) == 0 && info.st_size > 0) {
      void* mapped = ::mmap(nullptr, static_cast<std::size_t>(info.st_size),
                            PROT_READ, MAP_PRIVATE, fd, 0);
      if (mapped != MAP_FAILED) {
        data = static_cast<char const*>(mapped);
        size = static_cast<std::size_t>(info.st_size);
      }
    }
    ::close(fd);
  }
  Elf(Elf const&) = delete;
  Elf& operator=(Elf const&) = delete;
  ~Elf() {
    if (data != nullptr) ::munmap(const_cast<char*>(data), size);
  }
  Elf64_Ehdr const* header() const {
    return reinterpret_cast<Elf64_Ehdr const*>(data);
  }
  Elf64_Shdr const* section(std::size_t index) const {
    return reinterpret_cast<Elf64_Shdr const*>(data + header()->e_shoff +
                                               index * header()->e_shentsize);
  }
  char const* at(std::size_t offset) const { return data + offset; }
  bool valid() const {
    if (data == nullptr || size < sizeof(Elf64_Ehdr)) return false;
    auto const* h = header();
    return std::memcmp(h->e_ident, ELFMAG, SELFMAG) == 0 &&
           h->e_ident[EI_CLASS] == ELFCLASS64 &&
           h->e_shoff + std::size_t{h->e_shnum} * h->e_shentsize <= size;
  }
  Elf64_Shdr const* named(char const* name) const {
    auto const* names = section(header()->e_shstrndx);
    for (std::size_t i = 0; i < header()->e_shnum; ++i) {
      if (std::strcmp(at(names->sh_offset + section(i)->sh_name), name) == 0) {
        return section(i);
      }
    }
    return nullptr;
  }
};

bool carries_cuda_code(std::string const& path) {
  Elf const elf(path);
  return elf.valid() && (elf.named(".nv_fatbin") != nullptr ||
                         elf.named(".nvFatBinSegment") != nullptr);
}

// Returns {defined, undefined} membership of `symbol` in one symbol table.
std::pair<bool, bool> symbol_state(Elf const& elf, char const* table,
                                   char const* symbol) {
  auto const* symbols = elf.named(table);
  if (symbols == nullptr || symbols->sh_entsize == 0) return {false, false};
  auto const* strings = elf.section(symbols->sh_link);
  bool defined = false;
  bool undefined = false;
  for (std::size_t i = 0; i < symbols->sh_size / symbols->sh_entsize; ++i) {
    auto const* entry = reinterpret_cast<Elf64_Sym const*>(
      elf.at(symbols->sh_offset + i * symbols->sh_entsize));
    if (std::strcmp(elf.at(strings->sh_offset + entry->st_name), symbol) != 0) {
      continue;
    }
    (entry->st_shndx == SHN_UNDEF ? undefined : defined) = true;
  }
  return {defined, undefined};
}

void check_shared_runtime(std::string const& path) {
  Elf const elf(path);
  if (!elf.valid()) {
    fail(path + ": not a readable ELF64 image");
    return;
  }
  bool needs_cudart = false;
  if (auto const* dynamic = elf.named(".dynamic")) {
    auto const* strings = elf.section(dynamic->sh_link);
    for (std::size_t i = 0; i < dynamic->sh_size / sizeof(Elf64_Dyn); ++i) {
      auto const* entry = reinterpret_cast<Elf64_Dyn const*>(
        elf.at(dynamic->sh_offset + i * sizeof(Elf64_Dyn)));
      if (entry->d_tag == DT_NEEDED &&
          std::strncmp(elf.at(strings->sh_offset + entry->d_un.d_val),
                       "libcudart.so.", 13) == 0) {
        needs_cudart = true;
      }
    }
  }
  if (!needs_cudart) fail(path + ": does not need the shared libcudart.so");
  auto const imported = symbol_state(elf, ".dynsym", "__cudaRegisterFatBinary");
  if (!imported.second || imported.first) {
    fail(path + ": __cudaRegisterFatBinary is not imported from libcudart.so");
  }
  for (char const* symbol :
       {"__cudaRegisterFatBinary", "cudaLaunchKernel", "cudaFuncGetAttributes"}) {
    if (symbol_state(elf, ".symtab", symbol).first) {
      fail(path + ": embeds a static CUDA runtime (defines " + symbol + ")");
    }
  }
}

std::set<std::string> loaded_images() {
  std::set<std::string> images;
  dl_iterate_phdr(
    [](dl_phdr_info* info, std::size_t, void* output) {
      if (info->dlpi_name != nullptr && info->dlpi_name[0] == '/') {
        static_cast<std::set<std::string>*>(output)->insert(info->dlpi_name);
      }
      return 0;
    },
    &images);
  return images;
}

// Loads `path`, then checks that neither it nor any CUDA-code image it pulled
// in is unmapped by the matching dlclose.
void check_residency(std::string const& path) {
  auto const before = loaded_images();
  void* image = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (image == nullptr) {
    fail(path + ": dlopen: " + dlerror());
    return;
  }
  std::vector<std::string> cuda_images;
  std::size_t runtimes = 0;
  for (auto const& loaded : loaded_images()) {
    if (loaded.find("/libcudart.so") != std::string::npos) ++runtimes;
    if (before.count(loaded) == 0 && carries_cuda_code(loaded)) {
      cuda_images.push_back(loaded);
    }
  }
  if (runtimes != 1) {
    fail(path + ": expected exactly one shared libcudart in the process, found " +
         std::to_string(runtimes));
  }
  if (std::find(cuda_images.begin(), cuda_images.end(), path) ==
      cuda_images.end()) {
    fail(path + ": was not newly loaded as a CUDA-code image");
  }
  if (dlclose(image) != 0) fail(path + ": dlclose: " + dlerror());
  for (auto const& cuda_image : cuda_images) {
    void* resident =
      dlopen(cuda_image.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (resident == nullptr) {
      fail(cuda_image + ": unmapped by dlclose; link it with -z nodelete");
      continue;
    }
    dlclose(resident);
    std::printf("resident after dlclose: %s\n", cuda_image.c_str());
  }
}

}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <image.so>...\n", argv[0]);
    return 2;
  }
  for (int i = 1; i < argc; ++i) check_shared_runtime(argv[i]);
  for (int i = 1; i < argc; ++i) check_residency(argv[i]);
  if (failures != 0) return 1;
  std::puts("cugeo-geometry-cudf images use the shared libcudart and stay resident");
  return 0;
}
