// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: SDK context binding, the device lease release and the retention of
// failed releases.
// Does not own: semantic admission, device tables, geometry or engine errors.
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf_interop {
namespace {
std::string driver_message(CUresult status) {
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  return std::string{"cuGeo CUDA: "} + (message ? message : "unknown error");
}
cugeo_geometry_cuda_status fail(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic* diagnostic, const std::string& message) {
  diagnostic->status = status;
  std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", message.c_str());
  return status;
}
} // namespace
driver_error::driver_error(CUresult status)
    : std::runtime_error(driver_message(status)), status_(status) {}
void check_cuda(CUresult status) {
  if (status != CUDA_SUCCESS) throw driver_error(status);
}
cugeo_geometry_cuda_status spatial_session::open(const session_options& chosen, engine_resource resource,
    std::unique_ptr<spatial_session>* output, cugeo_geometry_cuda_diagnostic* diagnostic) {
  output->reset();
  auto const* digest = cugeo_geometry_cuda_contract_digest();
  if (digest == nullptr || std::strcmp(digest, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) != 0) {
    return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
  }
  if (resource.managed) {
    return fail(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, diagnostic, "the SDK takes no device spans from a managed memory resource");
  }
  CUcontext embedding = nullptr;
  if (auto status = cuCtxGetCurrent(&embedding); status != CUDA_SUCCESS) {
    return fail(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, diagnostic, driver_message(status));
  }
  if (!embedding) return fail(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, diagnostic, "cuGeo requires an initialized embedding CUDA context");
  std::unique_ptr<spatial_session> session(new spatial_session);
  if (auto status = cuCtxGetDevice(&session->device_); status != CUDA_SUCCESS) {
    return fail(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, diagnostic, driver_message(status));
  }
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = chosen.profile.sdk_profile();
  options.device_ordinal = session->device_;
  options.owned_device_bytes = chosen.device_bytes;

  options.host_output_bytes = chosen.host_bytes;
  options.output_rows = chosen.page_rows;
  options.point_tile = chosen.point_tile;
  options.work_per_launch = chosen.work_per_launch;
  options.device_memory_pool = resource.pool;
  auto allocator = std::make_unique<sdk_allocator>(std::move(resource.resource));
  options.device_allocator = allocator->descriptor();
  cugeo_geometry_cuda_context* raw = nullptr;
  auto status = cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &raw, diagnostic);
  // Successful creation transfers callback ownership to the SDK, whose
  // children may retain the context after this session is destroyed. Failure
  // does not call release, so the local owner handles that path.
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) allocator.release();
  session->context_.reset(raw);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
  status = cugeo_geometry_cuda_context_cuda_identity(raw, &session->cuda_, &session->device_, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
  if (session->cuda_ != embedding) {
    return fail(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, diagnostic, "cuGeo SDK and embedding CUDA contexts differ");
  }
  *output = std::move(session);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
namespace {
cugeo_geometry_cuda_status release_device_lease(void*, cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}
} // namespace

lease_ops<cugeo_geometry_cuda_device_lease> device_lease_ops() noexcept { return {nullptr, release_device_lease}; }
lease_retainer::lease_retainer(release_function release) noexcept : release_(release) {}
lease_retainer::~lease_retainer() {
  while (leases_) {
    auto retired = std::move(leases_);
    leases_ = std::move(retired->next);
  }
}
lease_quarantine<cugeo_geometry_cuda_device_lease> lease_retainer::quarantine() noexcept { return {this, take}; }
void lease_retainer::take(void* retainer, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
  static_cast<lease_retainer*>(retainer)->keep(nullptr, std::move(ticket));
}
void lease_retainer::keep(const account* holder, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
  if (!ticket) return;
  ticket->holder = holder;
  std::lock_guard lock(mutex_);
  *tail_ = std::move(ticket);
  tail_ = &(*tail_)->next;
}
std::size_t lease_retainer::size() const {
  std::lock_guard lock(mutex_);
  std::size_t size = 0;
  for (auto* kept = leases_.get(); kept; kept = kept->next.get()) ++size;
  return size;
}
std::size_t lease_retainer::retry() { return release_again(nullptr, false); }
std::size_t lease_retainer::release_again(const account* holder, bool forget) {
  std::vector<cugeo_geometry_cuda_device_lease*> leases;
  std::vector<char> freed;
  std::uint64_t call = 0;
  {
    std::lock_guard lock(mutex_);
    for (auto* kept = leases_.get(); kept; kept = kept->next.get()) {
      if (kept->holder == holder && kept->releasing == 0) leases.push_back(kept->value);
    }
    freed.resize(leases.size());
    // No entry changes until both result lists exist, so allocation failure
    // leaves the exact retry tokens available and releases none.
    call = ++calls_;
    std::size_t slot = 0;
    for (auto* kept = leases_.get(); kept; kept = kept->next.get()) {
      if (kept->holder == holder && kept->releasing == 0) {
        kept->releasing = call;
        kept->slot = slot++;
      }
    }
  }
  for (std::size_t i = 0; i < leases.size(); ++i) {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    freed[i] = release_(leases[i], &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
  lease_ticket<cugeo_geometry_cuda_device_lease> retired;
  std::size_t unreleased = 0;
  std::size_t still_held = 0;
  {
    std::lock_guard lock(mutex_);
    auto* current = &leases_;
    while (*current) {
      auto& kept = **current;
      bool remove = false;
      // Address reuse cannot settle a later lease: only this call's recorded
      // slot says whether the SDK consumed this record's token.
      if (kept.releasing == call) {
        remove = freed[kept.slot];
        kept.releasing = 0;
        if (!remove && (forget || kept.forgetting)) {
          if (forget && kept.holder == holder) ++unreleased;
          kept.holder = nullptr;
          kept.forgetting = false;
          remove = !kept.keepalive;
        } else if (!remove && kept.holder == holder) {
          ++still_held;
        }
      } else if (kept.holder == holder) {
        if (forget) {
          ++unreleased;
          kept.holder = nullptr;
          kept.forgetting = kept.releasing != 0;
          remove = !kept.keepalive && kept.releasing == 0;
        } else if (kept.releasing == 0) {
          ++still_held;
        }
      }
      if (remove) {
        auto removed = std::move(*current);
        *current = std::move(removed->next);
        removed->next = std::move(retired);
        retired = std::move(removed);
      } else {
        current = &kept.next;
      }
    }
    tail_ = current;
  }
  // Caller storage may release its physical context and reenter its account.
  // Destroy only detached records, with the retainer unlocked.
  while (retired) {
    auto removed = std::move(retired);
    retired = std::move(removed->next);
  }
  return forget ? unreleased : still_held;
}
std::size_t lease_retainer::forget(const account* holder) noexcept {
  lease_ticket<cugeo_geometry_cuda_device_lease> retired;
  std::size_t forgotten = 0;
  {
    std::lock_guard lock(mutex_);
    auto* current = &leases_;
    while (*current) {
      auto& kept = **current;
      if (kept.holder != holder) {
        current = &kept.next;
        continue;
      }
      ++forgotten;
      kept.holder = nullptr;
      kept.forgetting = kept.releasing != 0;
      if (kept.keepalive || kept.releasing != 0) {
        current = &kept.next;
      } else {
        auto removed = std::move(*current);
        *current = std::move(removed->next);
        removed->next = std::move(retired);
        retired = std::move(removed);
      }
    }
    tail_ = current;
  }
  while (retired) {
    auto removed = std::move(retired);
    retired = std::move(removed->next);
  }
  return forgotten;
}
lease_retainer::account::account(lease_retainer& retainer) noexcept : retainer_(&retainer) {}
lease_retainer::account::~account() { (void)forget(); }
lease_quarantine<cugeo_geometry_cuda_device_lease> lease_retainer::account::quarantine() noexcept { return {this, take}; }
void lease_retainer::account::take(void* account, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
  auto* self = static_cast<lease_retainer::account*>(account);
  self->retainer_->keep(self, std::move(ticket));
}
std::size_t lease_retainer::account::size() const {
  std::lock_guard lock(retainer_->mutex_);
  std::size_t size = 0;
  for (auto* kept = retainer_->leases_.get(); kept; kept = kept->next.get()) {
    if (kept->holder == this) ++size;
  }
  return size;
}
std::size_t lease_retainer::account::retry() { return retainer_->release_again(this, false); }
std::size_t lease_retainer::account::retire() { return retainer_->release_again(this, true); }
std::size_t lease_retainer::account::forget() noexcept { return retainer_->forget(this); }
lease_retainer& retained_device_leases() noexcept {
  alignas(lease_retainer) static std::byte storage[sizeof(lease_retainer)];
  static auto* retainer = new (storage) lease_retainer;
  return *retainer;
}
void retain_device_lease(void*, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
  auto quarantine = retained_device_leases().quarantine();
  quarantine.take(quarantine.state, std::move(ticket));
}
} // namespace cugeo::geometry::cudf_interop
