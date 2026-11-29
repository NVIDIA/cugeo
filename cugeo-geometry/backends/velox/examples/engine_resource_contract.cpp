// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/velox/runtime/resource.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <velox/experimental/cudf/CudfConfig.h>
#include <cudf/column/column_factories.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <cuda_runtime_api.h>
#include <velox/common/base/Exceptions.h>
#include <velox/experimental/cudf/exec/GpuResources.h>
#include "../../../tests/fixtures/srid_mismatch_oracle/srid_mismatch_oracle.inc"
#include <atomic>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace cugeo::geometry::velox;
namespace gpu = facebook::velox::cudf_velox;
namespace interop = cugeo::geometry::cudf_interop;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
void check_runtime(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void u32(std::string& out, uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back(char((value >> (8 * i)) & 255));
}
void f64(std::string& out, double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  for (int i = 0; i < 8; ++i) out.push_back(char((bits >> (8 * i)) & 255));
}
std::string point(double x, double y, bool z = false) {
  std::string out(1, '\1');
  u32(out, z ? 1001 : 1);
  f64(out, x);
  f64(out, y);
  if (z) f64(out, 7);
  return out;
}
std::string line() {
  std::string out(1, '\1');
  u32(out, 2);
  u32(out, 2);
  for (double value : {0.0, 0.0, 1.0, 1.0}) f64(out, value);
  return out;
}
// A non-null WKB STRING column of rows, allocated from mr.
std::unique_ptr<::cudf::column> wkb(const std::vector<std::string>& rows, ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr) {
  std::string payload;
  std::vector<int32_t> offsets{0};
  for (const auto& row : rows) {
    payload += row;
    offsets.push_back(int32_t(payload.size()));
  }
  auto offset_column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
      ::cudf::size_type(offsets.size()), ::cudf::mask_state::UNALLOCATED, stream, mr);
  check_runtime(cudaMemcpyAsync(offset_column->mutable_view().data<int32_t>(), offsets.data(),
      offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));
  rmm::device_buffer chars(payload.size(), stream, mr);
  if (!payload.empty())
    check_runtime(cudaMemcpyAsync(chars.data(), payload.data(), payload.size(), cudaMemcpyHostToDevice,
        stream.get()));
  check_runtime(cudaStreamSynchronize(stream.get()));
  return ::cudf::make_strings_column(::cudf::size_type(rows.size()), std::move(offset_column), std::move(chars),
      0, rmm::device_buffer{});
}
constexpr cugeo_geometry_cuda_geometry_identity kIdentity{1, 1, 1, 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0};
constexpr interop::session_options kOptions{.profile = interop::postgis,
    .device_bytes = 64ull << 20, .host_bytes = 8ull << 20, .page_rows = 16, .point_tile = 128,
    .work_per_launch = 4096};

struct CountingResource {
  struct Counts {
    std::atomic<uint64_t> live{0}, allocations{0};
  };
  std::shared_ptr<Counts> counts = std::make_shared<Counts>();
  interop::device_resource resource() const {
    return rmm::mr::callback_memory_resource(
        [counts = counts](size_t bytes, ::cuda::stream_ref stream, void*) -> void* {
          auto pointer = rmm::mr::cuda_memory_resource{}.allocate(stream, bytes, 256);
          counts->live.fetch_add(bytes);
          counts->allocations.fetch_add(1);
          return pointer;
        },
        [counts = counts](void* pointer, size_t bytes, ::cuda::stream_ref stream, void*) {
          rmm::mr::cuda_memory_resource{}.deallocate(stream, pointer, bytes, 256);
          counts->live.fetch_sub(bytes);
        });
  }
};
void bind(interop::device_resource resource) {
  gpu::output_mr_.emplace(std::move(resource));
  bindEngineResource();
  gpu::output_mr_.reset();
}
template <class Error>
bool throws(const std::function<void()>& call) {
  try {
    call();
  } catch (const Error&) {
    return true;
  }
  return false;
}
// The class or evaluation error the call raised; both nullopt when it
// returned or raised anything else.
struct Raised {
  std::optional<RefusalClass> refusal;
  std::optional<EvaluationError> error;
  bool any = false;
  bool contract = false;
  std::string what;  // the Velox errorCode(), or what() of any other exception
};
Raised raised(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& failure) {
    const auto* velox = dynamic_cast<const facebook::velox::VeloxException*>(&failure);
    return {refusalClass(failure), evaluationError(failure), true, dataContract(failure),
        velox ? velox->errorCode() : failure.what()};
  }
  return {};
}

void checkPoint(const interop::spatial_session& session, cugeo_geometry_cuda_geometry* geometry,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto output = exportWkb(session, geometry, 1, stream, mr);
  ::cudf::strings_column_view strings(output->view());
  const auto expected = point(1, 2);
  require(output->size() == 1 && output->null_count() == 0 &&
      uint64_t(strings.chars_size(stream)) == expected.size(), "retained geometry has one nonnull Point");
  std::string actual(expected.size(), '\0');
  check_runtime(cudaMemcpyAsync(actual.data(), strings.chars_begin(stream), actual.size(),
      cudaMemcpyDeviceToHost, stream.get()));
  check_runtime(cudaStreamSynchronize(stream.get()));
  require(actual == expected, "retained geometry exports its independent Point bytes");
}

// engineResource() throws std::logic_error until a binding exists, and
// bindEngineResource() until registerCudf has set the output resource. Runs
// first: the binding is process-wide.
void binding_requires_registration(::cuda::stream_ref) {
  gpu::output_mr_.reset();
  require(throws<std::logic_error>([] { engineResource(); }), "an unbound engine resource is a logic_error");
  require(throws<std::logic_error>([] { bindEngineResource(); }),
      "binding before registerCudf is a logic_error");
}
// Sessions allocate SDK device memory from Velox's output resource: the bytes
// the resource gains during SDK work are the bytes the SDK reports owning,
// and all of them return when the session and its geometry are gone. The
// fixture column and decode temporaries come from another resource, so only
// SDK allocations reach the counted one.
void sessions_use_output_resource(::cuda::stream_ref stream) {
  CountingResource counting;
  bind(counting.resource());
  rmm::mr::cuda_memory_resource fixture;
  const auto counts = counting.counts;
  const auto allocations = counts->allocations.load();
  const auto live = counts->live.load();
  {
    auto column = wkb({point(1, 2)}, stream, fixture);
    auto session = openSession(kOptions);
    auto geometry = decodeWkb(*session, column->view(), 1, kIdentity, stream, fixture);
    require(geometry.get() != nullptr, "a declared Point column decodes");
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    checkSpatial(cugeo_geometry_cuda_context_get_memory_info(session->get(), &memory, &diagnostic), diagnostic);
    require(memory.owned_device_bytes != 0 && counts->allocations.load() != allocations,
        "SDK allocations bypassed Velox's output resource");
    require(counts->live.load() - live == memory.owned_device_bytes,
        "the output resource holds exactly the device bytes the SDK reports owning");
    unbindEngineResource();
    checkPoint(*session, geometry.get(), stream, fixture);
  }
  unbindEngineResource();
  require(counts->live.load() == live, "SDK allocations on the output resource did not retire");
}
// The binding keeps a pooled output resource alive after Velox and the
// caller drop theirs, and reports the pool to the SDK.
void binding_keeps_pool(::cuda::stream_ref stream) {
  void* handle = nullptr;
  {
    rmm::mr::cuda_async_memory_resource async;
    handle = async.pool_handle();
    bind(async);
  }
  auto engine = engineResource();
  require(engine.pool == handle && !engine.managed, "the bound pool is Velox's output pool");
  auto session = openSession(kOptions);
  auto column = wkb({point(1, 2)}, stream, engine.resource);
  require(decodeWkb(*session, column->view(), 1, kIdentity, stream, engine.resource).get() != nullptr,
      "a session over the retained pool decodes");
  bind(rmm::mr::cuda_memory_resource{});
}
void managed_is_missing_capability(::cuda::stream_ref) {
  bind(rmm::mr::managed_memory_resource{});
  const auto outcome = raised([] { openSession(kOptions); });
  bind(rmm::mr::cuda_memory_resource{});
  require(outcome.refusal == RefusalClass::MissingCapability,
      "a managed output resource is a missing capability");
}
// errors.h: data contradicting the declaration is unsupported meaning,
// malformed WKB the invalid-geometry evaluation error, and an exhausted SDK
// budget a resource limit. A session stays usable after each.
void decode_outcomes(::cuda::stream_ref stream) {
  bind(rmm::mr::cuda_memory_resource{});
  auto mr = engineResource().resource;
  auto session = openSession(kOptions);
  auto decode = [&](const interop::spatial_session& on, const std::string& row, uint32_t family) {
    auto column = wkb({row}, stream, mr);
    return raised([&] { decodeWkb(on, column->view(), family, kIdentity, stream, mr); });
  };
  auto xyz = decode(*session, point(1, 2, true), 1);
  require(xyz.refusal == RefusalClass::UnsupportedMeaning && !xyz.error,
      "XYZ data under an XY declaration is unsupported meaning");
  auto family = decode(*session, line(), 3);
  require(family.refusal == RefusalClass::UnsupportedMeaning && !family.error,
      "LineString data under a Polygon declaration is unsupported meaning");
  auto malformed = decode(*session, "bad WKB", 1);
  require(malformed.error == EvaluationError::InvalidGeometry && !malformed.refusal,
      "malformed WKB is the invalid-geometry evaluation error");
  require(!decode(*session, point(1, 2), 1).any, "the session decodes after each refusal");
  auto exhausted = kOptions;
  exhausted.device_bytes = 1;
  auto tiny = openSession(exhausted);
  auto capacity = decode(*tiny, point(1, 2), 1);
  require(capacity.refusal == RefusalClass::ResourceLimit, "an exhausted SDK budget is a resource limit");
}

std::string bytes(std::string_view hex) {
  std::string out;
  for (size_t i = 0; i + 1 < hex.size(); i += 2) out.push_back(char(std::stoi(std::string(hex.substr(i, 2)), nullptr, 16)));
  return out;
}
// Captured SQL outcomes map through errors.h; a declared SRID of 0 still
// enforces the adapter data contract, which PostgreSQL does not check.
struct Expected {
  std::optional<EvaluationError> error;
  bool contract = false;
  const char* name = "success";
};
Expected expected(const char* sqlstate, bool answered_declared, int32_t declared) {
  if (!sqlstate) {
    if (answered_declared) return {};
    require(declared == 0, "PostGIS answered another SRID under a nonzero declared SRID");
    return {std::nullopt, true, kDataContract};
  }
  if (std::string_view{sqlstate} == "22023") return {EvaluationError::SridMismatch, false, kSridMismatch};
  if (std::string_view{sqlstate} == "XX000") return {EvaluationError::MixedSrid, false, kMixedSrid};
  throw std::runtime_error(std::string("PostGIS SQLSTATE ") + sqlstate + " has no expected Velox outcome");
}
// Whether got is want: success raised nothing at all, and an error is
// exactly its evaluation error or data-contract violation, never a refusal;
// appends the case to failures when it is not.
bool outcome(std::string& failures, const char* name, const Raised& got, const Expected& want) {
  const bool success = !want.error && !want.contract;
  if (success ? !got.any
              : got.any && !got.refusal && got.error == want.error && got.contract == want.contract)
    return true;
  failures += std::string(" ") + name + " raised " + (got.any ? "\"" + got.what + "\"" : "nothing") +
      " for " + want.name + ";";
  return false;
}
void srid_outcomes(::cuda::stream_ref stream) {
  bind(rmm::mr::cuda_memory_resource{});
  auto mr = engineResource().resource;
  auto session = openSession(kOptions);
  auto identity = [](int32_t srid) { return interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, srid); };
  std::string failures;
  for (const char* name : {"csv_ewkb_row_srid", "csv_ewkb_match", "csv_ewkb_declared_0"}) {
    const auto& entry = srid_mismatch_oracle::find(name);
    auto column = wkb({bytes(entry.input)}, stream, mr);
    outcome(failures, name, raised([&] { decodeWkb(*session, column->view(), 1, identity(entry.declared_srid), stream, mr); }),
        expected(entry.sqlstate, entry.srid == entry.declared_srid, entry.declared_srid));
  }
  for (const auto& entry : srid_mismatch_oracle::kOperandCases) {
    auto left = wkb({bytes(entry.left)}, stream, mr);
    auto right = wkb({bytes(entry.right)}, stream, mr);
    rmm::device_buffer values(sizeof(double), stream, mr), valid(1, stream, mr);
    const bool matched = outcome(failures, entry.name, raised([&] {
      auto l = decodeWkb(*session, left->view(), 1, identity(entry.left_srid), stream, mr);
      auto r = decodeWkb(*session, right->view(), 1, identity(entry.right_srid), stream, mr);
      auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
      request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
      request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
      request.count = 1;
      request.values = values.data();
      request.values_bytes = values.size();
      request.valid = static_cast<uint8_t*>(valid.data());
      request.valid_bytes = valid.size();
      request.cuda_context = session->cuda_context();
      request.device_ordinal = session->device();
      request.producer_stream = stream.get();
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      checkSpatial(cugeo_geometry_cuda_measure_distance_pairs_device(session->get(), l.get(), r.get(), &request, nullptr,
          &diagnostic), diagnostic);
    }), expected(entry.sqlstate, true, entry.left_srid));
    if (entry.sqlstate || !matched) continue;
    double distance = 0;
    uint8_t present = 0;
    check_runtime(cudaMemcpy(&distance, values.data(), sizeof(distance), cudaMemcpyDeviceToHost));
    check_runtime(cudaMemcpy(&present, valid.data(), 1, cudaMemcpyDeviceToHost));
    if (present != 1 || distance != entry.distance)
      failures += std::string(" ") + entry.name + " measured another distance;";
  }
  require(failures.empty(), "SRID outcomes differ from PostGIS:" + failures);
}

void explicit_unbind_rebind(::cuda::stream_ref stream) {
  CountingResource counting;
  const auto counts = counting.counts;
  {
    bind(counting.resource());
    auto owned = engineResource();
    unbindEngineResource();
    unbindEngineResource();
    require(throws<std::logic_error>([] { engineResource(); }), "lookup after unbind requires rebind");
    require(throws<std::logic_error>([] { openSession(kOptions); }), "session creation after unbind requires rebind");
    {
      rmm::device_buffer allocation(512, stream, owned.resource);
      require(counts->live.load() == 512, "returned owner allocates after explicit unbind");
      bind(rmm::mr::cuda_memory_resource{});
      auto session = openSession(kOptions);
      require(session->get() != nullptr, "rebinding enables new sessions");
    }
    require(counts->live.load() == 0, "ordinary final allocation release returns counted bytes");
  }
  unbindEngineResource();
}

void requirePrior(const CountingResource& prior, ::cuda::stream_ref stream) {
  const auto allocations = prior.counts->allocations.load();
  const auto live = prior.counts->live.load();
  {
    rmm::device_buffer allocation(512, stream, rmm::mr::get_current_device_resource_ref());
    require(prior.counts->allocations.load() != allocations && prior.counts->live.load() == live + 512,
        "unregister restores the independently installed prior resource");
  }
  require(prior.counts->live.load() == live, "restored prior resource releases allocations normally");
}

// The registry retains the caller's resource, while teardown retires only
// registration owners. Returned resources and SDK sessions remain usable.
template<class Resource>
[[noreturn]] void restoreAfterFailure(Resource& original, std::exception_ptr primary) {
  test::reportFailure("resource test failure",primary);
  try {
    test::retireResources();
    rmm::mr::set_current_device_resource(std::move(original));
  } catch (...) { test::reportFailure("resource test cleanup failed",std::current_exception()); }
  std::rethrow_exception(primary);
}

void registration_lifetime(::cuda::stream_ref stream) {
  CountingResource prior;
  auto original = rmm::mr::set_current_device_resource(prior.resource());
  try {
    auto& config = gpu::CudfConfig::getInstance();
    config.memoryResource = "pool"; config.memoryPercent = 10; config.outputMemoryResource.clear();
    for (int cycle = 0; cycle < 2; ++cycle) {
      gpu::registerCudf(); registerCuGeo();
      {
        auto owned = engineResource();
        auto session = openSession(kOptions);
        auto column = wkb({point(1, 2)}, stream, owned.resource);
        auto geometry = decodeWkb(*session, column->view(), 1, kIdentity, stream, owned.resource);
        column.reset();
        gpu::unregisterCudf();
        requirePrior(prior, stream);
        auto afterUnregister = engineResource();
        unbindEngineResource();
        require(throws<std::logic_error>([] { engineResource(); }), "explicit unbind removes the post-unregister binding");
        checkPoint(*session, geometry.get(), stream, owned.resource);
        auto another = wkb({point(1, 2)}, stream, afterUnregister.resource);
        auto decoded = decodeWkb(*session, another->view(), 1, kIdentity, stream, owned.resource);
        checkPoint(*session, decoded.get(), stream, afterUnregister.resource);
      }
      requirePrior(prior, stream);
    }
  } catch (...) { restoreAfterFailure(original,std::current_exception()); }
  rmm::mr::set_current_device_resource(std::move(original));
}

void failure_cleanup(::cuda::stream_ref stream) {
  CountingResource prior;
  auto original = rmm::mr::set_current_device_resource(prior.resource());
  try {
    auto& config = gpu::CudfConfig::getInstance();
    config.memoryResource = "async"; config.outputMemoryResource.clear();
    const auto failed = test::runEmbedding([&]() -> int {
      gpu::registerCudf(); registerCuGeo();
      auto session = openSession(kOptions);
      auto mr = engineResource().resource;
      auto column = wkb({point(1, 2)}, stream, mr);
      auto geometry = decodeWkb(*session, column->view(), 1, kIdentity, stream, mr);
      throw std::runtime_error("expected caller failure after SDK use");
    });
    require(failed != 0, "caller failure has a nonzero exit status");
    require(throws<std::logic_error>([] { engineResource(); }), "caller failure explicitly unbinds");
    requirePrior(prior, stream);
    const auto registrationFailed = test::runEmbedding([] {
      gpu::registerCudf(); registerCuGeo(); registerCuGeo();
      return 0;
    });
    require(registrationFailed != 0, "failure within registerCuGeo has a nonzero exit status");
    require(throws<std::logic_error>([] { engineResource(); }), "registerCuGeo failure explicitly unbinds");
    requirePrior(prior, stream);
    config.memoryResource = "pool"; config.memoryPercent = 10;
    config.outputMemoryResource = "invalid-output-resource";
    require(throws<facebook::velox::VeloxException>([] { gpu::registerCudf(); }),
        "invalid output resource fails registration after installing the current pool");
    require(!gpu::cudfIsRegistered(), "failed registration does not commit");
    requirePrior(prior, stream);
    config.outputMemoryResource.clear();
    gpu::registerCudf(); registerCuGeo(); test::retireResources();
    requirePrior(prior, stream);
  } catch (...) { restoreAfterFailure(original,std::current_exception()); }
  rmm::mr::set_current_device_resource(std::move(original));
}

struct Case {
  const char* name;
  void (*run)(::cuda::stream_ref);
};
constexpr Case kCases[] = {
    {"binding_requires_registration", binding_requires_registration},
    {"sessions_use_output_resource", sessions_use_output_resource},
    {"binding_keeps_pool", binding_keeps_pool},
    {"managed_is_missing_capability", managed_is_missing_capability},
    {"decode_outcomes", decode_outcomes},
    {"srid_outcomes", srid_outcomes},
    {"explicit_unbind_rebind", explicit_unbind_rebind},
    {"registration_lifetime", registration_lifetime},
    {"failure_cleanup", failure_cleanup},
};
} // namespace

int main() {
  try {
    require(::cudf::config_default_pinned_memory_resource({size_t{0}}), "configure pinned resource before allocations");
    check_runtime(cudaSetDevice(0));
    check_runtime(cudaFree(nullptr));
  } catch (const std::exception& error) {
    std::cerr << "device setup: " << error.what() << '\n';
    return 1;
  }
  rmm::cuda_stream stream;
  int failures = 0;
  for (const auto& entry : kCases) {
    try {
      entry.run(stream);
      std::cout << "PASS " << entry.name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cout << "FAIL " << entry.name << ": " << error.what() << '\n';
    }
    try { test::retireResources(); }
    catch (const std::exception& cleanup) {
      ++failures;
      std::cerr << "resource cleanup failed: " << cleanup.what() << '\n';
      return 1;
    }
  }
  return failures ? 1 : 0;
}
