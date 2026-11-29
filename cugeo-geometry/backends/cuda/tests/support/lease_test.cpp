// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cuda::test_support::FakeLeases and OwnedLease: an
// acquire publishes a lease distinct from every earlier one and charges only
// its owner; a release ends the lease, refunds and counts it; a release of a
// lease that is not live or of another owner changes nothing but the refused
// count, even after the lease's address would be reusable; an armed failure
// fails one release of a live lease and keeps the lease; OwnedLease releases
// what it holds exactly once, keeps a lease whose release failed, passes
// status and diagnostic through, and aborts when out() is called while it
// holds a lease. This executable defines cugeo_geometry_cuda_device_lease_release itself,
// so the guard calls this recorder instead of the SDK.
#include "cugeo_geometry_cuda_test_support/lease.hpp"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {
using cugeo::geometry::cuda::test_support::FakeLeases;
using cugeo::geometry::cuda::test_support::OwnedLease;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

struct ReleaseCall {
    cugeo_geometry_cuda_device_lease* lease;
    cugeo_geometry_cuda_diagnostic* diagnostic;
};
std::vector<ReleaseCall> release_calls;
std::vector<cugeo_geometry_cuda_status> release_results;

cugeo_geometry_cuda_device_lease* token(std::uintptr_t value) { return reinterpret_cast<cugeo_geometry_cuda_device_lease*>(value); }

void acquire_charges_its_owner() {
    int first_owner = 0, second_owner = 0;
    FakeLeases leases(16);
    void* a = leases.acquire(&first_owner);
    void* b = leases.acquire(&first_owner);
    void* c = leases.acquire(&second_owner);
    expect(a && b && c && a != b && a != c && b != c, "each acquire publishes a distinct non-null lease");
    expect(leases.reserved_bytes(&first_owner) == 32 && leases.reserved_bytes(&second_owner) == 16,
           "an acquire charges its own owner");
    expect(leases.live() == 3 && leases.released() == 0 && leases.refused() == 0, "acquired leases are live");
    expect(leases.reserved_bytes(&leases) == 0, "an owner without leases has no charge");
}

void release_ends_refunds_and_counts() {
    int owner = 0;
    FakeLeases leases(16);
    void* a = leases.acquire(&owner);
    void* b = leases.acquire(&owner);
    expect(leases.release(&owner, a) == CUGEO_GEOMETRY_CUDA_SUCCESS, "a live lease of its owner releases");
    expect(leases.reserved_bytes(&owner) == 16 && leases.live() == 1 && leases.released() == 1,
           "a release refunds, ends and counts one lease");
    expect(leases.release(&owner, b) == CUGEO_GEOMETRY_CUDA_SUCCESS && leases.reserved_bytes(&owner) == 0 && leases.live() == 0 &&
               leases.released() == 2 && leases.refused() == 0,
           "the last release returns the owner to no charge");
}

void misdirected_release_changes_nothing() {
    int owner = 0, other = 0, never_acquired = 0;
    FakeLeases leases(16);
    void* a = leases.acquire(&owner);
    expect(leases.release(&other, a) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER && leases.refused() == 1,
           "another owner's release is refused and counted");
    expect(leases.release(&owner, &never_acquired) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && leases.refused() == 2,
           "a lease never acquired is refused and counted");
    expect(leases.reserved_bytes(&owner) == 16 && leases.reserved_bytes(&other) == 0 && leases.live() == 1 &&
               leases.released() == 0,
           "refused releases change nothing else");
    expect(leases.release(&owner, a) == CUGEO_GEOMETRY_CUDA_SUCCESS && leases.refused() == 2,
           "a successful release is not counted as refused");
    expect(leases.release(&owner, a) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && leases.refused() == 3,
           "a second release of one lease is refused and counted");
    expect(leases.reserved_bytes(&owner) == 0 && leases.released() == 1, "the second release changes nothing else");
}

void stale_release_never_ends_a_later_lease() {
    int owner = 0;
    FakeLeases leases(16);
    std::set<void*> retired;
    for (int round = 0; round < 64; ++round) {
        void* stale = leases.acquire(&owner);
        expect(!retired.count(stale), "an acquire never reuses a released lease's address");
        expect(leases.release(&owner, stale) == CUGEO_GEOMETRY_CUDA_SUCCESS, "a fresh lease releases");
        retired.insert(stale);
        void* current = leases.acquire(&owner);
        expect(!retired.count(current), "an acquire after a release publishes a new address");
        expect(leases.release(&owner, stale) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a stale handle is refused");
        expect(leases.live() == 1 && leases.reserved_bytes(&owner) == 16,
               "a stale release leaves the later lease live and charged");
        expect(leases.release(&owner, current) == CUGEO_GEOMETRY_CUDA_SUCCESS, "the later lease releases");
        retired.insert(current);
    }
    expect(leases.refused() == 64 && leases.released() == 128 && leases.live() == 0,
           "each stale release was refused and counted");
}

void armed_failure_fails_one_release() {
    int owner = 0, other = 0, never_acquired = 0;
    FakeLeases leases(16);
    void* a = leases.acquire(&owner);
    leases.fail_next_release();
    expect(leases.release(&other, a) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "a refused release does not consume the armed failure");
    expect(leases.release(&owner, &never_acquired) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a lease that is not live is refused before the armed failure");
    expect(leases.release(&owner, a) == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "the armed release fails with the default status");
    expect(leases.reserved_bytes(&owner) == 16 && leases.live() == 1 && leases.released() == 0 &&
               leases.refused() == 2,
           "a failed release keeps the lease and its charge");
    expect(leases.release(&owner, a) == CUGEO_GEOMETRY_CUDA_SUCCESS && leases.reserved_bytes(&owner) == 0 && leases.released() == 1,
           "the retry after a failed release succeeds");
    void* b = leases.acquire(&owner);
    leases.fail_next_release(CUGEO_GEOMETRY_CUDA_CAPACITY);
    expect(leases.release(&owner, b) == CUGEO_GEOMETRY_CUDA_CAPACITY, "the armed release fails with the armed status");
    expect(leases.release(&owner, b) == CUGEO_GEOMETRY_CUDA_SUCCESS, "an armed failure fails one release only");
    expect(leases.refused() == 2, "an armed failure is not counted as refused");
}

void owned_lease_releases_once() {
    release_calls.clear();
    { OwnedLease empty; }
    expect(release_calls.empty(), "an empty guard releases nothing");
    {
        OwnedLease lease;
        *lease.out() = token(0x10);
        expect(lease.get() == token(0x10), "the guard holds what the borrow published");
    }
    expect(release_calls.size() == 1 && release_calls[0].lease == token(0x10),
           "destruction releases the held lease once");

    release_calls.clear();
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    {
        OwnedLease lease;
        *lease.out() = token(0x20);
        expect(lease.release(&diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && !lease.get(), "a successful release empties the guard");
    }
    expect(release_calls.size() == 1 && release_calls[0].lease == token(0x20) &&
               release_calls[0].diagnostic == &diagnostic,
           "release passes the lease and diagnostic, and destruction does not release again");
}

void owned_lease_keeps_a_failed_release() {
    release_calls.clear();
    {
        OwnedLease lease;
        *lease.out() = token(0x30);
        release_results = {CUGEO_GEOMETRY_CUDA_DEVICE_ERROR};
        expect(lease.release() == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "release returns the SDK's status");
        expect(lease.get() == token(0x30), "a failed release keeps the lease");
    }
    expect(release_calls.size() == 2 && release_calls[1].lease == token(0x30),
           "destruction retries the lease whose release failed");
}

void owned_lease_out_aborts_when_full() {
    const pid_t child = fork();
    expect(child >= 0, "fork succeeds");
    if (child == 0) {
        OwnedLease lease;
        *lease.out() = token(0x40);
        lease.out();
        _exit(0);
    }
    int status = 0;
    expect(waitpid(child, &status, 0) == child, "waitpid returns the child");
    expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "out() on a guard holding a lease aborts");
}

}  // namespace

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_device_lease_release(cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic* diagnostic) {
    release_calls.push_back({lease, diagnostic});
    if (release_results.empty()) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    const cugeo_geometry_cuda_status status = release_results.front();
    release_results.erase(release_results.begin());
    return status;
}

int main() {
    acquire_charges_its_owner();
    release_ends_refunds_and_counts();
    misdirected_release_changes_nothing();
    stale_release_never_ends_a_later_lease();
    armed_failure_fails_one_release();
    owned_lease_releases_once();
    owned_lease_keeps_a_failed_release();
    owned_lease_out_aborts_when_full();
    std::puts("lease: passed");
    return 0;
}
