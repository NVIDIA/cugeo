// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The context's device reclaimer (`cugeo_geometry_cudf_context_desc.device_reclaimer`),
//! through which the native context, when an allocation it makes is refused,
//! releases the retained state of the prepared geometry objects and
//! registered table columns no query leases, and reports what it could
//! release to every figure that sizes work.
//!
//! Order of release: registered table columns before the objects a caller
//! prepared explicitly ([`super::PreparedGeometry`]); within each, every
//! retained index before any retained geometry, and least recently used
//! first. A column a registered table keeps decoded, or whose material
//! another reference holds (an `info` call or a load in flight, see
//! [`super::PreparedEntry::material_unshared`]), gives up its index only.
//!
//! The callbacks run on the allocating thread inside a native call. They take
//! the registry lock, which no thread holds across a native call, only to
//! read the release order and to check that each object is still idle; they
//! evict, read and free it unlocked and allocate no device memory. Every
//! eviction is counted for the query profile
//! ([`PreparedRegistry::take_pressure`]).

use super::{lock, PreparedEntry, PreparedOrigin, PreparedRegistry};
use crate::data::c_abi::CugeoGeometryCudfDeviceReclaimer;
use std::{
    ffi::c_void,
    sync::{Arc, Mutex, Weak},
};

/// Evictions the reclaimer made since the last
/// [`PreparedRegistry::take_pressure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::native_grouped_request) struct Pressure {
    pub(in crate::native_grouped_request) indexes: u64,
    pub(in crate::native_grouped_request) geometries: u64,
    pub(in crate::native_grouped_request) released_bytes: u64,
}

impl std::ops::AddAssign for Pressure {
    fn add_assign(&mut self, other: Self) {
        self.indexes += other.indexes;
        self.geometries += other.geometries;
        self.released_bytes = self.released_bytes.saturating_add(other.released_bytes);
    }
}

/// What an eviction releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Index,
    Geometry,
}

/// An idle entry with retained state, as the release order sees it.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    id: u64,
    /// A caller prepared it ([`super::PreparedGeometry`]), rather than a
    /// registered table.
    explicit: bool,
    /// Only its index is released: a registered table keeps it decoded, or
    /// another reference keeps its geometry
    /// ([`PreparedEntry::material_unshared`]).
    keeps_geometry: bool,
    last_use: u64,
}

/// Whether evicting `entry` releases its index only: a registered table
/// keeps it decoded, or another reference keeps its geometry.
fn keeps_geometry(entry: &PreparedEntry) -> bool {
    entry.stored || !entry.material_unshared()
}

/// The order of release over `candidates`: registered table columns before
/// explicitly prepared objects; within each, every index before any
/// geometry, and least recently used first.
fn release_order(candidates: &[Candidate]) -> Vec<(Tier, u64)> {
    let mut order = Vec::new();
    for explicit in [false, true] {
        let mut class = candidates
            .iter()
            .filter(|candidate| candidate.explicit == explicit)
            .collect::<Vec<_>>();
        class.sort_by_key(|candidate| (candidate.last_use, candidate.id));
        order.extend(class.iter().map(|candidate| (Tier::Index, candidate.id)));
        order.extend(
            class
                .iter()
                .filter(|candidate| !candidate.keeps_geometry)
                .map(|candidate| (Tier::Geometry, candidate.id)),
        );
    }
    order
}

impl PreparedRegistry {
    fn is_idle(&self, entry: &PreparedEntry) -> bool {
        entry.material.is_some() && !self.leased(entry)
    }

    /// The entry `id` while it is idle and has retained state.
    fn idle(&self, id: u64) -> Option<&PreparedEntry> {
        self.entries
            .iter()
            .find(|entry| entry.id.0 == id)
            .filter(|entry| self.is_idle(entry))
    }

    /// Every idle entry with retained state, in registry order.
    fn idle_entries(&self) -> impl Iterator<Item = &PreparedEntry> {
        self.entries.iter().filter(|entry| self.is_idle(entry))
    }

    /// Every idle entry with retained state, in the release order.
    fn idle_in_order(&self) -> Vec<(Tier, u64)> {
        let candidates = self
            .idle_entries()
            .map(|entry| Candidate {
                id: entry.id.0,
                explicit: matches!(entry.origin, PreparedOrigin::File(_)),
                keeps_geometry: keeps_geometry(entry),
                last_use: entry.last_use,
            })
            .collect::<Vec<_>>();
        release_order(&candidates)
    }

    /// The evictions counted since the last call.
    pub(in crate::native_grouped_request) fn take_pressure(&mut self) -> Pressure {
        std::mem::take(&mut self.pressure)
    }
}

/// Release idle retained state of `registry` in the release order until at
/// least `bytes` are released or none is left, and return what was evicted.
/// An entry a query leased since the order was taken is skipped.
pub(in crate::native_grouped_request) fn reclaim(
    registry: &Mutex<PreparedRegistry>,
    bytes: u64,
) -> Pressure {
    let order = lock(registry).idle_in_order();
    let mut pressure = Pressure::default();
    for (tier, id) in order {
        if pressure.released_bytes >= bytes {
            break;
        }
        match tier {
            Tier::Index => {
                let material = {
                    let registry = lock(registry);
                    let Some(entry) = registry.idle(id) else {
                        continue;
                    };
                    entry.material.clone()
                };
                let evicted =
                    material.map_or(0, |material| material.object.evict_index().unwrap_or(0));
                if evicted != 0 {
                    pressure.indexes += 1;
                    pressure.released_bytes = pressure.released_bytes.saturating_add(evicted);
                }
            }
            Tier::Geometry => {
                let material = {
                    let mut registry = lock(registry);
                    if !registry
                        .idle(id)
                        .is_some_and(PreparedEntry::material_unshared)
                    {
                        continue;
                    }
                    let entry = registry
                        .entries
                        .iter_mut()
                        .find(|entry| entry.id.0 == id)
                        .expect("idle above");
                    entry.geometry_evictions += 1;
                    entry.material.take().expect("idle above")
                };
                let evicted = material.object.info().map_or(0, |info| {
                    info.geometry_device_bytes
                        .saturating_add(info.index_device_bytes)
                });
                // Freed unlocked: the caller's resource may take the registry
                // lock from its deallocation.
                drop(material);
                pressure.geometries += 1;
                pressure.released_bytes = pressure.released_bytes.saturating_add(evicted);
            }
        }
    }
    pressure
}

/// The bytes [`reclaim`] could release now: every idle retained index, and
/// every idle retained geometry nothing else keeps (a registered table that
/// keeps it decoded, or another reference). One pass over the registry, in
/// no order; each object's `info` is read once, unlocked.
pub(in crate::native_grouped_request) fn reclaimable(registry: &Mutex<PreparedRegistry>) -> u64 {
    let idle = {
        let registry = lock(registry);
        registry
            .idle_entries()
            .filter_map(|entry| {
                // Decided before the clone below, which shares the material.
                let frees_geometry = !keeps_geometry(entry);
                Some((Arc::clone(entry.material.as_ref()?), frees_geometry))
            })
            .collect::<Vec<_>>()
    };
    releasable_bytes(idle.iter().filter_map(|(material, frees_geometry)| {
        let info = material.object.info().ok()?;
        Some((
            info.index_device_bytes,
            info.geometry_device_bytes,
            *frees_geometry,
        ))
    }))
}

/// The total over idle objects given as (index bytes, geometry bytes,
/// whether evicting it frees the geometry): every index, and each geometry
/// that is freed; saturating.
fn releasable_bytes(objects: impl IntoIterator<Item = (u64, u64, bool)>) -> u64 {
    objects
        .into_iter()
        .map(|(index, geometry, frees_geometry)| {
            index.saturating_add(if frees_geometry { geometry } else { 0 })
        })
        .fold(0_u64, u64::saturating_add)
}

/// The reclaimer handed to one context's creation: it owns a weak reference
/// to the context's registry until the context is created, after which the
/// native context releases it.
pub(in crate::native_grouped_request) struct ContextReclaimer {
    descriptor: CugeoGeometryCudfDeviceReclaimer,
    owned: bool,
}

impl ContextReclaimer {
    pub(in crate::native_grouped_request) fn new(registry: &Arc<Mutex<PreparedRegistry>>) -> Self {
        let user_data = Box::into_raw(Box::new(Arc::downgrade(registry))) as *mut c_void;
        Self {
            descriptor: CugeoGeometryCudfDeviceReclaimer {
                user_data,
                reclaim: Some(reclaim_callback),
                reclaimable: Some(reclaimable_callback),
                release: Some(release_callback),
                ..CugeoGeometryCudfDeviceReclaimer::new()
            },
            owned: true,
        }
    }

    pub(in crate::native_grouped_request) fn descriptor(
        &self,
    ) -> *const CugeoGeometryCudfDeviceReclaimer {
        &self.descriptor
    }

    /// The context was created: its release frees the reference.
    pub(in crate::native_grouped_request) fn created(mut self) {
        self.owned = false;
    }
}

impl Drop for ContextReclaimer {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: the context was never created, so nothing else holds
            // user_data.
            unsafe { release_callback(self.descriptor.user_data) };
        }
    }
}

/// Runs `body` over the registry `user_data` names, while it lives; a panic
/// counts as nothing released, since it must not unwind into native code.
fn with_registry(
    user_data: *mut c_void,
    body: impl FnOnce(&Mutex<PreparedRegistry>) -> u64,
) -> u64 {
    // SAFETY: user_data is the Box this module made, live until release.
    let registry = unsafe { &*(user_data as *const Weak<Mutex<PreparedRegistry>>) };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.upgrade().map_or(0, |registry| body(&registry))
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn reclaim_callback(user_data: *mut c_void, bytes: u64) -> u64 {
    with_registry(user_data, |registry| {
        let pressure = reclaim(registry, bytes);
        lock(registry).pressure += pressure;
        pressure.released_bytes
    })
}

unsafe extern "C" fn reclaimable_callback(user_data: *mut c_void) -> u64 {
    with_registry(user_data, reclaimable)
}

unsafe extern "C" fn release_callback(user_data: *mut c_void) {
    // SAFETY: called once, for the Box this module made.
    drop(unsafe { Box::from_raw(user_data as *mut Weak<Mutex<PreparedRegistry>>) });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u64, explicit: bool, keeps_geometry: bool, last_use: u64) -> Candidate {
        Candidate {
            id,
            explicit,
            keeps_geometry,
            last_use,
        }
    }

    #[test]
    fn registered_columns_are_released_before_prepared_objects() {
        let order = release_order(&[candidate(1, true, false, 1), candidate(2, false, false, 9)]);
        assert_eq!(
            order,
            [
                (Tier::Index, 2),
                (Tier::Geometry, 2),
                (Tier::Index, 1),
                (Tier::Geometry, 1),
            ]
        );
    }

    #[test]
    fn within_a_class_indexes_go_before_geometry_least_recently_used_first() {
        let order = release_order(&[
            candidate(1, false, false, 7),
            candidate(2, false, false, 3),
            candidate(3, false, false, 5),
        ]);
        assert_eq!(
            order,
            [
                (Tier::Index, 2),
                (Tier::Index, 3),
                (Tier::Index, 1),
                (Tier::Geometry, 2),
                (Tier::Geometry, 3),
                (Tier::Geometry, 1),
            ]
        );
    }

    #[test]
    fn an_entry_whose_geometry_is_kept_elsewhere_gives_up_its_index_only() {
        let order = release_order(&[candidate(1, false, true, 1), candidate(2, false, false, 2)]);
        assert_eq!(
            order,
            [(Tier::Index, 1), (Tier::Index, 2), (Tier::Geometry, 2)]
        );
    }

    #[test]
    fn reclaimable_bytes_count_every_index_and_only_geometry_a_release_frees() {
        assert_eq!(releasable_bytes([]), 0);
        assert_eq!(
            releasable_bytes([(10, 100, true), (20, 200, false), (0, 400, true)]),
            10 + 100 + 20 + 400
        );
        assert_eq!(
            releasable_bytes([(u64::MAX - 1, 5, true), (7, 0, false)]),
            u64::MAX
        );
    }

    #[test]
    fn equal_stamps_release_the_older_entry_first() {
        let order = release_order(&[candidate(4, true, false, 0), candidate(3, true, false, 0)]);
        assert_eq!(order[0], (Tier::Index, 3));
    }
}
