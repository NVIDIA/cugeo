// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{
    error::{push, reserve},
    wkb::{expected, Reader},
    Error, Result,
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Identity {
    pub hi: u64,
    pub lo: u64,
    pub assurance_hi: u64,
    pub assurance_lo: u64,
    pub assurance: u32,
    pub srid: i32,
}

static NEXT_VERSION: AtomicU64 = AtomicU64::new(1);
fn identity(srid: i32) -> Result<Identity> {
    let lo = NEXT_VERSION
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| Error::capacity("Process-local version space exhausted"))?;
    Ok(Identity {
        hi: 0x5358525553540001,
        lo,
        srid,
        ..Default::default()
    })
}
fn declaration(id: &mut Identity, reason: &str, valid: bool) -> Result<Arc<str>> {
    if reason.trim().is_empty() {
        return Err(Error::input("Validity declaration requires provenance"));
    }
    id.assurance_hi = id.hi;
    id.assurance_lo = id.lo;
    id.assurance = if valid { 1 } else { 2 };
    Ok(Arc::from(reason))
}
/// The SDK's identity check (`cugeo_geometry_cuda_geometry_identity`): a tag above INVALID,
/// or VALID bound to another version, is invalid input. MISSING, INVALID and
/// VALID of this version pass; each operation decides what it requires.
pub(crate) fn check_identity(id: Identity) -> Result<()> {
    if id.assurance > 2 {
        return Err(Error::input("Unknown validity assurance tag"));
    }
    if id.assurance == 1 && (id.hi != id.assurance_hi || id.lo != id.assurance_lo) {
        return Err(Error::input("Validity assurance names another version"));
    }
    Ok(())
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn identity_check_admits_every_tag_of_this_version() {
        let base = identity(4326).unwrap();
        for assurance in [0, 1, 2] {
            let id = Identity {
                assurance,
                assurance_hi: base.hi,
                assurance_lo: base.lo,
                ..base
            };
            assert!(check_identity(id).is_ok(), "tag {assurance}");
        }
        assert!(
            check_identity(base).is_ok(),
            "MISSING with no bound version"
        );
        let stale = Identity {
            assurance: 1,
            assurance_hi: base.hi,
            assurance_lo: base.lo + 1,
            ..base
        };
        assert_eq!(
            check_identity(stale).unwrap_err().kind,
            ErrorKind::InvalidInput
        );
        let unknown = Identity {
            assurance: 3,
            ..base
        };
        assert_eq!(
            check_identity(unknown).unwrap_err().kind,
            ErrorKind::InvalidInput
        );
    }
}

#[derive(Default)]
pub(crate) struct PointData {
    pub coordinates: Vec<f64>,
    pub states: Vec<u8>,
    pub dimensions: Vec<u8>,
}
#[derive(Clone)]
pub struct Points {
    pub(crate) data: Arc<PointData>,
    pub(crate) identity: Identity,
    reason: Option<Arc<str>>,
}
pub struct PointBuilder {
    data: PointData,
    srid: i32,
}

impl PointBuilder {
    pub fn new(srid: i32) -> Self {
        Self {
            data: PointData::default(),
            srid,
        }
    }
    /// Appends one row atomically. NULL is distinct from WKB's empty Point.
    ///
    /// # Errors
    /// Returns input errors for malformed WKB, incompatible family/SRID or invalid
    /// coordinates/structure, and resource errors when row storage cannot grow.
    pub fn push(&mut self, wkb: Option<&[u8]>) -> Result<()> {
        let (coordinates, state, dimensions) = if let Some(bytes) = wkb {
            let mut r = Reader::new(bytes);
            let h = r.header(self.srid)?;
            expected(h.family, &[1])?;
            let c = r.coordinate(h)?;
            r.finish()?;
            if c[0].is_nan() && c[1].is_nan() {
                if (h.dimensions & 1 != 0 && !c[2].is_nan())
                    || (h.dimensions & 2 != 0 && !c[3].is_nan())
                {
                    return Err(Error::input("Ambiguous empty Point ordinates"));
                }
                ([0.; 4], 1, h.dimensions)
            } else {
                (c, 2, h.dimensions)
            }
        } else {
            ([0.; 4], 0, 0)
        };
        reserve(&mut self.data.coordinates, 4)?;
        reserve(&mut self.data.states, 1)?;
        reserve(&mut self.data.dimensions, 1)?;
        self.data.coordinates.extend_from_slice(&coordinates);
        self.data.states.push(state);
        self.data.dimensions.push(dimensions);
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.data.states.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// # Errors
    /// Returns an error if a fresh immutable geometry identity cannot be allocated.
    pub fn finish(self) -> Result<Points> {
        Ok(Points {
            data: Arc::new(self.data),
            identity: identity(self.srid)?,
            reason: None,
        })
    }
}

pub(crate) struct ZoneData {
    pub coordinates: Vec<f64>,
    pub row_parts: Vec<u64>,
    pub part_rings: Vec<u64>,
    pub ring_coordinates: Vec<u64>,
    pub states: Vec<u8>,
    pub families: Vec<u8>,
    pub dimensions: Vec<u8>,
    pub ids: Vec<i64>,
    pub id_valid: Vec<u8>,
}
impl Default for ZoneData {
    fn default() -> Self {
        Self {
            coordinates: vec![],
            row_parts: vec![0],
            part_rings: vec![0],
            ring_coordinates: vec![0],
            states: vec![],
            families: vec![],
            dimensions: vec![],
            ids: vec![],
            id_valid: vec![],
        }
    }
}
#[derive(Clone)]
pub struct Zones {
    pub(crate) data: Arc<ZoneData>,
    pub(crate) identity: Identity,
    reason: Option<Arc<str>>,
}
pub struct ZoneBuilder {
    data: ZoneData,
    srid: i32,
}
impl ZoneBuilder {
    pub fn new(srid: i32) -> Self {
        Self {
            data: ZoneData::default(),
            srid,
        }
    }
    /// Appends original rings/parts and a nullable signed int64 key. A failed row
    /// leaves the builder's previous rows unchanged and can safely be retried.
    ///
    /// # Errors
    /// Returns input errors for malformed WKB, incompatible family/SRID or invalid
    /// coordinates/structure, and resource errors when row storage cannot grow.
    pub fn push(&mut self, wkb: Option<&[u8]>, id: Option<i64>) -> Result<()> {
        let before = (
            self.data.coordinates.len(),
            self.data.part_rings.len(),
            self.data.ring_coordinates.len(),
            self.len(),
        );
        let result = self.append(wkb, id);
        if result.is_err() {
            let d = &mut self.data;
            d.coordinates.truncate(before.0);
            d.part_rings.truncate(before.1);
            d.ring_coordinates.truncate(before.2);
            d.row_parts.truncate(before.3 + 1);
            d.states.truncate(before.3);
            d.dimensions.truncate(before.3);
            d.families.truncate(before.3);
            d.ids.truncate(before.3);
            d.id_valid.truncate(before.3);
        }
        result
    }
    fn append(&mut self, wkb: Option<&[u8]>, id: Option<i64>) -> Result<()> {
        let d = &mut self.data;
        let (family, dimensions, state) = if let Some(bytes) = wkb {
            let mut r = Reader::new(bytes);
            let h = r.header(self.srid)?;
            expected(h.family, &[3, 6])?;
            let state = if h.family == 3 {
                let n = r.polygon(h, &mut d.coordinates, &mut d.ring_coordinates)?;
                // Match the ABI's structural-empty convention: no part for an
                // empty Polygon, but preserve empty children of MultiPolygon.
                if n != 0 {
                    push(&mut d.part_rings, (d.ring_coordinates.len() - 1) as u64)?;
                }
                if n == 0 {
                    1
                } else {
                    2
                }
            } else {
                let n = r.count(h.little, 9)?;
                reserve(&mut d.part_rings, n)?;
                for _ in 0..n {
                    let child = r.header(self.srid)?;
                    if child.family != 3 || child.dimensions != h.dimensions {
                        return Err(Error::input("MultiPolygon child type/dimensions mismatch"));
                    }
                    r.polygon(child, &mut d.coordinates, &mut d.ring_coordinates)?;
                    push(&mut d.part_rings, (d.ring_coordinates.len() - 1) as u64)?;
                }
                if n == 0 {
                    1
                } else {
                    2
                }
            };
            r.finish()?;
            (h.family as u8, h.dimensions, state)
        } else {
            (3, 0, 0)
        };
        push(&mut d.row_parts, (d.part_rings.len() - 1) as u64)?;
        push(&mut d.states, state)?;
        push(&mut d.families, family)?;
        push(&mut d.dimensions, dimensions)?;
        push(&mut d.ids, id.unwrap_or(0))?;
        push(&mut d.id_valid, u8::from(id.is_some()))?;
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.data.states.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// # Errors
    /// Returns an error if a fresh immutable geometry identity cannot be allocated.
    pub fn finish(self) -> Result<Zones> {
        Ok(Zones {
            data: Arc::new(self.data),
            identity: identity(self.srid)?,
            reason: None,
        })
    }
}

macro_rules! batch_methods {
    ($name:ident) => {
        impl $name {
            pub fn len(&self) -> usize {
                self.data.states.len()
            }
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }
            pub fn srid(&self) -> i32 {
                self.identity.srid
            }
            pub fn version(&self) -> (u64, u64) {
                (self.identity.hi, self.identity.lo)
            }
            pub(crate) fn same_storage(&self, other: &Self) -> bool {
                Arc::ptr_eq(&self.data, &other.data)
            }
            pub fn assurance_reason(&self) -> Option<&str> {
                self.reason.as_deref()
            }
            /// Caller declaration about the pinned XY validity of this exact
            /// immutable version. This performs no validation or repair.
            ///
            /// # Errors
            /// Returns an input error for an empty validity-declaration reason.
            pub fn declare_validity(&self, reason: &str, valid: bool) -> Result<Self> {
                let mut new = self.clone();
                new.reason = Some(declaration(&mut new.identity, reason, valid)?);
                Ok(new)
            }
            pub fn coordinates(&self) -> &[f64] {
                &self.data.coordinates
            }
            pub fn states(&self) -> &[u8] {
                &self.data.states
            }
            pub fn dimensions(&self) -> &[u8] {
                &self.data.dimensions
            }
        }
    };
}
batch_methods!(Points);
batch_methods!(Zones);

impl Points {
    pub fn packed_bytes(&self) -> usize {
        self.len() * 34
    }
    pub fn allocated_bytes(&self) -> usize {
        self.data.coordinates.capacity() * 8
            + self.data.states.capacity()
            + self.data.dimensions.capacity()
    }
}
impl Zones {
    pub fn row_parts(&self) -> &[u64] {
        &self.data.row_parts
    }
    pub fn part_rings(&self) -> &[u64] {
        &self.data.part_rings
    }
    pub fn ring_coordinates(&self) -> &[u64] {
        &self.data.ring_coordinates
    }
    pub fn families(&self) -> &[u8] {
        &self.data.families
    }
    pub fn ids(&self) -> &[i64] {
        &self.data.ids
    }
    pub fn id_valid(&self) -> &[u8] {
        &self.data.id_valid
    }
    pub fn packed_bytes(&self) -> usize {
        let d = &self.data;
        8 * (d.coordinates.len()
            + d.row_parts.len()
            + d.part_rings.len()
            + d.ring_coordinates.len())
            + self.len() * 12
    }
    pub fn allocated_bytes(&self) -> usize {
        let d = &self.data;
        8 * (d.coordinates.capacity()
            + d.row_parts.capacity()
            + d.part_rings.capacity()
            + d.ring_coordinates.capacity()
            + d.ids.capacity())
            + d.states.capacity()
            + d.families.capacity()
            + d.dimensions.capacity()
            + d.id_valid.capacity()
    }
}
