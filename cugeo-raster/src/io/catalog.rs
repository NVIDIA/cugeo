// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::MetadataValue;
use crate::tiff::writer_session::{
    writer_text, writer_vec, writer_workspace, GuardedString, WriterVec,
};
use crate::MemoryAdmissionLease;
use crate::{Error, Result};
use std::ops::Deref;

/// Availability of an inspected fact. Unavailable means its source was not
/// inspected; Unsupported means its representation is known but not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MetadataAvailability {
    Absent = 0,
    Present = 1,
    Unsupported = 2,
    Unavailable = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MetadataDomainKind {
    KeyValue = 0,
    Xml = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MetadataOrigin {
    Embedded = 0,
    Encoding = 1,
    SafeProduct = 2,
    Rpc = 3,
}

/// One decoded key/value item or raw XML string. XML has no key. Item order
/// retains the reference metadata-list order, including the first raw item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataItem {
    pub key: Option<String>,
    pub value: String,
}

impl MetadataItem {
    pub fn raw(&self) -> String {
        match &self.key {
            Some(key) => format!("{key}={}", self.value),
            None => self.value.clone(),
        }
    }
}

/// Domain scoped to one image's dataset (`None`) or zero-based band. Listing
/// visibility is independent of query availability. Strings own their storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataDomain {
    pub band_index: Option<usize>,
    pub name: String,
    pub kind: MetadataDomainKind,
    pub availability: MetadataAvailability,
    pub origin: MetadataOrigin,
    pub listed: bool,
    pub items: Vec<MetadataItem>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BandText {
    pub description: MetadataValue<String>,
    pub unit: MetadataValue<String>,
}

/// Detached embedded-metadata snapshot for one image. Discovery describes
/// whether a missing domain is established absent; it never certifies PAM,
/// derived subdatasets or other uninspected sources. No pixel decode is needed.
#[derive(Clone, Debug, PartialEq)]
pub struct MetadataCatalog {
    pub discovery: MetadataAvailability,
    pub domains: Vec<MetadataDomain>,
    pub bands: Vec<BandText>,
}

impl MetadataCatalog {
    /// Queries embedded metadata only. An unknown domain is absent only after
    /// complete discovery. Band indexes are zero-based; `None` is dataset scope.
    pub fn domain(&self, band_index: Option<usize>, name: &str) -> Result<Option<&MetadataDomain>> {
        if band_index.is_some_and(|band| band >= self.bands.len()) {
            return Err(Error::InvalidArgument(
                "metadata band index is out of range".into(),
            ));
        }
        let domain = self.domains.iter().find(|domain| {
            domain.band_index == band_index && domain.name.eq_ignore_ascii_case(name)
        });
        if domain.is_none() && self.discovery != MetadataAvailability::Present {
            return Err(Error::Unsupported(
                "embedded metadata discovery is unavailable".into(),
            ));
        }
        Ok(domain)
    }
}

struct StorageLease {
    address: usize,
    lease: MemoryAdmissionLease,
}

struct CatalogStorage {
    allocations: WriterVec<StorageLease>,
}

impl CatalogStorage {
    fn new() -> Result<Self> {
        Ok(Self {
            allocations: writer_vec(0)?,
        })
    }

    fn reserve(&mut self, count: usize) -> Result<()> {
        self.allocations.reserve_for(count)
    }

    fn adopt_vector<T>(&mut self, values: &Vec<T>) -> Result<()> {
        let bytes = values
            .capacity()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Error::ResourceLimit("catalog allocation extent overflows".into()))?;
        self.adopt_allocation(values.as_ptr() as usize, bytes)
    }

    fn adopt_text(&mut self, value: &String) -> Result<()> {
        self.adopt_allocation(value.as_ptr() as usize, value.capacity())
    }

    fn adopt_allocation(&mut self, address: usize, bytes: usize) -> Result<()> {
        if bytes != 0 {
            self.reserve(1)?;
            if let Some(lease) = writer_workspace(bytes)? {
                self.allocations.push(StorageLease { address, lease })?;
            }
        }
        Ok(())
    }

    fn capture_text(&mut self, text: GuardedString) -> Result<String> {
        if text.has_lease() {
            self.reserve(1)?;
        }
        let (value, lease) = text.into_parts();
        if let Some(lease) = lease {
            self.allocations.push(StorageLease {
                address: value.as_ptr() as usize,
                lease,
            })?;
        }
        Ok(value)
    }

    fn capture_vec<T>(&mut self, vector: WriterVec<T>) -> Result<Vec<T>> {
        if vector.has_lease() {
            self.reserve(1)?;
        }
        let (values, lease) = vector.into_parts();
        if let Some(lease) = lease {
            self.allocations.push(StorageLease {
                address: values.as_ptr() as usize,
                lease,
            })?;
        }
        Ok(values)
    }

    fn release(&mut self, address: usize) {
        if let Some(index) = self
            .allocations
            .iter()
            .position(|slot| slot.address == address)
        {
            drop(self.allocations.remove(index));
        }
    }

    fn discard_text(&mut self, value: String) {
        let address = value.as_ptr() as usize;
        let allocated = value.capacity() != 0;
        drop(value);
        if allocated {
            self.release(address);
        }
    }

    fn discard_value(&mut self, value: MetadataValue<String>) {
        if let MetadataValue::Present(value) = value {
            self.discard_text(value);
        }
    }

    fn discard_item(&mut self, item: MetadataItem) {
        if let Some(key) = item.key {
            self.discard_text(key);
        }
        self.discard_text(item.value);
    }

    fn discard_items(&mut self, items: Vec<MetadataItem>) {
        let address = items.as_ptr() as usize;
        let allocated = items.capacity() != 0;
        for item in items {
            self.discard_item(item);
        }
        if allocated {
            self.release(address);
        }
    }

    fn discard_domain(&mut self, domain: MetadataDomain) {
        self.discard_text(domain.name);
        self.discard_items(domain.items);
    }

    fn grow<T>(&mut self, values: &mut Vec<T>, needed: usize) -> Result<()> {
        if needed <= values.capacity() {
            return Ok(());
        }
        let capacity = values
            .capacity()
            .checked_mul(2)
            .unwrap_or(needed)
            .max(needed);
        let mut replacement = self.capture_vec(writer_vec(capacity)?)?;
        replacement.append(values);
        let old = std::mem::replace(values, replacement);
        let address = old.as_ptr() as usize;
        let allocated = old.capacity() != 0;
        drop(old);
        if allocated {
            self.release(address);
        }
        Ok(())
    }

    fn copy_value(&mut self, value: &MetadataValue<String>) -> Result<MetadataValue<String>> {
        Ok(match value {
            MetadataValue::Absent => MetadataValue::Absent,
            MetadataValue::Unsupported => MetadataValue::Unsupported,
            MetadataValue::Present(text) => {
                MetadataValue::Present(self.capture_text(writer_text(text)?)?)
            }
        })
    }

    fn transfer(self, retained: &mut WriterVec<MemoryAdmissionLease>) -> Result<()> {
        for allocation in self.allocations {
            retained.push(allocation.lease)?;
        }
        Ok(())
    }
}

/// Mutable construction of the actual public catalog with private allocation
/// guards. Domain flag edits cannot replace owned strings or vectors; storage
/// mutation uses this owner's methods. Finishing transfers surviving guards
/// to the containing source, without changing catalog semantic identity.
pub(crate) struct GuardedCatalog {
    catalog: MetadataCatalog,
    storage: CatalogStorage,
    _owner: Option<MemoryAdmissionLease>,
}

impl Deref for GuardedCatalog {
    type Target = MetadataCatalog;
    fn deref(&self) -> &MetadataCatalog {
        &self.catalog
    }
}

impl GuardedCatalog {
    pub(crate) fn adopt(catalog: MetadataCatalog) -> Result<Self> {
        let mut result = Self {
            catalog,
            storage: CatalogStorage::new()?,
            _owner: writer_workspace(std::mem::size_of::<Self>())?,
        };
        result.storage.adopt_vector(&result.catalog.bands)?;
        result.storage.adopt_vector(&result.catalog.domains)?;
        for band in &result.catalog.bands {
            for value in [&band.description, &band.unit] {
                if let MetadataValue::Present(text) = value {
                    result.storage.adopt_text(text)?;
                }
            }
        }
        for domain in &result.catalog.domains {
            result.storage.adopt_text(&domain.name)?;
            result.storage.adopt_vector(&domain.items)?;
            for item in &domain.items {
                if let Some(key) = &item.key {
                    result.storage.adopt_text(key)?;
                }
                result.storage.adopt_text(&item.value)?;
            }
        }
        Ok(result)
    }

    pub(crate) fn new(bands: usize) -> Result<Self> {
        let owner = writer_workspace(std::mem::size_of::<Self>())?;
        let mut storage = CatalogStorage::new()?;
        let mut values = writer_vec(bands)?;
        for _ in 0..bands {
            values.push(BandText {
                description: MetadataValue::Absent,
                unit: MetadataValue::Absent,
            })?;
        }
        Ok(Self {
            catalog: MetadataCatalog {
                discovery: MetadataAvailability::Present,
                domains: Vec::new(),
                bands: storage.capture_vec(values)?,
            },
            storage,
            _owner: owner,
        })
    }

    pub(crate) fn set_discovery(&mut self, value: MetadataAvailability) {
        self.catalog.discovery = value;
    }

    fn domain_index(
        &mut self,
        band_index: Option<usize>,
        name: &str,
        kind: MetadataDomainKind,
        listed: bool,
    ) -> Result<usize> {
        if let Some(index) = self.catalog.domains.iter().position(|domain| {
            domain.band_index == band_index && domain.name.eq_ignore_ascii_case(name)
        }) {
            return Ok(index);
        }
        let name = writer_text(name)?;
        let needed = self
            .catalog
            .domains
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("catalog domain extent overflows".into()))?;
        self.storage.grow(&mut self.catalog.domains, needed)?;
        let name = self.storage.capture_text(name)?;
        self.catalog.domains.push(MetadataDomain {
            band_index,
            name,
            kind,
            availability: MetadataAvailability::Present,
            origin: MetadataOrigin::Embedded,
            listed,
            items: Vec::new(),
        });
        Ok(self.catalog.domains.len() - 1)
    }

    pub(crate) fn ensure_domain(
        &mut self,
        band_index: Option<usize>,
        name: &str,
        kind: MetadataDomainKind,
        listed: bool,
    ) -> Result<&mut MetadataDomain> {
        let index = self.domain_index(band_index, name, kind, listed)?;
        Ok(&mut self.catalog.domains[index])
    }

    pub(crate) fn set(
        &mut self,
        band_index: Option<usize>,
        domain: &str,
        key: &str,
        value: &str,
    ) -> Result<()> {
        if value.is_empty() {
            return Ok(());
        }
        self.set_key_value(band_index, domain, key, value)
    }

    pub(crate) fn set_key_value(
        &mut self,
        band_index: Option<usize>,
        domain: &str,
        key: &str,
        value: &str,
    ) -> Result<()> {
        let index = self.domain_index(
            band_index,
            domain,
            MetadataDomainKind::KeyValue,
            !domain.is_empty(),
        )?;
        if self.catalog.domains[index].availability != MetadataAvailability::Present {
            return Ok(());
        }
        let position = self.catalog.domains[index].items.iter().position(|item| {
            item.key
                .as_deref()
                .is_some_and(|existing| existing.eq_ignore_ascii_case(key))
        });
        let key = writer_text(key)?;
        let value = writer_text(value)?;
        let needed = self.catalog.domains[index]
            .items
            .len()
            .checked_add(usize::from(position.is_none()))
            .ok_or_else(|| Error::ResourceLimit("catalog item extent overflows".into()))?;
        self.storage
            .grow(&mut self.catalog.domains[index].items, needed)?;
        self.storage
            .reserve(usize::from(key.has_lease()) + usize::from(value.has_lease()))?;
        let key = self.storage.capture_text(key)?;
        let value = self.storage.capture_text(value)?;
        if let Some(position) = position {
            let item = &mut self.catalog.domains[index].items[position];
            let old_key = std::mem::replace(&mut item.key, Some(key));
            let old_value = std::mem::replace(&mut item.value, value);
            if let Some(key) = old_key {
                self.storage.discard_text(key);
            }
            self.storage.discard_text(old_value);
        } else {
            self.catalog.domains[index].items.push(MetadataItem {
                key: Some(key),
                value,
            });
        }
        self.sort_items(index)
    }

    /// Appends an encoding-defined item without key sorting or replacement.
    pub(crate) fn append_item(
        &mut self,
        band: Option<usize>,
        domain: &str,
        key: &str,
        value: &str,
        listed: bool,
    ) -> Result<()> {
        let index = self.domain_index(band, domain, MetadataDomainKind::KeyValue, listed)?;
        let key = writer_text(key)?;
        let value = writer_text(value)?;
        let needed = self.catalog.domains[index]
            .items
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("catalog item extent overflows".into()))?;
        self.storage
            .grow(&mut self.catalog.domains[index].items, needed)?;
        let key = self.storage.capture_text(key)?;
        let value = self.storage.capture_text(value)?;
        self.catalog.domains[index].items.push(MetadataItem {
            key: Some(key),
            value,
        });
        Ok(())
    }

    fn sort_items(&mut self, index: usize) -> Result<()> {
        let items = &mut self.catalog.domains[index].items;
        let mut order = writer_vec(items.len())?;
        for position in 0..items.len() {
            order.push(position)?;
        }
        order.sort_unstable_by(|&a, &b| {
            items[a]
                .key
                .as_deref()
                .unwrap_or("")
                .bytes()
                .map(|c| c.to_ascii_uppercase())
                .cmp(
                    items[b]
                        .key
                        .as_deref()
                        .unwrap_or("")
                        .bytes()
                        .map(|c| c.to_ascii_uppercase()),
                )
                .then(a.cmp(&b))
        });
        for start in 0..order.len() {
            let mut position = start;
            while order[position] != start {
                let next = order[position];
                items.swap(position, next);
                order[position] = position;
                position = next;
            }
            order[position] = position;
        }
        Ok(())
    }

    pub(crate) fn xml(&mut self, name: &str, value: &str) -> Result<()> {
        let index = self.domain_index(None, name, MetadataDomainKind::Xml, true)?;
        let value = writer_text(value)?;
        let domain = &mut self.catalog.domains[index];
        let needed = domain
            .items
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("catalog XML item extent overflows".into()))?;
        self.storage.grow(&mut domain.items, needed)?;
        let value = self.storage.capture_text(value)?;
        domain.kind = MetadataDomainKind::Xml;
        domain.items.push(MetadataItem { key: None, value });
        Ok(())
    }

    pub(crate) fn unsupported(&mut self, band_index: Option<usize>, name: &str) -> Result<()> {
        let index = self.domain_index(
            band_index,
            name,
            MetadataDomainKind::KeyValue,
            !name.is_empty(),
        )?;
        let domain = &mut self.catalog.domains[index];
        domain.availability = MetadataAvailability::Unsupported;
        for item in domain.items.drain(..) {
            self.storage.discard_item(item);
        }
        Ok(())
    }

    pub(crate) fn replace_xml(
        &mut self,
        band: Option<usize>,
        name: &str,
        value: GuardedString,
    ) -> Result<()> {
        let index = self.domain_index(band, name, MetadataDomainKind::Xml, true)?;
        let mut items = self.storage.capture_vec(writer_vec(1)?)?;
        let value = self.storage.capture_text(value)?;
        items.push(MetadataItem { key: None, value });
        let old = std::mem::replace(&mut self.catalog.domains[index].items, items);
        self.storage.discard_items(old);
        Ok(())
    }

    pub(crate) fn band_text(
        &mut self,
        band: usize,
        unit: bool,
        value: MetadataValue<GuardedString>,
    ) -> Result<()> {
        if band >= self.catalog.bands.len() {
            return Err(Error::InvalidArgument(
                "metadata band is out of range".into(),
            ));
        }
        let value = match value {
            MetadataValue::Present(text) => {
                MetadataValue::Present(self.storage.capture_text(text)?)
            }
            MetadataValue::Absent => MetadataValue::Absent,
            MetadataValue::Unsupported => MetadataValue::Unsupported,
        };
        let destination = if unit {
            &mut self.catalog.bands[band].unit
        } else {
            &mut self.catalog.bands[band].description
        };
        let old = std::mem::replace(destination, value);
        self.storage.discard_value(old);
        Ok(())
    }

    pub(crate) fn retain_domains(&mut self, mut keep: impl FnMut(&MetadataDomain) -> bool) {
        let mut index = 0;
        while index < self.catalog.domains.len() {
            if keep(&self.catalog.domains[index]) {
                index += 1;
            } else {
                let old = self.catalog.domains.remove(index);
                self.storage.discard_domain(old);
            }
        }
    }

    pub(crate) fn domain_first(&mut self, index: usize) -> Result<()> {
        if index >= self.catalog.domains.len() {
            return Err(Error::InvalidArgument(
                "metadata domain is out of range".into(),
            ));
        }
        self.catalog.domains[..=index].rotate_right(1);
        Ok(())
    }

    pub(crate) fn set_origins(
        &mut self,
        mut select: impl FnMut(&MetadataDomain) -> bool,
        origin: MetadataOrigin,
    ) {
        for domain in &mut self.catalog.domains {
            if select(domain) {
                domain.origin = origin;
            }
        }
    }

    pub(crate) fn merge_domains(&mut self, other: Self) -> Result<()> {
        let Self {
            catalog,
            storage,
            _owner,
        } = other;
        for allocation in storage.allocations {
            self.storage.allocations.push(allocation)?;
        }
        let address = catalog.domains.as_ptr() as usize;
        let allocated = catalog.domains.capacity() != 0;
        for mut domain in catalog.domains {
            if domain.name.eq_ignore_ascii_case("IMAGE_STRUCTURE") {
                self.storage.discard_domain(domain);
                continue;
            }
            if let Some(index) = self.catalog.domains.iter().position(|existing| {
                existing.band_index == domain.band_index
                    && existing.name.eq_ignore_ascii_case(&domain.name)
            }) {
                std::mem::swap(&mut self.catalog.domains[index].name, &mut domain.name);
                let old = std::mem::replace(&mut self.catalog.domains[index], domain);
                self.storage.discard_domain(old);
            } else {
                let needed = self.catalog.domains.len().checked_add(1).ok_or_else(|| {
                    Error::ResourceLimit("catalog domain extent overflows".into())
                })?;
                self.storage.grow(&mut self.catalog.domains, needed)?;
                self.catalog.domains.push(domain);
            }
        }
        if allocated {
            self.storage.release(address);
        }
        let address = catalog.bands.as_ptr() as usize;
        let allocated = catalog.bands.capacity() != 0;
        for band in catalog.bands {
            self.storage.discard_value(band.description);
            self.storage.discard_value(band.unit);
        }
        if allocated {
            self.storage.release(address);
        }
        Ok(())
    }

    pub(crate) fn into_unscoped(self) -> Result<MetadataCatalog> {
        if !self.storage.allocations.is_empty() || self._owner.is_some() {
            return Err(Error::Buffer(
                "scoped metadata requires a retained allocation owner".into(),
            ));
        }
        Ok(self.catalog)
    }

    pub(crate) fn into_owned(self) -> Result<OwnedCatalog> {
        let owner = writer_workspace(std::mem::size_of::<OwnedCatalog>())?;
        let mut leases = writer_vec(0)?;
        let catalog = self.finish(&mut leases)?;
        Ok(OwnedCatalog {
            catalog,
            _leases: leases,
            _owner: owner,
        })
    }

    pub(crate) fn copy(source: &MetadataCatalog) -> Result<Self> {
        let mut result = Self::new(source.bands.len())?;
        result.catalog.discovery = source.discovery;
        result
            .storage
            .grow(&mut result.catalog.domains, source.domains.len())?;
        for domain in &source.domains {
            let name = result.storage.capture_text(writer_text(&domain.name)?)?;
            let mut items = result
                .storage
                .capture_vec(writer_vec(domain.items.len())?)?;
            for item in &domain.items {
                let key = item
                    .key
                    .as_deref()
                    .map(|text| result.storage.capture_text(writer_text(text)?))
                    .transpose()?;
                let value = result.storage.capture_text(writer_text(&item.value)?)?;
                items.push(MetadataItem { key, value });
            }
            result.catalog.domains.push(MetadataDomain {
                band_index: domain.band_index,
                name,
                kind: domain.kind,
                availability: domain.availability,
                origin: domain.origin,
                listed: domain.listed,
                items,
            });
        }
        for (destination, source) in result.catalog.bands.iter_mut().zip(&source.bands) {
            destination.description = result.storage.copy_value(&source.description)?;
            destination.unit = result.storage.copy_value(&source.unit)?;
        }
        Ok(result)
    }

    pub(crate) fn finish(
        self,
        retained: &mut WriterVec<MemoryAdmissionLease>,
    ) -> Result<MetadataCatalog> {
        retained.reserve_for(self.storage.allocations.len())?;
        self.storage.transfer(retained)?;
        Ok(self.catalog)
    }
}

/// Private owner for detached catalog data and its scoped allocation leases.
/// Equality compares metadata values, independent of admission identity.
pub(crate) struct OwnedCatalog {
    catalog: MetadataCatalog,
    _leases: WriterVec<MemoryAdmissionLease>,
    _owner: Option<MemoryAdmissionLease>,
}

impl Deref for OwnedCatalog {
    type Target = MetadataCatalog;
    fn deref(&self) -> &MetadataCatalog {
        &self.catalog
    }
}

impl std::fmt::Debug for OwnedCatalog {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.catalog.fmt(output)
    }
}

impl PartialEq for OwnedCatalog {
    fn eq(&self, other: &Self) -> bool {
        self.catalog == other.catalog
    }
}
