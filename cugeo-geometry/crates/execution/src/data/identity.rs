// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;
use std::{
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// Maximum byte length of a canonical backend token such as a device kind.
pub const MAX_CANONICAL_TOKEN_BYTES: usize = 1_024;

static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_identity() -> Result<u64, IdentityError> {
    NEXT_IDENTITY
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| IdentityError::new(IdentityErrorCode::IdentityExhausted, "identity"))
}

fn validate_row_domain_name(value: &str) -> Result<(), IdentityError> {
    if value.is_empty() {
        return Err(IdentityError::new(
            IdentityErrorCode::InvalidName,
            "row domain name",
        ));
    }
    Ok(())
}

pub(super) fn validate_canonical_token(
    subject: &'static str,
    value: &str,
) -> Result<(), IdentityError> {
    if value.is_empty() || value.len() > MAX_CANONICAL_TOKEN_BYTES {
        return Err(IdentityError::new(IdentityErrorCode::InvalidName, subject));
    }
    if !value
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
    {
        return Err(IdentityError::new(IdentityErrorCode::InvalidName, subject));
    }
    Ok(())
}

/// Stable categories for identity construction failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityErrorCode {
    InvalidName,
    IdentityExhausted,
}

/// A bounded identity validation error.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IdentityError {
    code: IdentityErrorCode,
    subject: &'static str,
}

impl IdentityError {
    const fn new(code: IdentityErrorCode, subject: &'static str) -> Self {
        Self { code, subject }
    }

    pub const fn code(&self) -> IdentityErrorCode {
        self.code
    }

    pub const fn subject(&self) -> &'static str {
        self.subject
    }
}

impl fmt::Display for IdentityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.code, self.subject) {
            (IdentityErrorCode::InvalidName, "row domain name") => write!(
                formatter,
                "invalid row domain name: expected a nonempty UTF-8 string"
            ),
            (IdentityErrorCode::InvalidName, subject) => write!(
                formatter,
                "invalid {}: expected 1..={MAX_CANONICAL_TOKEN_BYTES} bytes from [A-Za-z0-9._:-]",
                subject
            ),
            (IdentityErrorCode::IdentityExhausted, subject) => {
                write!(formatter, "{} space exhausted", subject)
            }
        }
    }
}

impl std::error::Error for IdentityError {}

/// The immutable version of a data object.
///
/// Fresh values are unique within the process. The numeric representation is
/// intentionally inaccessible and is not deserializable.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DataVersion(u64);

impl DataVersion {
    /// # Errors
    /// Returns `IdentityError` if the process-local identity counter is exhausted.
    pub fn fresh() -> Result<Self, IdentityError> {
        next_identity().map(Self)
    }

    pub(crate) const fn process_local_value(self) -> u64 {
        self.0
    }

    #[cfg(test)]
    pub(crate) const fn for_test(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Debug for DataVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("DataVersion(<opaque>)")
    }
}

/// The comparable identity of the owner retaining a data object's storage.
///
/// Cloning or copying this value preserves identity but grants no ability to
/// publish another version. Version issuance remains with [`RowDomainOwner`].
///
/// ```compile_fail
/// use cugeo_geometry_execution::data::RowDomain;
///
/// let observed = RowDomain::try_new("observed", 1).unwrap();
/// let identity = observed.owner();
/// identity.publish(2); // Comparable identity is not an issuance handle.
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnerIdentity(u64);

impl OwnerIdentity {
    pub(crate) fn fresh() -> Result<Self, IdentityError> {
        next_identity().map(Self)
    }

    pub(crate) const fn process_local_value(self) -> u64 {
        self.0
    }

    #[cfg(test)]
    pub(crate) const fn for_test(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Debug for OwnerIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("OwnerIdentity(<opaque>)")
    }
}

/// Opaque authority that publishes versions of one fixed row domain.
///
/// The validated name and owner identity are fixed when this handle is created.
/// Publishing accepts only a row count, so a version issued by this owner cannot
/// silently move to another named domain. The handle is intentionally neither
/// clonable nor serializable.
pub struct RowDomainOwner {
    name: String,
    identity: OwnerIdentity,
}

impl RowDomainOwner {
    /// # Errors
    /// Returns `IdentityError` for an invalid row-domain name or exhausted identity counter.
    pub fn try_new(name: impl Into<String>) -> Result<Self, IdentityError> {
        let name = name.into();
        validate_row_domain_name(&name)?;
        Ok(Self {
            name,
            identity: OwnerIdentity::fresh()?,
        })
    }

    /// Publish a fresh immutable version retaining this owner's name and identity.
    ///
    /// # Errors
    /// Returns `IdentityError` if a fresh data-version identity cannot be allocated.
    pub fn publish(&self, row_count: u64) -> Result<Arc<RowDomain>, IdentityError> {
        self.publish_value(row_count).map(Arc::new)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn identity(&self) -> OwnerIdentity {
        self.identity
    }

    fn publish_value(&self, row_count: u64) -> Result<RowDomain, IdentityError> {
        Ok(RowDomain {
            name: self.name.clone(),
            row_count,
            version: DataVersion::fresh()?,
            owner: self.identity,
        })
    }
}

/// Immutable identity and row count shared by aligned columns.
///
/// A newly constructed domain always receives a fresh owner and version. Clone a
/// domain to share it; reconstructing the same name and row count intentionally
/// creates a different domain.
///
/// ```compile_fail
/// use cugeo_geometry_execution::data::RowDomain;
///
/// let observed = RowDomain::try_new("observed", 1).unwrap();
/// observed.publish(2); // Observing a domain does not grant version issuance.
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowDomain {
    name: String,
    row_count: u64,
    version: DataVersion,
    owner: OwnerIdentity,
}

impl RowDomain {
    /// # Errors
    /// Returns `IdentityError` for an invalid row-domain name or exhausted identity counter.
    pub fn try_new(name: impl Into<String>, row_count: u64) -> Result<Self, IdentityError> {
        RowDomainOwner::try_new(name)?.publish_value(row_count)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    pub const fn version(&self) -> DataVersion {
        self.version
    }

    pub const fn owner(&self) -> OwnerIdentity {
        self.owner
    }

    pub fn same_owner(&self, other: &Self) -> bool {
        self.owner == other.owner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_identity_construction_is_available_only_to_crate_tests() {
        assert_eq!(DataVersion::for_test(7), DataVersion::for_test(7));
        assert_ne!(OwnerIdentity::for_test(7), OwnerIdentity::for_test(8));
    }
}
