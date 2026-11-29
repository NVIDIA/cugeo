// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::identity::{next_identity, validate_canonical_token, IdentityError};
use serde::Serialize;
use std::fmt;

/// Opaque identity of a backend device context.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextIdentity(u64);

impl ContextIdentity {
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

impl fmt::Debug for ContextIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ContextIdentity(<opaque>)")
    }
}

/// Opaque identity of a producer completion primitive.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SynchronizationToken(u64);

impl SynchronizationToken {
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

impl fmt::Debug for SynchronizationToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SynchronizationToken(<opaque>)")
    }
}

/// Whether producer work is already visible or still requires a token wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SynchronizationState {
    Ready,
    Pending,
}

/// Synchronization obligation attached to externally produced device data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProducerSynchronization {
    Ready,
    Pending(SynchronizationToken),
}

impl ProducerSynchronization {
    pub const fn state(self) -> SynchronizationState {
        match self {
            Self::Ready => SynchronizationState::Ready,
            Self::Pending(_) => SynchronizationState::Pending,
        }
    }

    pub const fn token(self) -> Option<SynchronizationToken> {
        match self {
            Self::Ready => None,
            Self::Pending(token) => Some(token),
        }
    }
}

/// Exact backend-neutral identity of device-resident data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceIdentity {
    kind: String,
    ordinal: u32,
    context: ContextIdentity,
    producer: ProducerSynchronization,
}

impl DeviceIdentity {
    /// # Errors
    /// Returns `IdentityError` unless the device kind is a canonical nonempty token.
    pub fn try_new(
        kind: impl Into<String>,
        ordinal: u32,
        context: ContextIdentity,
        producer: ProducerSynchronization,
    ) -> Result<Self, IdentityError> {
        let kind = kind.into();
        validate_canonical_token("device kind", &kind)?;
        Ok(Self {
            kind,
            ordinal,
            context,
            producer,
        })
    }

    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    pub const fn context(&self) -> ContextIdentity {
        self.context
    }

    pub const fn producer_synchronization(&self) -> ProducerSynchronization {
        self.producer
    }
}

/// Where a bound data object currently resides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataResidency {
    Host,
    Device(DeviceIdentity),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_identity_constructors_are_exact() {
        assert_eq!(ContextIdentity::for_test(3), ContextIdentity::for_test(3));
        assert_eq!(
            SynchronizationToken::for_test(4),
            SynchronizationToken::for_test(4)
        );
    }
}
