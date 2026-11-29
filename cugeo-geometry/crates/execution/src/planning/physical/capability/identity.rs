// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable wire identities for capability contracts: operation ids, stable join,
//! shape, error-phase and requirement enums, requirement contracts, capability
//! limits and implementation keys/identities.

use super::*;

/// Stable catalog operation identifier.  Serialization uses the canonical operation id (`spatial:intersects`, for example), not a Rust enum
/// variant spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperationId(Operation);

impl OperationId {
    pub const fn new(operation: Operation) -> Self {
        Self(operation)
    }
    pub const fn operation(self) -> Operation {
        self.0
    }
}

impl Serialize for OperationId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.id())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StableJoinKind {
    Inner,
    Left,
    Right,
    Full,
    Semi,
    Anti,
}

impl From<JoinKind> for StableJoinKind {
    fn from(value: JoinKind) -> Self {
        match value {
            JoinKind::Inner => Self::Inner,
            JoinKind::Left => Self::Left,
            JoinKind::Right => Self::Right,
            JoinKind::Full => Self::Full,
            JoinKind::Semi => Self::Semi,
            JoinKind::Anti => Self::Anti,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StableShape {
    Scalar,
    Vector,
    Relation,
}

impl From<Shape> for StableShape {
    fn from(value: Shape) -> Self {
        match value {
            Shape::Scalar => Self::Scalar,
            Shape::Vector => Self::Vector,
            Shape::Relation => Self::Relation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementGuardContract {
    Always,
    OperandsNonNull,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StableErrorPhase {
    DescriptorBinding,
    OperationBody,
}

impl From<ErrorPhase> for StableErrorPhase {
    fn from(value: ErrorPhase) -> Self {
        match value {
            ErrorPhase::DescriptorBinding => Self::DescriptorBinding,
            ErrorPhase::OperationBody => Self::OperationBody,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StableRequirementKind {
    CompatibleCrs,
    Interpretation { property: String },
    ProfileEvaluation,
    EqualLength,
    LengthOne { side: StableSide },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StableSide {
    Left,
    Right,
}

impl From<&RequirementKind> for StableRequirementKind {
    fn from(value: &RequirementKind) -> Self {
        match value {
            RequirementKind::CompatibleCrs => Self::CompatibleCrs,
            RequirementKind::Interpretation { property } => Self::Interpretation {
                property: property.clone(),
            },
            RequirementKind::ProfileEvaluation => Self::ProfileEvaluation,
            RequirementKind::EqualLength => Self::EqualLength,
            RequirementKind::LengthOne { side } => Self::LengthOne {
                side: match side {
                    cugeo_geometry_plan::Side::Left => StableSide::Left,
                    cugeo_geometry_plan::Side::Right => StableSide::Right,
                },
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RequirementContract {
    kind: StableRequirementKind,
    guard: RequirementGuardContract,
    profile: String,
    profile_digest: cugeo_geometry_plan::ContentDigest,
    error_phase: StableErrorPhase,
}

impl RequirementContract {
    /// # Errors
    /// Returns capability validation errors for invalid property/profile text,
    /// length limits or an unregistered property definition.
    pub fn try_new(
        kind: StableRequirementKind,
        guard: RequirementGuardContract,
        profile: impl Into<String>,
        profile_digest: cugeo_geometry_plan::ContentDigest,
        error_phase: StableErrorPhase,
        limits: CapabilityLimits,
    ) -> Result<Self, CapabilityError> {
        let profile = profile.into();
        if let StableRequirementKind::Interpretation { property } = &kind {
            validate_component("requirement property", property, limits.string_bytes)?;
        }
        validate_text("requirement profile", &profile, limits.string_bytes)?;
        if profile_digest.is_missing() {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidVersion,
                PlanningFailureKind::Internal,
                "requirement profile",
                "requirement profile digest must be present",
            ));
        }
        Ok(Self {
            kind,
            guard,
            profile,
            profile_digest,
            error_phase,
        })
    }
    pub fn kind(&self) -> &StableRequirementKind {
        &self.kind
    }
    pub const fn guard(&self) -> RequirementGuardContract {
        self.guard
    }
    pub fn profile(&self) -> &str {
        &self.profile
    }
    pub const fn profile_digest(&self) -> cugeo_geometry_plan::ContentDigest {
        self.profile_digest
    }
    pub const fn error_phase(&self) -> StableErrorPhase {
        self.error_phase
    }

    pub(super) fn validate_under(&self, limits: CapabilityLimits) -> Result<(), CapabilityError> {
        Self::try_new(
            self.kind.clone(),
            self.guard,
            self.profile.clone(),
            self.profile_digest,
            self.error_phase,
            limits,
        )
        .map(|_| ())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CapabilityLimits {
    offers: usize,
    capabilities_per_offer: usize,
    pub(super) values_per_signature: usize,
    sources_per_identity: usize,
    pub(super) string_bytes: usize,
}

impl CapabilityLimits {
    /// # Errors
    /// Returns `InvalidLimit` if any capability bound is zero.
    pub fn try_new(
        offers: usize,
        capabilities_per_offer: usize,
        values_per_signature: usize,
        sources_per_identity: usize,
        string_bytes: usize,
    ) -> Result<Self, CapabilityError> {
        if [
            offers,
            capabilities_per_offer,
            values_per_signature,
            sources_per_identity,
            string_bytes,
        ]
        .contains(&0)
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidLimit,
                PlanningFailureKind::Internal,
                "capability limits",
                "every capability limit must be positive",
            ));
        }
        Ok(Self {
            offers,
            capabilities_per_offer,
            values_per_signature,
            sources_per_identity,
            string_bytes,
        })
    }

    pub const fn offers(self) -> usize {
        self.offers
    }
    pub const fn capabilities_per_offer(self) -> usize {
        self.capabilities_per_offer
    }
    pub const fn values_per_signature(self) -> usize {
        self.values_per_signature
    }
    pub const fn sources_per_identity(self) -> usize {
        self.sources_per_identity
    }
    pub const fn string_bytes(self) -> usize {
        self.string_bytes
    }
}

impl Default for CapabilityLimits {
    fn default() -> Self {
        Self {
            offers: 256,
            capabilities_per_offer: 1_024,
            values_per_signature: 1_024,
            sources_per_identity: 1_024,
            string_bytes: 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct ImplementationKey {
    provider: String,
    implementation: String,
    version: u32,
    artifact_sha256: String,
}

impl ImplementationKey {
    pub fn provider(&self) -> &str {
        &self.provider
    }
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    pub const fn version(&self) -> u32 {
        self.version
    }
    pub fn artifact_sha256(&self) -> &str {
        &self.artifact_sha256
    }
}

/// Exact identity of one selected provider artifact.  Provider names are plain
/// versioned identifiers; this type has no knowledge of CUDA, libcudf, RMM, or a
/// dynamic-library representation.
///
/// `profiles` holds the (semantic profile id, profile digest) pairs the
/// implementation satisfies, as the implementation declares them; a plan is
/// served only when its own pair is a member ([`Self::satisfies`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ImplementationIdentity {
    schema_digest: cugeo_geometry_plan::ContentDigest,
    key: ImplementationKey,
    abi: String,
    profiles: BTreeSet<(String, cugeo_geometry_plan::ContentDigest)>,
    build: BTreeMap<String, String>,
    sources: BTreeMap<String, String>,
}

impl ImplementationIdentity {
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Returns capability identity/version/digest errors or `LimitExceeded` for
    /// profile, source, build-property or total text bounds.
    pub fn try_new(
        provider: impl Into<String>,
        implementation: impl Into<String>,
        version: u32,
        artifact_sha256: impl Into<String>,
        abi: impl Into<String>,
        profiles: impl IntoIterator<Item = (impl Into<String>, cugeo_geometry_plan::ContentDigest)>,
        build: BTreeMap<String, String>,
        sources: BTreeMap<String, String>,
        limits: CapabilityLimits,
    ) -> Result<Self, CapabilityError> {
        let provider = provider.into();
        let implementation = implementation.into();
        let artifact_sha256 = artifact_sha256.into();
        let abi = abi.into();
        let profiles: BTreeSet<_> = profiles
            .into_iter()
            .map(|(profile, digest)| (profile.into(), digest))
            .collect();
        validate_component("provider", &provider, limits.string_bytes)?;
        validate_component("implementation", &implementation, limits.string_bytes)?;
        validate_component("ABI", &abi, limits.string_bytes)?;
        for (profile, _) in &profiles {
            validate_text("profile", profile, limits.string_bytes)?;
        }
        validate_digest("artifact SHA-256", &artifact_sha256)?;
        if version == 0
            || profiles.is_empty()
            || profiles.iter().any(|(_, digest)| digest.is_missing())
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidVersion,
                PlanningFailureKind::Internal,
                "implementation identity",
                "implementation version and at least one profile with its digest must be present",
            ));
        }
        if profiles.len() > limits.sources_per_identity {
            return Err(CapabilityError::new(
                CapabilityErrorCode::LimitExceeded,
                PlanningFailureKind::Internal,
                "implementation profiles",
                "profile count exceeds the identity-entry limit",
            ));
        }
        if sources.is_empty() || sources.len() > limits.sources_per_identity {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidIdentity,
                PlanningFailureKind::Internal,
                "implementation sources",
                "a bounded nonempty source inventory is required",
            ));
        }
        if build.len() > limits.sources_per_identity {
            return Err(CapabilityError::new(
                CapabilityErrorCode::LimitExceeded,
                PlanningFailureKind::Internal,
                "implementation build properties",
                "build property count exceeds the identity-entry limit",
            ));
        }
        validate_map("build property", &build, limits)?;
        validate_map("source", &sources, limits)?;
        for digest in sources.values() {
            validate_digest("source SHA-256", digest)?;
        }
        let identity = Self {
            schema_digest: capability_schema_digest(),
            key: ImplementationKey {
                provider,
                implementation,
                version,
                artifact_sha256,
            },
            abi,
            profiles,
            build,
            sources,
        };
        if identity.text_bytes()? > limits.string_bytes {
            return Err(CapabilityError::limit(
                "implementation identity",
                "complete identity text exceeds limit",
            ));
        }
        Ok(identity)
    }

    pub fn schema_digest(&self) -> cugeo_geometry_plan::ContentDigest {
        self.schema_digest
    }
    pub fn key(&self) -> &ImplementationKey {
        &self.key
    }
    pub fn abi(&self) -> &str {
        &self.abi
    }
    pub fn profiles(&self) -> &BTreeSet<(String, cugeo_geometry_plan::ContentDigest)> {
        &self.profiles
    }
    /// Whether the implementation declares the profile `id` at `digest`.
    pub fn satisfies(&self, id: &str, digest: cugeo_geometry_plan::ContentDigest) -> bool {
        self.profiles
            .iter()
            .any(|(profile, declared)| profile == id && *declared == digest)
    }
    pub fn build(&self) -> &BTreeMap<String, String> {
        &self.build
    }
    pub fn sources(&self) -> &BTreeMap<String, String> {
        &self.sources
    }

    pub(crate) fn validate_under(&self, limits: CapabilityLimits) -> Result<(), CapabilityError> {
        if self.schema_digest != capability_schema_digest() {
            return Err(CapabilityError::new(
                CapabilityErrorCode::UnsupportedVersion,
                PlanningFailureKind::Internal,
                "implementation identity",
                "unsupported identity schema digest",
            ));
        }
        Self::try_new(
            self.key.provider.clone(),
            self.key.implementation.clone(),
            self.key.version,
            self.key.artifact_sha256.clone(),
            self.abi.clone(),
            self.profiles.clone(),
            self.build.clone(),
            self.sources.clone(),
            limits,
        )
        .map(|_| ())
    }

    pub(crate) fn validate_for_physical_limits(
        &self,
        maximum_sources: usize,
        maximum_text_bytes: usize,
    ) -> Result<(), CapabilityError> {
        let limits = CapabilityLimits::try_new(1, 1, 1, maximum_sources, maximum_text_bytes)?;
        self.validate_under(limits)
    }

    pub(crate) fn source_count(&self) -> usize {
        self.sources.len()
    }

    pub(crate) fn text_bytes(&self) -> Result<usize, CapabilityError> {
        [
            self.key.provider.len(),
            self.key.implementation.len(),
            self.key.artifact_sha256.len(),
            self.abi.len(),
        ]
        .into_iter()
        .chain(self.profiles.iter().map(|(profile, _)| profile.len()))
        .chain(
            self.build
                .iter()
                .chain(self.sources.iter())
                .flat_map(|(key, value)| [key.len(), value.len()]),
        )
        .try_fold(0usize, |total, bytes| {
            total.checked_add(bytes).ok_or_else(|| {
                CapabilityError::limit("implementation identity", "text size overflow")
            })
        })
    }
}
