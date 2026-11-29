// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validating a loaded image's build identity
//! (`cugeo_geometry_cudf_get_build_identity`) as the C ABI defines it, for every loader and
//! for `PreloadedImage::build_identity`, so all of them accept exactly the
//! same images; and the owned copy callers record.

use super::*;
use crate::data::c_abi::{
    validate_build_identity_metadata, CugeoGeometryCudfBuildComponent,
    CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES,
};
use serde::{Serialize, Serializer};

/// One record of a loaded image's build identity. `kind` is the record's
/// `CUGEO_GEOMETRY_CUDF_BUILD_*` value; records are listed in kind order from 1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NativeBuildComponent {
    pub kind: u32,
    pub name: String,
    /// For the two loaded-SDK records this is the spatial provider and
    /// profile name rather than a version (`cugeo/geometry/cudf/api.h`).
    /// Kinds 7–10 carry the content-derived component schema identity.
    pub version: String,
    /// SHA-256 over the component's build properties; serialized as
    /// lowercase hexadecimal.
    #[serde(serialize_with = "serialize_digest")]
    pub identity: CugeoGeometryCudfDigest256,
}

/// The build identity a native image reports: its ten build-input records,
/// then the spatial SDK provider and profile records, and the complete
/// backend digest over the build inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NativeBuildIdentity {
    pub contract_digest: String,
    #[serde(serialize_with = "serialize_digest")]
    pub complete_backend_digest: CugeoGeometryCudfDigest256,
    pub components: Vec<NativeBuildComponent>,
}

impl NativeBuildIdentity {
    /// The record of one `CUGEO_GEOMETRY_CUDF_BUILD_*` kind.
    pub fn component(&self, kind: u32) -> Option<&NativeBuildComponent> {
        self.components
            .iter()
            .find(|component| component.kind == kind)
    }
}

/// Lowercase hexadecimal, the form `CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST`
/// accepts.
pub fn digest_hex(digest: &CugeoGeometryCudfDigest256) -> String {
    use std::fmt::Write as _;
    digest
        .bytes
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

fn serialize_digest<S: Serializer>(
    digest: &CugeoGeometryCudfDigest256,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&digest_hex(digest))
}

pub(crate) fn check_build_identity_status(status: i32) -> Result<(), NativeGroupedRequestError> {
    if status == CUGEO_GEOMETRY_CUDF_SUCCESS {
        return Ok(());
    }
    Err(NativeGroupedRequestError {
        status: Some(status),
        ..NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_get_build_identity",
            "native discovery handshake failed",
        )
    })
}

impl PreloadedImage {
    /// The image's build identity, validated as the C ABI defines it and
    /// required to carry the spatial SDK records a runtime load requires.
    /// Reads static image data only; CUDA is not initialized.
    ///
    /// # Errors
    /// Returns native discovery status or a contract error for invalid/incomplete
    /// build identity and required SDK component records.
    pub fn build_identity(&self) -> Result<NativeBuildIdentity, NativeGroupedRequestError> {
        let mut build = build_identity_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: output records are initialized and live for the call.
        let status = unsafe {
            (self.image.symbols.get_build_identity)(
                CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                64,
                &mut build,
                &mut diagnostic,
            )
        };
        check_build_identity_status(status)?;
        validated_build_identity(&build)
            .map(|(identity, _)| identity)
            .map_err(|detail| {
                NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_get_build_identity",
                    detail,
                )
            })
    }
}

/// Validates a build identity a loaded image reported: every record as the
/// C ABI defines it, plus the spatial SDK records a runtime load requires.
/// Returns the owned identity and the spatial SDK identity it carries.
pub(crate) fn validated_build_identity(
    build: &CugeoGeometryCudfBuildIdentityInfo,
) -> Result<(NativeBuildIdentity, NativeSpatialIdentity), String> {
    if build.contract_digest != *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
        return Err("the image reports a different public contract".into());
    }
    if build.component_count > CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS
        || build.components.is_null()
    {
        return Err(format!(
            "the image reports {} build components at {:p}",
            build.component_count, build.components
        ));
    }
    // SAFETY: the image owns `component_count` static records for its
    // lifetime, and the count is bounded above.
    let components: &[CugeoGeometryCudfBuildComponent] =
        unsafe { std::slice::from_raw_parts(build.components, build.component_count as usize) };
    let text = |span: CugeoGeometryCudfBytes| -> Result<&[u8], String> {
        if span.size > CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as u64 {
            return Err(format!(
                "a build component text is {} bytes, over the {CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES}-byte limit",
                span.size
            ));
        }
        Ok(if span.data.is_null() {
            &[]
        } else {
            // SAFETY: build component spans reference static image storage
            // of the bounded size checked above.
            unsafe { std::slice::from_raw_parts(span.data, span.size as usize) }
        })
    };
    let names = components
        .iter()
        .map(|component| text(component.name))
        .collect::<Result<Vec<_>, _>>()?;
    let versions = components
        .iter()
        .map(|component| text(component.version))
        .collect::<Result<Vec<_>, _>>()?;
    validate_build_identity_metadata(build, components, &names, &versions)
        .map_err(|error| error.to_string())?;
    let spatial = read_spatial_identity(build)?;
    let utf8 = |bytes: &[u8]| {
        String::from_utf8(bytes.to_vec()).map_err(|_| "a build component text is not UTF-8")
    };
    let components = components
        .iter()
        .zip(names.iter().zip(&versions))
        .map(|(component, (name, version))| {
            Ok(NativeBuildComponent {
                kind: component.component_kind,
                name: utf8(name)?,
                version: utf8(version)?,
                identity: component.identity,
            })
        })
        .collect::<Result<Vec<_>, &str>>()?;
    Ok((
        NativeBuildIdentity {
            contract_digest: String::from_utf8(build.contract_digest.to_vec())
                .expect("validated contract digest"),
            complete_backend_digest: build.complete_backend_digest,
            components,
        },
        spatial,
    ))
}
