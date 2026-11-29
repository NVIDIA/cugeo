// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stored SRID identities and nullable authority fields from the pinned full
//! capture. The fixture manifest authenticates provenance and payload integrity.
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const PAYLOAD: &str = include_str!("../tests/fixtures/srid-authority-catalog/catalog.json");
const MANIFEST: &str = include_str!("../tests/fixtures/srid-authority-catalog/manifest.json");

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SridRow {
    pub srid: i32,
    #[serde(deserialize_with = "nullable")]
    pub auth_name: Option<String>,
    #[serde(deserialize_with = "nullable")]
    pub auth_srid: Option<i32>,
}
fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    Option::deserialize(d)
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Column {
    name: String,
    r#type: String,
    nullable: bool,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    schema: Vec<Column>,
    rows: Vec<SridRow>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogError {
    Json,
    Schema,
    Empty,
    OrderOrDuplicate,
    Integrity,
}
#[derive(Debug)]
pub struct SridCatalog {
    rows: Vec<SridRow>,
}
impl SridCatalog {
    /// Consume a complete capture and its generator manifest without replacing
    /// stored SRIDs by authority codes. Missing/malformed data fails closed.
    ///
    /// # Errors
    /// Returns `Json` for malformed JSON, `Schema` for an unexpected schema, `Empty`
    /// for no rows, `OrderOrDuplicate` for non-increasing SRIDs, or `Integrity` for
    /// a row-count or payload-digest mismatch.
    pub fn from_json(payload: &str, manifest: &str) -> Result<Self, CatalogError> {
        let capture: Capture = serde_json::from_str(payload).map_err(|_| CatalogError::Json)?;
        let expected = [
            ("srid", "integer", false),
            ("auth_name", "character varying(256)", true),
            ("auth_srid", "integer", true),
        ];
        if capture.schema.len() != expected.len()
            || capture
                .schema
                .iter()
                .zip(expected)
                .any(|(column, (name, kind, nullable))| {
                    column.name != name || column.r#type != kind || column.nullable != nullable
                })
        {
            return Err(CatalogError::Schema);
        }
        if capture.rows.is_empty() {
            return Err(CatalogError::Empty);
        }
        if capture
            .rows
            .windows(2)
            .any(|pair| pair[0].srid >= pair[1].srid)
        {
            return Err(CatalogError::OrderOrDuplicate);
        }
        let manifest: serde_json::Value =
            serde_json::from_str(manifest).map_err(|_| CatalogError::Json)?;
        if manifest["row_count"].as_u64() != Some(capture.rows.len() as u64)
            || manifest["sha256"]["catalog.json"].as_str()
                != Some(format!("{:x}", Sha256::digest(payload)).as_str())
        {
            return Err(CatalogError::Integrity);
        }
        Ok(Self { rows: capture.rows })
    }
    pub fn rows(&self) -> &[SridRow] {
        &self.rows
    }
    pub fn get(&self, stored_srid: i32) -> Option<&SridRow> {
        self.rows
            .binary_search_by_key(&stored_srid, |row| row.srid)
            .ok()
            .map(|index| &self.rows[index])
    }
}

/// # Errors
/// Returns the cached [`SridCatalog::from_json`] error if the embedded capture
/// or its manifest fails validation.
pub fn catalog() -> Result<&'static SridCatalog, CatalogError> {
    static CATALOG: OnceLock<Result<SridCatalog, CatalogError>> = OnceLock::new();
    CATALOG
        .get_or_init(|| SridCatalog::from_json(PAYLOAD, MANIFEST))
        .as_ref()
        .map_err(|error| *error)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformSridError {
    TargetZero,
    SourceZero,
    MissingSrid(i32),
    InvalidReservedSrid(i32),
    ReservedLaeaBand,
}
impl TransformSridError {
    pub const fn sqlstate(self) -> &'static str {
        "XX000"
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformSrids {
    Null,
    Identity,
    Resolved { source: i32, target: i32 },
}
/// Resolve the SRID part of a demanded Transform operation body. `None` means
/// a NULL operand; EMPTY is present. STRICT NULL and nonzero identity precede
/// every resolution. Source is the stored, already normalized label; target
/// is the unclamped int4. Resolve source before target, using the catalog below
/// 999000 and the pinned reserved-SRID branches above it. This does not select
/// or execute a projection backend.
///
/// # Errors
/// For present operands, returns `TargetZero` before `SourceZero`; after the
/// nonzero identity shortcut, resolves source before target and returns
/// `MissingSrid`, `InvalidReservedSrid` or `ReservedLaeaBand` as applicable.
pub fn transform_srids(
    source: Option<i32>,
    target: Option<i32>,
    contains: impl Fn(i32) -> bool,
) -> Result<TransformSrids, TransformSridError> {
    let (Some(source), Some(target)) = (source, target) else {
        return Ok(TransformSrids::Null);
    };
    if target == 0 {
        return Err(TransformSridError::TargetZero);
    }
    if source == 0 {
        return Err(TransformSridError::SourceZero);
    }
    if source == target {
        return Ok(TransformSrids::Identity);
    }
    for srid in [source, target] {
        if srid < 999000 {
            if contains(srid) {
                continue;
            }
            return Err(TransformSridError::MissingSrid(srid));
        }
        match srid {
            999000..=999062 | 999101..=999282 => (),
            999283 => return Err(TransformSridError::ReservedLaeaBand),
            _ => return Err(TransformSridError::InvalidReservedSrid(srid)),
        }
    }
    Ok(TransformSrids::Resolved { source, target })
}
