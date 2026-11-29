// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Read binding record contracts of a program, the mirror of native
//! `read_binding_validation.cpp`. Each Read's header echoes its operation and
//! (in a READ stage) its output boundary, its field records name distinct
//! source and output fields, and Reads of one input agree on that input's
//! declaration and on every source field they share.

use super::{
    digest_from_words_le, digest_lower_hex, CAbiError, CugeoGeometryCudfProgramField,
    CugeoGeometryCudfSemanticRecord, CugeoGeometryCudfStatusCode,
    CUGEO_GEOMETRY_CUDF_READ_DECODE_NONE, CUGEO_GEOMETRY_CUDF_ROW_SOURCE,
    CUGEO_GEOMETRY_CUDF_TYPE_BINARY, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
};
use std::collections::{BTreeMap, BTreeSet};

/// The output boundary of a Read that runs in a READ stage.
pub(super) struct ReadBoundary<'a> {
    pub records: &'a [CugeoGeometryCudfSemanticRecord],
    pub text0: &'a [&'a [u8]],
    pub text1: &'a [&'a [u8]],
    pub fields: &'a [CugeoGeometryCudfProgramField],
}

struct Input<'a> {
    shape: u64,
    domain: &'a [u8],
    contract: [u64; 4],
}

#[derive(Default)]
pub(super) struct ReadBindingValidator<'a> {
    inputs: BTreeMap<&'a [u8], Input<'a>>,
    sources: BTreeMap<(&'a [u8], u32), [u64; 4]>,
}

fn mismatch(detail: &'static str) -> CAbiError {
    CAbiError::new(CugeoGeometryCudfStatusCode::ProgramMismatch, detail)
}

impl<'a> ReadBindingValidator<'a> {
    /// `records`/`text0`/`text1` are the Read's semantic records (capability
    /// first), already validated record by record.
    pub fn validate(
        &mut self,
        read_name: &[u8],
        records: &[CugeoGeometryCudfSemanticRecord],
        text0: &[&'a [u8]],
        text1: &[&'a [u8]],
        boundary: Option<ReadBoundary<'_>>,
    ) -> Result<(), CAbiError> {
        let capability = &records[0];
        let values =
            (capability.arguments[7] >> 32) as usize + capability.arguments[7] as u32 as usize;
        let header = &records[1 + values];
        let (input_id, domain) = (text0[1 + values], text1[1 + values]);
        let mappings = &records[2 + values..];
        let inputs = (capability.arguments[7] >> 32) as usize;
        if mappings.len() != capability.arguments[7] as u32 as usize {
            return Err(mismatch("Read output arity"));
        }
        if input_id != read_name {
            return Err(mismatch("Read binding header echoes"));
        }
        if let Some(boundary) = &boundary {
            if boundary.records.len() < 2
                || mappings.len() != boundary.fields.len()
                || boundary.records[1].tag != CUGEO_GEOMETRY_CUDF_ROW_SOURCE
                || boundary.text0[1] != input_id
                || boundary.text1[1] != domain
            {
                return Err(mismatch("Read binding header echoes"));
            }
        }

        let declared = Input {
            shape: header.arguments[0],
            domain,
            contract: [
                header.arguments[2],
                header.arguments[3],
                header.arguments[4],
                header.arguments[5],
            ],
        };
        match self.inputs.get(input_id) {
            Some(input)
                if input.shape != declared.shape
                    || input.domain != declared.domain
                    || input.contract != declared.contract =>
            {
                return Err(mismatch("repeated Read source declaration"));
            }
            Some(_) => {}
            None => {
                self.inputs.insert(input_id, declared);
            }
        }

        let mut source_ids = BTreeSet::new();
        let mut output_ids = BTreeSet::new();
        for (ordinal, mapping) in mappings.iter().enumerate() {
            if !source_ids.insert(mapping.arguments[1])
                || !output_ids.insert(mapping.arguments[2])
                || boundary.as_ref().is_some_and(|boundary| {
                    mapping.arguments[2] != u64::from(boundary.fields[ordinal].field_id)
                })
            {
                return Err(mismatch("Read field mapping"));
            }
            let contract = [
                mapping.arguments[3],
                mapping.arguments[4],
                mapping.arguments[5],
                mapping.arguments[6],
            ];
            let value = &records[1 + inputs + ordinal];
            if mapping.arguments[7] != CUGEO_GEOMETRY_CUDF_READ_DECODE_NONE
                && value.arguments[1] != u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BINARY)
            {
                return Err(mismatch("checked decode requires a Binary Read field"));
            }
            if value.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && value.geometry_family_mask != 0
            {
                let digest = digest_from_words_le(&contract);
                if text0[1 + inputs + ordinal] != digest_lower_hex(digest)
                    || boundary.as_ref().is_some_and(|boundary| {
                        let field = &boundary.fields[ordinal];
                        field.type_digest != digest
                            || field.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                            || u64::from(field.nullable) != value.arguments[2]
                            || u64::from(field.layout) != value.arguments[4]
                    })
                {
                    return Err(mismatch("Read geometry source/output facts"));
                }
            }
            let source = self
                .sources
                .entry((input_id, mapping.arguments[1] as u32))
                .or_insert(contract);
            if *source != contract {
                return Err(mismatch("overlapping Read source field contract"));
            }
        }
        Ok(())
    }
}
