// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which program record fields the normalized record digest covers: every
//! field of every record type is named once, as covered (a change moves the
//! digest or is refused) or as one `normalized_program_records` documents as
//! not covered (a change leaves the digest as it is).

use cugeo_geometry_execution::data::c_abi::*;

/// Owned copies of a program's records, changed one field at a time.
#[derive(Clone)]
struct Records {
    desc: CugeoGeometryCudfProgramDesc,
    stages: Vec<CugeoGeometryCudfProgramStage>,
    stage_inputs: Vec<u32>,
    boundaries: Vec<CugeoGeometryCudfProgramBoundary>,
    fields: Vec<CugeoGeometryCudfProgramField>,
    field_names: Vec<Vec<u8>>,
    operations: Vec<CugeoGeometryCudfProgramOperation>,
    references: Vec<CugeoGeometryCudfProgramReference>,
    semantic_names: Vec<Vec<u8>>,
    semantic_details: Vec<Vec<u8>>,
    semantics: Vec<CugeoGeometryCudfSemanticRecord>,
    semantic_text0: Vec<Vec<u8>>,
    semantic_text1: Vec<Vec<u8>>,
    demands: Vec<CugeoGeometryCudfStageDemand>,
}

fn owned_bytes(spans: Vec<&[u8]>) -> Vec<Vec<u8>> {
    spans.into_iter().map(<[u8]>::to_vec).collect()
}

fn borrowed(bytes: &[Vec<u8>]) -> Vec<&[u8]> {
    bytes.iter().map(Vec::as_slice).collect()
}

impl Records {
    fn of(owned: &CugeoGeometryCudfOwnedProgramDesc) -> Self {
        Self {
            desc: owned.descriptor(),
            stages: owned.stages().to_vec(),
            stage_inputs: owned.stage_inputs().to_vec(),
            boundaries: owned.boundaries().to_vec(),
            fields: owned.fields().to_vec(),
            field_names: owned_bytes(owned.field_name_bytes()),
            operations: owned.operations().to_vec(),
            references: owned.references().to_vec(),
            semantic_names: owned_bytes(owned.operation_name_bytes()),
            semantic_details: owned_bytes(owned.operation_detail_bytes()),
            semantics: owned.semantics().to_vec(),
            semantic_text0: owned_bytes(owned.semantic_text0_bytes()),
            semantic_text1: owned_bytes(owned.semantic_text1_bytes()),
            demands: owned.demands().to_vec(),
        }
    }

    fn digest(&self) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
        let (field_names, semantic_names, semantic_details, semantic_text0, semantic_text1) = (
            borrowed(&self.field_names),
            borrowed(&self.semantic_names),
            borrowed(&self.semantic_details),
            borrowed(&self.semantic_text0),
            borrowed(&self.semantic_text1),
        );
        normalized_program_record_digest(
            &self.desc,
            &CugeoGeometryCudfProgramMetadata {
                stages: &self.stages,
                stage_inputs: &self.stage_inputs,
                boundaries: &self.boundaries,
                fields: &self.fields,
                field_names: &field_names,
                operations: &self.operations,
                references: &self.references,
                semantic_names: &semantic_names,
                semantic_details: &semantic_details,
                semantics: &self.semantics,
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: &self.demands,
            },
        )
    }
}

type Change = fn(&mut Records);

/// The top-level field names of a record's `Debug` text, `Name { a: .., b: .. }`.
fn debug_fields(text: &str) -> Vec<String> {
    let body = &text[text.find('{').unwrap() + 1..text.rfind('}').unwrap()];
    let (mut names, mut depth, mut start) = (Vec::new(), 0usize, 0usize);
    for (index, character) in body.char_indices().chain([(body.len(), ',')]) {
        match character {
            '{' | '[' | '(' => depth += 1,
            '}' | ']' | ')' => depth -= 1,
            ',' if depth == 0 => {
                let entry = body[start..index].trim();
                names.push(entry[..entry.find(':').unwrap()].to_owned());
                start = index + 1;
            }
            _ => {}
        }
    }
    names
}

/// Asserts that each covered change of `owned`'s records moves the
/// normalized record digest or is refused, that each change of a field
/// documented as not covered leaves it unchanged, and that every field of
/// every record type is listed once. `owned` holds at least one record of
/// each type.
pub(super) fn assert_digest_covers_every_normalized_field(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
) {
    let mut records = Records::of(owned);
    assert!(
        !(records.stages.is_empty()
            || records.stage_inputs.is_empty()
            || records.boundaries.is_empty()
            || records.fields.is_empty()
            || records.operations.is_empty()
            || records.references.is_empty()
            || records.semantics.is_empty()),
        "the fixture lacks a record type"
    );
    assert_eq!(records.digest().unwrap(), owned.normalized_record_digest());
    if records.demands.is_empty() {
        // The digest reads a term's fields, not its binding, so one term on
        // stage 0 exercises them.
        records.demands.push(CugeoGeometryCudfStageDemand {
            kind: CUGEO_GEOMETRY_CUDF_DEMAND_VALUE,
            ..CugeoGeometryCudfStageDemand::new()
        });
        records.stages[0].demand_count = 1;
        records.desc.demand_count = 1;
    }
    let original = records.digest().unwrap();
    let covered: Vec<(&str, &str, Change)> = vec![
        ("desc", "contract_digest", |r| {
            r.desc.contract_digest[0] ^= 1
        }),
        ("desc", "stage_count", |r| r.desc.stage_count += 1),
        ("desc", "stage_input_count", |r| {
            r.desc.stage_input_count += 1
        }),
        ("desc", "boundary_count", |r| r.desc.boundary_count += 1),
        ("desc", "field_count", |r| r.desc.field_count += 1),
        ("desc", "operation_count", |r| r.desc.operation_count += 1),
        ("desc", "reference_count", |r| r.desc.reference_count += 1),
        ("desc", "semantic_count", |r| r.desc.semantic_count += 1),
        ("desc", "demand_count", |r| r.desc.demand_count += 1),
        ("desc", "required_backend_digest", |r| {
            r.desc.required_backend_digest.bytes[0] ^= 1
        }),
        ("stage", "stage_id", |r| r.stages[0].stage_id ^= 1),
        ("stage", "output_boundary_id", |r| {
            r.stages[0].output_boundary_id ^= 1
        }),
        ("stage", "input_count", |r| r.stages[0].input_count ^= 1),
        ("stage", "operation_count", |r| {
            r.stages[0].operation_count ^= 1
        }),
        ("stage", "implementation", |r| {
            r.stages[0].implementation ^= 1
        }),
        ("stage", "output_kind", |r| r.stages[0].output_kind ^= 1),
        ("stage", "flags", |r| r.stages[0].flags ^= 1),
        ("stage", "demand_count", |r| r.stages[0].demand_count ^= 1),
        ("demand", "kind", |r| r.demands[0].kind ^= 1),
        ("demand", "producer", |r| r.demands[0].producer ^= 1),
        ("demand", "consumer", |r| r.demands[0].consumer ^= 1),
        ("stage input", "value", |r| r.stage_inputs[0] ^= 1),
        ("boundary", "boundary_id", |r| {
            r.boundaries[0].boundary_id ^= 1
        }),
        ("boundary", "domain_kind", |r| {
            r.boundaries[0].domain_kind ^= 1
        }),
        ("boundary", "residency", |r| r.boundaries[0].residency ^= 1),
        ("boundary", "ordering", |r| r.boundaries[0].ordering ^= 1),
        ("boundary", "domain0", |r| r.boundaries[0].domain0 ^= 1),
        ("boundary", "domain1", |r| r.boundaries[0].domain1 ^= 1),
        ("boundary", "domain2", |r| r.boundaries[0].domain2 ^= 1),
        ("boundary", "field_count", |r| {
            r.boundaries[0].field_count += 1
        }),
        ("boundary", "semantic_count", |r| {
            r.boundaries[0].semantic_count ^= 1
        }),
        ("field", "field_id", |r| r.fields[0].field_id ^= 1),
        ("field", "logical_type", |r| r.fields[0].logical_type ^= 1),
        ("field", "decimal_precision", |r| {
            r.fields[0].decimal_precision ^= 1
        }),
        ("field", "decimal_scale", |r| r.fields[0].decimal_scale ^= 1),
        ("field", "time_unit", |r| r.fields[0].time_unit ^= 1),
        ("field", "timestamp_adjusted_to_utc", |r| {
            r.fields[0].timestamp_adjusted_to_utc ^= 1
        }),
        ("field", "nullable", |r| r.fields[0].nullable ^= 1),
        ("field", "layout", |r| r.fields[0].layout ^= 1),
        ("field", "name", |r| r.field_names[0].push(b'x')),
        ("field", "type_digest", |r| {
            r.fields[0].type_digest.bytes[0] ^= 1
        }),
        ("operation", "stage_id", |r| r.operations[0].stage_id ^= 1),
        ("operation", "operation_index", |r| {
            r.operations[0].operation_index ^= 1
        }),
        ("operation", "operation_kind", |r| {
            r.operations[0].operation_kind ^= 1
        }),
        ("operation", "semantic_kind", |r| {
            r.operations[0].semantic_kind ^= 1
        }),
        ("operation", "logical_type", |r| {
            r.operations[0].logical_type ^= 1
        }),
        ("operation", "decimal_precision", |r| {
            r.operations[0].decimal_precision ^= 1
        }),
        ("operation", "decimal_scale", |r| {
            r.operations[0].decimal_scale ^= 1
        }),
        ("operation", "time_unit", |r| r.operations[0].time_unit ^= 1),
        ("operation", "timestamp_adjusted_to_utc", |r| {
            r.operations[0].timestamp_adjusted_to_utc ^= 1
        }),
        ("operation", "type_digest", |r| {
            r.operations[0].type_digest.bytes[0] ^= 1
        }),
        ("operation", "nullable", |r| r.operations[0].nullable ^= 1),
        ("operation", "value_valid", |r| {
            r.operations[0].value_valid ^= 1
        }),
        ("operation", "value_bits", |r| {
            r.operations[0].value_bits ^= 1
        }),
        ("operation", "semantic_name", |r| {
            r.semantic_names[0].push(b'x')
        }),
        ("operation", "semantic_detail", |r| {
            r.semantic_details[0].push(b'x')
        }),
        ("operation", "subject_id", |r| {
            r.operations[0].subject_id ^= 1
        }),
        ("operation", "input0", |r| r.operations[0].input0 ^= 1),
        ("operation", "input1", |r| r.operations[0].input1 ^= 1),
        ("operation", "input2", |r| r.operations[0].input2 ^= 1),
        ("operation", "reference_count", |r| {
            r.operations[0].reference_count ^= 1
        }),
        ("operation", "semantic_count", |r| {
            r.operations[0].semantic_count ^= 1
        }),
        ("reference", "kind", |r| r.references[0].kind ^= 1),
        ("reference", "id", |r| r.references[0].id ^= 1),
        ("reference", "auxiliary", |r| r.references[0].auxiliary ^= 1),
        ("semantic", "kind", |r| r.semantics[0].kind ^= 1),
        ("semantic", "tag", |r| r.semantics[0].tag ^= 1),
        ("semantic", "arguments", |r| {
            r.semantics[0].arguments[0] ^= 1
        }),
        ("semantic", "arguments", |r| {
            let last = r.semantics[0].arguments.len() - 1;
            r.semantics[0].arguments[last] ^= 1
        }),
        ("semantic", "text0", |r| r.semantic_text0[0].push(b'x')),
        ("semantic", "text1", |r| r.semantic_text1[0].push(b'x')),
        ("semantic", "geometry_family_mask", |r| {
            r.semantics[0].geometry_family_mask ^= 1
        }),
        ("semantic", "geometry_srid", |r| {
            r.semantics[0].geometry_srid ^= 1
        }),
        ("semantic", "geometry_flags", |r| {
            r.semantics[0].geometry_flags ^= 1
        }),
    ];
    // Pointers and spans, whose bytes the record slices carry, are listed but
    // not changed.
    let unchanged: Vec<(&str, &str, Option<Change>)> = vec![
        ("desc", "struct_size", Some(|r| r.desc.struct_size ^= 1)),
        ("desc", "stages", None),
        ("desc", "stage_inputs", None),
        ("desc", "boundaries", None),
        ("desc", "fields", None),
        ("desc", "operations", None),
        ("desc", "references", None),
        ("desc", "semantics", None),
        ("desc", "demands", None),
        (
            "desc",
            "canonical_plan_digest",
            Some(|r| r.desc.canonical_plan_digest.bytes[0] ^= 1),
        ),
        (
            "desc",
            "declaration_digest",
            Some(|r| r.desc.declaration_digest.bytes[0] ^= 1),
        ),
        (
            "desc",
            "physical_program_seal",
            Some(|r| r.desc.physical_program_seal.bytes[0] ^= 1),
        ),
        (
            "desc",
            "result_contract_digest",
            Some(|r| r.desc.result_contract_digest.bytes[0] ^= 1),
        ),
        ("desc", "reserved", Some(|r| r.desc.reserved[0] ^= 1)),
        (
            "stage",
            "struct_size",
            Some(|r| r.stages[0].struct_size ^= 1),
        ),
        (
            "stage",
            "input_offset",
            Some(|r| r.stages[0].input_offset ^= 1),
        ),
        (
            "stage",
            "operation_offset",
            Some(|r| r.stages[0].operation_offset ^= 1),
        ),
        (
            "stage",
            "demand_offset",
            Some(|r| r.stages[0].demand_offset ^= 1),
        ),
        (
            "boundary",
            "struct_size",
            Some(|r| r.boundaries[0].struct_size ^= 1),
        ),
        (
            "boundary",
            "field_offset",
            Some(|r| r.boundaries[0].field_offset ^= 1),
        ),
        (
            "boundary",
            "semantic_offset",
            Some(|r| r.boundaries[0].semantic_offset ^= 1),
        ),
        (
            "boundary",
            "domain_digest",
            Some(|r| r.boundaries[0].domain_digest.bytes[0] ^= 1),
        ),
        (
            "boundary",
            "reserved",
            Some(|r| r.boundaries[0].reserved[0] ^= 1),
        ),
        (
            "field",
            "struct_size",
            Some(|r| r.fields[0].struct_size ^= 1),
        ),
        ("field", "reserved", Some(|r| r.fields[0].reserved[0] ^= 1)),
        ("field", "reserved0", Some(|r| r.fields[0].reserved0 ^= 1)),
        (
            "operation",
            "struct_size",
            Some(|r| r.operations[0].struct_size ^= 1),
        ),
        ("operation", "flags", Some(|r| r.operations[0].flags ^= 1)),
        (
            "operation",
            "semantic_digest",
            Some(|r| r.operations[0].semantic_digest.bytes[0] ^= 1),
        ),
        (
            "operation",
            "reference_offset",
            Some(|r| r.operations[0].reference_offset ^= 1),
        ),
        (
            "operation",
            "semantic_offset",
            Some(|r| r.operations[0].semantic_offset ^= 1),
        ),
        (
            "operation",
            "reserved",
            Some(|r| r.operations[0].reserved[0] ^= 1),
        ),
        (
            "reference",
            "struct_size",
            Some(|r| r.references[0].struct_size ^= 1),
        ),
        ("reference", "flags", Some(|r| r.references[0].flags ^= 1)),
        (
            "reference",
            "reserved",
            Some(|r| r.references[0].reserved[0] ^= 1),
        ),
        (
            "semantic",
            "struct_size",
            Some(|r| r.semantics[0].struct_size ^= 1),
        ),
        ("semantic", "flags", Some(|r| r.semantics[0].flags ^= 1)),
        (
            "semantic",
            "reserved0",
            Some(|r| r.semantics[0].reserved0 ^= 1),
        ),
        (
            "semantic",
            "reserved",
            Some(|r| r.semantics[0].reserved[0] ^= 1),
        ),
        (
            "demand",
            "struct_size",
            Some(|r| r.demands[0].struct_size ^= 1),
        ),
        (
            "demand",
            "reserved",
            Some(|r| r.demands[0].reserved[0] ^= 1),
        ),
    ];
    for (record, field, change) in &covered {
        let mut changed = records.clone();
        change(&mut changed);
        assert_ne!(changed.digest().ok(), Some(original), "{record}.{field}");
    }
    for (record, field, change) in &unchanged {
        if let Some(change) = change {
            let mut changed = records.clone();
            change(&mut changed);
            assert_eq!(changed.digest().ok(), Some(original), "{record}.{field}");
        }
    }

    // A field's geometry type is covered on GeoArrow layouts. SRID is
    // covered on layouts without per-row SRID and on nonzero SIDECAR labels.
    let conditional = |layout: u32, change: Change| {
        let mut base = records.clone();
        base.fields[0].layout = layout;
        let mut changed = base.clone();
        change(&mut changed);
        changed.digest().unwrap() != base.digest().unwrap()
    };
    let geometry_type: Change = |r| r.fields[0].geometry_type ^= 1;
    let srid: Change = |r| r.fields[0].srid ^= 1;
    let srid_source: Change = |r| r.fields[0].srid_source ^= 1;
    for layout in [
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
    ] {
        assert!(
            conditional(layout, geometry_type),
            "geometry_type, layout {layout}"
        );
    }
    for layout in [
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
    ] {
        assert!(conditional(layout, srid), "srid, layout {layout}");
        if layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR {
            assert!(
                conditional(layout, srid_source),
                "srid_source, layout {layout}"
            );
        }
    }
    assert!(!conditional(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, srid));
    for layout in [
        CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
    ] {
        assert!(
            !conditional(layout, srid_source),
            "srid_source, layout {layout}"
        );
        assert!(
            !conditional(layout, geometry_type),
            "geometry_type, layout {layout}"
        );
    }
    assert!(!conditional(
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
        geometry_type
    ));

    let listed = |record: &str| {
        let mut names: Vec<&str> = covered
            .iter()
            .filter(|(kind, _, _)| *kind == record)
            .map(|(_, field, _)| *field)
            .chain(
                unchanged
                    .iter()
                    .filter(|(kind, _, _)| *kind == record)
                    .map(|(_, field, _)| *field),
            )
            .chain(if record == "field" {
                vec!["geometry_type", "srid", "srid_source"]
            } else {
                Vec::new()
            })
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    };
    for (record, text) in [
        ("desc", format!("{:?}", records.desc)),
        ("stage", format!("{:?}", records.stages[0])),
        ("boundary", format!("{:?}", records.boundaries[0])),
        ("field", format!("{:?}", records.fields[0])),
        ("operation", format!("{:?}", records.operations[0])),
        ("reference", format!("{:?}", records.references[0])),
        ("semantic", format!("{:?}", records.semantics[0])),
        ("demand", format!("{:?}", records.demands[0])),
    ] {
        let mut declared = debug_fields(&text);
        declared.sort_unstable();
        assert_eq!(
            listed(record),
            declared,
            "{record}: fields listed versus declared"
        );
    }
}
