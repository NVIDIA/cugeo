// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Program-identity pin: the stage program descriptor the default planner
//! emits for each SpatialBench case.
//!
//! Every case that passes every Rust layer (SQL compile, Normalize, Select,
//! descriptor emission) has the SHA-256 of its descriptor's canonical text
//! pinned in `program_identity.tsv` as `id<TAB>stage<TAB>digest`, one row per
//! case sorted by id, after one `#` header line. The text covers every
//! record, every text span and every descriptor field except the in-memory
//! pointers, seal, ABI contract digest, canonical-plan and declaration digests,
//! and requirement profile digests. The aggregate plan and declaration digests
//! include global catalog/profile identities; their owners validate them at
//! binding and restore. The executable records remain pinned in full, so an
//! unrelated catalog change does not move a case's stored program identity.
//! The test fails when the generated pins differ byte for byte or a canonical
//! Q1-Q12 query does not plan. `tests/stage_select/stage_select.rs` reads the
//! pinned ids as the staged set.
//!
//! `SPATIAL_CASES_WRITE_PROGRAM_IDENTITY=1` writes the generated text to
//! `program_identity.tsv` and fails without comparing. A change that moves pins
//! shows, from before and after dumps, that every moved pin differs only by
//! the intended change.
//!
//! `SPATIAL_CASES_PROGRAM_DUMP=<file>` writes every case's outcome
//! (`planned` with the masked and full digests, `reject` with the planner
//! stage and message, or `sql`) for before/after comparisons, and fails.
//! CPU only: no GPU, no data files.

use cugeo_geometry_cases::SwitchWrite;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfBytes, CugeoGeometryCudfDigest256, CugeoGeometryCudfOwnedProgramDesc,
            CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::SelectOptions,
};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::ptr;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");
const PINS: &str = include_str!("../program_identity.tsv");

pub(super) struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

pub(super) fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

/// Every case directory with a query, sorted by id.
pub(super) fn cases() -> Vec<(String, String)> {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    let mut cases = Vec::new();
    for family in std::fs::read_dir(root).unwrap() {
        let family = family.unwrap().path();
        if !family.is_dir() {
            continue;
        }
        for dir in std::fs::read_dir(family).unwrap() {
            let dir = dir.unwrap().path();
            if let Ok(sql) = std::fs::read_to_string(dir.join("query.sql")) {
                cases.push((dir.file_name().unwrap().to_string_lossy().into_owned(), sql));
            }
        }
    }
    cases.sort();
    cases
}

fn no_ptr(bytes: CugeoGeometryCudfBytes) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: ptr::null(),
        size: bytes.size,
    }
}

const ZERO: CugeoGeometryCudfDigest256 = CugeoGeometryCudfDigest256 { bytes: [0; 32] };

/// Canonical text of a descriptor without in-memory pointers; `masked` also
/// clears the seal and aggregate identities validated by their owners.
fn canonical(owned: &CugeoGeometryCudfOwnedProgramDesc, masked: bool) -> String {
    let mut desc = owned.descriptor();
    desc.stages = ptr::null();
    desc.stage_inputs = ptr::null();
    desc.boundaries = ptr::null();
    desc.fields = ptr::null();
    desc.operations = ptr::null();
    desc.references = ptr::null();
    desc.semantics = ptr::null();
    desc.demands = ptr::null();
    if masked {
        desc.physical_program_seal = ZERO;
        desc.contract_digest = [0; 64];
        desc.canonical_plan_digest = ZERO;
        desc.declaration_digest = ZERO;
    }
    let mut text = format!("{desc:?}\n");
    for stage in owned.stages() {
        writeln!(text, "{stage:?}").unwrap();
    }
    writeln!(text, "{:?}", owned.stage_inputs()).unwrap();
    for boundary in owned.boundaries() {
        writeln!(text, "{boundary:?}").unwrap();
    }
    for field in owned.fields() {
        let mut field = *field;
        field.name = no_ptr(field.name);
        writeln!(text, "{field:?}").unwrap();
    }
    for operation in owned.operations() {
        let mut operation = *operation;
        operation.semantic_name = no_ptr(operation.semantic_name);
        operation.semantic_detail = no_ptr(operation.semantic_detail);
        writeln!(text, "{operation:?}").unwrap();
    }
    for reference in owned.references() {
        writeln!(text, "{reference:?}").unwrap();
    }
    for semantic in owned.semantics() {
        let mut semantic = *semantic;
        semantic.text0 = no_ptr(semantic.text0);
        semantic.text1 = no_ptr(semantic.text1);
        writeln!(text, "{semantic:?}").unwrap();
    }
    for demand in owned.demands() {
        writeln!(text, "{demand:?}").unwrap();
    }
    let profile = cugeo_geometry_plan::catalog::Profile::Postgis
        .digest()
        .to_string();
    let semantic_text1 = owned.semantic_text1_bytes();
    let semantic_text1 = owned
        .semantics()
        .iter()
        .zip(semantic_text1)
        .map(|(record, text)| {
            if masked && record.kind == CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT {
                assert_eq!(text, profile.as_bytes());
                &[b'0'; 64][..]
            } else {
                text
            }
        })
        .collect();
    for spans in [
        owned.field_name_bytes(),
        owned.operation_name_bytes(),
        owned.operation_detail_bytes(),
        owned.semantic_text0_bytes(),
        semantic_text1,
    ] {
        writeln!(text, "{spans:?}").unwrap();
    }
    text
}

fn sha(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

enum Outcome {
    /// Passes every Rust layer: (masked digest, full digest, masked text).
    Planned(String, String, String),
    /// Rejected in Rust: (stage, message).
    Rejected(String, String),
    NotCompiled,
}

fn observe(sql: &str, catalog: &SqlCatalog, select: SelectOptions) -> Outcome {
    if !matches!(
        cugeo_geometry_sql::compile(sql, catalog, &SqlLimits::default()),
        CompileOutcome::Compiled(_)
    ) {
        return Outcome::NotCompiled;
    }
    let mut config = FileQueryConfig::new(catalog.clone());
    config.select = select;
    match plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    ) {
        Ok(planned) => Outcome::Planned(
            sha(&canonical(planned.descriptor(), true)),
            sha(&canonical(planned.descriptor(), false)),
            canonical(planned.descriptor(), true),
        ),
        Err(error) => Outcome::Rejected(format!("{:?}", error.stage()), error.to_string()),
    }
}

const HEADER: &str = "# case id\troute (stage: the default planner)\tsha256 of the masked program \
                      descriptor (see program_identity.rs)\n";

/// The pin file for `planned`, keyed and ordered by (case id, route).
fn render(planned: &BTreeMap<(String, &str), String>) -> String {
    let mut text = HEADER.to_owned();
    for ((id, route), masked) in planned {
        writeln!(text, "{id}\t{route}\t{masked}").unwrap();
    }
    text
}

#[test]
fn emitted_programs_match_their_pins_except_global_identities() {
    let catalog = catalog();
    let mut dumped = String::new();
    let mut planned = BTreeMap::new();
    for (id, sql) in cases() {
        let route = "stage";
        let outcome = observe(&sql, &catalog, SelectOptions::default());
        let line = match &outcome {
            Outcome::Planned(masked, full, text) => format!(
                "planned\t{masked}\t{full}\t{}",
                serde_json::to_string(text).unwrap()
            ),
            Outcome::Rejected(stage, message) => format!("reject\t{stage}\t{message}"),
            Outcome::NotCompiled => "sql".to_owned(),
        };
        writeln!(dumped, "{id}\t{route}\t{line}").unwrap();
        if let Outcome::Planned(masked, _, _) = outcome {
            planned.insert((id.clone(), route), masked);
        }
    }
    assert!(
        planned.len() >= 160,
        "only {} planned programs",
        planned.len()
    );
    for query in 1..=12 {
        let id = format!("q{query}");
        assert!(
            planned.contains_key(&(id.clone(), "stage")),
            "canonical {id} does not plan"
        );
    }
    let generated = render(&planned);
    let mut writes = Vec::new();
    if let Some(path) = cugeo_geometry_cases::switch("SPATIAL_CASES_PROGRAM_DUMP") {
        writes.push(SwitchWrite {
            switch: "SPATIAL_CASES_PROGRAM_DUMP",
            path: path.into(),
            contents: dumped,
        });
    }
    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_PROGRAM_IDENTITY")
        .is_some_and(|value| value == "1")
    {
        writes.push(SwitchWrite {
            switch: "SPATIAL_CASES_WRITE_PROGRAM_IDENTITY",
            path: PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
                .join("tests/program_identity.tsv"),
            contents: generated.clone(),
        });
    }
    cugeo_geometry_cases::write_then_fail(writes);
    let mut mismatches = Vec::new();
    let mut pins: BTreeMap<(&str, &str), &str> = BTreeMap::new();
    for line in PINS.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<&str> = line.split('\t').collect();
        let [id, route, digest] = fields[..] else {
            mismatches.push(format!(
                "malformed row, expected id<TAB>route<TAB>digest: {line:?}"
            ));
            continue;
        };
        if pins.insert((id, route), digest).is_some() {
            mismatches.push(format!("{id} {route}: pinned more than once"));
        }
    }
    for ((id, route), pin) in &pins {
        match planned.get(&((*id).to_owned(), *route)) {
            Some(masked) if masked == pin => {}
            Some(masked) => {
                mismatches.push(format!("{id} {route}: pinned {pin}, emitted {masked}"))
            }
            None => mismatches.push(format!("{id} {route}: pinned but no longer planned")),
        }
    }
    for (id, route) in planned.keys() {
        if !pins.contains_key(&(id.as_str(), *route)) {
            mismatches.push(format!("{id} {route}: planned but not pinned"));
        }
    }
    assert!(
        PINS == generated,
        "program_identity.tsv differs from the generated pins; review the change and \
         regenerate with SPATIAL_CASES_WRITE_PROGRAM_IDENTITY=1 cargo test -p cugeo-geometry-cases \
         --test cases program_identity. {} entries differ{}:\n{}",
        mismatches.len(),
        if mismatches.is_empty() {
            " (row order, header or line ends only)"
        } else {
            ""
        },
        mismatches.join("\n")
    );
}
