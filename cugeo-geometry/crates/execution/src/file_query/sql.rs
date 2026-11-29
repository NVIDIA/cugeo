// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL compilation and timing for the flat file-query facade.

use super::{prepare_bound_query, BoundQuery, FileQueryConfig, FileQueryError, PlannedFileQuery};
use crate::{data::c_abi::CugeoGeometryCudfDigest256, grouped_request::GroupedSourceCatalog};
use cugeo_geometry_sql::{CompileOutcome, CompiledSql, SqlCatalog, SqlLimits};

/// Compile SQL once and prepare it through the bound-query entry point, without
/// opening a native context. `backend_digest` identifies the loaded image.
///
/// # Errors
/// Returns a SQL-stage `FileQueryError` for invalid SQL or missing declarations;
/// otherwise propagates [`prepare_bound_query`] errors for declaration mismatch,
/// lowering, selection, parameter/source binding or program-description failures.
pub fn plan_file_query<C: GroupedSourceCatalog>(
    sql: &str,
    config: &FileQueryConfig,
    sources: &C,
    backend_digest: CugeoGeometryCudfDigest256,
) -> Result<PlannedFileQuery<C::Source>, FileQueryError> {
    plan_timed(sql, config, sources, backend_digest).map(|(_, planned, _)| planned)
}

pub(super) fn plan_timed<C: GroupedSourceCatalog>(
    sql: &str,
    config: &FileQueryConfig,
    sources: &C,
    backend_digest: CugeoGeometryCudfDigest256,
) -> Result<(BoundQuery, PlannedFileQuery<C::Source>, f64), FileQueryError> {
    let start = std::time::Instant::now();
    let request = compile_request(sql, config)?;
    let compile_ms = crate::native_grouped_request::query_profile_ms(start);
    let planned = prepare_bound_query(&request, sources, backend_digest)?;
    Ok((request, planned, compile_ms))
}

pub(crate) fn compile_discovered(
    sql: &str,
    discovery: &crate::native_grouped_request::NativeFileCatalogDiscovery,
    semantics: &cugeo_geometry_plan::SemanticEnvironment,
    configure: impl FnOnce(&mut FileQueryConfig),
    options: &super::BoundQueryOptions,
) -> Result<BoundQuery, FileQueryError> {
    let (catalog, _) = super::install_sql_sources(
        discovery,
        SqlCatalog {
            semantics: semantics.clone(),
            ..SqlCatalog::default()
        },
    )?;
    let mut config = FileQueryConfig::from_bound_options(catalog, options.clone());
    configure(&mut config);
    let start = std::time::Instant::now();
    let request = compile_request(sql, &config)?;
    if crate::native_grouped_request::query_profile_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({
                "cugeo_geometry_cudf_query_profile": 1, "stage": "sql_compile", "purpose": "execution",
                "elapsed_ms": crate::native_grouped_request::query_profile_stage_ms(start),
            })
        );
    }
    Ok(request)
}

fn compile_request(sql: &str, config: &FileQueryConfig) -> Result<BoundQuery, FileQueryError> {
    let compiled = compile(sql, &config.sql_catalog, &config.sql_limits)?;
    Ok(BoundQuery {
        plan: compiled.plan,
        declarations: compiled.declarations,
        semantics: config.sql_catalog.semantics.clone(),
        options: config.bound_options(),
        parameters: config.parameters.clone(),
    })
}

pub(crate) fn compile(
    sql: &str,
    catalog: &SqlCatalog,
    limits: &SqlLimits,
) -> Result<CompiledSql, FileQueryError> {
    #[cfg(test)]
    COMPILE_CALLS.with(|calls| calls.set(calls.get() + 1));
    match cugeo_geometry_sql::compile(sql, catalog, limits) {
        CompileOutcome::Compiled(compiled) => Ok(compiled),
        CompileOutcome::NeedsBindings(diagnostic) | CompileOutcome::Invalid(diagnostic) => {
            Err(FileQueryError::sql(diagnostic))
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static COMPILE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod query_session_live {
    use super::*;
    use crate::{
        file_query::BoundQueryOptions,
        grouped_request::GroupedRequestLimits,
        native_grouped_request::{
            NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
        },
        planning::physical::{capability::CapabilityLimits, ir::PhysicalLimits},
        source::LocalFileCatalog,
    };

    #[test]
    #[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
    fn discovered_sql_preserves_nondefault_options_and_configure_precedence() {
        let library = std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap();
        let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        // SAFETY: the live runner supplies the trusted ABI-compatible image.
        let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
        let mut files = LocalFileCatalog::new();
        files
            .insert_file(
                "trip",
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/device-export/values.parquet"),
            )
            .unwrap();
        let discovery = runtime
            .discover_local_file_catalog(
                crate::file_query::sql_source_assignments(&files).unwrap(),
                GroupedRequestLimits::default(),
            )
            .unwrap();
        let options = BoundQueryOptions {
            physical_limits: PhysicalLimits::try_new(32, 32, 128, 128, 256, 8, 1024).unwrap(),
            capability_limits: CapabilityLimits::try_new(3, 4, 5, 6, 512).unwrap(),
            unique_keys: [("trip".into(), "id".into())].into(),
            ..BoundQueryOptions::default()
        };
        let semantics = cugeo_geometry_plan::SemanticEnvironment::default();
        let request = compile_discovered(
            "SELECT id FROM trip",
            &discovery,
            &semantics,
            |_| {},
            &options,
        )
        .unwrap();
        assert_eq!(request.options.physical_limits, options.physical_limits);
        assert_eq!(request.options.capability_limits, options.capability_limits);
        assert_eq!(request.options.unique_keys, options.unique_keys);
        let overridden = compile_discovered(
            "SELECT id FROM trip",
            &discovery,
            &semantics,
            |config| {
                config.physical_limits = PhysicalLimits::default();
                config.unique_keys.clear();
            },
            &options,
        )
        .unwrap();
        assert_eq!(
            overridden.options.physical_limits,
            PhysicalLimits::default()
        );
        assert_eq!(
            overridden.options.capability_limits,
            options.capability_limits
        );
        assert!(overridden.options.unique_keys.is_empty());
    }
}
