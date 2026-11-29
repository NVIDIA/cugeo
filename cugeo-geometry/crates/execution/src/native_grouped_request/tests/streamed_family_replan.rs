// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Any-family decoding lets a late non-Point row reach replanning rather than
//! fail in the Point decoder. The hook changes only the real execute diagnostic.

use super::*;
use crate::{
    data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL,
    },
    file_query::{FileQueryAdapter, FileQueryConfig},
    planning::physical::select::{ObservedCoverage, ObservedFamily},
    query_cli::write_tsv,
    source::LocalFileCatalog,
};
use std::cell::RefCell;

#[derive(Default)]
struct Probe {
    wording: Option<&'static str>,
    refusals: Vec<(i32, u32)>,
}

thread_local! {
    static PROBE: RefCell<Probe> = RefCell::default();
}

pub(in crate::native_grouped_request) fn discover_families() -> bool {
    PROBE.with(|probe| probe.borrow().wording.is_some())
}

pub(in crate::native_grouped_request) fn record_diagnostic(
    status: i32,
    diagnostic: &mut CugeoGeometryCudfDiagnostic,
) {
    PROBE.with(|probe| {
        let mut probe = probe.borrow_mut();
        let Some(wording) = probe.wording else { return };
        if status != CUGEO_GEOMETRY_CUDF_SUCCESS {
            probe.refusals.push((status, diagnostic.reason));
        }
        if diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL {
            diagnostic.message.fill(0);
            for (target, byte) in diagnostic.message.iter_mut().zip(wording.bytes()) {
                *target = byte as c_char;
            }
        }
    });
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        PROBE.with(|probe| *probe.borrow_mut() = Probe::default());
        std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
        std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS");
        std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_native_later_chunk_refusal_replans_with_reworded_diagnostics() {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-pair-families");
    let derived: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("point-polygon-resident-input.json")).unwrap(),
    )
    .unwrap();
    let resident_keys = derived["resident_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key.as_i64().unwrap())
        .collect::<Vec<_>>();
    assert!(!resident_keys.is_empty());
    // Restricting one input of this pair-local inner join restricts its pinned
    // pair bag by the same keys; projection and renaming preserve multiplicity.
    let sql = format!(
        "SELECT a, b FROM ({}) pairs",
        std::fs::read_to_string(root.join("neq-overlap.sql"))
            .unwrap()
            .replace(
                "FROM building l JOIN building r",
                "FROM left_building l JOIN right_building r"
            )
    );
    let mut expected = std::fs::read_to_string(root.join("point-polygon-neq.tsv"))
        .unwrap()
        .lines()
        .filter(|line| resident_keys.contains(&line.split('\t').nth(1).unwrap().parse().unwrap()))
        .map(|line| line.split('\t').take(2).collect::<Vec<_>>().join("\t"))
        .collect::<Vec<_>>();
    expected.sort();
    assert!(!expected.is_empty());
    for wording in ["the observed geometries need another choice", ""] {
        let _reset = Reset;
        PROBE.with(|probe| {
            *probe.borrow_mut() = Probe {
                wording: Some(wording),
                refusals: Vec::new(),
            }
        });
        std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "1");
        let pool = caller_device_pool::CallerDevicePool::new(2 << 30);
        let mut config =
            NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        config.device_allocator = Some(pool.allocator());
        let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
        // SAFETY: the live runner supplies the exact built public native image.
        let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
        let mut files = LocalFileCatalog::new();
        for (input, file) in [
            ("left_building", "point-polygon.parquet"),
            ("right_building", "point-polygon-resident.parquet"),
        ] {
            files.insert_file(input, root.join(file)).unwrap();
        }
        let discovery = runtime
            .discover_local_file_catalog(
                crate::file_query::sql_source_assignments(&files).unwrap(),
                GroupedRequestLimits::default(),
            )
            .unwrap();
        let mut config = FileQueryConfig::new(
            crate::file_query::install_sql_sources(&discovery, SqlCatalog::default())
                .unwrap()
                .0,
        );
        // Partial observations speculate beyond the observed rows: the first
        // Point is followed by a Polygon in this undeclared source.
        for (input, mask) in [
            ("left_building", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
            ("right_building", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ] {
            config.observed_families.insert(
                (input.into(), "b_boundary".into()),
                ObservedFamily {
                    axes_mask: 0,
                    mask,
                    coverage: ObservedCoverage::Partial,
                    refuted: false,
                },
            );
        }
        let mut adapter = FileQueryAdapter::new(runtime, config);
        let result = adapter.execute(&sql, discovery.bound_catalog()).unwrap();
        drop(adapter);
        assert_eq!(
            pool.live(),
            (0, 0),
            "all attempts release their context allocations"
        );
        let refusals = PROBE.with(|probe| probe.borrow().refusals.clone());
        assert!(
            !refusals.is_empty(),
            "the real streamed stage must refuse a later chunk"
        );
        assert!(
            refusals.iter().all(|pair| *pair
                == (
                    CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL
                )),
            "{refusals:?}"
        );
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let mut actual = String::from_utf8(tsv)
            .unwrap()
            .lines()
            .skip(1)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        actual.sort();
        assert_eq!(actual, expected, "{wording:?}");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn resident_recovery_preserves_complete_postgis_point_pair_rows() {
    let _reset = Reset;
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION");
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS");
    std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "3");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/streamed-edges");
    let sql =
        std::fs::read_to_string(root.join("zone-point-rows-point-pairs-contains.sql")).unwrap();
    let expected =
        std::fs::read_to_string(root.join("zone-point-rows-point-pairs-contains.tsv")).unwrap();
    assert!(!expected.is_empty());
    let pool = caller_device_pool::CallerDevicePool::new(2 << 30);
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.device_allocator = Some(pool.allocator());
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    // SAFETY: the live runner supplies the exact built public native image.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
    let mut files = LocalFileCatalog::new();
    for input in ["trip", "trip2"] {
        files
            .insert_file(input, root.join("trip-declared-point.parquet"))
            .unwrap();
    }
    let discovery = runtime
        .discover_local_file_catalog(
            crate::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    let mut config = FileQueryConfig::new(
        crate::file_query::install_sql_sources(&discovery, SqlCatalog::default())
            .unwrap()
            .0,
    );
    config.geometry_hints = discovery.geometry_hints().clone();
    config.observed_families = discovery.observed_families().clone();
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let mut before = super::super::resident_exhaustion::injected_exhaustions();
    for forced in [false, true, false] {
        if forced {
            std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", "execution");
        } else {
            std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION");
        }
        let result = adapter.execute(&sql, discovery.bound_catalog()).unwrap();
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        assert_eq!(
            String::from_utf8(tsv)
                .unwrap()
                .lines()
                .skip(1)
                .collect::<Vec<_>>(),
            expected.lines().collect::<Vec<_>>(),
            "complete PostGIS rows, forced recovery: {forced}",
        );
        let after = super::super::resident_exhaustion::injected_exhaustions();
        if forced {
            assert!(
                after > before,
                "the resident execution must actually exhaust"
            );
        } else {
            assert_eq!(after, before, "an unforced execution must not exhaust");
        }
        before = after;
    }
    drop(adapter);
    assert_eq!(
        pool.live(),
        (0, 0),
        "all attempts release their context allocations"
    );
}
