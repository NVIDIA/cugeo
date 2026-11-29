// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Warm timing driver for the default stage route, where a KNN TopK runs
//! KNN_JOIN's group bound, against the forced-generic route over
//! caller-named Parquet files.
//!
//! Running one query in several execution modes, alternating the modes
//! within each repetition after warm-up rounds, and announcing every run on
//! stderr (`knn-timing-begin` / `knn-timing-end` with wall time, row count
//! and a SHA-256 of the result TSV) so the native profile lines between the
//! two markers belong to that run. Modes:
//! - `fused`: the default stage route, whose KNN_JOIN carries the demand
//!   terms the group bound reads;
//! - `unfused`: the same with fusion disabled (forced generic).
//!
//! With `KNN_TIMING_SF1_ORACLE` set, the canonical SF1 Q12 uses the
//! checks in `support/spatialbench_q12_result.rs`.
//!
//! Environment: `KNN_TIMING_SQL` (query file), `KNN_TIMING_TABLES`
//! (`relation=path,...`), `KNN_TIMING_MODES` (default `fused,unfused`),
//! `KNN_TIMING_WARMUP` (rounds, default 1), `KNN_TIMING_REPS` (default 5).
//! A failing run is announced with its error and the rest continue.

use crate::spatialbench_q12_result as q12_result;

use cugeo_geometry_execution::{
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{
        execute_local_file_query_configured, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q12/sf1-expected.tsv");

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

fn count(name: &str, default: usize) -> usize {
    var(name).map_or(default, |value| {
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} is a count"))
    })
}

fn request() -> LocalFileQueryRequest {
    let sql_path = PathBuf::from(var("KNN_TIMING_SQL").expect("KNN_TIMING_SQL"));
    let mut file_catalog = LocalFileCatalog::new();
    for entry in var("KNN_TIMING_TABLES")
        .expect("KNN_TIMING_TABLES")
        .split(',')
    {
        let (relation, path) = entry.split_once('=').expect("relation=path");
        file_catalog.insert_file(relation, path).unwrap();
    }
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn execute(
    mode: &str,
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
) -> Result<GroupedHostResult, String> {
    let stage_route = |fusion: Fusion| {
        execute_local_file_query_configured(request, bootstrap, &[], |config| {
            config.select = SelectOptions::stage_route(fusion);
        })
    };
    match mode {
        "fused" => stage_route(Fusion::Enabled),
        "unfused" => stage_route(Fusion::Disabled),
        other => panic!("unknown mode {other}"),
    }
    .map_err(|error| error.to_string().replace('\n', " "))
}

#[test]
#[ignore = "live timing: needs CUGEO_GEOMETRY_CUDF_LIBRARY and KNN_TIMING_SQL / KNN_TIMING_TABLES"]
fn knn_top_k_timing() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let request = request();
    let modes = var("KNN_TIMING_MODES").unwrap_or_else(|| "fused,unfused".to_owned());
    let modes = modes.split(',').collect::<Vec<_>>();
    let warmup = count("KNN_TIMING_WARMUP", 1);
    let reps = count("KNN_TIMING_REPS", 5);
    let oracle = var("KNN_TIMING_SF1_ORACLE").is_some();
    let mut digests = BTreeMap::<&str, Vec<String>>::new();
    for round in 0..warmup + reps {
        let phase = if round < warmup { "warmup" } else { "warm" };
        for &mode in &modes {
            eprintln!("knn-timing-begin {mode} {phase} {round}");
            let start = Instant::now();
            let result = execute(mode, &request, &bootstrap);
            let wall_ms = start.elapsed().as_secs_f64() * 1e3;
            match result {
                Ok(result) => {
                    if oracle {
                        q12_result::assert_sf1(&result, EXPECTED_TSV);
                    }
                    let mut tsv = Vec::new();
                    write_tsv(&result, &mut tsv).unwrap();
                    let rows = tsv.iter().filter(|&&byte| byte == b'\n').count() - 1;
                    let digest = format!("{:x}", Sha256::digest(&tsv));
                    eprintln!(
                        "knn-timing-end {mode} {phase} {round} wall_ms={wall_ms:.3} rows={rows} sha256={digest}"
                    );
                    if let Some(dir) = var("KNN_TIMING_RESULTS") {
                        let path = PathBuf::from(dir).join(format!("{mode}.tsv"));
                        if !path.exists() {
                            fs::write(path, &tsv).unwrap();
                        }
                    }
                    digests.entry(mode).or_default().push(digest);
                }
                Err(error) => {
                    eprintln!(
                        "knn-timing-end {mode} {phase} {round} wall_ms={wall_ms:.3} error={error}"
                    );
                    digests
                        .entry(mode)
                        .or_default()
                        .push(format!("error: {error}"));
                }
            }
        }
    }
    let mut distinct = digests.values().flatten().collect::<Vec<_>>();
    distinct.sort_unstable();
    distinct.dedup();
    eprintln!(
        "knn-timing-compare modes_agree={} distinct={distinct:?}",
        distinct.len() == 1
    );
}
