// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of chunk cursors, execution-input topology, streamed scan budgets, region-input partitioning and the shared context envelope.

use super::*;

#[test]
fn terminal_results_preserve_only_their_source_read_domain() {
    use crate::data::c_abi::*;
    let reads = BTreeMap::from([(
        7,
        ProgramRead {
            input_id: b"source".to_vec(),
            fields: BTreeMap::new(),
        },
    )]);
    let mut records = [
        CugeoGeometryCudfSemanticRecord::new(),
        CugeoGeometryCudfSemanticRecord::new(),
    ];
    records[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    records[0].arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN;
    records[1].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    records[1].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    records[1].arguments[0] = 7;
    let mut result = CugeoGeometryCudfProgramOperation {
        operation_kind: CUGEO_GEOMETRY_CUDF_OP_RESULT,
        subject_id: 7,
        input0: u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION),
        semantic_count: 2,
        ..CugeoGeometryCudfProgramOperation::new()
    };
    let source = |operation, records: &[CugeoGeometryCudfSemanticRecord]| {
        result_source_read(&[operation], records, &reads).unwrap()
    };
    assert_eq!(source(result, &records), Some(7));
    result.subject_id = 9;
    assert_eq!(
        source(result, &records),
        None,
        "a computed relation has a fresh domain"
    );
    result.input0 = u64::from(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE);
    assert_eq!(
        source(result, &records),
        Some(7),
        "evaluated rows preserve their Read domain"
    );
    records[1].arguments[0] = 9;
    assert_eq!(source(result, &records), None);
    records[0].arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE;
    records[1].arguments[0] = 7;
    assert_eq!(source(result, &records), None);
    assert!(result_source_read(&[], &records, &reads).is_err());
    assert!(result_source_read(&[result, result], &records, &reads).is_err());
    result.semantic_offset = u64::MAX;
    assert!(result_source_read(&[result], &records, &reads).is_err());
    result.semantic_offset = 0;
    result.semantic_count = 3;
    assert!(result_source_read(&[result], &records, &reads).is_err());
    result.semantic_count = 1;
    records[0].arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN;
    assert!(result_source_read(&[result], &records, &reads).is_err());
    result.semantic_count = 3;
    let duplicated = [records[0], records[1], records[1]];
    assert!(result_source_read(&[result], &duplicated, &reads).is_err());
    records[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    result.semantic_count = 2;
    assert!(result_source_read(&[result], &records, &reads).is_err());
}

unsafe extern "C" fn source_table_info(
    table: *mut CugeoGeometryCudfTable,
    info: *mut CugeoGeometryCudfTableInfo,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    // SAFETY: this seam receives a live test-owned response as its opaque table.
    unsafe {
        let response = &*table.cast::<TableMetadataResponse>();
        *info = response.info;
        (*diagnostic).status = response.status;
        (*diagnostic).status
    }
}

struct TableMetadataResponse {
    info: CugeoGeometryCudfTableInfo,
    status: i32,
}

#[test]
fn result_domains_match_read_identity_and_propagate_metadata_failures() {
    let mut first = table_info();
    first.row_domain_version = CugeoGeometryCudfIdentity::new(11, 12);
    first.row_domain_owner = CugeoGeometryCudfIdentity::new(13, 14);
    let mut second = table_info();
    second.row_domain_version = CugeoGeometryCudfIdentity::new(21, 22);
    second.row_domain_owner = CugeoGeometryCudfIdentity::new(23, 24);
    let mut first_response = TableMetadataResponse {
        info: first,
        status: CUGEO_GEOMETRY_CUDF_SUCCESS,
    };
    let mut second_response = TableMetadataResponse {
        info: second,
        status: CUGEO_GEOMETRY_CUDF_SUCCESS,
    };
    let first_ptr =
        (&mut first_response as *mut TableMetadataResponse).cast::<CugeoGeometryCudfTable>();
    let second_ptr =
        (&mut second_response as *mut TableMetadataResponse).cast::<CugeoGeometryCudfTable>();
    let fresh = || panic!("a preserved Read must use authoritative table metadata");
    let tables = [(first_ptr, [1, 4].as_slice()), (second_ptr, [7].as_slice())];
    let expected = (second.row_domain_version, second.row_domain_owner);
    assert_eq!(
        result_row_domain(Some(7), tables, source_table_info, fresh).unwrap(),
        expected
    );
    assert_eq!(
        result_row_domain(Some(7), tables.into_iter().rev(), source_table_info, fresh).unwrap(),
        expected
    );
    for read in [1, 4] {
        assert_eq!(
            result_row_domain(Some(read), tables, source_table_info, fresh).unwrap(),
            (first.row_domain_version, first.row_domain_owner)
        );
    }
    let mut next = 0;
    let generated = result_row_domain(None, tables, source_table_info, || {
        next += 1;
        Ok(CugeoGeometryCudfIdentity::new(99, next))
    })
    .unwrap();
    assert_eq!(
        generated,
        (
            CugeoGeometryCudfIdentity::new(99, 1),
            CugeoGeometryCudfIdentity::new(99, 2)
        )
    );
    let missing = result_row_domain(Some(8), tables, source_table_info, fresh).unwrap_err();
    assert_eq!(
        (missing.operation(), missing.status()),
        ("cugeo_geometry_cudf_execute", None)
    );
    let ambiguous = [(first_ptr, [7].as_slice()), (second_ptr, [7].as_slice())];
    let error = result_row_domain(Some(7), ambiguous, source_table_info, fresh).unwrap_err();
    assert_eq!(
        (error.operation(), error.status()),
        ("cugeo_geometry_cudf_execute", None)
    );
    let repeated = [(second_ptr, [7, 7].as_slice())];
    assert!(result_row_domain(Some(7), repeated, source_table_info, fresh).is_err());
    second_response.status = crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
    let error = result_row_domain(Some(7), tables, source_table_info, fresh).unwrap_err();
    assert_eq!(
        (error.operation(), error.status()),
        (
            "cugeo_geometry_cudf_table_get_info",
            Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH)
        )
    );
    second_response.status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    second_response.info.row_domain_owner = CugeoGeometryCudfIdentity::new(0, 0);
    let error = result_row_domain(Some(7), tables, source_table_info, fresh).unwrap_err();
    assert_eq!(
        (error.operation(), error.status()),
        ("cugeo_geometry_cudf_table_get_info", None)
    );
}

#[test]
fn chunk_cursor_starts_after_the_descriptor_chunk_and_rewinds_to_chunk_zero() {
    let chunk = |first_row, row_count| crate::file_query::ScanChunk {
        first_row,
        row_count,
    };
    let chunks = [chunk(0, 17), chunk(17, 13), chunk(30, 18)];
    let mut cursor = ChunkCursor::new(&chunks);
    let drain = |cursor: &mut ChunkCursor<'_>| {
        let mut seen = Vec::new();
        while let Some(next) = cursor.peek() {
            seen.push(next.first_row);
            cursor.advance();
        }
        seen
    };
    assert_eq!(drain(&mut cursor), [17, 30]);
    assert_eq!(cursor.peek(), None);
    cursor.rewind();
    assert_eq!(drain(&mut cursor), [0, 17, 30]);
    cursor.rewind();
    cursor.advance();
    cursor.rewind();
    assert_eq!(drain(&mut cursor), [0, 17, 30]);
}

#[test]
fn execution_inputs_match_the_verified_read_topology_of_any_input_count() {
    let reads = |reads: &[(u64, &[u8])]| {
        reads
            .iter()
            .map(|(read, input)| {
                (
                    *read,
                    ProgramRead {
                        input_id: input.to_vec(),
                        fields: BTreeMap::new(),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let one = reads(&[(1, b"trip")]);
    assert!(verify_execution_input_topology(&one, &[(1, b"trip")]).is_ok());
    assert!(verify_execution_input_topology(&one, &[]).is_err());
    assert!(verify_execution_input_topology(&one, &[(1, b"other")]).is_err());
    assert!(verify_execution_input_topology(&one, &[(2, b"trip")]).is_err());

    let two = reads(&[(1, b"trip"), (2, b"zone")]);
    assert!(verify_execution_input_topology(&two, &[(2, b"zone"), (1, b"trip")]).is_ok());
    assert!(verify_execution_input_topology(&two, &[(1, b"trip"), (1, b"trip")]).is_err());
    assert!(verify_execution_input_topology(&two, &[(1, b"zone"), (2, b"trip")]).is_err());

    // Two Reads of one source are two inputs of that source.
    let repeated = reads(&[(1, b"trip"), (4, b"trip")]);
    assert!(verify_execution_input_topology(&repeated, &[(4, b"trip"), (1, b"trip")]).is_ok());
    assert!(verify_execution_input_topology(&repeated, &[(1, b"trip")]).is_err());
    assert!(verify_execution_input_topology(&repeated, &[(1, b"trip"), (1, b"trip")]).is_err());
    assert!(verify_execution_input_topology(&repeated, &[(1, b"trip"), (4, b"zone")]).is_err());

    let three = reads(&[(1, b"a"), (2, b"b"), (3, b"c")]);
    assert!(verify_execution_input_topology(&three, &[(3, b"c"), (1, b"a"), (2, b"b")]).is_ok());
    assert!(verify_execution_input_topology(&three, &[(1, b"a"), (2, b"b")]).is_err());
    assert!(verify_execution_input_topology(&three, &[(1, b"a"), (2, b"b"), (2, b"b")]).is_err());
    assert!(verify_execution_input_topology(&three, &[(1, b"a"), (2, b"b"), (4, b"d")]).is_err());
    assert!(
        verify_execution_input_topology(&three, &[(1, b"a"), (2, b"b"), (3, b"c"), (4, b"d")])
            .is_err()
    );

    assert!(verify_execution_input_topology(&BTreeMap::new(), &[]).is_ok());
    assert!(verify_execution_input_topology(&BTreeMap::new(), &[(1, b"trip")]).is_err());
}

#[test]
fn streamed_scan_budget_uses_the_envelope_left_by_resident_inputs() {
    const GIB: u64 = 1 << 30;
    let budget = scan_budget(
        None,
        4 * GIB,
        3 * GIB + GIB / 2,
        CUGEO_GEOMETRY_CUDF_MAX_ROWS,
    )
    .unwrap();
    assert_eq!(budget.maximum_chunk_bytes, GIB / 2);
    assert_eq!(budget.maximum_chunk_rows, CUGEO_GEOMETRY_CUDF_MAX_ROWS);
    // A roomy envelope caps a Parquet chunk so its binary columns stay below
    // the Int64-offset switch and its decode temporaries stay bounded.
    let budget = scan_budget(None, 64 * GIB, GIB, CUGEO_GEOMETRY_CUDF_MAX_ROWS).unwrap();
    assert_eq!(budget.maximum_chunk_bytes, 63 * GIB);
    assert_eq!(
        within_parquet_chunk_ceiling(budget).maximum_chunk_bytes,
        STREAMED_CHUNK_BYTES_CEILING
    );
    assert!(scan_budget(None, GIB, GIB, CUGEO_GEOMETRY_CUDF_MAX_ROWS).is_err());
    assert!(scan_budget(None, GIB, 2 * GIB, CUGEO_GEOMETRY_CUDF_MAX_ROWS).is_err());
    // Chunks never exceed a smaller per-table context envelope.
    let budget = scan_budget(None, 4 * GIB, 0, 1_000).unwrap();
    assert_eq!(budget.maximum_chunk_rows, 1_000);
    assert!(scan_budget(None, 4 * GIB, 0, 0).is_err());
}

#[test]
fn streamed_scan_chunks_take_a_share_of_the_device_memory_limit() {
    const GIB: u64 = 1 << 30;
    let roomy = scan_budget(None, 64 * GIB, 0, CUGEO_GEOMETRY_CUDF_MAX_ROWS).unwrap();
    assert_eq!(within_device_memory_limit(roomy, 0), roomy);
    assert_eq!(
        within_device_memory_limit(roomy, GIB).maximum_chunk_bytes,
        GIB / LIMITED_CHUNK_SHARE
    );
    let limited = within_device_memory_limit(roomy, 8 * GIB);
    assert_eq!(limited.maximum_chunk_bytes, 2 * GIB);
    assert_eq!(
        within_parquet_chunk_ceiling(limited).maximum_chunk_bytes,
        STREAMED_CHUNK_BYTES_CEILING
    );
    // A registered range takes the limit's share, above the Parquet ceiling;
    // the device memory available does not widen it.
    assert_eq!(registered_range_budget(limited, 8 * GIB, 48 * GIB), limited);
    // The row override has no byte bound to narrow.
    let rows = scan_budget(
        Some(OsStr::new("65536")),
        0,
        0,
        CUGEO_GEOMETRY_CUDF_MAX_ROWS,
    )
    .unwrap();
    assert_eq!(within_device_memory_limit(rows, GIB), rows);
    assert_eq!(within_parquet_chunk_ceiling(rows), rows);
    assert_eq!(registered_range_budget(rows, 0, 48 * GIB), rows);
}

/// Without a device memory limit, a registered range takes the same share of
/// the device memory available, not the input envelope left by resident
/// inputs, and keeps a byte bound however little is available.
#[test]
fn a_scan_reads_ahead_only_when_its_share_holds_two_chunks_of_the_picked_size() {
    const GIB: u64 = 1 << 30;
    let share = |bytes| StreamedScanBudget {
        maximum_chunk_bytes: bytes,
        maximum_chunk_rows: CUGEO_GEOMETRY_CUDF_MAX_ROWS,
    };
    // A roomy envelope: the Parquet ceiling picks the chunk, and two fit.
    let roomy = scan_budget(None, 64 * GIB, 0, CUGEO_GEOMETRY_CUDF_MAX_ROWS).unwrap();
    assert!(reads_ahead(roomy, within_parquet_chunk_ceiling(roomy)));
    assert!(reads_ahead(
        share(2 * GIB),
        within_parquet_chunk_ceiling(share(2 * GIB))
    ));
    // An envelope the chunk fills, or one it fills more than half of, scans
    // serially with the chunk its sizing picks.
    let tight = share(2 * GIB - 1);
    assert_eq!(
        within_parquet_chunk_ceiling(tight).maximum_chunk_bytes,
        STREAMED_CHUNK_BYTES_CEILING
    );
    assert!(!reads_ahead(tight, within_parquet_chunk_ceiling(tight)));
    assert!(!reads_ahead(
        share(GIB / 2),
        within_parquet_chunk_ceiling(share(GIB / 2))
    ));
    // Under a device memory limit the share is the limit's chunk share, which
    // the chunk fills below 8 GiB.
    for (limit, ahead) in [(GIB, false), (7 * GIB, false), (8 * GIB, true)] {
        let limited = within_device_memory_limit(roomy, limit);
        assert_eq!(
            reads_ahead(limited, within_parquet_chunk_ceiling(limited)),
            ahead,
            "{limit}"
        );
    }
    // A registered range under a limit takes the whole share.
    let limited = within_device_memory_limit(roomy, 8 * GIB);
    assert!(!reads_ahead(
        limited,
        registered_range_budget(limited, 8 * GIB, 0)
    ));
    // A chunk without a byte bound has no size to fit twice.
    assert!(!reads_ahead(roomy, share(0)));
    assert!(!reads_ahead(share(u64::MAX), share(u64::MAX / 2 + 1)));
}

#[test]
fn a_registered_range_without_a_limit_takes_the_share_of_the_available_memory() {
    const GIB: u64 = 1 << 30;
    let envelope = scan_budget(None, 64 * GIB, GIB, CUGEO_GEOMETRY_CUDF_MAX_ROWS).unwrap();
    assert_eq!(envelope.maximum_chunk_bytes, 63 * GIB);
    assert_eq!(
        registered_range_budget(envelope, 0, 40 * GIB),
        StreamedScanBudget {
            maximum_chunk_bytes: 40 * GIB / LIMITED_CHUNK_SHARE,
            maximum_chunk_rows: CUGEO_GEOMETRY_CUDF_MAX_ROWS,
        }
    );
    // A smaller envelope still bounds it.
    let small = scan_budget(None, 4 * GIB, 0, CUGEO_GEOMETRY_CUDF_MAX_ROWS).unwrap();
    assert_eq!(registered_range_budget(small, 0, 40 * GIB), small);
    assert_eq!(
        registered_range_budget(envelope, 0, 0).maximum_chunk_bytes,
        1
    );
}

#[test]
fn streamed_scan_row_override_is_a_positive_row_bound() {
    let budget = scan_budget(
        Some(OsStr::new("65536")),
        0,
        u64::MAX,
        CUGEO_GEOMETRY_CUDF_MAX_ROWS,
    )
    .unwrap();
    assert_eq!(
        budget,
        StreamedScanBudget {
            maximum_chunk_bytes: 0,
            maximum_chunk_rows: 65_536,
        }
    );
    let budget = scan_budget(Some(OsStr::new("65536")), 0, 0, 1_000).unwrap();
    assert_eq!(budget.maximum_chunk_rows, 1_000);
    for invalid in ["0", "-1", "", "64k", "18446744073709551616"] {
        assert!(scan_budget(
            Some(OsStr::new(invalid)),
            1 << 30,
            0,
            CUGEO_GEOMETRY_CUDF_MAX_ROWS
        )
        .is_err());
    }
}

/// The fit decision compares a region input's WKB and decoded bytes with
/// the memory left beside the Point chunk; no fixed size decides it.
#[test]
fn a_region_input_is_partitioned_only_when_it_does_not_fit() {
    use super::region_partitions::{partition_budget, PARTITION_SHARE, REGION_RESIDENT_FACTOR};
    use crate::file_query::PartitionRequest::IfNeeded;
    const GIB: u64 = 1 << 30;
    // SF10 zone (~2 GiB of WKB) uncapped on a roomy device: resident.
    assert_eq!(partition_budget(2 * GIB, 70 * GIB, GIB, IfNeeded), None);
    // Exactly fitting twice its bytes is resident; one byte less is not.
    assert_eq!(partition_budget(GIB, 3 * GIB, GIB, IfNeeded), None);
    let share = PARTITION_SHARE * REGION_RESIDENT_FACTOR;
    assert_eq!(
        partition_budget(GIB, 3 * GIB - 1, GIB, IfNeeded),
        Some((2 * GIB - 1) / share)
    );
    // Under a 2 GiB cap the Point chunk takes a quarter of it.
    assert_eq!(
        partition_budget(2 * GIB, 2 * GIB, GIB / 2, IfNeeded),
        Some((GIB + GIB / 2) / share)
    );
    // No room at all still plans (the smallest partitions the scan allows).
    assert_eq!(partition_budget(GIB, GIB / 2, GIB, IfNeeded), Some(1));
    assert_eq!(partition_budget(0, 0, 0, IfNeeded), None);
}

/// The bytes a region input lacks to be read whole are what the fit
/// decision compares: reclaiming exactly them reads it whole, one byte less
/// partitions it.
#[test]
fn the_resident_shortfall_is_what_the_fit_decision_lacks() {
    use super::region_partitions::{partition_budget, resident_shortfall};
    use crate::file_query::PartitionRequest::IfNeeded;
    const GIB: u64 = 1 << 30;
    for (estimated, available, point) in [
        (GIB, 3 * GIB, GIB),
        (GIB, 3 * GIB - 1, GIB),
        (2 * GIB, 2 * GIB, GIB / 2),
        (GIB, GIB / 2, GIB),
        (GIB, 0, 0),
        (0, 0, 0),
        (11 * GIB, 13 * GIB, GIB),
    ] {
        let shortfall = resident_shortfall(estimated, available, point);
        assert_eq!(
            shortfall == 0,
            partition_budget(estimated, available, point, IfNeeded).is_none(),
            "{estimated} {available} {point}"
        );
        assert_eq!(
            partition_budget(estimated, available + shortfall, point, IfNeeded),
            None
        );
        if shortfall != 0 {
            assert!(
                partition_budget(estimated, available + shortfall - 1, point, IfNeeded).is_some()
            );
        }
    }
}

/// A region input the cugeo-geometry-cuda child decodes is sized without the
/// reclaimable bytes `available_bytes` counts. When it fits only with them,
/// exactly its shortfall is reclaimed first and it is read whole if that much
/// was released; otherwise nothing is reclaimed and it is partitioned.
#[test]
fn a_child_decoded_input_reclaims_its_shortfall_before_it_is_read_whole() {
    use super::region_partitions::{child_input_available, partition_budget};
    use crate::file_query::PartitionRequest::{AfterExhaustion, IfNeeded};
    use std::cell::Cell;
    const GIB: u64 = 1 << 30;
    // 1 GiB of WKB is resident in 2 GiB beside a 1 GiB Point chunk: 3 GiB.
    // 4 GiB available, of which 2 GiB is reclaimable, leaves 2 GiB firm.
    let (estimated, available, reclaimable, point) = (GIB, 4 * GIB, 2 * GIB, GIB);
    let asked = Cell::new(None);
    let sized = |request, released: u64| {
        asked.set(None);
        child_input_available(estimated, available, reclaimable, point, request, |bytes| {
            asked.set(Some(bytes));
            released
        })
    };

    let whole = sized(IfNeeded, GIB);
    assert_eq!(asked.get(), Some(GIB), "the shortfall, no more");
    assert_eq!(whole, 3 * GIB);
    assert_eq!(partition_budget(estimated, whole, point, IfNeeded), None);

    let short = sized(IfNeeded, GIB - 1);
    assert_eq!(asked.get(), Some(GIB));
    assert!(partition_budget(estimated, short, point, IfNeeded).is_some());

    assert_eq!(sized(AfterExhaustion { halvings: 0 }, GIB), 2 * GIB);
    assert_eq!(
        asked.get(),
        None,
        "an exhausted attempt reclaims nothing here"
    );

    // 2.5 GiB available, of which 0.25 GiB is reclaimable: 0.75 GiB short.
    let beyond = child_input_available(
        estimated,
        2 * GIB + GIB / 2,
        GIB / 4,
        point,
        IfNeeded,
        |_| panic!("reclaimable bytes that cannot cover the shortfall are not reclaimed"),
    );
    assert_eq!(beyond, 2 * GIB + GIB / 4);
    assert!(partition_budget(estimated, beyond, point, IfNeeded).is_some());

    let roomy = child_input_available(estimated, 8 * GIB, reclaimable, point, IfNeeded, |_| {
        panic!("an input that fits without the reclaimable bytes reclaims nothing")
    });
    assert_eq!(roomy, 6 * GIB);
}

/// After an exhaustion every request partitions: at most half the input
/// and the memory's share, halved per retry down to the floor.
#[test]
fn an_exhausted_region_input_is_partitioned_smaller_per_retry() {
    use super::region_partitions::{
        partition_budget, PARTITION_BYTES_FLOOR, PARTITION_SHARE, REGION_RESIDENT_FACTOR,
    };
    use crate::file_query::PartitionRequest::AfterExhaustion;
    const GIB: u64 = 1 << 30;
    let share = PARTITION_SHARE * REGION_RESIDENT_FACTOR;
    // Measured as fitting: half the input.
    assert_eq!(
        partition_budget(2 * GIB, 70 * GIB, GIB, AfterExhaustion { halvings: 0 }),
        Some(GIB)
    );
    // Little room: the memory's share, then halved.
    let first = (3 * GIB) / share;
    for halvings in 0..4 {
        assert_eq!(
            partition_budget(2 * GIB, 4 * GIB, GIB, AfterExhaustion { halvings }),
            Some(first >> halvings)
        );
    }
    // Halvings stop at the floor; a small input still gets its first retry.
    assert_eq!(
        partition_budget(
            4 * PARTITION_BYTES_FLOOR,
            70 * GIB,
            0,
            AfterExhaustion { halvings: 1 }
        ),
        Some(PARTITION_BYTES_FLOOR)
    );
    assert_eq!(
        partition_budget(
            4 * PARTITION_BYTES_FLOOR,
            70 * GIB,
            0,
            AfterExhaustion { halvings: 2 }
        ),
        None
    );
    assert_eq!(
        partition_budget(4096, 70 * GIB, 0, AfterExhaustion { halvings: 0 }),
        Some(2048)
    );
    assert_eq!(
        partition_budget(4096, 70 * GIB, 0, AfterExhaustion { halvings: 1 }),
        None
    );
    assert_eq!(
        partition_budget(GIB, 70 * GIB, 0, AfterExhaustion { halvings: 64 }),
        None
    );
}

#[test]
fn shared_context_envelope_must_match_every_resource_budget() {
    let resources = NativeGroupedResources::phase4_development();
    let limits = GroupedRequestLimits::default();
    let digest = CugeoGeometryCudfDigest256 { bytes: [9; 32] };
    let mut info = context_info();
    info.complete_backend_digest = digest;
    info.process_id = u64::from(std::process::id());
    info.maximum_rows = limits.maximum_rows_per_input;
    info.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE;
    info.device_ordinal = resources.device_ordinal;
    info.input_device_bytes = resources.input_device_bytes;
    info.spatial_device_bytes = resources.spatial_device_bytes;
    info.relational_device_bytes = resources.relational_device_bytes;
    info.export_device_bytes = resources.export_device_bytes;
    info.composite_device_bytes = resources.composite_device_bytes;
    info.pinned_host_bytes = resources.pinned_host_bytes;
    assert!(context_envelope_matches(&info, &resources, limits, digest));

    // A runtime sharing the same image but configured with any different
    // budget, device, row limit or backend must reject the context.
    let variants: [fn(&mut NativeGroupedResources); 7] = [
        |r| r.device_ordinal += 1,
        |r| r.input_device_bytes += 1,
        |r| r.spatial_device_bytes += 1,
        |r| r.relational_device_bytes += 1,
        |r| r.export_device_bytes += 1,
        |r| r.composite_device_bytes += 1,
        |r| r.pinned_host_bytes += 1,
    ];
    for change in variants {
        let mut other = resources;
        change(&mut other);
        assert!(!context_envelope_matches(&info, &other, limits, digest));
    }
    let mut other_limits = limits;
    other_limits.maximum_rows_per_input -= 1;
    assert!(!context_envelope_matches(
        &info,
        &resources,
        other_limits,
        digest
    ));
    assert!(!context_envelope_matches(
        &info,
        &resources,
        limits,
        CugeoGeometryCudfDigest256 { bytes: [8; 32] }
    ));
    let mut foreign = info;
    foreign.process_id = foreign.process_id.wrapping_add(1);
    assert!(!context_envelope_matches(
        &foreign, &resources, limits, digest
    ));
}
