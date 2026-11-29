// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whether a partitionable input fits resident in the device memory
//! the context has left, and the row-range partitions it is read in when
//! it does not.

use super::parquet_scan::ScanPlan;
use super::registered_scan::RangeSource;
use super::*;
use crate::file_query::{PartitionRequest, ScanChunk};

/// Test-only override partitioning every partitionable input into ranges of
/// at most this many rows, whether or not it fits, so small data exercises
/// the partitioned execution.
const PARTITION_ROWS_OVERRIDE: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";

/// A region input is resident twice over while it loads: its WKB bytes and
/// the regions decoded from them (decoded regions take about as many bytes
/// as their WKB).
pub(super) const REGION_RESIDENT_FACTOR: u64 = 2;

/// A partition takes at most this share of the memory left beside the
/// Point chunk: the rest holds its region index, the join pages and the
/// aggregate state while it is read.
pub(super) const PARTITION_SHARE: u64 = 2;

/// After an exhaustion, partitions are halved down to this many estimated
/// bytes; below it the input is not the memory the execution lacks.
pub(super) const PARTITION_BYTES_FLOOR: u64 = 16 << 20;

/// The scan-plan byte budget of one partition of an input whose projected
/// bytes are `estimated_bytes`: `available_bytes` is the device memory the
/// context has left and `point_chunk_bytes` what the streamed input's chunk
/// will take of it. For [`PartitionRequest::IfNeeded`], `None` when the
/// input fits resident. After an exhaustion, at most half the input, halved
/// `halvings` times; `None` when a halving would go below
/// [`PARTITION_BYTES_FLOOR`].
pub(super) fn partition_budget(
    estimated_bytes: u64,
    available_bytes: u64,
    point_chunk_bytes: u64,
    request: PartitionRequest,
) -> Option<u64> {
    let room = available_bytes.saturating_sub(point_chunk_bytes);
    let share = (room / (PARTITION_SHARE * REGION_RESIDENT_FACTOR)).max(1);
    match request {
        PartitionRequest::IfNeeded => {
            let resident = estimated_bytes.saturating_mul(REGION_RESIDENT_FACTOR);
            (resident > room).then_some(share)
        }
        PartitionRequest::AfterExhaustion { halvings } => {
            let first = share.min(estimated_bytes / 2).max(1);
            let budget = first.checked_shr(halvings).unwrap_or(0);
            (halvings == 0 || budget >= PARTITION_BYTES_FLOOR).then_some(budget.max(1))
        }
    }
}

/// The bytes `available_bytes` lacks for an input whose projected bytes are
/// `estimated_bytes` to be read resident beside the Point chunk's
/// `point_chunk_bytes`: 0 exactly when [`partition_budget`] reads it whole
/// for [`PartitionRequest::IfNeeded`].
pub(super) fn resident_shortfall(
    estimated_bytes: u64,
    available_bytes: u64,
    point_chunk_bytes: u64,
) -> u64 {
    estimated_bytes
        .saturating_mul(REGION_RESIDENT_FACTOR)
        .saturating_add(point_chunk_bytes)
        .saturating_sub(available_bytes)
}

/// The device memory an input of `estimated_bytes` that the cugeo-geometry-cuda
/// child decodes is sized from, beside the Point chunk's
/// `point_chunk_bytes`: `available_bytes` without the `reclaimable_bytes` it
/// counts, which the child's allocations cannot reclaim, plus what `reclaim`
/// releases. `reclaim` is called, with the input's
/// [`resident_shortfall`], only for [`PartitionRequest::IfNeeded`] when the
/// input does not fit without the reclaimable bytes and fits with them.
pub(super) fn child_input_available(
    estimated_bytes: u64,
    available_bytes: u64,
    reclaimable_bytes: u64,
    point_chunk_bytes: u64,
    request: PartitionRequest,
    reclaim: impl FnOnce(u64) -> u64,
) -> u64 {
    let firm = available_bytes.saturating_sub(reclaimable_bytes);
    let shortfall = resident_shortfall(estimated_bytes, firm, point_chunk_bytes);
    let released = if matches!(request, PartitionRequest::IfNeeded)
        && shortfall != 0
        && shortfall <= reclaimable_bytes
    {
        reclaim(shortfall)
    } else {
        0
    };
    firm.saturating_add(released)
}

/// The device bytes a chunk of the streamed input takes while a partition is
/// read: for a registered table, the largest range of its streamed plan
/// `registered` at that plan's range-load bytes per row; for a Parquet file,
/// its chunk budget `parquet_chunk_bytes`.
pub(super) fn point_chunk_reservation(
    parquet_chunk_bytes: u64,
    registered: Option<&ScanPlan>,
) -> u64 {
    let Some(plan) = registered else {
        return parquet_chunk_bytes;
    };
    let rows = plan
        .ranges
        .iter()
        .fold(0_u64, |total, range| total.saturating_add(range.row_count));
    let largest = plan
        .ranges
        .iter()
        .map(|range| range.row_count)
        .max()
        .unwrap_or(0);
    if rows == 0 {
        return 0;
    }
    largest.saturating_mul(plan.range_bytes.div_ceil(rows))
}

impl NativeGroupedRequestRuntime {
    /// `plan_partitioned_input` of the file-query runtime. The cugeo-geometry-cuda
    /// child decodes and indexes the input, and the device reclaimer is not
    /// called for its allocations: the input is sized from the device memory
    /// left without the idle retained state the context could reclaim, and
    /// when reclaiming some of it lets the input be read whole, that much is
    /// reclaimed first. A registered input is judged whole by its complete
    /// load and, after an exhaustion, halved from its range loads.
    pub(super) fn plan_region_partitions(
        &self,
        context: &mut NativeGroupedContext,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        streamed: Option<(&crate::source::BoundParquetSource, &GroupedInputProjection)>,
        request: PartitionRequest,
    ) -> Result<Option<Vec<ScanChunk>>, NativeGroupedRequestError> {
        if !projection.partitionable() || projection.row_filter().is_some() {
            return Ok(None);
        }
        let Some(range_source) = self.range_source(context, source)? else {
            return Ok(None);
        };
        let maximum_rows = context.info.maximum_rows;
        let budget = match partition_row_override()? {
            Some(rows) => {
                let rows = match request {
                    PartitionRequest::IfNeeded => rows,
                    PartitionRequest::AfterExhaustion { halvings } => {
                        match rows.checked_shr(halvings + 1).filter(|rows| *rows > 0) {
                            Some(rows) => rows,
                            None => return Ok(None),
                        }
                    }
                };
                StreamedScanBudget {
                    maximum_chunk_bytes: 0,
                    maximum_chunk_rows: rows.min(maximum_rows),
                }
            }
            None => {
                let whole = StreamedScanBudget {
                    maximum_chunk_bytes: 0,
                    maximum_chunk_rows: maximum_rows,
                };
                let whole =
                    self.plan_range_scan(context, &range_source, projection, whole, request)?;
                let estimated = match request {
                    PartitionRequest::IfNeeded => whole.estimated_bytes,
                    PartitionRequest::AfterExhaustion { .. } => whole.range_bytes,
                };
                let point_chunk_bytes = match streamed {
                    Some((source, projection)) => {
                        self.point_chunk_bytes(context, source, projection)?
                    }
                    None => 0,
                };
                let reclaimable = context.reclaimable_bytes();
                let available = child_input_available(
                    estimated,
                    self.device_memory(context)?.available_bytes,
                    reclaimable,
                    point_chunk_bytes,
                    request,
                    |bytes| context.reclaim_before_child_work(bytes),
                );
                let Some(bytes) =
                    partition_budget(estimated, available, point_chunk_bytes, request)
                else {
                    return Ok(None);
                };
                StreamedScanBudget {
                    maximum_chunk_bytes: bytes,
                    maximum_chunk_rows: maximum_rows,
                }
            }
        };
        let plan = self.plan_range_scan(context, &range_source, projection, budget, request)?;
        Ok(Some(
            plan.ranges
                .into_iter()
                .map(|range| ScanChunk {
                    first_row: range.first_row,
                    row_count: range.row_count,
                })
                .collect(),
        ))
    }

    /// [`point_chunk_reservation`] for a chunk of `projection` over `source`,
    /// planned beside no resident input.
    fn point_chunk_bytes(
        &self,
        context: &NativeGroupedContext,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
    ) -> Result<u64, NativeGroupedRequestError> {
        let parquet = within_parquet_chunk_ceiling(streamed_scan_budget(
            &self.query_resources(),
            &[],
            context.info.maximum_rows,
        )?)
        .maximum_chunk_bytes;
        let registered = match source.registered() {
            Some(table) => {
                let range_source = RangeSource::Registered(table);
                let budget = self.streamed_chunk_budget(context, &range_source, &[])?;
                Some(self.plan_range_scan(
                    context,
                    &range_source,
                    projection,
                    budget,
                    PartitionRequest::IfNeeded,
                )?)
            }
            None => None,
        };
        Ok(point_chunk_reservation(parquet, registered.as_ref()))
    }

    pub(super) fn device_memory(
        &self,
        context: &NativeGroupedContext,
    ) -> Result<CugeoGeometryCudfDeviceMemoryInfo, NativeGroupedRequestError> {
        let mut info = CugeoGeometryCudfDeviceMemoryInfo {
            limit_bytes: 0,
            used_bytes: 0,
            peak_bytes: 0,
            available_bytes: 0,
            libcudf_temporaries_routed: 0,
            ..CugeoGeometryCudfDeviceMemoryInfo::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context is live and `info` is an initialized record.
        let status = unsafe {
            (self.image.symbols.context_get_device_memory)(context.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_context_get_device_memory",
            status,
            &diagnostic,
        )?;
        Ok(info)
    }
}

fn partition_row_override() -> Result<Option<u64>, NativeGroupedRequestError> {
    let Some(value) = std::env::var_os(PARTITION_ROWS_OVERRIDE) else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|text| text.parse::<u64>().ok())
        .filter(|rows| *rows > 0)
        .map(Some)
        .ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "plan partitioned input",
                format!("{PARTITION_ROWS_OVERRIDE} must be a positive row count"),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A streamed registered input's chunk is reserved at its own range size,
    /// not a Parquet chunk's: with 40 GiB available and a 1 GiB Parquet
    /// chunk, a 17 GiB region input (34 GiB while it loads) fits beside a
    /// Parquet chunk and not beside a 10 GiB registered range.
    #[test]
    fn a_streamed_registered_input_reserves_its_own_range() {
        const GIB: u64 = 1 << 30;
        let plan = ScanPlan {
            ranges: vec![
                CugeoGeometryCudfParquetRowRange::span(0, 500_000_000),
                CugeoGeometryCudfParquetRowRange::span(500_000_000, 250_000_000),
            ],
            estimated_bytes: u64::MAX,
            range_bytes: 15 * GIB,
        };
        let reserved = point_chunk_reservation(GIB, Some(&plan));
        assert_eq!(reserved, 500_000_000 * (15 * GIB).div_ceil(750_000_000));
        assert!(reserved >= 10 * GIB);
        assert_eq!(point_chunk_reservation(GIB, None), GIB);
        let region = 17 * GIB;
        assert_eq!(
            partition_budget(region, 40 * GIB, GIB, PartitionRequest::IfNeeded),
            None
        );
        assert!(partition_budget(region, 40 * GIB, reserved, PartitionRequest::IfNeeded).is_some());
    }
}
