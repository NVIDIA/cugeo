// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned occurrence inputs for typed paired geometry execution. Physical
//! registrations remain unchanged; discovery/planning sees the selected extent.
use super::registered_geometry::require_paired_geometry_srids;
use super::*;
use crate::data::c_abi::{
    CugeoGeometryCudfExternalOwnerDesc, CugeoGeometryCudfGeometryOccurrences,
};

pub(super) struct GeometryOccurrences {
    source: RegisteredTable,
    expected: CugeoGeometryCudfTableInfo,
    pub(super) ordinal: u64,
    pub(super) row_count: u64,
    domain_version: CugeoGeometryCudfIdentity,
    domain_owner: CugeoGeometryCudfIdentity,
    records: ArrowProducerRecords,
}

// SAFETY: records are immutable; device producers may not modify borrowed
// buffers before release. Final release may run on any thread, as required by
// ArrowProducerRecords. Sources use atomic native ownership.
unsafe impl Send for GeometryOccurrences {}
// SAFETY: shared access only reads the same immutable records and atomic sources.
unsafe impl Sync for GeometryOccurrences {}

pub(super) struct OwnedOccurrences {
    pub(super) descriptor: CugeoGeometryCudfGeometryOccurrences,
    _owner: NativeExternalOwner,
}

unsafe extern "C" fn release_occurrences(state: *mut c_void) {
    // SAFETY: external_owner_create takes this box on success, releases once.
    let state = unsafe { Box::from_raw(state.cast::<Arc<GeometryOccurrences>>()) };
    let _ = crate::contain_panic(|| drop(state));
}

impl NativeGroupedRequestRuntime {
    /// Bind two immutable CUDA uint64 maps to retained decoded sources for
    /// paired operations. Domains and source echoes are checked by native
    /// admission; SDK evaluation checks source positions without narrowing.
    ///
    /// # Errors
    /// Returns a context or registration contract error for an invalid input,
    /// a native inspection or map error, or a capability error for unequal SRIDs.
    pub fn geometry_occurrences(
        &self,
        context: &NativeGroupedContext,
        sources: [(&RegisteredTable, u64, ArrowProducerRecords); 2],
    ) -> Result<[RegisteredTable; 2], NativeGroupedRequestError> {
        let namespace = next_request_namespace();
        let version = CugeoGeometryCudfIdentity {
            hi: namespace,
            lo: 1,
        };
        let owner = CugeoGeometryCudfIdentity {
            hi: namespace,
            lo: 2,
        };
        let mut selected = Vec::with_capacity(2);
        for (source, ordinal, records) in sources {
            Self::require_registered_context(context, source, "geometry occurrences")?;
            if records.batches.len() != 1 || source.1.is_some() {
                return Err(NativeGroupedRequestError::contract(
                    "geometry occurrences",
                    "one map over an original registration is required",
                ));
            }
            let mut expected = table_info();
            let mut diagnostic = new_diagnostic();
            // SAFETY: the source and initialized outputs are live.
            let status = unsafe {
                (self.image.symbols.table_get_info)(source.0.raw, &mut expected, &mut diagnostic)
            };
            check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
            let row_count = records.batches[0].array.length.max(0) as u64;
            let map = GeometryOccurrences {
                source: source.clone(),
                expected,
                ordinal,
                row_count,
                domain_version: version,
                domain_owner: owner,
                records,
            };
            selected.push(RegisteredTable(source.0.clone(), Some(Arc::new(map))));
        }
        let srids = selected
            .iter()
            .map(|table| {
                let map = table.1.as_ref().expect("occurrence source");
                map.source
                    .geometry_column(map.ordinal)
                    .map(|column| column.geometry_srid)
            })
            .collect::<Result<Vec<_>, _>>()?;
        require_paired_geometry_srids(srids[0], srids[1], || {
            for table in &selected {
                let map = table.1.as_ref().expect("occurrence source");
                let mut diagnostic = new_diagnostic();
                // SAFETY: retained source and immutable producer records remain
                // live through blocking validation, including stream retirement.
                let status = unsafe {
                    (self.image.symbols.table_validate_geometry_occurrences)(
                        map.source.0.raw,
                        &map.expected,
                        map.ordinal,
                        ptr::from_ref(&map.records.schema).cast(),
                        ptr::from_ref(&map.records.batches[0]).cast(),
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_table_validate_geometry_occurrences",
                    status,
                    &diagnostic,
                )?;
            }
            Ok(())
        })?;
        Ok(selected.try_into().unwrap_or_else(|_| unreachable!()))
    }

    pub(super) fn own_geometry_occurrences(
        &self,
        map: Arc<GeometryOccurrences>,
    ) -> Result<OwnedOccurrences, NativeGroupedRequestError> {
        let state = Box::into_raw(Box::new(map.clone()));
        let desc = CugeoGeometryCudfExternalOwnerDesc {
            state: state.cast(),
            release: Some(release_occurrences),
            ..CugeoGeometryCudfExternalOwnerDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: desc owns state until success transfers it to the native owner.
        let status =
            unsafe { (self.image.symbols.external_owner_create)(&desc, &mut raw, &mut diagnostic) };
        if status != CUGEO_GEOMETRY_CUDF_SUCCESS || raw.is_null() {
            // SAFETY: failure consumed no state reference.
            drop(unsafe { Box::from_raw(state) });
            check_status(
                "cugeo_geometry_cudf_external_owner_create",
                status,
                &diagnostic,
            )?;
            return Err(null_success("cugeo_geometry_cudf_external_owner_create"));
        }
        Ok(OwnedOccurrences {
            descriptor: CugeoGeometryCudfGeometryOccurrences {
                source: map.source.0.raw,
                source_ordinal: map.ordinal,
                source_row_count: map.expected.row_count,
                source_version: map.expected.table_version,
                source_owner: map.expected.table_owner,
                source_row_domain_version: map.expected.row_domain_version,
                source_row_domain_owner: map.expected.row_domain_owner,
                row_count: map.row_count,
                row_domain_version: map.domain_version,
                row_domain_owner: map.domain_owner,
                schema: ptr::from_ref(&map.records.schema).cast(),
                array: ptr::from_ref(&map.records.batches[0]).cast(),
                storage_owner: raw,
                ..CugeoGeometryCudfGeometryOccurrences::new()
            },
            _owner: NativeExternalOwner {
                image: self.image.clone(),
                raw,
            },
        })
    }
}
