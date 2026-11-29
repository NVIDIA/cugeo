// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

// `CU_STREAM_LEGACY` and `CU_STREAM_PER_THREAD` of `cuda.h`.
const CU_STREAM_LEGACY: usize = 0x1;
const CU_STREAM_PER_THREAD: usize = 0x2;

/// Validate copied table metadata and trusted slices without dereferencing any
/// pointer contained in `table` or its column descriptors.
///
/// Validation order and first-fault status match native preflight
/// (`backends/cudf/src/table_validation.cpp`).
///
/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_table_metadata(
    table: &CugeoGeometryCudfTableDesc,
    columns: &[CugeoGeometryCudfColumnDesc],
    input_id: &[u8],
    row_domain_name: &[u8],
    field_names: &[&[u8]],
    cuda_access: &[Option<&CugeoGeometryCudfCudaAccess>],
) -> Result<(), CAbiError> {
    validate_base_table(
        table,
        columns,
        input_id,
        row_domain_name,
        field_names,
        cuda_access,
    )
    .map(|_| ())
}

/// The running byte totals of one table descriptor that the native preflight
/// bounds: metadata text against `CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES`, column value and
/// required validity bytes against `u64`.
#[derive(Default)]
struct TableTotals {
    metadata_bytes: usize,
    value_bytes: u64,
    validity_bytes: u64,
}

impl TableTotals {
    fn add_metadata_text(&mut self, bytes: usize) -> Result<(), CAbiError> {
        self.metadata_bytes = self
            .metadata_bytes
            .checked_add(bytes)
            .filter(|total| *total <= CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize)
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "table metadata text ceiling",
                )
            })?;
        Ok(())
    }
}

fn validate_base_table(
    table: &CugeoGeometryCudfTableDesc,
    columns: &[CugeoGeometryCudfColumnDesc],
    input_id: &[u8],
    row_domain_name: &[u8],
    field_names: &[&[u8]],
    cuda_access: &[Option<&CugeoGeometryCudfCudaAccess>],
) -> Result<TableTotals, CAbiError> {
    validate_header(
        table.struct_size,
        size_of::<CugeoGeometryCudfTableDesc>(),
        "table",
    )?;
    validate_reserved(&table.reserved, "table")?;
    validate_row_count(table.row_count, "table row count")?;
    if table.column_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "table column count",
        ));
    }
    validate_column_count(table.column_count, size_of::<CugeoGeometryCudfColumnDesc>())?;
    let mut totals = TableTotals::default();
    validate_required_name_span(table.input_id, input_id, "input id")?;
    totals.add_metadata_text(input_id.len())?;
    validate_required_name_span(table.row_domain_name, row_domain_name, "row domain name")?;
    totals.add_metadata_text(row_domain_name.len())?;
    validate_identity(table.table_version, "table version")?;
    validate_identity(table.table_owner, "table owner")?;
    validate_identity(table.row_domain_version, "row domain version")?;
    validate_identity(table.row_domain_owner, "row domain owner")?;
    validate_array(table.columns, table.column_count, columns, "table columns")?;
    if field_names.len() != columns.len() || cuda_access.len() != columns.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "column metadata slices",
        ));
    }

    let mut field_ids = BTreeSet::new();
    for ((column, name), cuda) in columns.iter().zip(field_names).zip(cuda_access) {
        validate_column_metadata(column, table.row_count, name, *cuda, &mut totals)?;
        if !field_ids.insert(column.field_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "field id",
            ));
        }
    }
    Ok(totals)
}

/// Validate the additive provider-neutral spatial table metadata without
/// dereferencing provider, storage-owner, CUDA, value, or validity pointers.
#[allow(clippy::too_many_arguments)]
/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_provider_spatial_table_metadata(
    desc: &CugeoGeometryCudfProviderSpatialTableDesc,
    table: &CugeoGeometryCudfTableDesc,
    base_columns: &[CugeoGeometryCudfColumnDesc],
    input_id: &[u8],
    row_domain_name: &[u8],
    base_field_names: &[&[u8]],
    base_cuda_access: &[Option<&CugeoGeometryCudfCudaAccess>],
    geometries: &[CugeoGeometryCudfProviderGeometrySidecarDesc],
    geometry_field_names: &[&[u8]],
    geometry_cuda_access: &[&CugeoGeometryCudfCudaAccess],
    geometry_rejection_messages: &[&[u8]],
    declarations: &[CugeoGeometryCudfProviderWkbDeclarationDesc],
) -> Result<(), CAbiError> {
    validate_header(
        desc.struct_size,
        size_of::<CugeoGeometryCudfProviderSpatialTableDesc>(),
        "provider spatial table",
    )?;
    validate_reserved(&desc.reserved, "provider spatial table")?;
    if !ptr::eq(desc.table, table) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "provider spatial table base table",
        ));
    }
    if desc.geometry_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "provider geometry descriptor extent",
        ));
    }
    validate_column_count(
        desc.geometry_count,
        size_of::<CugeoGeometryCudfProviderGeometrySidecarDesc>(),
    )?;
    if desc.geometry_count == 0 && desc.wkb_declaration_count == 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "provider spatial table geometry array",
        ));
    }
    validate_array(
        desc.geometries,
        desc.geometry_count,
        geometries,
        "provider geometry sidecars",
    )?;
    let mut totals = validate_base_table(
        table,
        base_columns,
        input_id,
        row_domain_name,
        base_field_names,
        base_cuda_access,
    )?;
    if desc.wkb_declaration_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "WKB declaration extent",
        ));
    }
    if (desc.wkb_declarations as usize)
        % std::mem::align_of::<CugeoGeometryCudfProviderWkbDeclarationDesc>()
        != 0
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "WKB declaration alignment",
        ));
    }
    validate_array(
        desc.wkb_declarations,
        desc.wkb_declaration_count,
        declarations,
        "WKB declarations",
    )?;
    let mut declared = BTreeSet::new();
    for declaration in declarations {
        validate_header(
            declaration.struct_size,
            size_of::<CugeoGeometryCudfProviderWkbDeclarationDesc>(),
            "WKB declaration",
        )?;
        validate_reserved(&declaration.reserved, "WKB declaration")?;
        let column = base_columns
            .iter()
            .find(|column| column.field_id == declaration.field_id);
        let mask = declaration.declared_family_mask;
        let known = CUGEO_GEOMETRY_CUDF_FAMILY_POINT
            | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
            | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
            | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT
            | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING
            | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON
            | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
        if column.is_none_or(|column| column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY)
            || mask == 0
            || mask & !known != 0
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "WKB declaration field contract",
            ));
        }
        if !declared.insert(declaration.field_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "WKB declaration field",
            ));
        }
    }
    if geometry_field_names.len() != geometries.len()
        || geometry_cuda_access.len() != geometries.len()
        || geometry_rejection_messages.len() != geometries.len()
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "provider geometry sidecar metadata",
        ));
    }

    let mut fields = base_columns
        .iter()
        .map(|column| column.field_id)
        .collect::<BTreeSet<_>>();
    for (((geometry, field_name), cuda), rejection_message) in geometries
        .iter()
        .zip(geometry_field_names)
        .zip(geometry_cuda_access)
        .zip(geometry_rejection_messages)
    {
        validate_header(
            geometry.struct_size,
            size_of::<CugeoGeometryCudfProviderGeometrySidecarDesc>(),
            "provider geometry sidecar",
        )?;
        validate_reserved(&geometry.reserved, "provider geometry sidecar")?;
        validate_field_name_span(geometry.field_name, field_name, "geometry field name")?;
        totals.add_metadata_text(field_name.len())?;
        validate_bool(geometry.nullable, "geometry nullability")?;
        if !matches!(
            geometry.logical_type,
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
        ) || geometry.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
            || geometry.provider_object_kind != CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY
            || geometry.provider_object_version == 0
            || geometry.family_mask == 0
            || geometry.family_mask
                & !(CUGEO_GEOMETRY_CUDF_FAMILY_POINT
                    | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
                    | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                    | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT
                    | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING
                    | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON
                    | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION)
                != 0
            || !matches!(
                geometry.axes,
                CUGEO_GEOMETRY_CUDF_AXES_XY
                    | CUGEO_GEOMETRY_CUDF_AXES_XYZ
                    | CUGEO_GEOMETRY_CUDF_AXES_XYM
                    | CUGEO_GEOMETRY_CUDF_AXES_XYZM
                    | CUGEO_GEOMETRY_CUDF_AXES_ANY
            )
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "provider geometry field contract",
            ));
        }
        validate_digest(geometry.type_digest, "geometry type digest")?;
        if geometry.row_count != table.row_count {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "provider geometry row count",
            ));
        }
        if geometry.provider_object.is_null() || geometry.storage_owner.is_null() {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "provider geometry ownership",
            ));
        }
        validate_digest(geometry.provider_identity, "geometry provider identity")?;
        validate_digest(
            geometry.qualification_identity,
            "geometry qualification identity",
        )?;
        validate_identity(geometry.geometry_version, "geometry version")?;
        validate_identity(geometry.geometry_owner, "geometry owner")?;
        validate_identity(geometry.row_domain_version, "geometry row domain version")?;
        validate_identity(geometry.row_domain_owner, "geometry row domain owner")?;
        if geometry.row_domain_version != table.row_domain_version
            || geometry.row_domain_owner != table.row_domain_owner
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::StaleData,
                "geometry row domain",
            ));
        }
        if !ptr::eq(geometry.cuda, *cuda) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ResidencyMismatch,
                "provider geometry CUDA access",
            ));
        }
        validate_cuda_access(cuda)?;
        validate_rejections(geometry, table.row_count, rejection_message, &mut totals)?;
        if !fields.insert(geometry.field_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "provider geometry field",
            ));
        }
    }
    Ok(())
}

/// The sidecar's rejection fields, in the order of the native preflight
/// (`backends/cudf/src/table_validation.cpp`): all absent, or a mask
/// of `rows` bytes with a status other than success and a nonempty message.
fn validate_rejections(
    geometry: &CugeoGeometryCudfProviderGeometrySidecarDesc,
    rows: u64,
    message: &[u8],
    totals: &mut TableTotals,
) -> Result<(), CAbiError> {
    if geometry.rejection_encoding > CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "provider geometry rejection encoding",
        ));
    }
    let rejected = !geometry.rejected.is_null();
    let expected = if rejected { rows } else { 0 };
    if geometry.rejected_bytes != expected || (expected == 0) == rejected {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "provider geometry rejection mask",
        ));
    }
    if rejected != (geometry.rejection_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "provider geometry rejection status",
        ));
    }
    validate_text_span(
        geometry.rejection_message,
        message,
        CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
        !rejected,
        "provider geometry rejection message",
    )?;
    totals.add_metadata_text(message.len())?;
    if !rejected && !message.is_empty() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "provider geometry rejection message",
        ));
    }
    Ok(())
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_result_info_metadata(info: &CugeoGeometryCudfResultInfo) -> Result<(), CAbiError> {
    validate_header(
        info.struct_size,
        size_of::<CugeoGeometryCudfResultInfo>(),
        "result info",
    )?;
    validate_reserved(&info.reserved, "result info")?;
    validate_row_count(info.row_count, "result row count")?;
    validate_column_count(info.column_count, size_of::<CugeoGeometryCudfColumnView>())?;
    validate_shape(info.shape, info.row_count)?;
    validate_residency(info.residency)?;
    validate_contract_identity(&info.contract)?;
    validate_identity(info.result_version, "result version")?;
    validate_identity(info.result_owner, "result owner")?;
    validate_identity(info.row_domain_version, "result row domain version")?;
    validate_identity(info.row_domain_owner, "result row domain owner")
}

/// Validate a `cugeo_geometry_cudf_cuda_consumer` against the rule shared by
/// `cugeo_geometry_cudf_result_borrow_cuda` and `cugeo_geometry_cudf_result_export_arrow_device`. A
/// `consumer_stream` of 0 or `CU_STREAM_PER_THREAD` is `InvalidArgument`.
/// `CU_STREAM_LEGACY` passes: the Arrow export accepts it and only the
/// native lease rejects it.
///
/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_cuda_consumer_metadata(
    consumer: &CugeoGeometryCudfCudaConsumer,
) -> Result<(), CAbiError> {
    validate_header(
        consumer.struct_size,
        size_of::<CugeoGeometryCudfCudaConsumer>(),
        "CUDA consumer",
    )?;
    if consumer.reserved0 != 0 || consumer.reserved.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "CUDA consumer",
        ));
    }
    if consumer.device_ordinal < 0 || consumer.cuda_context == 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContextMismatch,
            "CUDA consumer access",
        ));
    }
    if matches!(consumer.consumer_stream, 0 | CU_STREAM_PER_THREAD) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "CUDA consumer default stream",
        ));
    }
    validate_identity(consumer.context_identity, "CUDA consumer context")
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_table_view_metadata(
    table: &CugeoGeometryCudfTableView,
    columns: &[CugeoGeometryCudfColumnView],
    field_names: &[&[u8]],
) -> Result<(), CAbiError> {
    validate_header(
        table.struct_size,
        size_of::<CugeoGeometryCudfTableView>(),
        "table view",
    )?;
    if table.reserved0 != 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "table view",
        ));
    }
    validate_reserved(&table.reserved, "table view")?;
    validate_row_count(table.row_count, "table view row count")?;
    validate_column_count(table.column_count, size_of::<CugeoGeometryCudfColumnView>())?;
    validate_shape(table.shape, table.row_count)?;
    validate_array(
        table.columns,
        table.column_count,
        columns,
        "table view columns",
    )?;
    if field_names.len() != columns.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "table view field names",
        ));
    }
    validate_contract_identity(&table.contract)?;
    let mut field_ids = BTreeSet::new();
    for (column, name) in columns.iter().zip(field_names) {
        validate_view_column(column, table.row_count, name)?;
        if !field_ids.insert(column.field_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "table view field id",
            ));
        }
    }
    Ok(())
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_mutable_host_table_metadata(
    table: &CugeoGeometryCudfMutableHostTableDesc,
    columns: &[CugeoGeometryCudfMutableHostColumnDesc],
    field_names: &[&[u8]],
) -> Result<(), CAbiError> {
    validate_header(
        table.struct_size,
        size_of::<CugeoGeometryCudfMutableHostTableDesc>(),
        "mutable host table",
    )?;
    if table.reserved0 != 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "mutable host table",
        ));
    }
    validate_reserved(&table.reserved, "mutable host table")?;
    validate_row_count(table.row_count, "mutable host row count")?;
    validate_column_count(
        table.column_count,
        size_of::<CugeoGeometryCudfMutableHostColumnDesc>(),
    )?;
    validate_shape(table.shape, table.row_count)?;
    validate_array_mut(
        table.columns,
        table.column_count,
        columns,
        "mutable host columns",
    )?;
    if field_names.len() != columns.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "mutable host field names",
        ));
    }
    let mut field_ids = BTreeSet::new();
    for (column, name) in columns.iter().zip(field_names) {
        validate_header(
            column.struct_size,
            size_of::<CugeoGeometryCudfMutableHostColumnDesc>(),
            "mutable host column",
        )?;
        validate_reserved(&column.reserved, "mutable host column")?;
        validate_field_name_span(column.field_name, name, "mutable host field name")?;
        validate_logical_type_contract(
            column.logical_type,
            column.decimal_precision,
            column.decimal_scale,
            column.time_unit,
            column.timestamp_adjusted_to_utc,
            column.type_digest,
            column.nullable,
            false,
            "mutable host logical type",
        )?;
        if column.row_count != table.row_count {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "mutable host row count",
            ));
        }
        if !layout_geometry_type_valid(column.layout, column.geometry_type) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "host geometry type",
            ));
        }
        if column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW {
            // Packed offsets in text_offsets and ordinates in values, whose
            // extents the result's host layout states.
            if column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                || column.geometry_type == 0
                || column.text_offsets_bytes % size_of::<i64>() as u64 != 0
                || column.values_bytes % size_of::<f64>() as u64 != 0
                || !column.text_chars.is_null()
                || column.text_chars_bytes != 0
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "host GeoArrow layout",
                ));
            }
            validate_mut_pointer_length(
                column.text_offsets.cast(),
                column.text_offsets_bytes,
                column.text_offsets_bytes,
                "host GeoArrow offsets",
            )?;
            validate_mut_pointer_length(
                column.values,
                column.values_bytes,
                column.values_bytes,
                "host GeoArrow ordinates",
            )?;
        } else if let Some(admitted) = result_offsets_layout(column.logical_type, column.layout) {
            if !admitted || !column.values.is_null() || column.values_bytes != 0 {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "host text layout",
                ));
            }
            let offsets_bytes = column
                .row_count
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(size_of::<i64>() as u64))
                .ok_or_else(|| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::LimitExceeded,
                        "host text offsets",
                    )
                })?;
            validate_mut_pointer_length(
                column.text_offsets.cast(),
                column.text_offsets_bytes,
                offsets_bytes,
                "host text offsets",
            )?;
            validate_mut_pointer_length(
                column.text_chars.cast(),
                column.text_chars_bytes,
                column.text_chars_bytes,
                "host text chars",
            )?;
        } else {
            if column.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
                || !column.text_offsets.is_null()
                || column.text_offsets_bytes != 0
                || !column.text_chars.is_null()
                || column.text_chars_bytes != 0
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "host fixed-width layout",
                ));
            }
            let value_bytes = fixed_width_extent(
                column.logical_type,
                column.decimal_precision,
                column.row_count,
            )?;
            validate_mut_pointer_length(
                column.values,
                column.values_bytes,
                value_bytes,
                "host values",
            )?;
        }
        let validity_bytes = if column.nullable == 1 {
            column.row_count
        } else {
            0
        };
        validate_mut_pointer_length(
            column.validity.cast::<c_void>(),
            column.validity_bytes,
            validity_bytes,
            "host validity",
        )?;
        if !field_ids.insert(column.field_id) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::DuplicateField,
                "mutable host field id",
            ));
        }
    }
    Ok(())
}

fn validate_column_metadata(
    column: &CugeoGeometryCudfColumnDesc,
    table_rows: u64,
    field_name: &[u8],
    cuda: Option<&CugeoGeometryCudfCudaAccess>,
    totals: &mut TableTotals,
) -> Result<(), CAbiError> {
    validate_header(
        column.struct_size,
        size_of::<CugeoGeometryCudfColumnDesc>(),
        "column",
    )?;
    validate_reserved(&column.reserved, "column")?;
    validate_field_name_span(column.field_name, field_name, "field name")?;
    totals.add_metadata_text(field_name.len())?;
    validate_bool(column.nullable, "column nullability")?;
    validate_logical_type_contract(
        column.logical_type,
        column.decimal_precision,
        column.decimal_scale,
        column.time_unit,
        column.timestamp_adjusted_to_utc,
        column.type_digest,
        column.nullable,
        false,
        "column logical type",
    )?;
    if column.row_count != table_rows {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "column row count",
        ));
    }
    let value_bytes = if matches!(
        column.logical_type,
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT
            | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
            | CUGEO_GEOMETRY_CUDF_TYPE_BINARY
    ) {
        let layout = if column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY {
            CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL
        } else {
            CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
        };
        if column.layout != layout {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "column text layout",
            ));
        }
        validate_const_pointer_length(
            column.values,
            column.values_bytes,
            0,
            "column text fixed-width values",
        )?;
        if column.text_offset_width != size_of::<i32>() as u32
            && column.text_offset_width != size_of::<i64>() as u32
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "column text offset width",
            ));
        }
        if (column.text_offsets as usize) % column.text_offset_width as usize != 0 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "column text offsets alignment",
            ));
        }
        let offsets_bytes = column
            .row_count
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(u64::from(column.text_offset_width)))
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "column text offsets",
                )
            })?;
        validate_const_pointer_length(
            column.text_offsets,
            column.text_offsets_bytes,
            offsets_bytes,
            "column text offsets",
        )?;
        if column.text_offset_width == size_of::<i32>() as u32
            && column.text_chars_bytes > i32::MAX as u64
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "column text chars",
            ));
        }
        validate_const_pointer_length(
            column.text_chars.cast(),
            column.text_chars_bytes,
            column.text_chars_bytes,
            "column text chars",
        )?;
        offsets_bytes
            .checked_add(column.text_chars_bytes)
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "column text value extent",
                )
            })?
    } else {
        if column.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "column fixed-width layout",
            ));
        }
        if column.text_offset_width != 0 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "column fixed-width text offset width",
            ));
        }
        let expected = fixed_width_extent(
            column.logical_type,
            column.decimal_precision,
            column.row_count,
        )?;
        validate_const_pointer_length(
            column.values,
            column.values_bytes,
            expected,
            "column values",
        )?;
        validate_const_pointer_length(
            column.text_offsets,
            column.text_offsets_bytes,
            0,
            "column fixed-width text offsets",
        )?;
        validate_const_pointer_length(
            column.text_chars.cast(),
            column.text_chars_bytes,
            0,
            "column fixed-width text chars",
        )?;
        expected
    };
    let validity_bytes =
        validate_validity(&column.validity, column.row_count, column.nullable == 1)?;
    validate_identity(column.column_version, "column version")?;
    validate_identity(column.column_owner, "column owner")?;
    match column.residency {
        CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST => {
            if !column.cuda.is_null() || cuda.is_some() {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ResidencyMismatch,
                    "host column CUDA access",
                ));
            }
        }
        CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA => {
            let cuda = cuda.ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::ResidencyMismatch,
                    "CUDA column access",
                )
            })?;
            if column.storage_owner.is_null() || !ptr::eq(column.cuda, cuda) {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ResidencyMismatch,
                    "CUDA column owner/access",
                ));
            }
            validate_cuda_access(cuda)?;
        }
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ResidencyMismatch,
                "column residency",
            ));
        }
    }
    totals.value_bytes = totals.value_bytes.checked_add(value_bytes).ok_or_else(|| {
        CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "table value byte total",
        )
    })?;
    totals.validity_bytes = totals
        .validity_bytes
        .checked_add(validity_bytes)
        .ok_or_else(|| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "table validity byte total",
            )
        })?;
    Ok(())
}

fn validate_view_column(
    column: &CugeoGeometryCudfColumnView,
    table_rows: u64,
    field_name: &[u8],
) -> Result<(), CAbiError> {
    validate_header(
        column.struct_size,
        size_of::<CugeoGeometryCudfColumnView>(),
        "column view",
    )?;
    validate_reserved(&column.reserved, "column view")?;
    validate_field_name_span(column.field_name, field_name, "column view field name")?;
    validate_logical_type_contract(
        column.logical_type,
        column.decimal_precision,
        column.decimal_scale,
        column.time_unit,
        column.timestamp_adjusted_to_utc,
        column.type_digest,
        column.nullable,
        false,
        "column view logical type",
    )?;
    if column.row_count != table_rows {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "column view row count",
        ));
    }
    if !layout_geometry_type_valid(column.layout, column.geometry_type) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "view geometry type",
        ));
    }
    if column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW {
        if column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
            || column.geometry_type == 0
            || !column.values.is_null()
            || column.values_bytes != 0
            || !column.text_offsets.is_null()
            || column.text_offsets_bytes != 0
            || !column.text_chars.is_null()
            || column.text_chars_bytes != 0
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "view GeoArrow layout",
            ));
        }
    } else if let Some(admitted) = result_offsets_layout(column.logical_type, column.layout) {
        if !admitted || !column.values.is_null() || column.values_bytes != 0 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "view text layout",
            ));
        }
        let offsets_bytes = column
            .row_count
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(size_of::<i64>() as u64))
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "view text offsets",
                )
            })?;
        validate_const_pointer_length(
            column.text_offsets.cast(),
            column.text_offsets_bytes,
            offsets_bytes,
            "view text offsets",
        )?;
        validate_const_pointer_length(
            column.text_chars.cast(),
            column.text_chars_bytes,
            column.text_chars_bytes,
            "view text chars",
        )?;
    } else {
        if column.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
            || !column.text_offsets.is_null()
            || column.text_offsets_bytes != 0
            || !column.text_chars.is_null()
            || column.text_chars_bytes != 0
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "view fixed-width layout",
            ));
        }
        let expected = fixed_width_extent(
            column.logical_type,
            column.decimal_precision,
            column.row_count,
        )?;
        validate_const_pointer_length(column.values, column.values_bytes, expected, "view values")?;
    }
    validate_validity(&column.validity, column.row_count, column.nullable == 1)?;
    validate_identity(column.column_version, "view column version")?;
    validate_identity(column.column_owner, "view column owner")
}

/// For a result column type stored as Int64 offsets plus bytes, whether
/// `layout` is one it publishes (Text and Numeric: UTF8_TEXT; Binary:
/// CANONICAL; Geometry: GEOMETRY_SIDECAR or GEOMETRY_WKB); `None` for a
/// fixed-width type.
fn result_offsets_layout(logical_type: u32, layout: u32) -> Option<bool> {
    match logical_type {
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC => {
            Some(layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY => Some(layout == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL),
        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY => Some(matches!(
            layout,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
        )),
        _ => None,
    }
}

fn validate_cuda_access(cuda: &CugeoGeometryCudfCudaAccess) -> Result<(), CAbiError> {
    validate_header(
        cuda.struct_size,
        size_of::<CugeoGeometryCudfCudaAccess>(),
        "CUDA access",
    )?;
    validate_reserved(&cuda.reserved, "CUDA access")?;
    if cuda.device_ordinal < 0 || cuda.cuda_context == 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContextMismatch,
            "CUDA context",
        ));
    }
    validate_identity(cuda.context_identity, "CUDA context identity")?;
    match cuda.producer_kind {
        CUGEO_GEOMETRY_CUDF_PRODUCER_READY
            if cuda.producer_handle == 0 && cuda.producer_identity.is_zero() =>
        {
            Ok(())
        }
        CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM if cuda.producer_handle == CU_STREAM_LEGACY => {
            Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProducerMismatch,
                "CUDA producer legacy default stream",
            ))
        }
        CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM | CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT
            if cuda.producer_handle != 0 && !cuda.producer_identity.is_zero() =>
        {
            Ok(())
        }
        CUGEO_GEOMETRY_CUDF_PRODUCER_READY
        | CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM
        | CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProducerMismatch,
            "CUDA producer",
        )),
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProducerMismatch,
            "CUDA producer kind",
        )),
    }
}

/// The validity bytes `validity` must make accessible for `row_count` rows:
/// 0 for ALL_VALID, `row_count` for BYTE_PER_ROW and the bytes covering
/// `bit_offset + row_count` bits for BITMASK_LSB0.
fn validate_validity(
    validity: &CugeoGeometryCudfValidityDesc,
    row_count: u64,
    nullable: bool,
) -> Result<u64, CAbiError> {
    validate_header(
        validity.struct_size,
        size_of::<CugeoGeometryCudfValidityDesc>(),
        "validity",
    )?;
    if validity.reserved0 != 0 || validity.reserved.iter().any(|value| *value != 0) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "validity",
        ));
    }
    if !nullable && validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::NullabilityMismatch,
            "nonnullable validity",
        ));
    }
    match validity.encoding {
        CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
            if validity.data.is_null() && validity.byte_length == 0 && validity.bit_offset == 0 =>
        {
            Ok(0)
        }
        CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW if validity.bit_offset == 0 => {
            validate_const_pointer_length(
                validity.data,
                validity.byte_length,
                row_count,
                "byte validity",
            )?;
            Ok(row_count)
        }
        CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 => {
            let end = validity.bit_offset.checked_add(row_count).ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "validity bit extent",
                )
            })?;
            let bytes = end.checked_add(7).ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "validity byte extent",
                )
            })? / 8;
            if validity.byte_length < bytes
                || (validity.byte_length == 0) != validity.data.is_null()
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::InvalidValidity,
                    "bitmask validity",
                ));
            }
            Ok(bytes)
        }
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidValidity,
            "validity encoding",
        )),
    }
}
