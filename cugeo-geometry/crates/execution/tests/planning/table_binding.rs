// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::data::{
    BoundColumn, BoundTable, DataResidency, HostColumnValues, HostValidity, InputId, RowDomain,
    TableBindingCode,
};
use cugeo_geometry_plan::{Family, Field, FieldId, ValueType};
use std::sync::Arc;

fn domain(rows: u64) -> Arc<RowDomain> {
    Arc::new(RowDomain::try_new("orders.rows", rows).unwrap())
}

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn validity(values: &[u8]) -> HostValidity {
    HostValidity::bytes(Arc::<[u8]>::from(values))
}

fn int64_column(
    row_domain: Arc<RowDomain>,
    nullable: bool,
    values: &[i64],
    validity: HostValidity,
) -> BoundColumn {
    BoundColumn::try_new_host(
        row_domain,
        ValueType::int64(nullable),
        HostColumnValues::Int64(Arc::from(values)),
        validity,
    )
    .unwrap()
}

#[test]
fn input_id_preserves_every_nonempty_canonical_plan_utf8_identity() {
    let input = InputId::try_new("\"Café orders\"/東京:2026").unwrap();
    assert_eq!(input.as_str(), "\"Café orders\"/東京:2026");
    assert_eq!(input.to_string(), "\"Café orders\"/東京:2026");

    let long_multibyte = "東京 café / quoted name 🗺️ ".repeat(2_048);
    assert!(long_multibyte.len() > 1_024);
    let long_input = InputId::try_new(long_multibyte.clone()).unwrap();
    assert_eq!(long_input.as_str().as_bytes(), long_multibyte.as_bytes());

    assert_eq!(
        InputId::try_new("").unwrap_err().code(),
        TableBindingCode::InvalidInputIdentity
    );
}

#[test]
fn all_supported_fixed_width_types_bind_as_immutable_host_columns() {
    let row_domain = domain(2);
    let columns = [
        BoundColumn::try_new_host(
            row_domain.clone(),
            ValueType::boolean(false),
            HostColumnValues::Boolean(Arc::from([0, 1])),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            row_domain.clone(),
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from([1, 2])),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            row_domain.clone(),
            ValueType::int64(false),
            HostColumnValues::Int64(Arc::from([3, 4])),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            row_domain.clone(),
            ValueType::float64(true),
            HostColumnValues::Float64(Arc::from([1.5, -0.0])),
            validity(&[1, 1]),
        )
        .unwrap(),
    ];

    for column in &columns {
        assert!(Arc::ptr_eq(column.row_domain(), &row_domain));
        assert_eq!(column.row_count(), 2);
        assert_eq!(column.residency(), &DataResidency::Host);
        assert_eq!(column.values().len(), 2);
        assert!(!column.values().is_empty());
    }
    assert_ne!(columns[0].owner(), columns[1].owner());
    assert_ne!(columns[0].version(), columns[1].version());
    let cloned = columns[0].clone();
    assert_eq!(cloned.owner(), columns[0].owner());
    assert_eq!(cloned.version(), columns[0].version());
}

#[test]
fn column_rejects_wrong_value_and_validity_lengths_with_exact_counts() {
    let row_domain = domain(3);
    let wrong_values = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::int32(false),
        HostColumnValues::Int32(Arc::from([1, 2])),
        HostValidity::AllValid,
    )
    .unwrap_err();
    assert_eq!(wrong_values.code(), TableBindingCode::ValueLengthMismatch);
    assert_eq!(wrong_values.expected(), Some(3));
    assert_eq!(wrong_values.actual(), Some(2));

    let wrong_validity = BoundColumn::try_new_host(
        row_domain,
        ValueType::int32(true),
        HostColumnValues::Int32(Arc::from([1, 2, 3])),
        validity(&[1, 0]),
    )
    .unwrap_err();
    assert_eq!(
        wrong_validity.code(),
        TableBindingCode::ValidityLengthMismatch
    );
    assert_eq!(wrong_validity.expected(), Some(3));
    assert_eq!(wrong_validity.actual(), Some(2));
}

#[test]
fn column_rejects_unsupported_and_mismatched_physical_types() {
    let row_domain = domain(1);
    let unsupported = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::geometry([Family::Point], true),
        HostColumnValues::Int64(Arc::from([1])),
        HostValidity::AllValid,
    )
    .unwrap_err();
    assert_eq!(unsupported.code(), TableBindingCode::UnsupportedValueType);

    let mismatch = BoundColumn::try_new_host(
        row_domain,
        ValueType::int32(false),
        HostColumnValues::Int64(Arc::from([1])),
        HostValidity::AllValid,
    )
    .unwrap_err();
    assert_eq!(mismatch.code(), TableBindingCode::ValueTypeMismatch);
}

#[test]
fn validity_bytes_are_canonical_and_nonnullable_columns_reject_nulls() {
    let row_domain = domain(3);
    let invalid_byte = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::int64(true),
        HostColumnValues::Int64(Arc::from([1, 2, 3])),
        validity(&[1, 2, 0]),
    )
    .unwrap_err();
    assert_eq!(invalid_byte.code(), TableBindingCode::InvalidValidityByte);
    assert_eq!(invalid_byte.row(), Some(1));
    assert_eq!(invalid_byte.actual(), Some(2));

    let null = BoundColumn::try_new_host(
        row_domain,
        ValueType::int64(false),
        HostColumnValues::Int64(Arc::from([1, 2, 3])),
        validity(&[1, 0, 1]),
    )
    .unwrap_err();
    assert_eq!(null.code(), TableBindingCode::NonNullableNull);
    assert_eq!(null.row(), Some(1));
}

#[test]
fn nullable_and_nonnullable_schemas_both_accept_all_valid_storage() {
    let row_domain = domain(2);
    for nullable in [false, true] {
        let column = BoundColumn::try_new_host(
            row_domain.clone(),
            ValueType::int64(nullable),
            HostColumnValues::Int64(Arc::from([5, 6])),
            HostValidity::AllValid,
        )
        .unwrap();
        assert_eq!(column.value_type().nullable, nullable);
        assert_eq!(column.is_valid(0), Some(true));
        assert_eq!(column.is_valid(2), None);
    }
}

#[test]
fn zero_row_and_explicit_nonnullable_validity_bind_successfully() {
    let empty_domain = domain(0);
    let empty = BoundColumn::try_new_host(
        empty_domain,
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([])),
        validity(&[]),
    )
    .unwrap();
    assert_eq!(empty.row_count(), 0);
    assert_eq!(empty.validity().as_bytes(), Some(&[][..]));

    let nonnullable_domain = domain(3);
    let nonnullable = BoundColumn::try_new_host(
        nonnullable_domain,
        ValueType::int32(false),
        HostColumnValues::Int32(Arc::from([10, 20, 30])),
        validity(&[1, 1, 1]),
    )
    .unwrap();
    assert_eq!(nonnullable.is_valid(0), Some(true));
    assert_eq!(nonnullable.is_valid(2), Some(true));
}

#[test]
fn boolean_validation_never_inspects_a_null_payload() {
    let row_domain = domain(3);
    let column = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([1, 255, 0])),
        validity(&[1, 0, 1]),
    )
    .unwrap();
    assert_eq!(column.validity().as_bytes(), Some(&[1, 0, 1][..]));
    assert_eq!(column.is_valid(1), Some(false));

    let invalid = BoundColumn::try_new_host(
        row_domain,
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([1, 2, 0])),
        validity(&[1, 1, 0]),
    )
    .unwrap_err();
    assert_eq!(invalid.code(), TableBindingCode::InvalidBooleanValue);
    assert_eq!(invalid.row(), Some(1));
    assert_eq!(invalid.actual(), Some(2));
}

#[test]
fn table_preserves_field_order_duplicate_names_and_field_id_lookup() {
    let row_domain = domain(2);
    let first = int64_column(row_domain.clone(), false, &[10, 20], HostValidity::AllValid);
    let second = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([1, 0])),
        validity(&[1, 0]),
    )
    .unwrap();
    let first_version = first.version();
    let table = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        row_domain.clone(),
        vec![
            (field(91, "value", ValueType::int64(false)), first),
            (field(7, "value", ValueType::boolean(true)), second),
        ],
    )
    .unwrap();

    assert_eq!(table.input().as_str(), "orders");
    assert_eq!(table.row_count(), 2);
    assert!(Arc::ptr_eq(table.row_domain(), &row_domain));
    assert_eq!(table.fields()[0].id, FieldId(91));
    assert_eq!(table.fields()[1].id, FieldId(7));
    assert_eq!(table.fields()[0].name, table.fields()[1].name);
    assert_eq!(table.field_slot(FieldId(91)), Some(0));
    assert_eq!(table.field_slot(FieldId(7)), Some(1));
    assert_eq!(
        table.field(FieldId(7)).unwrap().value_type,
        ValueType::boolean(true)
    );
    assert_eq!(table.column(FieldId(91)).unwrap().version(), first_version);
    assert!(table.field(FieldId(1000)).is_none());
    assert!(table.column(FieldId(1000)).is_none());
    assert_eq!(table.len(), 2);
    assert!(!table.is_empty());
    assert_ne!(table.version(), table.columns()[0].version());
    assert_ne!(table.owner(), table.columns()[0].owner());
    assert_ne!(table.version(), row_domain.version());
    assert_ne!(table.owner(), row_domain.owner());
}

#[test]
fn table_rejects_duplicate_field_ids() {
    let row_domain = domain(1);
    let first = int64_column(row_domain.clone(), false, &[1], HostValidity::AllValid);
    let second = int64_column(row_domain.clone(), false, &[2], HostValidity::AllValid);
    let error = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        row_domain,
        vec![
            (field(4, "left", ValueType::int64(false)), first),
            (field(4, "right", ValueType::int64(false)), second),
        ],
    )
    .unwrap_err();
    assert_eq!(error.code(), TableBindingCode::DuplicateFieldId);
    assert_eq!(error.field(), Some(FieldId(4)));
}

#[test]
fn table_requires_the_same_concrete_row_domain_object() {
    let table_domain = domain(1);
    let equal_but_distinct_arc = Arc::new((*table_domain).clone());
    assert_eq!(table_domain, equal_but_distinct_arc);
    assert!(!Arc::ptr_eq(&table_domain, &equal_but_distinct_arc));
    let column = int64_column(equal_but_distinct_arc, false, &[1], HostValidity::AllValid);
    let error = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        table_domain,
        vec![(field(8, "id", ValueType::int64(false)), column)],
    )
    .unwrap_err();
    assert_eq!(error.code(), TableBindingCode::RowDomainMismatch);
    assert_eq!(error.field(), Some(FieldId(8)));
}

#[test]
fn table_checks_schema_data_type_and_nullability_separately() {
    let row_domain = domain(1);
    let nullable = int64_column(row_domain.clone(), true, &[1], HostValidity::AllValid);
    let nullability_error = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        row_domain.clone(),
        vec![(field(1, "id", ValueType::int64(false)), nullable)],
    )
    .unwrap_err();
    assert_eq!(
        nullability_error.code(),
        TableBindingCode::NullabilityMismatch
    );
    assert_eq!(nullability_error.field(), Some(FieldId(1)));

    let boolean = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::boolean(false),
        HostColumnValues::Boolean(Arc::from([1])),
        HostValidity::AllValid,
    )
    .unwrap();
    let type_error = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        row_domain,
        vec![(field(2, "id", ValueType::int64(false)), boolean)],
    )
    .unwrap_err();
    assert_eq!(type_error.code(), TableBindingCode::ValueTypeMismatch);
    assert_eq!(type_error.field(), Some(FieldId(2)));
}

#[test]
fn zero_column_table_retains_explicit_row_count_and_fresh_identity() {
    let row_domain = domain(42);
    let first = BoundTable::try_new(
        InputId::try_new("empty_projection").unwrap(),
        row_domain.clone(),
        vec![],
    )
    .unwrap();
    let second = BoundTable::try_new(
        InputId::try_new("empty_projection").unwrap(),
        row_domain,
        vec![],
    )
    .unwrap();

    assert!(first.is_empty());
    assert_eq!(first.row_count(), 42);
    assert!(first.fields().is_empty());
    assert!(first.columns().is_empty());
    assert_ne!(first.owner(), second.owner());
    assert_ne!(first.version(), second.version());
}

#[test]
fn field_ids_are_scoped_by_input_table() {
    let domain_a = domain(1);
    let domain_b = Arc::new(RowDomain::try_new("customers.rows", 1).unwrap());
    let table_a = BoundTable::try_new(
        InputId::try_new("orders").unwrap(),
        domain_a.clone(),
        vec![(
            field(0, "id", ValueType::int64(false)),
            int64_column(domain_a, false, &[1], HostValidity::AllValid),
        )],
    )
    .unwrap();
    let table_b = BoundTable::try_new(
        InputId::try_new("customers").unwrap(),
        domain_b.clone(),
        vec![(
            field(0, "id", ValueType::int64(false)),
            int64_column(domain_b, false, &[2], HostValidity::AllValid),
        )],
    )
    .unwrap();

    assert_eq!(table_a.field_slot(FieldId(0)), Some(0));
    assert_eq!(table_b.field_slot(FieldId(0)), Some(0));
    assert_ne!(table_a.input(), table_b.input());
}

#[test]
fn text_binding_is_utf8_binary_typed_and_rejects_postgresql_nul() {
    let row_domain = domain(3);
    let column = BoundColumn::try_new_host(
        row_domain.clone(),
        ValueType::text(true),
        HostColumnValues::Text(Arc::from([
            "Å".to_owned(),
            "A".to_owned(),
            "hidden\0payload".to_owned(),
        ])),
        validity(&[1, 1, 0]),
    )
    .unwrap();
    assert_eq!(column.value_type(), &ValueType::text(true));
    let HostColumnValues::Text(values) = column.values() else {
        panic!("text binding must retain text storage")
    };
    assert_eq!(values[0].as_bytes(), "Å".as_bytes());
    assert_eq!(values[1].as_bytes(), b"A");

    let error = BoundColumn::try_new_host(
        Arc::new(RowDomain::try_new("text.rows", 1).unwrap()),
        ValueType::text(false),
        HostColumnValues::Text(Arc::from(["invalid\0text".to_owned()])),
        HostValidity::AllValid,
    )
    .unwrap_err();
    assert_eq!(error.code(), TableBindingCode::InvalidTextValue);
    assert_eq!(error.row(), Some(0));
}
