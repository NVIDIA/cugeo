// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::data::{
    BoundColumn, BoundTable, DataResidency, HostColumnValues, HostValidity, InputId, RowDomain,
};
use cugeo_geometry_plan::{Field, FieldId, ValueType};
use std::sync::Arc;

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn differential_table() -> BoundTable {
    let domain = Arc::new(RowDomain::try_new("differential rows", 5).unwrap());
    let nullable = HostValidity::bytes(Arc::<[u8]>::from([1, 1, 0, 1, 1]));
    let boolean = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([0, 1, 255, 1, 0])),
        nullable.clone(),
    )
    .unwrap();
    let int32 = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int32(false),
        HostColumnValues::Int32(Arc::from([i32::MIN, -1, 0, 1, i32::MAX])),
        HostValidity::AllValid,
    )
    .unwrap();
    let int64 = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int64(true),
        HostColumnValues::Int64(Arc::from([
            i64::MIN,
            -1,
            0x5555_5555_5555_5555,
            1,
            i64::MAX,
        ])),
        nullable,
    )
    .unwrap();
    let float64 = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::float64(false),
        HostColumnValues::Float64(Arc::from([
            f64::NEG_INFINITY,
            -0.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
        ])),
        HostValidity::AllValid,
    )
    .unwrap();
    BoundTable::try_new(
        InputId::try_new("differential").unwrap(),
        domain,
        vec![
            (field(40, "duplicate", ValueType::boolean(true)), boolean),
            (field(10, "i32", ValueType::int32(false)), int32),
            (
                field(30, "duplicate", ValueType::int64(true)),
                int64.clone(),
            ),
            (field(20, "f64", ValueType::float64(false)), float64),
            (field(31, "duplicate", ValueType::int64(true)), int64),
        ],
    )
    .unwrap()
}

fn semantic_rows(table: &BoundTable) -> Vec<Vec<Option<u64>>> {
    table
        .columns()
        .iter()
        .map(|column| {
            (0..table.row_count())
                .map(|row| {
                    column.is_valid(row).unwrap().then(|| {
                        let row = usize::try_from(row).unwrap();
                        match column.values() {
                            HostColumnValues::Boolean(values) => u64::from(values[row]),
                            HostColumnValues::Int32(values) => u64::from(values[row] as u32),
                            HostColumnValues::Int64(values) => values[row] as u64,
                            HostColumnValues::Float64(values) => values[row].to_bits(),
                            HostColumnValues::Text(_) | HostColumnValues::Binary(_) => {
                                panic!("fixed-width differential table contains bytes")
                            }
                        }
                    })
                })
                .collect()
        })
        .collect()
}

#[test]
fn fixed_width_differential_preserves_order_names_types_and_repeated_projections() {
    let table = differential_table();
    assert_eq!(table.row_count(), 5);
    assert_eq!(
        table
            .fields()
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>(),
        [
            FieldId(40),
            FieldId(10),
            FieldId(30),
            FieldId(20),
            FieldId(31)
        ]
    );
    assert_eq!(
        table
            .fields()
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["duplicate", "i32", "duplicate", "f64", "duplicate"]
    );
    assert_eq!(table.columns()[0].residency(), &DataResidency::Host);
    assert_eq!(table.columns()[0].is_valid(2), Some(false));
    assert_eq!(table.columns()[2].is_valid(2), Some(false));
    assert_eq!(table.columns()[2].owner(), table.columns()[4].owner());
    assert_eq!(table.columns()[2].version(), table.columns()[4].version());
    assert_eq!(semantic_rows(&table)[2], semantic_rows(&table)[4]);
    assert_eq!(
        semantic_rows(&table),
        vec![
            vec![Some(0), Some(1), None, Some(1), Some(0)],
            vec![
                Some(0x8000_0000),
                Some(0xffff_ffff),
                Some(0),
                Some(1),
                Some(0x7fff_ffff)
            ],
            vec![
                Some(0x8000_0000_0000_0000),
                Some(u64::MAX),
                None,
                Some(1),
                Some(0x7fff_ffff_ffff_ffff)
            ],
            vec![
                Some(f64::NEG_INFINITY.to_bits()),
                Some((-0.0_f64).to_bits()),
                Some(f64::MIN_POSITIVE.to_bits()),
                Some(f64::MAX.to_bits()),
                Some(f64::INFINITY.to_bits())
            ],
            vec![
                Some(0x8000_0000_0000_0000),
                Some(u64::MAX),
                None,
                Some(1),
                Some(0x7fff_ffff_ffff_ffff)
            ],
        ]
    );
}

#[test]
fn zero_row_and_zero_column_relations_keep_independent_shape_facts() {
    let zero_rows = Arc::new(RowDomain::try_new("zero rows", 0).unwrap());
    let zero_row_column = BoundColumn::try_new_host(
        zero_rows.clone(),
        ValueType::int64(false),
        HostColumnValues::Int64(Arc::from([])),
        HostValidity::AllValid,
    )
    .unwrap();
    let zero_row_table = BoundTable::try_new(
        InputId::try_new("zero rows input").unwrap(),
        zero_rows,
        vec![(field(1, "value", ValueType::int64(false)), zero_row_column)],
    )
    .unwrap();
    assert_eq!(zero_row_table.row_count(), 0);
    assert_eq!(zero_row_table.len(), 1);

    let zero_columns = BoundTable::try_new(
        InputId::try_new("zero columns input").unwrap(),
        Arc::new(RowDomain::try_new("five rows", 5).unwrap()),
        vec![],
    )
    .unwrap();
    assert_eq!(zero_columns.row_count(), 5);
    assert!(zero_columns.is_empty());
}
