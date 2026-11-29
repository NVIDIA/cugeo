# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuDF attribute ingress through device arrays and schema-only adaptation."""


def _canonical_table(table):
    """Copy sliced validity/string views on the producer resource and stream.

    Fixed-width views without masks retain their original storage. The returned
    table owns each conversion and borrows every unaffected column.
    """
    import pylibcudf as plc

    columns = table.columns()
    normalized = [column.copy() if column.offset() and
                  (column.null_mask() is not None or column.type().id() == plc.types.TypeId.STRING)
                  else column for column in columns]
    return (plc.Table(normalized, num_rows=table.num_rows())
            if any(a is not b for a, b in zip(columns, normalized)) else table)


def register(session, frame, *, copy, producer_stream):
    from . import RegisteredTable, _missing_capability

    if type(copy) is not bool:
        raise TypeError("copy must be a bool")
    import cudf

    if not isinstance(frame, cudf.DataFrame):
        raise TypeError("table_from_cudf needs a cudf.DataFrame")
    labels = list(frame.columns)
    if any(not isinstance(name, str) for name in labels):
        raise TypeError("cuDF column labels must be text")
    if len(set(labels)) != len(labels):
        raise ValueError("cuDF column labels must be unique")
    session._native.prepare_cudf_producer(producer_stream)

    import pyarrow as pa

    table, metadata = frame.to_pylibcudf()
    if not labels:
        import pylibcudf as plc

        table = plc.Table([], num_rows=len(frame))
    table = _canonical_table(table)
    schema_capsule, array_capsule = table.__arrow_c_device_array__()
    schema = pa.Schema._import_from_c_capsule(schema_capsule)
    names = list(metadata["columns"])
    if names != labels or len(schema) != len(labels):
        raise ValueError("cuDF producer schema does not match its column labels")
    fields = []
    for field, name, dtype in zip(schema, names, frame.dtypes):
        storage = field.type
        if getattr(dtype, "tz", None) is not None:
            storage = pa.timestamp(dtype.unit, tz=str(dtype.tz))
        if isinstance(dtype, (cudf.Decimal32Dtype, cudf.Decimal64Dtype, cudf.Decimal128Dtype)):
            storage = pa.decimal128(dtype.precision, dtype.scale)
            if pa.types.is_decimal32(field.type):
                storage = pa.decimal32(dtype.precision, dtype.scale)
            elif pa.types.is_decimal64(field.type):
                storage = pa.decimal64(dtype.precision, dtype.scale)
        if isinstance(dtype, cudf.CategoricalDtype) or pa.types.is_binary(storage) or pa.types.is_large_binary(storage):
            error = _missing_capability(f"cuDF attribute {name!r} ({dtype}) has no supported representation")
            error.stage = "input_load"
            raise error
        fields.append(pa.field(name, storage, nullable=field.nullable, metadata=field.metadata))
    adapted = pa.schema(fields, metadata=schema.metadata)
    owner = (frame, table, metadata, schema, adapted, producer_stream)
    return RegisteredTable(session._native.register_cudf_array(
        adapted.__arrow_c_schema__(), array_capsule, owner, copy))
