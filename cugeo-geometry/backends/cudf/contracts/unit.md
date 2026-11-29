# Unit

[Stage contract index](README.md).

`CUGEO_GEOMETRY_CUDF_IMPL_UNIT` owns exactly one `CUGEO_GEOMETRY_CUDF_OP_UNIT`, has no input stages and
publishes `CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS`. Its relation contains exactly one row and
zero value columns. `CUGEO_GEOMETRY_CUDF_ROW_UNIT` identifies that row independently of
value columns; the absence of columns does not mean zero rows.

An ordinary Project over Unit broadcasts its expressions over that row.
A false Filter keeps the projected field types and names with zero rows.
A constant cross join retains the other input's rows, duplicates and NULLs;
an empty input gives a typed empty join. Literal parameter CTEs use these
ordinary relation and projection contracts without a dataset binding.

Native record validation checks the zero-input/zero-output capability and
unused operation slots. `StagePlanBuilder` checks the single-operation region,
empty input list, zero-field boundary, references and ROWS output kind.
Select emits the same implementation and derives Unit's singleton fact.

The resident Frame owns dense row IDs through the existing execution stream
and query resource. Result owners preserve their normal lifetime after the
caller releases program and input handles. [Expression evaluation](expressions.md)
owns NULL propagation, errors and the distinction between canonical planning
folds and unfolded native per-row expressions.
