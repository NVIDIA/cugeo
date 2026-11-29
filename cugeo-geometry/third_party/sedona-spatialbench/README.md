# Apache Sedona SpatialBench

Upstream: <https://github.com/apache/sedona-spatialbench> (Apache License 2.0).
`LICENSE` and `NOTICE` are upstream's files at commit
`02572d236839e91a02625ea7c0b0e607452c3556`. They are byte-identical at the other
two commits the fixtures cite, `2c88536a24b3c34c13cc93a465e9e7c199128833` and
`68fbe5d648f58b7f1ef3895cbb7a15e87d3097e4`.

No SpatialBench source code or data generator is copied. The repository tracks
SpatialBench's published query text and SF1 answers, the SF1 building polygons
that two Q9 test fixtures carry as operands, and the files derived from them.

| Upstream path | Commit | Used by |
| --- | --- | --- |
| `spatialbench-queries/print_queries.py` (Q1, Q2, Q6, Q7, Q8) | `2c88536a24b3c34c13cc93a465e9e7c199128833` | query text |
| `spatialbench-queries/print_queries.py` (Q3) | `68fbe5d648f58b7f1ef3895cbb7a15e87d3097e4` | query text |
| `spatialbench-queries/print_queries.py` (Q5, Q9, Q12) | `02572d236839e91a02625ea7c0b0e607452c3556` | query text |
| `benchmark/answers/sf1/q1.csv` to `q12.csv` | `02572d236839e91a02625ea7c0b0e607452c3556` | expected answers |
| `spatialbench-data/v0.1.0/sf1/building/` generated table | none; written by SpatialBench's data generator | Q9 operand polygons |

Each answer CSV has the same bytes at all three commits. Q4, Q10 and Q11 record no
query revision; their query files match the text at the commits above.

## Fixture directories

`F` is `cugeo-geometry/crates/execution/tests/fixtures`. `N` is the
query number.

| Path | Class |
| --- | --- |
| `F/spatialbench-qN/qN.sql`, Q1 to Q12 | Copied query text. Verbatim for Q1, Q2, Q5 to Q10 and Q12; Q3 is verbatim at the Q3 commit above; Q4 and Q11 differ only in layout and a trailing semicolon, and their header names the query they modify |
| `F/spatialbench-qN/sf1-expected.tsv` for Q1, Q2, Q3, Q6, Q7, Q8, Q10, Q12 | Decoded from upstream's `qN.csv`: the same fields joined by tabs |
| `F/spatialbench-q5/sf1-expected.tsv` | Derived: keys, order and counts are upstream's; the area column is recomputed with PostGIS and timestamps are rewritten to ISO-8601 with microseconds |
| `F/spatialbench-q9/sf1-expected.tsv` | Derived: keys and row order are upstream's; the area, overlap and IoU columns are recomputed with PostGIS and GEOS |
| `F/spatialbench-qN/sf1-expected.json`, Q1 to Q12 | cuGeo-authored provenance record that also carries answer values (rows, `first_row`, `last_row` or the count) taken from upstream's answer, or from the recomputed Q5 and Q9 TSV |
| `F/spatialbench-q4/sf1-limits-expected.json` | Derived: row counts and digests of results computed over the SF1 tables for three `LIMIT` values |
| `F/spatialbench-q9/small-expected.json` | cuGeo-authored |
| `F/spatialbench-qN-local-files/qN.sql`, N in 1, 3, 5, 6, 7, 8, 9, 10, 12 | Copied query text, as in `F/spatialbench-qN/qN.sql` |
| `F/spatialbench-qN-local-files/catalog.json` | cuGeo-authored; the `sql` field holds copied query text |
| `F/spatialbench-qN-local-files/renamed-*.sql` | cuGeo-authored rewrites of the query with other identifiers; derived from its structure |
| `F/spatialbench-qN-local-files/*.parquet` | cuGeo-authored synthetic rows, written by `tools/spatialbench_q*_file_fixture.py` where one exists; not generator output. Column names follow SpatialBench's schema |
| `F/spatialbench-qN-local-files/*expected.json` | cuGeo-authored; computed by the fixture oracle over the synthetic rows |
| `F/spatialbench-q10-large-offsets/` | cuGeo-authored; `generate.py` widens the Q10 local-file Parquet types |
| `F/spatialbench-streamed-top-k/` | cuGeo-authored synthetic data, generator and expected results |

## Other tracked files with SpatialBench material

Found by the search described under "Search method". Paths are relative to
`cugeo-geometry/`.

| Path | Material |
| --- | --- |
| `backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv` | Derived: the SF1 building polygons of the Q9 answer's pairs, and the answer's keys and areas |
| `backends/cuda/tests/geometry/fixtures/geometry-overlay-order.tsv` | Derived: the same 44 SF1 building polygons as the operands of its `q9-*` rows (copied from the file above by `tools/geometry_overlay_order_oracle.py`), with overlay results computed from them |
| `docs/site/_static/spatialbench-q5.html` | Q5 query text and five SF1 answer rows |
| `docs/site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md` | Q8 query text |
| `tools/spatialbench_generalization/cases/` | `canonical/` copies the queries, `mutate-*/` edits them, and 29 `novel-*/` cases adapt them. Each copy or adaptation names its query in its header, except the canonical copies whose SHA-256 the fixtures above pin; `tools/spatialbench_generalization/NOTICE` attributes them all |
| `crates/cases/tests/fixtures/admission_probes/` `spatialbench-q*.sql`, `knn-*.sql`, `aggregate-q5.sql`, `pair-metric-q7-rides.sql`, `pair-metric-q9-footprints.sql`, `point-region-q4-p-limit37.sql` | Copied query text, or an edit of it; `spatialbench-q4.sql` and `spatialbench-q11.sql` are the Q4 and Q11 fixture text and carry its header |
| `crates/execution/tests/fixtures/region-pair-families/q9.sql` | Copied Q9 query text |
| `crates/execution/tests/spatialbench/`, `crates/execution/tests/support/spatialbench_*.rs`, `crates/sql/tests/spatialbench/`, `tests/qualification/test_spatialbench_*.py`, `tools/spatialbench_q*_file_fixture.py` | cuGeo-authored test and generator sources; those that embed query text or answer values do so from the files above |
| `crates/cases/tests/cases/normalize_tripwire.rs`, `crates/cases/tests/stage_select/stage_select_{constant_columns,knn_top_k,streaming}.rs`, `crates/execution/src/query_cli/tests.rs`, `crates/execution/src/file_query/scan_row_filter_tests.rs`, `crates/execution/tests/file_query_adapter/{queries,loading_and_release,refusals_and_retries,projection_pair_and_knn_bindings}.rs`, `crates/execution/tests/live/query_session_live.rs`, `crates/execution/tests/planning/region_partition_plan.rs`, `crates/execution/tests/fixtures/streamed-edges/zone-point-rows-contains-scalar.sql`, `crates/execution/tests/fixtures/streamed-edges/mixed-manifest.json`, `crates/sql/tests/frontend/{source_catalog,frontend_gaps}.rs`, `backends/cudf/tests/fixtures/stage_oracle/{oracle_pair_cases.py,stage_oracle.inc}` | cuGeo-authored sources that embed query text, whole or adapted (alias renamed, predicate or literal changed) |

## Search method

The inventory lists the files that the three searches below found, run over
every tracked text file at the revision that adds this README.

- **Query text.** Each query of every benchmark class (SpatialBench, SedonaDB,
  DuckDB, Databricks) in upstream's `print_queries.py` at the three commits was
  read by parsing the file, never by running it. Query and file text were
  normalized by dropping SQL comments, case, quote characters, `;` and Rust
  string continuations, converting `\n` escapes to line breaks, and stripping
  HTML tags, then cut into tokens. A file is listed when at least 40% of an
  upstream query's six-token windows occur in it. Whole copies and adaptations
  with a renamed alias or a changed predicate or literal score above that;
  unrelated queries over the same tables score below it, so a query that only
  resembles one in shape is not listed.
- **Answer values.** Floating-point and text values of each upstream answer CSV,
  at least two distinct values in one file; short common floats were discarded
  after reading the matches.
- **Q9 operands.** The 44 polygons of the Q9 pairs, searched as hex in either
  case and as raw bytes, in text and binary files.

Not searched: query text split across files or built by code at run time,
SQL in Parquet metadata or other binary files, material that is only a fragment
below the threshold, and upstream sources other than `print_queries.py` and the
answer CSVs, such as upstream's documentation or its other query
implementations. Run the same searches before relying on the inventory after the
tree changes.

Files that only name SpatialBench for its schema, query numbers, repository or
revisions, and fall below these searches, are cuGeo-authored.
