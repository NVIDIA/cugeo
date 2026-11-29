# nanoarrow

A native cugeo-geometry-cudf build compiles Apache Arrow nanoarrow 0.8.0, the release
libcudf 26.10.02 vendors, from its source release archive. The archive's URL
and SHA-256 are pinned in
[backends/cudf/dependencies/source-archives.lock](../../backends/cudf/dependencies/source-archives.lock);
no nanoarrow source is copied into this repository. `LICENSE.txt` and
`NOTICE.txt` are the archive's. The archive's `thirdparty/flatcc` is the
flatcc runtime, whose license is in [../flatcc](../flatcc/README.md).
