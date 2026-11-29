<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fixture and oracle manifests

`fixture-manifest.schema.json` is the versioned machine-readable contract for
codec and geometry fixtures. `jpeg2000/SOURCE_MANIFEST.json` is the complete
v1 template. Copy one of its fixture objects rather than inventing a narrower
format-specific record.

Each fixture records and offline-verifies:

- the encoded artifact and originating source paths plus SHA-256 values;
- source identity, provenance, revision, retrieval date, license, notice, and a
  hash of the local license record;
- a deterministic generation or mutation recipe, recipe/tool versions, seed,
  exact command, options, and hashed inputs;
- raster/container structure, including layout, blocks, compression, levels,
  selection, and metadata interpretation;
- the oracle producer version, required and observed driver, exact options,
  and pixel/status artifacts; and
- support classification, success or failure, failure phase, and destination
  mutation expectation.

Use seed `0` for a deterministic process that has no random input. Versions
are normalized with whitespace removed at the ends and case folded for
placeholder detection; `unknown`, `unspecified`, `latest`, `none`, `TBD`, and
`N/A` are rejected. Set an unused pixel or status artifact to `null`; a
successful fixture always requires a hashed pixel oracle and no expected
error. Every negative fixture requires a hashed pixel/status result or a
structured `expected_error` (`category`, optional exact `code`, and
`message_contains`). This permits open/parse/plan failures to remain fully
specified even when no status bytes exist.

An `explicit-rejection` is always a failure. Open, parse, and plan failures
must leave the destination unchanged. Mutation may be permitted only after an
enqueue, execution, or finalization failure. These constraints are enforced by
both the schema and the offline loader.

`allowed-with-notice` redistribution requires a nonblank `required_notice`.
Other redistribution modes accept either `null` or a nonblank notice.

All paths are relative to the manifest and must remain beneath the supplied
repository root. Verify fixtures without GDAL, a network, or a GPU:

```console
python scripts/fixture_manifest.py --repository-root . \
  tests/data/jpeg2000/SOURCE_MANIFEST.json
```

The complete frozen F1 covering corpus uses the stricter closed schema at
`f1/f1-corpus-v1.schema.json`. It combines a bounded checked-in compact matrix
with tracked recipes and compact oracles for ignored scalable artifacts. Its
offline gate is:

```console
python3 tools/check-f1-corpus.py
```

See `f1/README.md` for the exact GeoTIFF/JPEG2000 axes, negative semantics,
toolchain identity, regeneration commands, and the disclosed 4096
product-native-equivalent JPEG2000 large lane.

The verifier rejects malformed or duplicate-key JSON, unsupported schema
versions, missing hashes, missing or placeholder generator versions, observed
oracle drivers that differ from the required driver, incoherent failure
expectations, paths outside the root, and byte-hash mismatches (including the
license record). F1 additionally has immutable document and per-ID review
digests in the checker. Regeneration cannot rewrite those anchors; follow the
manual review/update procedure in `f1/README.md` for an intentional change.
