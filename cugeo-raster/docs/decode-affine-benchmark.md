<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decode-to-affine benchmark

`benchmarks/benchmark_decode_affine.py` is the decode-to-affine evidence
harness (named DC0 in its packets). It drives the private codec and CUDA
affine owners directly; it is not a public decode route or composition API.

The measured nvTIFF lane uses one caller-owned pitched-BIP source allocation,
one explicit non-default stream, and retained decoder and affine preparations.
The affine submission immediately follows codec submission on that stream.
There is no host completion wait between them. Timing events recorded on the
same stream delimit decode and affine device work; validation copies happen
only after the timed completion boundary. nvImageCodec's required future-host
completion cannot be isolated from submission, so that lane is explicitly
`unavailable` rather than publishing a misleading measurement.

Run both available TIFF lanes and write a packet bundle with:

```console
python3 benchmarks/benchmark_decode_affine.py --backend all \
  --warmups 5 --samples 30 --cold-samples 5 --run-groups 2 \
  --output /tmp/decode-affine.json
```

Each group preloads the fixture into the page cache outside timing, launches
five fresh processes/owners for cold samples, then launches a separate process
with five warmups and 30 recorded samples. The entire group is repeated. When
no CUDA device is visible, nvTIFF emits a schema-valid `no-device` packet
without compiling or loading the codec stack. The JPEG2000 lane emits
`unavailable` until a reusable prepared JPEG2000 decoder owner exists; its
canonical JP2 fixture identity still comes from
`tests/data/jpeg2000/SOURCE_MANIFEST.json`. This is deliberate: TIFF and
JPEG2000 share the evidence shape, but the schema never invents a common
compressed-read/staging measurement. That stage is explicitly reported as
backend-owned and unseparated from decode.

Every measured packet contains raw samples and median, p10, p90, MAD, and
count for each observable stage, plus decoded and output throughput. It retains
the complete codec and affine child receipts from every fresh owner. nvTIFF's
foreign allocation scope remains explicitly unknown (`known: false`, null
bytes); observed retained/transient high-water marks from its hard-capped
custom allocator are reported separately. Caller allocation capacities,
validation D2H traffic, compressed-byte observability, source/build identity,
and page-cache policy are explicit. Retained allocator high-water is the
maximum of prepared-creation, execution-start, and completion retention across
all raw runs; transient execution peaks remain separate. Device and pinned
custom-allocator caps and caller capacity are reported independently. Because
foreign allocator bypasses remain unknown, the packet never claims a total
memory ceiling. The exact Cargo test profile, CUDA toolkit, CUDA runtime,
nvTIFF, and nvImageCodec roots, versions, and hashes are bound into identity;
unused optional dependencies are marked not applicable. TIFF provenance binds
the upstream revision and retrieval date, local license-record hash, and the
required Copernicus notice. Pixel, status, validity,
unused validity bits, source padding, and destination padding are checked
exactly against the external GDAL oracle and affine contract before a packet
can be marked measured.

The versioned packet contract is
`benchmarks/characterization/schemas/decode-affine-packet.schema.json`.
