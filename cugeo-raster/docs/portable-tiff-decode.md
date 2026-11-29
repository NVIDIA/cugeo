<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Portable TIFF reader contract

The native TIFF parser remains the container and metadata authority. Portable
pixel decode is an owned codec leaf: `weezl` 0.1.12 decodes TIFF LZW and
`miniz_oxide` 0.9.1 decodes zlib-wrapped Deflate (TIFF compression values 8
and 32946). GDAL and libtiff are fixture oracles only and are never runtime
backends or fallbacks.

## Page subdatasets

This contributor reference defines the required discovery and read behavior
for multi-page TIFF and BigTIFF. The implementation does not yet expose TIFF
page discovery or reopening. The initial profile covers local files whose
pages use the [existing native host read profile](#supported-execution) and
have self-contained metadata. The profile admits SubIFDs as overviews or
masks. A SubIFD with an independent image role is outside this profile, as
are metadata sidecars, remote and virtual files, page writing and CUDA
page decoding.

### Page identity and discovery

Use a page's one-based position in the top-level TIFF image file directory
(IFD) chain. SubIFDs do not contribute to that position. A discoverable page
has NewSubfileType absent, zero or equal to FILETYPE_PAGE. Reduced-resolution
and mask directories are excluded from discovery. A top-level overview or
mask still occupies a position in the chain. For example, a chain containing
an image, an overview and another image yields page identifiers 1 and 3.
Only advertise subdatasets if GDAL's page classification finds at least two
pages. The catalog's existing raster view remains the default image.

Rust, C and C++ discover typed identifiers in ascending directory position
and open a selected page directly from its identifier. An identifier contains
the UTF-8 path and positive one-based uint32 directory position. Rust and C++
return owned paths. C writes fields and the path into caller-owned storage.
The C path-size query includes the terminating NUL, and insufficient capacity
returns code 3. Opening borrows the caller's input path for the call.
Discovered identifiers carry an absolute local path and remain usable after
the original reader closes or the working directory changes.

Python exposes a fresh `list[str]` through `subdatasets`, using
`GTIFF_DIR:<index>:<path>` names. Match Rasterio 1.4.4's string sort of the
decimal metadata keys. This can place directory 10 ahead of directory 2.
A single-image TIFF and a selected page expose empty lists. Subdataset access
on a closed reader raises its existing closed-object `ValueError`. A list
returned before closing remains usable.

When discovery returns names, `tags(ns="SUBDATASETS")` raises unsupported
code 2 until the raw name and description domain is exposed. A reader that
establishes that the domain is absent returns an empty dictionary.

For an admitted file, discovery advertises the complete reference page set.
If a file has multiple reference pages and any has an unsupported host read
or metadata profile, discovery returns unsupported code 2. A direct open
validates its selected page independently. An unsupported sibling page does
not disable ordinary default-image access or selected-page reads.

### Reopening and reads

Python accepts the exact uppercase prefix and a positive decimal uint32 index
without a sign, leading zeroes or whitespace. The prefix and index delimiters
precede the entire path, so spaces and colons within the path are literal.
Names use an unquoted, nonempty UTF-8 local path without NUL. Relative paths
in direct names or typed identifiers resolve against the working directory
at open time. Both entry points use one native validation and open operation.
Opening a discovered name uses the file present at that path at open time.

Missing fields, empty paths, NUL and a directory position outside the actual
chain receive invalid-argument code 1. Unsupported syntax or meaning,
including GDAL's directory-offset syntax, noncanonical reference-accepted
spellings, remote and virtual paths, and selection of an overview or mask as
a page, receives unsupported code 2. Missing or unreadable files and corrupt
directory chains retain the existing typed file and TIFF parser failures.
Preserve bounded directory traversal and checked offset validation.

The native TIFF source owns mapping the directory position to the selected
IFD and deriving its metadata. Ordinary indexed and windowed host reads use
the selected page's dimensions, bands, dtype, transform, CRS, nodata and
pixels. An absent selected-page field keeps its ordinary absence semantics.
It does not inherit a value from the first page. Reuse ordinary read,
caller-buffer and host residency contracts. A requested device route without
page support returns unsupported code 2. A selected reader owns its source
independently of the identifier and the original reader.

An explicit page open exposes the selected IFD and its associated overview
and mask SubIFDs. Image index zero is the selected page, and
`metadata.images` and per-read image indexes are scoped to that page's
directory set. The reader uses only those associations under
the existing mask and overview rules. This applies to explicit directory 1
as well as later pages. Other top-level directories and the base file's
`.msk` and `.ovr` sidecars supply no masks or overviews to the selected reader.
Page selection does not invoke automatic overview selection.

### Reference validation

Use [GDAL 3.8.4's GeoTIFF driver](https://github.com/OSGeo/gdal/tree/v3.8.4/frmts/gtiff)
and [Rasterio 1.4.4's discovery accessor](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_base.pyx#L1079).
Record the Rasterio 1.4.4 build linked to GDAL 3.8.4 used for qualification. Compare names
after absolute-path normalization, and compare page metadata and pixels
exactly within the admitted profile. Controlled classic TIFF and BigTIFF
fixtures distinguish page pixels and grids and include an intervening
overview or mask, a single image, and enough directories to exercise
double-digit ordering. Compare the directory inventory and available masks
and overviews for explicit opens of directory 1 and a later page. Cover
page-owned mask and overview SubIFDs, intervening top-level directories,
and base-file sidecars that a plain open may use. Cover direct and
discovery-based opens, paths with
spaces and colons, retained identifiers, typed errors and an intentionally
wrong page-index or pixel expectation that fails. GDAL and Rasterio are
development references.

## Supported execution

The ordinary Rust, C, C++, and Python native-host surfaces use the same route.
The stable backend identifier remains `native-tiff-uncompressed` for API
compatibility; the read plan's separate compression field is authoritative
for whether that native route executes uncompressed, LZW, or Deflate storage.
They accept strips or tiles, contiguous or separate planar storage, either
TIFF byte order, explicit image-directory/overview indices, and caller-owned
positive-stride BIP, BIL, BSQ, or valid general layouts. Edge blocks are
decoded at their physical stored dimensions and clipped only while scattering
the requested window.

Predictor 1 is accepted for every native sample type already supported by the
host reader: UInt8, UInt16, Int16, Int32, Float32, and Float64. Horizontal
predictor 2 is accepted only for homogeneous 8-, 16-, or 32-bit integer
samples. Floating-point predictor 3 is accepted only for homogeneous Float32
or Float64 samples. Its byte-plane accumulation and unshuffle are bounded to
one decoded row and preserve the file's declared byte order until the existing
native-endian conversion. Samples are returned in host byte order with their
declared scalar type and native band order.

No color conversion, alpha compositing, mask application, nodata replacement,
or scale/offset operation is implicit. Photometric interpretation, extra
samples/alpha, mask IFDs, nodata, scale/offset, georeferencing, and overview
roles remain separately inspectable metadata. An overview or mask is read only
when its image index is selected explicitly.

Planning validates the complete image/window geometry, chunk count and file
ranges, destination shape/type/positive strides/extent, supported compression
and predictor, and bounded decoded-chunk size before caller memory is touched.
Execution retains at most one compressed chunk and one decoded chunk plus a
one-byte overrun guard for scalar reads. Predictor 3 additionally retains one
exact decoded-row scratch region; an extent mismatch rejects before predictor
execution. Read-many reserves compressed, decoded, and applicable predictor-row
arenas in its reusable plan and performs no successful-execution heap
allocation. Reported codec scratch is a non-additive subset combining those
arenas, the one-byte guard, and applicable fixed retained codec-owner state.
The decoded arena and guard are charged to the payload arena; applicable fixed
owner state is charged to workspace bytes and its allocation count. Together
they form `codec_scratch_bytes` and contribute to the exact minimum budget and
total retained requested bytes. Codec owners are retained only when their
compression is present. A corrupt stream can fail after an earlier scalar chunk
was written, as recorded by the fixture manifest, but failure is returned and
is never reported as successful completion. Read-many decodes before its atomic
scatter gate, so a failed subbatch does not publish partial destination bytes.

## Qualification boundary

The frozen F1 independent GDAL/libtiff oracle matrix qualifies every required
portable lane: classic TIFF and compressed BigTIFF; both byte orders; strips
and tiles; contiguous and separate planar data; UInt8, UInt16, and Float32;
one, three, and four bands; none, LZW, and Deflate compression; predictors 1,
2, and 3; base images and an explicit compressed overview; and full, odd,
edge, and physical-boundary-crossing selections. Exact oracle comparisons run
through both the Rust and Python host surfaces with positive-stride destination
coverage. Reusable read-many predictor-3 execution is checked against the same
oracle twice through the same retained plan and codec owners, with distinct
destination sentinels, an exact minimum capacity, and a one-byte-below
rejection. The window selects two physical tiles, so the frozen codec-scratch
decomposition is twice 16,384 decoded tile bytes plus a one-byte expansion
guard and a 256-byte predictor-row scratch per tile, then one 43,296-byte
retained Deflate owner charge, totaling 76,578 bytes.

The F1 negative lanes cover truncation, corrupt byte counts, unsupported
compression, and out-of-bounds requests without destination mutation or
fallback. ZSTD, PackBits, and JPEG-in-TIFF remain explicit non-target probes.

Remaining gaps in the portable floor include
compressed signed sample fixtures, compressed masks and alpha/radiometry
application (which remain non-implicit by contract), broader malformed-input
and fuzz coverage, additional predictor-3 Float64 oracles, PackBits, ZSTD,
JPEG, and JPEG2000-in-TIFF support, and performance or memory-pressure behavior
outside the representative local corpus.

## Performance

[portable-tiff-performance.md](portable-tiff-performance.md) records
development measurements of generated 256-, 1024-, and 2048-square
LZW/Deflate lanes across strips and tiles, both byte orders, and predictors 1
and 2, with exact oracle output and minimum-capacity behavior. It makes no
comparator, speedup, routing, device-decode, or zero-copy claim.
