<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python exception and warning contract

This reference defines failure presentation for admitted ordinary raster
operations. `cugeo.raster.errors` exports the selected exception hierarchy and
warning categories below. Ordinary readers preserve body failures when cleanup
also fails. Admitted RGBA mask reads present native nodata-shadow facts through
standard Python warnings. Georeference initialization warning emission remains
unavailable. The
[Python facade](python-api.md) describes delivered operations.

## Compatibility and ownership

Under the required interface, applications substitute selected imports from `rasterio.errors` with imports
from `cugeo.raster.errors`. cuGeo owns these classes: a handler for a Rasterio
class does not catch a cuGeo exception. Selected names and built-in ancestry
are required; identical complete Rasterio method resolution orders are not.
There is no Rasterio runtime dependency or GDAL runtime fallback.

[_ffi/errors.py](../cugeo/raster/_ffi/errors.py) owns the single class
definitions and native translator. Public `errors` re-exports that owner's
selected public types; it creates no classes or translator. The package root
exports the `errors` namespace. Existing root `CugeoRasterError` and
`UnsupportedError` exports refer to the same definitions. Other selected
names are accessed through `errors`; there is no root `WindowError` alias.

The [shared CRS authority](crs-contract.md#shared-authority) remains separate.
Required identity is `cugeo.raster.CRS is cugeo.proj.CRS`. Direct shared CRS
construction and methods retain cugeo-proj's exceptions. A raster-native
failure retains the raster mapping and code; Python never reconstructs a
shared CRS subtype from raster diagnostic text. A selected raster `CRSError`
handler does not catch direct shared CRS construction errors. `ValueError`
covers corresponding invalid-definition errors from both interfaces; it does
not cover every shared CRS capability failure.

## Selected types

The following table specifies immediate bases. It admits no additional
operation merely because its exception has a name.

| Name in `errors` | Bases | Meaning |
| --- | --- | --- |
| `CugeoRasterError` | `RuntimeError` | Common custom raster failure |
| `RasterioError` | `CugeoRasterError` | Selected ordinary operation failure |
| `RasterIOError` | `RasterioError`, `OSError` | Dataset cannot be opened, accessed or read |
| `CRSError` | `CugeoRasterError`, `ValueError` | Explicitly classified raster CRS interpretation failure |
| `RPCError` | `CugeoRasterError`, `ValueError` | Explicit invalid RPC argument/model at a raster operation boundary |
| `WindowError` | `CugeoRasterError` | Window helper failure under the window contract |
| `WindowEvaluationError` | `CugeoRasterError`, `ValueError` | Contextual window evaluation failure where the owning operation specifies it |
| `DatasetIOShapeError` | `RasterioError` | Native dataset caller-buffer shape or accessible extent mismatch |
| `UnsupportedOperation` | `UnsupportedError`, `RasterioError` | An exposed method is incompatible with the dataset's open mode |
| `WarpOptionsError` | `RasterioError` | Invalid native warp options identified as such |
| `WarpOperationError` | `RasterioError` | Admitted warp execution fails |
| `UnsupportedError` | `CugeoRasterError` | Valid request needs unsupported meaning or a missing capability |
| `DriverCapabilityError` | `UnsupportedError`, `RasterioError`, `ValueError` | A selected driver cannot provide a valid requested creation capability |
| `ResourceLimitError` | `CugeoRasterError` | Established allocation, capacity or resource-budget exhaustion |
| `NotGeoreferencedWarning` | `UserWarning` | Source georeferencing is proven absent |
| `NodataShadowWarning` | `UserWarning` | Nodata masks shadow alpha on an admitted mask-read path |

`RasterioIOError` is an alias to the identical `RasterIOError` class. Public
examples use `RasterIOError`; either imported name catches the same failures.
The `RasterioError` base retains its name.

`WindowError` retains its direct cuGeo base even though Rasterio puts its
namesake under `RasterioError`. `UnsupportedError` retains its existing base.
`UnsupportedOperation` and `DriverCapabilityError` retain capability
classification while supporting the selected `RasterioError` handler.
The hierarchy contains no CLI, environment, VRT, vector or statistics classes.
Built-in preflight exceptions and ordinary Python `MemoryError` remain their
original types. Existing specialized receipt errors, including
`OrthorectifyFileError` and `ReadBatchError`, retain their operation contracts;
their presence does not erase a known capability or resource classification.

For the selected exceptions raised by admitted ordinary raster operations,
the required attributes and optional receipt are:

| Attribute | Required value |
| --- | --- |
| `code` | Unchanged native raster integer for a native failure; otherwise `None`, except a binding admission explicitly assigned a numeric code by its operation contract |
| `context` | An owned mapping containing `operation`, the binding's semantic operation name, and only established diagnostic facts |
| `receipt` (optional) | The operation's supplied receipt, including partial results; absent or `None` when no receipt is supplied |

Context may contain a source path, band, requested window, required/available
capacity or originating subsystem code when the owner supplies that fact.
It must not infer values from the message, pretend unknown counts are zero,
or require a new attribution system. A receipt keeps its existing type and
meaning; its presence does not certify successful execution or complete
output. Ordinary built-ins need no synthetic raster attributes. `OSError.errno`
is not the raster `code`. Native messages remain diagnostic, without exact
text stability. Preserve original causes and tracebacks when normalization or
translation wraps an exception; use standard Python exception chaining.

Advanced errors retain their existing `.results`, receipt and context
contracts. Operation context is required there only where its owner
establishes it. This contract adds no attribution requirement across advanced
error sites.

## Numeric classification

The [native header](../include/cugeo/raster/raster.h),
[Rust errors](../src/error.rs) and [FFI owner](../src/ffi/common.rs) define the
primary codes. These numbers retain their meanings across Python translation.
A call-site context can refine a code only when that call identifies the
semantic cause unambiguously.

| Native result | Required presentation |
| --- | --- |
| 0 `SUCCESS` | No exception |
| 1 `INVALID_ARGUMENT` | Selected CRS/RPC/window/warp-options class only for that established cause; otherwise retain `CugeoRasterError`, code 1 |
| 2 `UNSUPPORTED` | `UnsupportedError`; `UnsupportedOperation` for an established wrong-mode operation, or `DriverCapabilityError` for an established driver capability failure |
| 3 `BUFFER_ERROR` | Caller-buffer failure; `DatasetIOShapeError` only for established ordinary image shape/extent failure |
| 4 `IO_ERROR` | `RasterIOError` for dataset/storage access; an identified warp execution failure can use `WarpOperationError` |
| 5 `CUDA_UNAVAILABLE` | Preserve the existing CUDA-entry-point missing-capability mapping to `UnsupportedError`, code 5 |
| 6 `CUDA_ERROR` | Device/runtime failure retaining code 6; `WarpOperationError` in an identified warp execution context; no inferred OOM |
| 7 `WOULD_BLOCK` | Preserve the owning try/admission API's busy or pending behavior; never relabel contention as exhaustion |
| 8 `RESOURCE_LIMIT` | `ResourceLimitError` for a typed allocation, addressable-size or resource-budget refusal |
| 255 `INTERNAL_ERROR`, or unknown nonzero integer | `CugeoRasterError` with that integer, never success, unsupported or a guessed retryable class |

Rust represents resource causes as `Error::ResourceLimit(String)`, mapped to
native `RESOURCE_LIMIT` (8). Caller-buffer failures retain `Error::Buffer`
and native `BUFFER_ERROR` (3). The C error record retains its size, code and
message fields without a layout change. Short band-metadata scratch is a
caller-buffer failure, not an ordinary image-shape failure.

`ResourceLimitError` requires a checked addressable-size limit, a configured
resource budget/capacity refusal or an actual allocator exhaustion result.
Busy admission retains its successful pending/WOULD_BLOCK behavior. Generic
CUDA failures do not imply exhaustion. Binding output-size admission uses
code 8 and `context['origin'] = 'binding'`. Provider NumPy/CuPy allocation
exceptions retain their provider's type.

Operation-specific compressed-snapshot limits retain their codec policy,
including scalar `compressed-file-too-large` rejection and low-level code 3.
The ordinary JPEG2000 batch compressed-snapshot limit raises generic
`CugeoRasterError`, code 3. Suggested-output coefficient/scale representation
failures retain code 3; dimension/count overflow uses code 8.
No additional compressed-input or encoder-status policy is established here.
A mismatched native error record fails closed to `CugeoRasterError`, retaining
the result integer and record diagnostics. Unknown result integers remain
generic errors with their original numbers.

## Operation boundaries and preflight

| Situation | Required behavior before execution |
| --- | --- |
| Wrong Python representation or numeric protocol | Existing `TypeError`; preserve a protocol exception where its type contract requires propagation |
| Band index outside `1..count` | `IndexError` |
| Empty indexes, invalid rank/dimensions, malformed output shape/dtype/strides, conflicting arguments | Existing `ValueError` preflight; a dtype spelling rejected by a dtype constructor retains its `TypeError` |
| Missing path, unreadable or corrupt admitted dataset | `RasterIOError`; preserve a native code when supplied |
| Pixel read on a closed reader | `RasterIOError`, binding-only `code=None`, before decode or submission |
| Exposed wrong-mode operation, including a writer read | `UnsupportedOperation`, retaining `UnsupportedError` classification and code 2 where assigned by the operation contract; before mutation |
| Unknown mode or conflicting open arguments | Existing `ValueError`; wrong mode argument type is `TypeError` |
| Well-formed unsupported format, layout, resampler or serialization | `UnsupportedError`, preserving the operation's numeric capability code |

Ordinary `read` follows the
[effective destination dtype rules](array-contract.md#types-and-numerical-rules).
Boolean and nonnumeric outputs raise `TypeError`. Recognized unsupported
numeric types, including `float16`, and non-native byte order raise
`UnsupportedError`, code 2, with binding-origin context. Admitted native
destinations convert from source storage. These checks precede pixel execution;
unchanged-dtype lower-level APIs retain their own admission rules.

Preflight is the validation and admission possible before pixel execution.
It leaves caller outputs unchanged and submits no work for that request.
It does not promise validation without opening a source or inspecting metadata.
An exposed writer read raises `UnsupportedOperation`, code 2. This is a
subclass refinement of the capability refusal and adds no writer read method
or execution support.
No universal ordering among independent invalid arguments is imposed.
A recognized but unimplemented feature is unsupported, never invalid merely
because the implementation lacks it. Existing generic CUDA paths remain
available when an optimized strategy declines.

The [window contract](window-contract.md#error-ownership) owns exact window
conditions. Unsupported outer forms and wrong endpoint types raise `TypeError`;
malformed inner row/column structure and missing slice sizes raise
`WindowError`; negative lengths and nonfinite evaluation raise `ValueError`.
Do not replace those settled helper errors with `WindowEvaluationError`.
Valid unimplemented window execution is a capability refusal.

Source metadata corruption is distinct from explicit CRS/RPC input validation.
Malformed admitted container/catalog storage is native I/O failure, code 4.
The [raster CRS mapping](crs-contract.md#writer-and-operation-admission)
retains code 1 for a stored CRS definition rejected at the CRS interpretation
boundary; this does not reclassify every malformed file as `CRSError`.
Explicit invalid raster CRS/RPC input uses its identified class; direct
shared CRS calls retain their shared types. Missing source metadata is not
invalid caller input and cannot be converted to a default after a parser
failure. Valid but unimplemented metadata interpretation remains unsupported.
RPC value/transform admission belongs to its semantic owner.

The [warp contract](warp-contract.md) owns conflicting georeferencing,
resampler admission and destination requirements. Python argument conflicts
retain their selected built-ins. Invalid native warp options use
`WarpOptionsError` only when established; execution failures use
`WarpOperationError` without overriding known capability/resource failures.
Per-pixel outside coverage, nodata and coordinate-failure statuses are not
whole-call exceptions. Existing documented resampler differences remain in
force; the exception names add no warp capability.

Closing a reader prevents new pixel reads. It does not invalidate returned
arrays, copied metadata mappings, strings or shared CRS values. Accessors
that still need a live source follow their own lifetime contract; no blanket
closed-state rule is imposed on every metadata method. Detached metadata
lifetime is not permission to access a released native handle.

## Partial execution and cleanup

After execution starts, failure can leave partial caller output. Supplied
receipts retain completed/failed work and known mutation or drain facts.
There is no new rollback, file transaction, synchronization or automatic
retry guarantee. A missing receipt is not proof that nothing ran.
[Array completion](array-contract.md#file-read-allocation-and-completion)
and native execution owners govern observation, retention and safe draining.

For ordinary construction and context-manager cleanup:

- On successful body execution, a cleanup failure propagates.
- If construction, a warning promoted to error, or the context body already
  failed, preserve that primary exception. A secondary cleanup failure must
  remain observable through Python chaining or an attached cleanup exception;
  it must not replace the primary class, code or receipt.
- Release safely acquired resources on failed construction and attempt the
  owner's required cleanup on context exit. Successful cleanup does not
  suppress the primary error.

These rules do not authorize releasing live resources after a failed drain.
The [advanced lifecycle](jpeg2000-prepared-lifecycle.md#owners-and-state-transitions)
retains retryable fallible-close ownership and terminal fail-stop behavior
where safe reclamation cannot be established. Native handles, backing owners
and resource charges survive as that owner requires. Error presentation adds
no device-wide wait or unconditional completion wait. The
[writer lifecycle](raster-writing.md#lifecycle) owns publication and abort;
this contract does not move publication to construction or context cleanup.

## Warning conditions and filters

`NotGeoreferencedWarning` is emitted once during ordinary reader metadata
initialization when native facts prove affine, GCPs and RPCs all absent.
A stored identity affine is present; an ordinary identity fallback is not.
Known GCP or RPC presence suppresses the warning without granting any
transformation capability. Unknown/uninspected presence is not absence:
suppress this warning until all three absence facts are established.
The warning categories are importable. The native georeference record lacks the required GCP-presence fact,
and the ordinary warning emission path is absent. Repeated transform
access and ordinary pixel reads do not re-emit initialization warnings.
Writer warnings use the creation/publication boundary set by the writer
lifecycle owner; a reader rule does not decide writer timing.

`NodataShadowWarning` applies when an admitted mask-read path uses nodata
masks in the RGBA/alpha case established by the native mask-source owner.
Opening that dataset, inspecting metadata and reading unmasked pixels do not
emit it. Explicit masks take their precedence from the
[mask contract](dataset-mask-contract.md#source-discovery-and-precedence);
Python does not choose mask sources again or infer them from pixel values.

For the canonical four-band RGBA dataset with nodata on every band, Rasterio
1.4.4 emits four warnings per mask-read invocation under an `always` filter.
Its scan covers the dataset's band mask flags, even for a scalar selection,
alpha-only selection or repeated indexes. Repeating a selected index does
not multiply the scan; a subsequent call emits again. `dataset_mask()` in
this nodata-shadow case also emits four. Preserve this finite behavior on
that admitted path. Per-selected-affected-band multiplicity is not the
reference behavior. Other color arrangements gain no warning/admission rule
from this example. The native owner supplies the applicable source/flag
facts. Host TIFF and admitted CUDA TIFF mask reads implement this warning;
JPEG2000 alpha masks remain unsupported. No GCP/RPC executor is implied.

The [mask interface](dataset-mask-contract.md#public-interface-and-representation)
explicitly refuses `masked=True` with code 2 before mutation/submission.
It cannot be used as an alternative warning-emission or masked-array path.

Use standard Python warning filters: `always`, `default`, `once`, `ignore`
and `error` retain their normal meanings. Emit on each qualifying invocation
without a private once-only registry. Use `stacklevel` to identify the public
caller's location, accounting for helper depth. Warning text is diagnostic;
filters should select the cuGeo warning category.

Evaluate warnings after the required source selection and argument admission,
before output mutation or device submission. If a filter promotes a warning
to an exception, leave supplied outputs unchanged and clean up construction
resources under the precedence rules above. It is a warning-category
exception, without a synthetic raster `.code`. No decoded-mask comparison,
GPU wait or file publication is required just to emit a warning. Source
failures remain errors; an I/O failure cannot be downgraded to a warning.

Unchanged supplied output includes bytes, shape, strides, dtype and data pointer.
Rasterio 1.4.4/GDAL 3.8.4 preserves the bytes but can reshape scalar supplied
output before raising this warning. cuGeo retains its unchanged-output contract
instead of reproducing that metadata side effect.

## Reference and qualification boundary

The Python presentation reference is Rasterio **1.4.4**. Its
[selected error declarations](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/errors.py)
establish names and built-in ancestry; its
[mask-read warning scan](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_io.pyx)
establishes the bounded multiplicity above. Canonical independent probes use
private synthetic local TIFFs and the source-built Rasterio 1.4.4/GDAL 3.8.4
[qualification environment](qualification-contract.md). A wheel linked to
GDAL 3.10.3 is a different reference and cannot supply this baseline.
Neither reference becomes a runtime dependency.

Qualification compares classes, selected ancestry, native numbers, structured
facts, warning counts and output canaries independently of message wording.
It distinguishes invalid-input cases from capability gaps. Deliberate wrong-
class, lost-code and suppressed-warning controls must fail. Filter-as-error
construction/cleanup and body/close precedence require behavioral checks;
a warning count or successful import alone proves neither. Device resource,
partial-execution and drain behavior require their owning on-demand runtime
checks. This contract and host reference observations establish no cuGeo
runtime parity, ABI implementation, device qualification or performance claim.
