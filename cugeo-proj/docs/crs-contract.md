<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CRS interpretation contract

This contract defines the shared `cugeo.proj.CRS` value and native CRS
inspection, export and equivalence service. Runtime qualification belongs to
the source, artifact and reference identities recorded by the qualification
tools; the interface alone establishes no transform or raster capability.

## Authority and availability

cugeo-proj owns CRS interpretation through its linked runtime PROJ and database.
Consumers use cugeo-proj's public Python or C interface; they make no direct
PROJ calls and maintain no second parser or classification table. Interpretation
requires no coordinate-operation registry match or grid file. With the host
payload selected, it requires no GPU, driver or CUDA runtime.
It never downloads resources or enables PROJ networking.

The canonical immutable Python type is `cugeo.proj.CRS`. The raster integration
contract requires its namespace to export the identical class. The default
combined Python installation requires cugeo-proj and NumPy 2. Native installation supplies compatible host cugeo-proj,
PROJ 9.4 or newer, matching libtiff and a discoverable PROJ database under
the [existing packaging rules](packaging.md). The database and system libraries
remain deployment prerequisites; installing a Python wheel does not promise to
install them. CUDA remains optional.

One selected cugeo-proj native payload serves Python CRS values and raster's
native consumers in a combined installation. Raster does not package a second
cugeo-proj payload or select a different database. Interpretation does not
initialize CUDA; a host-only installation does not load CUDA dependencies.
When an automatic CUDA selection cannot load its optional driver or runtime,
the loader uses the intact installed host payload under the
[packaging rules](packaging.md#extras-and-native-payloads). CRS and NumPy calls
remain available. Explicit overrides and invalid artifacts fail closed; device
operations retain their execution requirements.

## Construction

All successful constructors own a native CRS object and preserve its complete
definition. PROJ determines type, axes and units. Python only validates argument
types and marshals values. No numeric EPSG range or Python text inspection
determines geographic or projected meaning.

| Entry point | Admitted input |
| --- | --- |
| `CRS(initialdata=None, **kwargs)` | Delegate to `from_dict` with the same nonempty mapping and override rules |
| `from_epsg(code)` | Positive integer or decimal integer string; booleans are rejected |
| `from_authority(auth_name, code)` | Authority name and integer/string code present in the runtime database; initial qualification covers EPSG, OGC and ESRI |
| `from_wkt(wkt)` | WKT1 or WKT2 CRS text accepted by runtime PROJ |
| `from_proj4(text)` | PROJ CRS parameter string; native construction supplies CRS interpretation when `+type=crs` is omitted |
| `from_dict(initialdata=None, **kwargs)` | PROJ parameter mapping with scalar string/number/boolean values, or a PROJJSON object; keywords override mapping keys |
| `from_string(text)` | Authority identifier, WKT, PROJ parameter string or JSON mapping text |
| `from_user_input(value, *, memory_budget_bytes=None, retained_input_bytes=0)` | Canonical CRS, EPSG integer, admitted string/mapping, or object with callable `to_wkt()` returning a string; optional host preparation admission |

`from_user_input` returns an existing canonical CRS unchanged. Foreign objects
are copied through `to_wkt()`; no Rasterio or pyproj import is required. The
method is called once, its result is validated and its exceptions propagate.
Arbitrary stringification, filesystem paths, URL fetching and free-text name
search are outside the admitted input forms. PROJ parameter strings and
constructor parameter mappings, including `CRS(..., **kwargs)` and
`from_dict(..., **kwargs)`, follow linked PROJ parsing. That parsing may accept
or ignore unused or unknown parameters. cuGeo adds no parameter allowlist or
unused-parameter rejection guarantee.

cuGeo-owned method options have explicit signatures: `to_wkt(version=None)`,
`to_dict(projjson=False)`, `to_authority(confidence_threshold=70)` and
`to_epsg(confidence_threshold=70)`. Unknown option names raise `TypeError`;
invalid admitted option values follow the failure table below. Constructor
PROJ parameters are not method options.

After keyword overrides, a mapping containing `proj` or `init` is a PROJ
parameter mapping; otherwise it is PROJJSON. Native marshalling applies this
rule to `from_dict`, the ordinary constructor and decoded JSON mapping text.
PROJ parameter `type=crs` alone does not identify a complete definition.
The selected representation is submitted to PROJ once; a native failure does
not trigger fallback to another format. Acceptance of unused members and other
parameter details follows PROJ rather than a blanket rejection guarantee.

`None` represents absent CRS in consumer metadata, not an empty CRS value.
Empty strings/mappings and an empty constructor are invalid. A non-CRS operation
definition is invalid as a CRS. A valid coordinate-metadata wrapper carrying a
coordinate epoch is unsupported by this first value interface; it must not be
unwrapped and lose the epoch. Dynamic datum information represented in an
admitted CRS definition remains part of that definition.

## Inspection

The native service returns copied metadata; Python exposes immutable values.
Missing names, identifiers or unit information remain `None` or empty tuples,
as appropriate, and are never guessed. `name` is optional text; `type_name`
names the runtime PROJ CRS type. `axis_info` is a tuple of records containing
name, abbreviation, direction, unit name, SI conversion factor and optional
unit authority/code, in declared order. Angular factors convert to radians;
linear factors convert to metres. Sub-CRS inspection preserves compound
components and bound source/target definitions.

`is_geographic` and `is_projected` follow the corresponding pinned GDAL
predicates, implemented through PROJ's type/component inspection. Geographic
2D/3D, projected, geocentric, vertical, compound, bound and engineering CRSs
remain distinct native kinds. Compound and bound predicates inspect the
relevant horizontal/source component as GDAL does; reporting a horizontal
predicate never discards the enclosing definition. In particular, geocentric
and vertical CRSs are neither geographic nor projected, while a compound
projected-plus-vertical CRS can have `is_projected == True`.

For a projected horizontal component, `linear_units` and `linear_units_factor`
return its linear unit name and its name/factor-to-metres pair. For a geographic
CRS, `linear_units` returns `"unknown"` and `linear_units_factor` raises
`UnsupportedError`. `units_factor` returns the geographic angular unit and
factor-to-radians or the projected linear unit and factor-to-metres. The
factor convenience methods are limited to these horizontal components;
other kinds receive `UnsupportedError`. This finite scope does not promise
every Rasterio unit convenience for geocentric, vertical or engineering CRSs.
Missing requested unit metadata is unsupported, not an assumed metre/degree.
`axis_info` remains available for all admitted kinds and mixed-axis units.

## Preparation admission

Bounded creation uses a positive `memory_budget_bytes` and nonnegative
`retained_input_bytes`, both representable by native `size_t`. All known
first-party request JSON/UTF-8, parsed fields and parser workspace, metadata
and return/decode/object overlap are admitted before growth. A cap refusal
is `RESOURCE_LIMIT` / `ResourceLimitError`; unknown opaque PROJ allocations
are separate from these requests. Foreign `to_wkt()` executes once; its
exceptions and result validation are preserved. Its returned text has a known
external retained span, while callback internals remain unknown. No proxy
callback exempts first-party normalization.

`memory_info` is immutable and reports bounded creation's requested retained
storage and known peak, supplied retained inputs, external text and unknown
opaque/external resources. Unadmitted facts are `None`. Preparation facts on
an existing canonical value remain historical; passing that value returns
the same object and does not attribute its creation to the new operation.
Known requests follow the JSON and CRS-info schema and container growth;
these bounds are not process, stack, physical-memory or allocator isolation.

## Identification and exports

`to_authority(confidence_threshold=70)` returns a PROJ-identified authority/code
pair or `None`; `to_epsg` restricts identification to EPSG and returns an integer
or `None`. Thresholds are integers from 0 through 100. A match identifies a
candidate; it does not establish semantic equality or authorize replacing the
stored definition. The runtime's identification ordering selects among matches.

| Export | Required behavior |
| --- | --- |
| `to_wkt(version=None)` and `wkt` | Default WKT1_GDAL for the representable subset; explicit WKT1_GDAL, WKT2_2015 and WKT2_2019 supported |
| `to_wkt_into(buffer=None, *, version=None)` | The same loss-checked dialect; return UTF-8 size including NUL or copy into caller-owned writable C-contiguous storage |
| `to_dict(projjson=True)` | Fresh PROJJSON dictionary preserving the admitted definition's semantics |
| `to_dict()` and `to_proj4()` | Explicit legacy PROJ parameter export; names, identifiers, axes, ensembles and other modern metadata may be lost |
| `to_string()` and `str(crs)` | Authority identifier only when reparsing it is semantically equivalent; otherwise full WKT2_2019 |

The internal transport between cuGeo components uses full WKT2 or a retained
native CRS handle, never legacy PROJ export or a best-match EPSG code. A WKT
export is admitted only when PROJ exports it successfully and reparsing the
result compares equal under this contract's axis-aware semantic equality.
Otherwise it refuses with `UNSUPPORTED`. This rule defines the representable
WKT1 subset, including ordinary EPSG:4326, without demanding byte-identical
datum/ensemble spelling. Full WKT2 and
PROJJSON round trips preserve semantic equivalence, not original spelling or
byte-identical serialization. Exported text depends on the runtime version.
Size-only `to_wkt_into()` and native WKT queries create no complete Rust or
Python transport copy. PROJ's opaque export and semantic-validation allocations
remain unreported. Filling a supplied buffer borrows it only until return;
insufficient capacity raises `BufferError` without partial writes. Readonly or
noncontiguous storage raises `InvalidArgumentError`. Query and fill calls on one
CRS retain the same caller-serialization requirement. No process-memory bound
is implied.
Legacy PROJ export is explicitly lossy and carries no such round-trip promise.
ESRI morph flags, WKT1_ESRI output, mapping-style access to a CRS, pickling and
empty CRS objects are outside the first compatibility subset.

## Equality and lifetime

`__eq__` and `equals(other)` normalize admitted inputs with `from_user_input`
and compare through native PROJ semantic equivalence with declared axis order
preserved. They do not use the comparison mode that ignores geographic axis
order. Invalid definitions and objects outside the admitted protocols compare
unequal; database/native availability failures propagate. `__ne__` is the
negation of equality. Equivalent WKT spellings compare equal; EPSG:4326 and
OGC:CRS84 compare unequal. Different datum realizations, datum reference epochs,
vertical components and bound transformations cannot be erased before comparison.
An authority identifier alone is insufficient for equality. Insignificant name
or identifier spelling differences follow PROJ's equivalence rules.

CRS is unhashable: `hash(crs)`, set membership and dictionary-key use raise
`TypeError`. This deliberate difference from Rasterio avoids requiring a
canonical semantic hash in the first interface.

<!--
Equivalent CRS values can have different serialized representations. Revisit
hashability when https://github.com/rasterio/rasterio/issues/3677 establishes
an equality-consistent approach, including comparisons with other input types.
-->

The CRS API reference baseline is Rasterio 1.4.3, source tag `1.4.3`, probed
with GDAL 3.9.3, PROJ 9.4.1 and EPSG v11.006. Its
[equality implementation](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/crs.pyx#L875-L884)
uses GDAL `OSRIsSameEx` with axis mapping considered; it does not compare only
EPSG matches. The observed EPSG:4326/OGC:CRS84 inequality is part of this
baseline, not an intentional divergence. Explicit differences comprise
unhashability, the finite input/method scope, loss-checked WKT export and
full-definition `to_string` when an identified authority is not equivalent.
Source/build digests and independent observations belong in qualification
evidence; this design baseline is not a delivered CRS oracle fixture.

Constructors copy borrowed text/mappings and retain all native resources they
need. Metadata and exports outlive the call and cannot mutate the source CRS.
A CRS returned by a reader outlives reader closure; a plan retains or copies
its CRS independently of the Python argument's lifetime. The public value has
no mutable handle or caller-managed close requirement. Native opaque handles
have matched create/release ownership, initialized outputs on failure and
caller-buffer text queries. Concurrent native calls using the same CRS handle
are unsupported: callers serialize those calls, including comparisons using
that handle. Copied immutable metadata may be read concurrently without native
calls. This contract requires no new internal locking, mutable global CRS cache
or cross-version byte identity.

## Failures and capability boundaries

| Condition | Native code / Python behavior |
| --- | --- |
| Wrong Python argument type or protocol result | `TypeError` |
| Invalid numeric option/threshold, including nonpositive EPSG integer | `INVALID_ARGUMENT` / `InvalidArgumentError` |
| Definition rejected as a CRS, empty definition, unknown authority code or non-CRS object | `INVALID_CRS` / `InvalidCrsError` |
| Valid definition or export outside this interface's capabilities | `UNSUPPORTED` / `UnsupportedError`, missing-capability refusal |
| Unavailable database or unexpected PROJ failure | `PROJ_ERROR` / `ProjError` |
| Missing or unloadable cugeo-proj native library | `ImportError` |
| Insufficient caller text buffer | `BUFFER_ERROR`; required length includes NUL |
| Known host preparation exceeds an explicit cap or representable extent | `RESOURCE_LIMIT` / `ResourceLimitError` |

Construction checks database availability before classifying a lookup failure
as an invalid authority code. It does not decide from diagnostic message text.
Runtime PROJ and database metadata versions are available through the native
service for diagnostics and qualification.

The native `Crs::family()` and `cugeo_proj_crs_family`
queries classify WGS84 degree geographic, WGS84 UTM, Web Mercator, World
Mercator and equidistant cylindrical through the existing equivalence matcher.
Projected family comparison normalizes a temporary copy to metre units and
visualization axes. International foot, US survey foot and projected axis
variants therefore retain the same family. Geographic comparison ignores
declared axis order but retains degree units. Datum, ellipsoid, prime meridian,
projection parameters and components remain significant. Family membership
does not establish CRS equivalence or operation availability; Unlisted is a
successful classification. The query selects no operation and never replaces
the actual retained definition, axes or units. Execution keeps its own admission.

An exception raised by a foreign `to_wkt()` implementation propagates even
during comparison. cugeo-proj's own normalization failures for invalid
definitions, numeric EPSG arguments or object protocols compare unequal;
availability and capability errors are not swallowed.

Interpreting a CRS grants no transform or writer capability. Existing native
operation owners retain resource, dimensionality, axis-mapping and registry
admission. A valid but unimplemented operation remains `UNSUPPORTED`; an absent
required grid remains `MISSING_RESOURCE`. The
[raster CRS contract](../../cugeo-raster/docs/crs-contract.md) defines raster
integration and serialization limits.
