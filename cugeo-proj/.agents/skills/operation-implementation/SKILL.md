---
name: operation-implementation
description: Use when adding a new coordinate operation, projection family, direction, or GPU backend to cugeo-proj. Keeps contract, implementation, oracle, failures, benchmark, registry, and attribution in one reviewable unit.
---

# Implementing an operation in cugeo-proj

Do not begin with a kernel. First establish the operation as a complete unit.

## Sequence

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

1. **Contract:** define explicit source/target CRS, axis order, units,
   dimensionality, precision, area/domain, operation selection, fallback policy,
   row failures, validity, and tolerance in the canonical specification.
2. **Lineage:** inspect primary mathematical references and exact upstream
   commits. Decide whether code or fixtures are imported, adapted, or written
   independently. Complete licensing and attribution before reuse.
3. **Registry:** add the operation and named qualification cases to
   `registry/operations.json`; run `tools/generate.py` rather than editing its
   outputs.
4. **Host oracle path:** make PROJ selection deterministic and expose its
   pipeline/version in explain output. Unsupported or ambiguous requests fail.
5. **Backend:** implement the same semantics through the native ABI. Preserve
   caller buffers, stream, context, graph, lifetime, and no-fallback contracts.
6. **Correctness:** add independent oracle values and the hardest failure and
   boundary cases before performance tuning. Cover forward and inverse.
7. **Interoperability:** exercise native C/C++, Python device arrays, supported
   layouts and aliases, validity, concurrency, and Arrow Device as applicable.
8. **Performance:** define representative and adversarial corpora; measure
   preparation, device-resident execution, transfers, and end-to-end boundaries
   separately against pinned relevant baselines.
9. **Evidence:** update artifact manifests, qualification records, source
   digests, notices, compatibility claims, and actual build/test commands.

Leave raster, terrain, resampling, and orthorectification work to cugeo-raster
(planned).
Do not broaden the supported surface merely because PROJ can parse it. A new
operation is supported only on the lanes with passing recorded evidence.
