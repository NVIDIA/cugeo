---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Add and qualify an operation profile

Start with the profile ID, supported directions and implementation IDs. Record these fields separately for the profile.

| Field | Record |
| --- | --- |
| Authority area | The authority’s area of use |
| Implementation admission bounds | Restrictions imposed by the implementation |
| Oracle comparison domain | The coordinates used for comparison |
| Numerical budget | The allowed error and its units |

Select build features explicitly for the target you will test. Rust 1.85.1 is the floor. Default features are empty, `cuda` is optional, and `qualification-telemetry` requires `cuda`.

## Generate and inspect

Edit the typed registry inputs, then regenerate capabilities, manifests, argument layouts and fixtures. Follow regeneration with `generate --check`, the no-write consistency check.

Inspect the inventory for missing and unexpected implementation IDs, and read the cumulative QA matrix JSON by stage. Registry inventory identifies the profile. Implementation coverage checks its manifests. Implementation coverage is the default endpoint and permits declared planned gaps. For example, `epsg-6933-ellipsoidal-cea` has a source artifact manifest but empty qualification lanes and records. The manifest identifies an available implementation artifact. The measurements needed for qualification remain to be supplied.

## Compare and validate

Run the relevant forward, inverse and boundary comparisons on the named build and target. Link numerical records to their source, data and runtime identities, lane, direction, units, budget and measured result.

Run offline qualification validation on the linked records. It checks the identities and budgets in those records. It does not run GPU comparisons. Then obtain the cumulative QA matrix report through the numerical stage and inspect that stage and any remaining gaps in the JSON. For exact feature dependencies and qualification record fields, see [Build capabilities and qualification records](../reference/build-capabilities-and-qualification-records.html).
