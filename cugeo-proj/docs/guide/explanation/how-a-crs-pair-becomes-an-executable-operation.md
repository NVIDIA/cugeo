---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# How a CRS pair becomes an executable operation

Consider two points, `(0°, 85°)` and `(0°, 87°)`, in explicit XY order: longitude first, latitude second. Both name positions in EPSG:4326, and both request EPSG:6933. The endpoints leave two questions open: which operation connects them, and which inputs does that operation admit?

## From CRS definitions to a choice

Axes, units and dimension determine the numbers presented to selection and execution. A geographic definition using its native axes can put latitude first.

An epoch-bearing WKT can be refused by the CRS constructor even when an epoch-qualified definition is admitted during operation resolution. `Resolution.resolve` combines the CRS definitions with an area of interest, available grid directory, authority or candidate pin, and decimal or reference epoch as applicable. These inputs constrain the available choices, and a pin refusal can carry its reason.

| Description | What it describes |
| --- | --- |
| `explain` and a record | The selected operation, before coordinates run. |
| `prepared_explain` | The route prepared for execution. |

## A selected operation still has a domain

On the fixed forward `epsg-6933-ellipsoidal-cea` route, the first point meets the implementation's ±86° latitude condition at 85°. The second exceeds it at 87°. Another implementation can produce a finite result there while cuGeo refuses the point at its own implementation bound.

The inverse uses an authalic extent with numerical checks at the poles, so read its admission test in the inverse direction. If a row has a refusal byte, [look up what its status establishes](../reference/errors-and-per-point-statuses.html).

## Why can the data change the choice?

A prepared single choice can refuse a point outside `pick_region`. On supported routes, `row_choice` permits the operation to vary by point. A direct projection plan refuses a pair requiring multiple operations per point. Published candidate area metadata alone does not determine the exact implementation boundary.

## What can you predict from a record or a sample?

Replay of a verified transform record retains the selected operation and saved axis mode. Bare records default to XY, replay permits an explicit axis override, and an inverse handle can borrow the same selection. A transformer borrowing a `Resolution` depends on that resolution remaining open.

Successfully transforming sample points leaves the space between them untested. For supported single-choice stages, a host rectangle certificate checks continuity through intermediate charts and enclosures across the rectangle. Per-row selection or an unsupported enclosure can prevent that proof. Certification returns a continuity result without computing a transformed envelope.
