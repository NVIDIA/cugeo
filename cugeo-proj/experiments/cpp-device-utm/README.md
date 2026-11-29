<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental C++ device UTM caller

This directory contains the bounded `cpp-device-utm-fused-v1` experiment. It
is not part of the stable C++ API. It consumes an installed
`cugeo::proj_device_utm_experimental` target.

The CUDA runner compares two same-stream paths. The bulk path calls the stable
prepared API and then packs rebased `float2` data. The fused path calls the
experimental device function and writes the same final representation without
materializing projected FP64 coordinates. Four actions run in alternating
order. CUDA events measure `first_call`, `warmup`, and two canonical samples.

The adapter accepts a versioned JSON request and writes a response only after
request validation, runner success, and exact final-output comparison. It owns
no dataset or numerical oracle. Invoke it as:

```text
python3 adapter.py BUILD/cugeo-proj-device-utm-fused-runner REQUEST.json RESPONSE.json
```

The request schema is `cugeo.proj.cpp-device-utm-adapter-request.v1`. It uses the
same operation and fixed schedule as the Rust single-instruction,
multiple-thread adapter. Inputs are `raw-f64-le`. Output x and y are
`raw-f32-le`. Output status is `raw-u8`. A request also contains a numeric
`rebase_origin` object with `x` and `y` members.

Build with `build.py --prefix PREFIX --build BUILD`. This records configure and
compile duration beside the runner. The adapter includes that record in a
successful response.

The response records source, registry, device-header, runner, descriptor,
device, timing, output, and compiled-resource identities. Local request,
response, corpus, and measurement files belong outside the source tree.

The local CUDA 13.1 `sm_89` compile used 35 registers for the fused forward
kernel, 36 for inverse, and 14 for the separate pack kernel. Each fused kernel
used a 40-byte stack. None used shared or local memory. Compilation and
resource inspection do not establish numerical or performance eligibility.

## Disposition

This is a research fixture, not a supported surface. Promoting it needs a run
of the independent hard-case corpus and the fused comparison, with both the
CUDA 12 and CUDA 13 lanes passing. Do not add another projection family before
that review.
