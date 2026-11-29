<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust and Python public API snapshots

`tools/test-api-surface.sh` protects the two source-level surfaces that are not
covered by the C ABI snapshots:

- the client-addressable Rust modules, root/module re-exports, public types,
  enum variants, public record fields, trait items, and inherent associated
  items; and
- the literal export lists of every package module that declares `__all__`,
  including `cugeo.raster`, `cugeo.raster.cuda`, `cugeo.raster.io`,
  `cugeo.raster.lowlevel`, `cugeo.raster.diagnostics`, and the two coordinated
  underscore modules, plus the intentional public `cugeo.raster.__version__`
  attribute.

The Rust inspector starts from `src/lib.rs`. It follows only public modules and
items re-exported through those modules or the crate root. A `pub` declaration
inside a private implementation module is therefore not frozen merely because
Rust visibility is convenient internally. This boundary is important for the
raw FFI, CUDA bridge, codec, and parser modules described as implementation
details in `docs/api-contract.md`.

Availability conditions are retained from the public module, definition,
re-export, implementation block, and individual member. Nested `all`, `any`,
and `not` expressions remain visible, duplicate cfg-exclusive declarations are
canonicalized, and only exact plain `pub` visibility is included. Inherent
implementations are resolved to one nominal type across source-module files;
public type aliases and alias chains inherit those reachable methods without
inventing duplicate types. Direct crate root items and their members use the
same resolution path as re-exports. Ambiguous, cyclic, or unresolved internal
alias/implementation identity fails closed. The deliberately small source grammar
follows bounded literal `#[path = "..."]` module roots inside the packaged
crate and their declared file modules. These trees retain nested namespaces
and cfg conditions; missing, escaping, duplicate, cyclic, ambiguous and symlink
paths fail closed. Qualified re-exports resolve each component through the
declared module tree, including `crate`, `self`, and `super` roots. Literal
path attributes inside `include!` fragments are unsupported and fail closed.
An included file-module declaration also fails closed when the fragment's
directory differs from the declaring module's implicit source directory. This
applies to private, public and attributed declarations, including nested
includes. Same-directory mechanical includes retain one source identity;
ordinary declaration and method includes remain supported. String literals,
comments and raw method identifiers do not declare file modules.
Other nested public modules remain unsupported. The grammar
also fails closed on exported macros, inline public modules, glob or nested
re-export trees, conditional `cfg_attr(..., cfg(...))`,
any `cfg_attr` that recursively contains the syntax-affecting `path` or
`macro_export` attributes, ambiguous same-stem source files, unresolved
exports, and malformed syntax.
Adversarial fixtures exercise each boundary before the repository snapshot is
compared.

The Python inspector parses sources without importing the package or loading
the shared library. Every Python module beneath maintained core, mapped, and
extension Python roots must belong to an explicit production package mapping.
The two underscore-prefixed module lists are coordination
surfaces for the package root and remain implementation details; only names in
the package-root list (and `__version__`) are public imports.
`__all__` and `__version__` must each have one simple top-level literal
assignment. Appending, extending, augmented assignment, item mutation,
deletion, or reassignment fails closed instead of attempting partial execution.
Top-level bindings are evaluated in source order, so deleting an exported name
also fails unless a later simple binding restores it. A compound statement is
not partially executed: if an `if`, loop, `try`, `with`, or `match` can bind or
delete an exported name, `__all__`, or `__version__`, the inspection fails
closed even when a branch condition is a literal constant. Function and class
bodies are separate scopes, so their local names do not shadow module exports;
conditional function and class declarations are still rejected when the
declaration name itself is exported.

The classification codes are defined in
[`docs/api-contract.md`](../../docs/api-contract.md#classification), which
also lists the snapshots and the check that guards each surface:

- stable floor (`SF`) is the foundational API ordinary callers need;
- advanced (`A`) is supported outside the six-name ordinary Rust discovery
  set or the ordinary Python facade;
- compatibility alias (`CA`) applies to Rust and C second spellings; the
  Python facade has no compatibility aliases; and
- implementation detail (`ID`) is excluded from the Rust snapshot and does not
  become client API by appearing in an underscore-prefixed Python module list.

The snapshots record names and addressability, not source formatting or private
implementation. A public signature, semantic, ownership, or safety-contract
change still requires ordinary source review; the C snapshot suite
additionally compiler-checks exact C signatures and layouts.

A deliberate interface change updates the relevant snapshot and
`docs/api-contract.md` in the same reviewed change. Do not regenerate a
snapshot merely to accept an unexplained diff.

Run the focused check with:

```console
tools/test-api-surface.sh
```
