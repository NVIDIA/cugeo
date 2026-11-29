# spatial-sql

`spatial-sql` translates one bounded PostgreSQL/PostGIS `SELECT` into a
verified [spatial-plan](../plan/AGENTS.md) graph using immutable
declarations. It owns SQL namespace and overload resolution, parse analysis,
and SQL type-modifier lineage. It does not read rows,
decode geometry, contact a database or select execution strategies.

The [README](README.md) describes the supported dialect, adapter contracts,
parser toolchain and test commands.
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-sql)
maps code, tests, fixtures and oracles to their owners.

## Contracts

- The adapter supplies the effective search path, relevant same-name overloads,
  `plain_relation` promise and geometry type modifiers in `SqlCatalog`. Do not
  infer them from spelling. Represent unknown overloads as `Unsupported` and
  reject partial resolution.
- Keep physical WKB as Binary. Preserve `ST_GeomFromWKB`, written or from the
  reference's implicit `geometry(bytea)` cast, as canonical decode intent. `spatial_plan::derive_input_requirements` derives logical
  scan and decode requirements from the verified graph. Declare
  Geometry directly only for a compatible decoded layout.
- Distinguish valid but unsupported SQL, unadmitted types and invalid SQL with
  `SqlCode`. The pinned reference's inventory (`src/reference_catalog.rs`)
  resolves function calls before admission and classifies unadmitted
  operators: `UnadmittedFunction` where
  the reference defines it for the argument types, its `UndefinedFunction` or
  `AmbiguousFunction` where the reference rejects it. Consumers make
  decisions from typed diagnostic fields, including identifier components and
  binder code, never rendered text.
- Match PostgreSQL's admitted literal and conversion semantics, including its
  rounding where applicable; refuse values or forms whose semantics the frontend
  cannot represent. The literal parsers live in `src/frontend/literals/`.
- Keep lexical, AST and expansion work bounded by `SqlLimits`. Changes to parsing
  or expansion must preserve those bounds.
- The feature-gated `reference` emitter is a test backend that emits PostgreSQL
  SQL. It reads the verified graph and matching declarations, and `emit_compiled` also reads
  sealed SQL presentation metadata. It must not read source SQL, parser trees or
  normalized intent, and must reject contracts it does not implement.

## Changes

Bind SQL signatures in their owning frontend modules and define canonical
meaning in [spatial-plan](../plan/AGENTS.md). Reuse an existing canonical
operation when it already has the required meaning; backend availability does
not decide SQL meaning. Add frontend tests for changed behavior; their expected
values follow the [stored-oracle rule](../../../AGENTS.md#correctness). Physical selection and admission
belong to [spatial-execution](../execution/AGENTS.md) and
[spatial-cases](../cases/AGENTS.md).

Keep generated support matrices in sync with their authorities. The
[generator commands and checks](../../tools/AGENTS.md#agent-facing-indexes)
cover both SQL and canonical support matrices.
