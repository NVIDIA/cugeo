# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Library of tools/abi_mirrors.py: the status-class tables and every rendering of them.

Three tables, each with the owner of its status space, are the one authority for how a status is
classified:

- `backends/cuda/contracts/status-classes.toml`: the class of every `cugeo_geometry_cuda_status`;
- `backends/cudf/contracts/status-classes.toml`: the `cugeo_geometry_cudf_status` each `cugeo_geometry_cuda_status`
  reports in each kind of SDK call, and the refusal class, SQLSTATE and exhausted memory (device or
  host) and row-error mark of every `cugeo_geometry_cudf_status`;
- `crates/execution/contracts/refusal-classes.toml`: the SQLSTATE of each refusal class, the
  class and SQLSTATE of each SQL frontend code, and the reason code and class of each reason the planner
  layer refuses a query for.

`render` validates them against the status enumerators the header parse found and returns, by output name
(the path in the build directory the generator writes to), and the module or include that holds each:

- `cugeo/geometry/cudf_interop/contracts/status_classes.hpp` (cudf-interop's include): `failure`, `classify` and
  `status_classes`;
- `status_classes.hpp` (cugeo-geometry-cudf's `src/`): one `map_<context>_status` per context,
  `status_exhausts_resources`, `status_is_row_error`, `kSdkStatusRows` and `kUnknownSdkStatus`;
- `cugeo_geometry_cudf_status_classes.rs` (`cugeo_geometry_execution::data::c_abi::status_classes`):
  `cugeo_geometry_cudf_status_exhausts_resources`, `cugeo_geometry_cudf_status_exhausts_host_memory` and `cugeo_geometry_cudf_status_sqlstate`;
- `failure_refusal_classes.rs` (`cugeo_geometry_execution::failure::refusal_classes`): SQL-free exhaustive
  binder/builder outcomes, codes and code-owned SQLSTATEs; `RefusalClass::as_str` and `sqlstate`;
- `file_query_refusal_classes.rs` (`cugeo_geometry_execution::file_query::refusal_classes`):
  `RefusalClass::of_sql_code`, one `<NAME>_REFUSAL` per planner refusal reason and `of_native_status`,
  with the test-only `SQL_CODES`, one `<NAME>_REFUSAL_CODE` per planner refusal reason and
  `sql_code_sqlstate`;
- `fragment_refusal_classes.rs` (`cugeo_geometry_execution::fragment::refusal_classes`): one
  `fragment::RefusalClass::<NAME>_REFUSAL` per planner refusal reason the fragment runtime raises too
  (`fragment = true`);
- `binder_codes.rs` (`cugeo_geometry_sql::binder_codes`): the SQL-owned `SqlCode::of_binder` conversion;
- `status_classes.json`: every table, with the status values, for tools and tests.

Every switch and match lists each known status in an arm of its own or an alternation; only a value the
enum does not define reaches the fallback. Validation raises the error class it is given,
`abi_model.GenerationError` from `abi_mirrors.py` (exit 2), when:

- an enumerator has no row, or a row names no enumerator;
- a key is unknown or missing, or a value names no status, class or context;
- a SQLSTATE is not five digits or capitals;
- a class, context or planner refusal name is not lower_snake_case, or an SQL code is not CamelCase;
- a planner refusal code is not CamelCase, two planner refusal reasons share a code, a reason's doc
  does not name its code, or its `subject` or `fragment` is not true or false;
- a status's `exhausts` is neither "device" nor "host", or a status that exhausts resources is not a
  resource limit;
- a status's `row_error` is not true, or a row error is a refusal;
- an SDK status maps, in some context, to a `cugeo_geometry_cudf_status` of another refusal class than its own
  class's, except a declared contextual override for a non-refusal SDK status.
"""
from __future__ import annotations

import json
import keyword
import re
import textwrap
import tomllib
from pathlib import Path

SDK_TABLE = "backends/cuda/contracts/status-classes.toml"
CUDF_TABLE = "backends/cudf/contracts/status-classes.toml"
RECORD_TABLE = "crates/execution/contracts/refusal-classes.toml"
TABLES = (SDK_TABLE, CUDF_TABLE, RECORD_TABLE)

INTEROP_HEADER = "cugeo/geometry/cudf_interop/contracts/status_classes.hpp"
CUDF_HEADER = "status_classes.hpp"
RUST_STATUSES = "cugeo_geometry_cudf_status_classes.rs"
RUST_REFUSALS = "file_query_refusal_classes.rs"
FRAGMENT_REFUSALS = "fragment_refusal_classes.rs"
COMMON_REFUSALS = "failure_refusal_classes.rs"
SQL_BINDER_CODES = "binder_codes.rs"
COMMON_INPUTS = {"binder": ("crates/plan/src/diagnostic.rs", "DiagnosticCode"),
                 "builder": ("crates/execution/src/engine.rs", "EngineError"),
                 "decimal": ("crates/plan/src/arithmetic/constants.rs", "DecimalConstructionError"),
                 "coercion": ("crates/plan/src/arithmetic/coercion.rs", "OperandCoercionCode")}
SQL_CODE_INPUT = ("crates/sql/src/lib.rs", "SqlCode")
ENUM_INPUTS = (*COMMON_INPUTS.values(), SQL_CODE_INPUT)
JSON_COPY = "status_classes.json"
OUTPUTS = (INTEROP_HEADER, CUDF_HEADER, RUST_STATUSES, RUST_REFUSALS, FRAGMENT_REFUSALS, COMMON_REFUSALS, SQL_BINDER_CODES, JSON_COPY)

MARKER = "Generated by tools/abi_mirrors.py"
SQLSTATE = re.compile(r"[0-9A-Z]{5}")
IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*")
SQL_CODE = re.compile(r"[A-Z][A-Za-z0-9]*")
CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch", "char", "class", "const",
    "constexpr", "continue", "decltype", "default", "delete", "do", "double", "else", "enum", "explicit",
    "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable",
    "namespace", "new", "noexcept", "not", "nullptr", "operator", "or", "private", "protected", "public",
    "register", "return", "short", "signed", "sizeof", "static", "struct", "switch", "template", "this",
    "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
    "volatile", "while", "xor"})


def generated(*sources: str) -> str:
    """The first lines of every rendering: the marker and its sources."""
    return f"{MARKER} from {' and '.join(sources)} at build time; edit the table."


def wrapped(marker: str, text: str, width: int = 100) -> list[str]:
    return [f"{marker} {line}" for line in textwrap.wrap(" ".join(text.split()), width - len(marker) - 1,
                                                         break_on_hyphens=False)]


def camel(name: str) -> str:
    return "".join(word[:1].upper() + word[1:] for word in name.split("_"))


class Tables:
    """The three tables, validated against the status enumerators of both headers."""

    def __init__(self, root: Path, sdk_statuses: list[tuple[str, int]], cudf_statuses: list[tuple[str, int]],
                 error: type[Exception]) -> None:
        self.error = error
        self.sdk_statuses = sdk_statuses
        self.cudf_statuses = cudf_statuses
        sdk, cudf, record = (self.load(root, path) for path in TABLES)

        self.keys(record, RECORD_TABLE, required=("class", "sql_code", "planner_refusal", "common_code"))
        self.refusals: dict[str, dict] = {}
        for name, row in self.section(record, RECORD_TABLE, "class").items():
            where = f"{RECORD_TABLE} [class.{name}]"
            if not IDENTIFIER.fullmatch(name):
                raise error(f"{where}: a class name is lower_snake_case")
            self.keys(row, where, required=("sqlstate",), optional=("exhausted_sqlstate",))
            self.refusals[name] = {key: self.sqlstate(row.get(key), where, key)
                                   for key in ("sqlstate", "exhausted_sqlstate")}
        self.sql_codes: dict[str, dict] = {}
        for name, row in self.rows(record, RECORD_TABLE, "sql_code",
                                   [(v, 0) for v in self.enum_variants(root, *SQL_CODE_INPUT)], SQL_CODE_INPUT[0]).items():
            where = f"{RECORD_TABLE} [sql_code.{name}]"
            if not SQL_CODE.fullmatch(name):
                raise error(f"{where}: a SqlCode variant is CamelCase")
            self.keys(row, where, optional=("refusal", "sqlstate"))
            self.sql_codes[name] = {"refusal": self.refusal(row.get("refusal"), where),
                                    "sqlstate": self.sqlstate(row.get("sqlstate"), where, "sqlstate")}
        self.common_codes: dict[str, dict] = {}
        common = self.section(record, RECORD_TABLE, "common_code")
        self.keys(common, RECORD_TABLE + " [common_code]", required=tuple(COMMON_INPUTS))
        for origin, (path, enum) in COMMON_INPUTS.items():
            variants = self.enum_variants(root, path, enum)
            rows = self.rows(common, RECORD_TABLE, origin, [(v, 0) for v in variants], path)
            self.common_codes[origin] = {}
            for code, row in rows.items():
                where = f"{RECORD_TABLE} [common_code.{origin}.{code}]"
                self.keys(row, where, required=("sql_code",) if origin != "builder" else (),
                          optional=("refusal", "sqlstate", "payload"))
                if origin != "builder" and (not isinstance(row["sql_code"], str) or row["sql_code"] not in self.sql_codes):
                    raise error(f"{where}: sql_code names no SqlCode")
                payload = row.get("payload", "detail" if origin == "binder" else "coercion" if origin == "coercion" else None)
                if payload not in (("detail",) if origin == "binder" else ("coercion",) if origin == "coercion" else (None,) if origin == "decimal" else (None, "input", "limit")):
                    raise error(f"{where}: unknown payload {payload!r}")
                if origin == "builder" and bool(payload) != variants[code]:
                    raise error(f"{where}: payload does not match the owning variant")
                self.common_codes[origin][code] = {
                    "refusal": self.refusal(row.get("refusal"), where),
                    "sqlstate": self.sqlstate(row.get("sqlstate"), where, "sqlstate"), "payload": payload,
                    **({"sql_code": row["sql_code"]} if origin != "builder" else {})}
        self.planner_refusals: dict[str, dict] = {}
        self.planner_docs: dict[str, str] = {}
        codes: dict[str, str] = {}
        for name, row in self.section(record, RECORD_TABLE, "planner_refusal").items():
            where = f"{RECORD_TABLE} [planner_refusal.{name}]"
            if not IDENTIFIER.fullmatch(name):
                raise error(f"{where}: a planner refusal name is lower_snake_case")
            self.keys(row, where, required=("code", "refusal", "doc"), optional=("subject", "fragment"))
            code = row["code"]
            if not isinstance(code, str) or not SQL_CODE.fullmatch(code):
                raise error(f"{where}: code is a CamelCase reason code")
            if code in codes:
                raise error(f"{where}: code {code} is the code of [planner_refusal.{codes[code]}] too")
            codes[code] = name
            subject, fragment = row.get("subject", False), row.get("fragment", False)
            for key, value in (("subject", subject), ("fragment", fragment)):
                if not isinstance(value, bool):
                    raise error(f"{where}: {key} is true or false")
            doc = self.text(row["doc"], where, "doc")
            if f"`{code}`" not in doc:
                raise error(f"{where}: doc does not name the code `{code}`")
            self.planner_refusals[name] = {"code": code, "subject": subject, "fragment": fragment,
                                           "refusal": self.refusal(row["refusal"], where)}
            self.planner_docs[name] = doc

        self.keys(sdk, SDK_TABLE, required=("classes", "status", "unknown"))
        self.classes: dict[str, dict] = {}
        for name, row in self.section(sdk, SDK_TABLE, "classes").items():
            where = f"{SDK_TABLE} [classes.{name}]"
            if not IDENTIFIER.fullmatch(name) or name in CPP_KEYWORDS:
                raise error(f"{where}: a class name is a lower_snake_case C++ identifier")
            self.keys(row, where, required=("doc",), optional=("refusal",))
            self.classes[name] = {"refusal": self.refusal(row.get("refusal"), where),
                                  "doc": self.text(row["doc"], where, "doc")}
        rows = self.rows(sdk, SDK_TABLE, "status", sdk_statuses, "cugeo/geometry/cuda/api.h")
        self.sdk_classes = {name: self.sdk_class(row, f"{SDK_TABLE} [status.{name}]") for name, row in rows.items()}
        self.sdk_unknown_class = self.sdk_class(sdk["unknown"], f"{SDK_TABLE} [unknown]")

        self.keys(cudf, CUDF_TABLE, required=("contexts", "sdk", "sdk_unknown", "status"))
        self.contexts: dict[str, str] = {}
        self.context_refusals: dict[str, dict[str, str]] = {}
        for name, row in self.section(cudf, CUDF_TABLE, "contexts").items():
            where = f"{CUDF_TABLE} [contexts.{name}]"
            if not IDENTIFIER.fullmatch(name) or name in CPP_KEYWORDS or keyword.iskeyword(name):
                raise error(f"{where}: a context name is a lower_snake_case C++ and Rust identifier")
            self.keys(row, where, required=("doc",), optional=("refusal_overrides",))
            overrides = row.get("refusal_overrides", {})
            self.keys(overrides, where + " refusal_overrides", optional=tuple(self.sdk_classes))
            self.context_refusals[name] = {
                status: self.refusal(refusal, where) for status, refusal in overrides.items()}
            self.contexts[name] = self.text(row["doc"], where, "doc")
        cudf_names = {name for name, _ in cudf_statuses}
        self.statuses: dict[str, dict] = {}
        for name, row in self.rows(cudf, CUDF_TABLE, "status", cudf_statuses, "cugeo/geometry/cudf/api.h").items():
            where = f"{CUDF_TABLE} [status.{name}]"
            self.keys(row, where, optional=("refusal", "sqlstate", "exhausts", "row_error"))
            exhausts = row.get("exhausts")
            if exhausts not in (None, "device", "host"):
                raise error(f"{where}: exhausts is \"device\" or \"host\"")
            refusal = self.refusal(row.get("refusal"), where)
            if exhausts is not None and refusal != "resource_limit":
                raise error(f"{where}: a status that exhausts resources is a resource_limit refusal")
            row_error = row.get("row_error", False)
            if row_error is not True and "row_error" in row:
                raise error(f"{where}: row_error is true or absent")
            if row_error and refusal is not None:
                raise error(f"{where}: a row error is no refusal")
            self.statuses[name] = {"refusal": refusal, "sqlstate": self.sqlstate(row.get("sqlstate"), where,
                                                                                "sqlstate"),
                                   "exhausts_resources": exhausts is not None, "exhausts": exhausts,
                                   "row_error": row_error}
        self.sdk_maps: dict[str, dict[str, str]] = {}
        for name, row in self.rows(cudf, CUDF_TABLE, "sdk", sdk_statuses, "cugeo/geometry/cuda/api.h").items():
            self.sdk_maps[name] = self.sdk_map(row, f"{CUDF_TABLE} [sdk.{name}]", cudf_names)
        self.sdk_unknown_map = self.sdk_map(cudf["sdk_unknown"], f"{CUDF_TABLE} [sdk_unknown]", cudf_names)

        mapped = [(name, self.sdk_classes[name], self.sdk_maps[name]) for name, _ in sdk_statuses]
        for name, sdk_class, mapping in mapped + [("an undefined SDK status", self.sdk_unknown_class,
                                                   self.sdk_unknown_map)]:
            refusal = self.classes[sdk_class]["refusal"]
            for context, status in mapping.items():
                override = self.context_refusals[context].get(name)
                if name in self.context_refusals[context] and (refusal is not None or override is None):
                    raise error(f"{CUDF_TABLE}: {name} in context {context}: only a non-refusal SDK status "
                                "can have a nonempty contextual refusal override")
                expected = override if override is not None else refusal
                if self.statuses[status]["refusal"] != expected:
                    raise error(f"{CUDF_TABLE}: {name} in context {context} reports {status}, refusal class "
                                f"{self.statuses[status]['refusal']}, but its SDK class {sdk_class} is refusal "
                                f"class {refusal} ({SDK_TABLE})")

    def enum_variants(self, root: Path, path: str, enum: str) -> dict[str, bool]:
        try:
            source = (root / path).read_text()
        except OSError as cause:
            raise self.error(f"cannot read enum owner {path}: {cause}") from cause
        body = re.search(r"pub enum " + enum + r"\s*\{([^}]+)\}", source)
        if body is None:
            raise self.error(f"cannot enumerate {enum} in {path}")
        variants = {}
        for line in body[1].splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            variant = re.fullmatch(r"([A-Z][A-Za-z0-9]*)(\([^()\n]+\))?,", line)
            if variant is None:
                raise self.error(f"cannot enumerate {enum} in {path}: {line!r}")
            variants[variant[1]] = variant[2] is not None
        return variants

    def load(self, root: Path, path: str) -> dict:
        try:
            with open(root / path, "rb") as table:
                return tomllib.load(table)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise self.error(f"cannot read the status table {path}: {error}") from error

    def keys(self, row: object, where: str, required: tuple[str, ...] = (),
             optional: tuple[str, ...] = ()) -> None:
        if not isinstance(row, dict):
            raise self.error(f"{where}: not a table")
        missing = [key for key in required if key not in row]
        unknown = sorted(set(row) - set(required) - set(optional))
        if missing or unknown:
            raise self.error(f"{where}: missing keys {missing}, unknown keys {unknown}")

    def section(self, table: dict, path: str, name: str) -> dict:
        rows = table[name]
        if not isinstance(rows, dict) or not rows:
            raise self.error(f"{path} [{name}]: no rows")
        return rows

    def rows(self, table: dict, path: str, name: str, statuses: list[tuple[str, int]], header: str) -> dict:
        rows = self.section(table, path, name)
        names = [status for status, _ in statuses]
        missing = [status for status in names if status not in rows]
        extra = sorted(set(rows) - set(names))
        if missing:
            raise self.error(f"{path} [{name}]: no row for {missing}, enumerators of the status enum of {header}")
        if extra:
            raise self.error(f"{path} [{name}]: {extra} name no enumerator of the status enum of {header}")
        return {status: rows[status] for status in names}

    def text(self, value: object, where: str, key: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise self.error(f"{where}: {key} is text")
        return " ".join(value.split())

    def refusal(self, value: object, where: str) -> str | None:
        if value is not None and value not in self.refusals:
            raise self.error(f"{where}: refusal {value!r} is no class of {RECORD_TABLE}")
        return value

    def sqlstate(self, value: object, where: str, key: str) -> str | None:
        if value is not None and not (isinstance(value, str) and SQLSTATE.fullmatch(value)):
            raise self.error(f"{where}: {key} {value!r} is not a SQLSTATE")
        return value

    def sdk_class(self, row: object, where: str) -> str:
        self.keys(row, where, required=("class",))
        if row["class"] not in self.classes:
            raise self.error(f"{where}: class {row['class']!r} is not in [classes]")
        return row["class"]

    def sdk_map(self, row: object, where: str, cudf_names: set[str]) -> dict[str, str]:
        self.keys(row, where, required=tuple(self.contexts))
        for context in self.contexts:
            if row[context] not in cudf_names:
                raise self.error(f"{where}: {context} {row[context]!r} is no enumerator of the status enum of "
                                 "cugeo/geometry/cudf/api.h")
        return {context: row[context] for context in self.contexts}


# ---------------------------------------------------------------- renderings


def interop_header(tables: Tables) -> str:
    lines = [*wrapped("//", generated(SDK_TABLE, "cugeo/geometry/cuda/api.h")),
             "#pragma once", "#include <cugeo/geometry/cuda/api.h>", "#include <cstdint>", "",
             "namespace cugeo::geometry::cudf_interop {",
             *wrapped("//", "The failure class of an SDK status. The classes with a refusal class are refusals: "
                            "valid work cuGeo declines, which another engine path may answer."),
             "enum class failure : uint32_t {"]
    for position, (name, row) in enumerate(tables.classes.items()):
        refusal = f" Refusal class {row['refusal']}." if row["refusal"] else ""
        lines += wrapped("  //", row["doc"] + refusal)
        lines.append(f"  {name}{' = 1' if position == 0 else ''},")
    lines += ["};", "", *wrapped("//", "The failure class of status, decided by its code alone; a value the "
                                       f"status enum does not define is failure::{tables.sdk_unknown_class}."),
              "[[nodiscard]] constexpr failure classify(cugeo_geometry_cuda_status status) noexcept {", "  switch (status) {"]
    lines += [f"    case {name}: return failure::{tables.sdk_classes[name]};" for name, _ in tables.sdk_statuses]
    lines += ["  }", f"  return failure::{tables.sdk_unknown_class};", "}", "",
              "// A status of cugeo/geometry/cuda/api.h and its failure class.",
              "struct status_class {", "  cugeo_geometry_cuda_status status;", "  const char* name;", "  failure kind;", "};", "",
              "// Every status of cugeo/geometry/cuda/api.h, in declaration order.",
              "inline constexpr status_class status_classes[] = {"]
    lines += [f'    {{{name}, "{name}", failure::{tables.sdk_classes[name]}}},' for name, _ in tables.sdk_statuses]
    lines += ["};", "} // namespace cugeo::geometry::cudf_interop"]
    return "\n".join(lines) + "\n"


def cudf_header(tables: Tables) -> str:
    contexts = list(tables.contexts)
    lines = [*wrapped("//", generated(CUDF_TABLE, "cugeo/geometry/cuda/api.h")),
             "#pragma once", "", '#include "cugeo/geometry/cudf/api.h"', "", "#include <cugeo/geometry/cuda/api.h>", "",
             "namespace cugeo::geometry::cudf::detail {"]
    for context, text in tables.contexts.items():
        lines += ["", *wrapped("//", f"The cugeo_geometry_cudf_status a failure with status reports in the {context} context. "
                                     f"{text} A success raised as a failure and a value the SDK status enum does not "
                                     "define are classified too."),
                  f"[[nodiscard]] constexpr cugeo_geometry_cudf_status map_{context}_status(cugeo_geometry_cuda_status status) noexcept {{",
                  "  switch (status) {"]
        lines += [f"    case {name}: return {tables.sdk_maps[name][context]};" for name, _ in tables.sdk_statuses]
        lines += ["  }", f"  return {tables.sdk_unknown_map[context]};", "}"]
    exhausting = [name for name, _ in tables.cudf_statuses if tables.statuses[name]["exhausts_resources"]]
    lines += ["", *wrapped("//", "Whether a failure with status reports exhausted device or host memory or another "
                                 "resource extent that a smaller unit of work may fit, so a retry after freeing memory "
                                 f"or in smaller units may succeed: {', '.join(exhausting)}. Every other status, and a "
                                 "value the enum does not define, is decided by the work or the data."),
              "[[nodiscard]] constexpr bool status_exhausts_resources(cugeo_geometry_cudf_status status) noexcept {",
              "  switch (status) {"]
    lines += [f"    case {name}: return {'true' if tables.statuses[name]['exhausts_resources'] else 'false'};"
              for name, _ in tables.cudf_statuses]
    lines += ["  }", "  return false;", "}"]
    row_errors = [name for name, _ in tables.cudf_statuses if tables.statuses[name]["row_error"]]
    lines += ["", *wrapped("//", "Whether a failure with status is a row error, which PostgreSQL raises only on "
                                 "a row it evaluates, so a LIMIT above that row may keep its count without it: "
                                 f"{', '.join(row_errors)}. Every other status, and a value the enum does not "
                                 "define, raises at once."),
              "[[nodiscard]] constexpr bool status_is_row_error(cugeo_geometry_cudf_status status) noexcept {",
              "  switch (status) {"]
    lines += [f"    case {name}: return {'true' if tables.statuses[name]['row_error'] else 'false'};"
              for name, _ in tables.cudf_statuses]
    lines += ["  }", "  return false;", "}"]
    lines += ["", "// The cugeo_geometry_cudf_status a failure reports in each context.", "struct SdkStatusMap final {",
              *[f"  cugeo_geometry_cudf_status {context};" for context in contexts], "};", "",
              "// A status of cugeo/geometry/cuda/api.h and what a failure with it reports.",
              "struct SdkStatusRow final {", "  cugeo_geometry_cuda_status status;", "  char const* name;", "  SdkStatusMap map;",
              "};", "", "// Every status of cugeo/geometry/cuda/api.h, in declaration order.",
              "inline constexpr SdkStatusRow kSdkStatusRows[] = {"]
    def designated(mapping: dict[str, str], indent: str) -> list[str]:
        return [f"{indent}.{context} = {mapping[context]}," for context in contexts]

    for name, _ in tables.sdk_statuses:
        lines += [f'    {{{name}, "{name}", {{', *designated(tables.sdk_maps[name], "        "), "    }},"]
    lines += ["};", "", "// What a failure with a value the SDK status enum does not define reports.",
              "inline constexpr SdkStatusMap kUnknownSdkStatus{", *designated(tables.sdk_unknown_map, "    "), "};",
              "", "}  // namespace cugeo::geometry::cudf::detail"]
    return "\n".join(lines) + "\n"


def alternation(names: list[str]) -> str:
    return " | ".join(names)


def rust_statuses(tables: Tables) -> str:
    names = [name for name, _ in tables.cudf_statuses]
    exhausting = [name for name in names if tables.statuses[name]["exhausts_resources"]]
    others = [name for name in names if name not in exhausting]
    lines = [*wrapped("//", generated(CUDF_TABLE, "cugeo/geometry/cudf/api.h")), "", "use super::*;", "",
             *wrapped("///", "Whether a native `status` reports exhausted device or host memory or another "
                             "resource extent that a smaller unit of work (an input in more, smaller partitions) "
                             "may fit, so a retry in smaller units may succeed: "
                             f"{', '.join(f'`{n}`' for n in exhausting)}. Every other status, and a value the enum "
                             "does not define, is decided by the work or the data, and a retry would fail the same "
                             "way."),
             "pub const fn cugeo_geometry_cudf_status_exhausts_resources(status: i32) -> bool {", "    match status {"]
    if exhausting:
        lines.append(f"        {alternation(exhausting)} => true,")
    if others:
        lines.append(f"        {alternation(others)} => false,")
    lines += ["        _ => false,", "    }", "}", ""]
    host = [name for name in names if tables.statuses[name]["exhausts"] == "host"]
    not_host = [name for name in names if name not in host]
    lines += [*wrapped("///", "Whether a native `status` reports exhausted host memory, not device memory: "
                              f"{', '.join(f'`{n}`' for n in host) or 'none'}. Device memory a caller retains "
                              "does not cause it. Every such status also exhausts resources."),
              "pub const fn cugeo_geometry_cudf_status_exhausts_host_memory(status: i32) -> bool {", "    match status {"]
    if host:
        lines.append(f"        {alternation(host)} => true,")
    if not_host:
        lines.append(f"        {alternation(not_host)} => false,")
    lines += ["        _ => false,", "    }", "}", "",
              *wrapped("///", "The SQLSTATE, in PostgreSQL's code space, that cuGeo raises for a native failure "
                              "with `status`, or `None` where the status determines none (the refusal class's "
                              "then applies) or the enum does not define it. It equals PostgreSQL's only where "
                              "PostgreSQL raises an error for the same query and data; for a refusal PostgreSQL "
                              "would answer the query."),
              "pub const fn cugeo_geometry_cudf_status_sqlstate(status: i32) -> Option<&'static str> {", "    match status {"]
    by_state: dict[str | None, list[str]] = {}
    for name in names:
        by_state.setdefault(tables.statuses[name]["sqlstate"], []).append(name)
    for state, group in by_state.items():
        value = "None" if state is None else f'Some("{state}")'
        lines.append(f"        {alternation(group)} => {value},")
    lines += ["        _ => None,", "    }", "}"]
    return "\n".join(lines) + "\n"


def class_methods(tables: Tables) -> list[str]:
    lines = [*wrapped("//", generated(RECORD_TABLE)), "",
             "use super::{Outcome, RefusalClass};", "use cugeo_geometry_plan::DiagnosticCode;", "use crate::engine::EngineError;", "use cugeo_geometry_plan::arithmetic::{DecimalConstructionError, OperandCoercionCode};", "",
             "impl RefusalClass {", "    /// The record name of the class.", "    pub const fn as_str(self) -> &'static str {",
             "        match self {"]
    lines += [f'            Self::{camel(name)} => "{name}",' for name in tables.refusals]
    lines += ["        }", "    }", "",
              *wrapped("    ///", "The SQLSTATE of a refusal of this class that no SQL code or native status "
                                  "determines. `resources_exhausted` reports a resource status a smaller unit of "
                                  "work may fit, which gives a class its exhausted SQLSTATE where it has one."),
              "    pub const fn sqlstate(self, resources_exhausted: bool) -> &'static str {", "        match self {"]
    for name, row in tables.refusals.items():
        if row["exhausted_sqlstate"]:
            lines.append(f'            Self::{camel(name)} if resources_exhausted => "{row["exhausted_sqlstate"]}",')
        lines.append(f'            Self::{camel(name)} => "{row["sqlstate"]}",')
    return lines + ["        }", "    }", "}"]


def rust_refusals(tables: Tables) -> str:
    lines = [*wrapped("//", generated(RECORD_TABLE, CUDF_TABLE)), "",
             "use crate::failure::RefusalClass;", "use crate::data::c_abi::*;", "use cugeo_geometry_sql::SqlCode;", "",
             "impl RefusalClass {",
              *wrapped("    ///", "The coarse refusal class of an SQL compilation failure with `code`; `None` for a nonrefusal "
                                  "error. A deciding common cause takes precedence."),
              "    pub const fn of_sql_code(code: SqlCode) -> Option<Self> {", "        match code {"]
    by_class: dict[str | None, list[str]] = {}
    for name, row in tables.sql_codes.items():
        by_class.setdefault(row["refusal"], []).append(f"SqlCode::{name}")
    for refusal, group in by_class.items():
        value = "None" if refusal is None else f"Some(Self::{camel(refusal)})"
        lines.append(f"            {alternation(group)} => {value},")
    lines += ["        }", "    }", ""]
    for name, row in tables.planner_refusals.items():
        lines += [*wrapped("    ///", f"The refusal class of {tables.planner_docs[name]}."),
                  f"    pub const {name.upper()}_REFUSAL: Self = Self::{camel(row['refusal'])};", ""]
    lines += [*wrapped("    ///", "The refusal class a native failure with `status` names; `None` when it is no "
                                  "refusal or the enum does not define it."),
              "    pub const fn of_native_status(status: i32) -> Option<Self> {", "        match status {"]
    by_class = {}
    for name, _ in tables.cudf_statuses:
        by_class.setdefault(tables.statuses[name]["refusal"], []).append(name)
    for refusal, group in by_class.items():
        value = "None" if refusal is None else f"Some(Self::{camel(refusal)})"
        lines.append(f"            {alternation(group)} => {value},")
    lines += ["            _ => None,", "        }", "    }", "}", "",
              "/// Every `SqlCode`, in the table's order.", "#[cfg(test)]",
              "pub(crate) const SQL_CODES: &[SqlCode] = &["]
    lines += [f"    SqlCode::{name}," for name in tables.sql_codes]
    lines.append("];")
    for name, row in tables.planner_refusals.items():
        lines += ["", f"/// The reason code the message of a `{name.upper()}_REFUSAL` refusal starts with.",
                  "#[cfg(test)]", f"pub(crate) const {name.upper()}_REFUSAL_CODE: &str = \"{row['code']}\";"]
    lines += ["", "/// The table's SQLSTATE of `code`, which `SqlCode::sqlstate` must equal.", "#[cfg(test)]",
              "pub(crate) const fn sql_code_sqlstate(code: SqlCode) -> Option<&'static str> {", "    match code {"]
    by_state: dict[str | None, list[str]] = {}
    for name, row in tables.sql_codes.items():
        by_state.setdefault(row["sqlstate"], []).append(f"SqlCode::{name}")
    for state, group in by_state.items():
        value = "None" if state is None else f'Some("{state}")'
        lines.append(f"        {alternation(group)} => {value},")
    lines += ["    }", "}"]
    return "\n".join(lines) + "\n"


def sql_binder_codes(tables: Tables) -> str:
    lines = [*wrapped("//", generated(RECORD_TABLE)), "", "use crate::SqlCode;",
             "use cugeo_geometry_plan::DiagnosticCode;", "", "impl SqlCode {",
             "    pub(crate) const fn of_binder(code: DiagnosticCode) -> Self {", "        match code {"]
    lines += [f"            DiagnosticCode::{code} => Self::{row['sql_code']},"
              for code, row in tables.common_codes["binder"].items()]
    lines += ["        }", "    }"]
    for origin in ("decimal", "coercion"):
        enum = COMMON_INPUTS[origin][1]
        lines += [f"    pub(crate) const fn of_{origin}(code: cugeo_geometry_plan::arithmetic::{enum}) -> Self {{", "        match code {"]
        lines += [f"            cugeo_geometry_plan::arithmetic::{enum}::{code} => Self::{row['sql_code']}," for code, row in tables.common_codes[origin].items()]
        lines += ["        }", "    }"]
    return "\n".join(lines + ["}"]) + "\n"


def common_refusals(tables: Tables) -> str:
    lines = class_methods(tables)
    for origin, (_, enum) in COMMON_INPUTS.items():
        rows = tables.common_codes[origin]
        for method, result_type in (("outcome", "Outcome"), ("code", "&'static str"),
                                    ("sqlstate", "Option<&'static str>")):
            arg = "&" + enum if origin == "builder" else enum
            lines += ["", f"pub(crate) const fn {origin}_{method}(code: {arg}) -> {result_type} {{",
                      "    match code {"]
            for code, row in rows.items():
                pattern = f"{enum}::{code}" + ("(_)" if origin == "builder" and row["payload"] else "")
                value = {"outcome": (f"Outcome::Refusal(RefusalClass::{camel(row['refusal'])})"
                                      if row["refusal"] else "Outcome::Error"),
                         "code": f'"{code}"',
                         "sqlstate": f'Some("{row["sqlstate"]}")' if row["sqlstate"] else "None"}[method]
                lines.append(f"        {pattern} => {value},")
            lines += ["    }", "}"]
    return "\n".join(lines) + "\n"


def fragment_refusals(tables: Tables) -> str:
    lines = [*wrapped("//", generated(RECORD_TABLE)), "", "use super::RefusalClass;", "", "impl RefusalClass {"]
    for name, row in tables.planner_refusals.items():
        if row["fragment"]:
            lines += [*wrapped("    ///", f"The refusal class of {tables.planner_docs[name]}."),
                      f"    pub const {name.upper()}_REFUSAL: Self = Self::{camel(row['refusal'])};"]
    lines.append("}")
    return "\n".join(lines) + "\n"


def json_copy(tables: Tables) -> str:
    copy = {
        "generated": generated(*TABLES, "cugeo/geometry/cuda/api.h", "cugeo/geometry/cudf/api.h"),
        "refusal_classes": tables.refusals,
        "sql_codes": tables.sql_codes,
        "common_codes": tables.common_codes,
        "planner_refusals": tables.planner_refusals,
        "cugeo_geometry_cuda_classes": tables.classes,
        "cugeo_geometry_cuda_statuses": {name: {"value": value, "class": tables.sdk_classes[name], "cugeo_geometry_cudf": tables.sdk_maps[name]}
                           for name, value in tables.sdk_statuses},
        "cugeo_geometry_cuda_unknown": {"class": tables.sdk_unknown_class, "cugeo_geometry_cudf": tables.sdk_unknown_map},
        "cugeo_geometry_cudf_contexts": tables.contexts,
        "cugeo_geometry_cudf_statuses": {name: {"value": value, **tables.statuses[name]} for name, value in tables.cudf_statuses},
    }
    return json.dumps(copy, indent=2) + "\n"


def render(root: Path, sdk_statuses: list[tuple[str, int]], cudf_statuses: list[tuple[str, int]],
           error: type[Exception]) -> dict[str, str]:
    """Every rendering of the tables under `root`, by path; raises `error` on a table that does not
    classify exactly the statuses given."""
    tables = Tables(root, sdk_statuses, cudf_statuses, error)
    return {INTEROP_HEADER: interop_header(tables), CUDF_HEADER: cudf_header(tables),
            RUST_STATUSES: rust_statuses(tables), RUST_REFUSALS: rust_refusals(tables),
            FRAGMENT_REFUSALS: fragment_refusals(tables), COMMON_REFUSALS: common_refusals(tables), SQL_BINDER_CODES: sql_binder_codes(tables), JSON_COPY: json_copy(tables)}
