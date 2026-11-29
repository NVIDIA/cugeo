#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored answers come from the independent reference pinned in
tests/fixtures/reference-environment.json; stage_oracle.json seals the header.
Cell units and encodings: t timestamp epoch microseconds, u duration microseconds,
i integer, f Float64, n NUMERIC, d scaled Decimal, b Boolean t/f, s UTF-8.
A null pointer denotes SQL NULL; text ordering uses COLLATE "C"."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.append(str(ROOT / "tools"))
from oracle_semi_cases import *  # noqa: E402,F401,F403  (re-exports oracle_join_cases)
from oracle_pair_cases import PAIR_CASES, PairError  # noqa: E402
import oracle_point_join_cases  # noqa: E402,F401  (registers the pp_pj_* cases in PAIR_CASES)
import oracle_window_cases  # noqa: E402,F401  (appends the win_* cases to CASES)
import oracle_geoarrow_cases  # noqa: E402,F401  (appends the ga_* cases to CASES)
import oracle_limit_row_error_cases  # noqa: E402,F401  (appends the re_* cases to CASES)
from oracle_limit_row_error_cases import WINNER_ROWS  # noqa: E402
from oracle_unit_cases import UNIT_RESULT_ROWS  # noqa: E402  (appends the unit_* cases to CASES)
import oracle_classify_cases  # noqa: E402,F401  (appends the jc_* cases to CASES)

# A new list: extending in place would also add the pair cases to
# oracle_join_cases.CASES, which the pair-case tests read as the other cases.
CASES = CASES + [c.generator_tuple() for c in PAIR_CASES]
# Topology diagnostics have function prefixes, coordinates and join-order-dependent
# argument order; compare only the pinned fragment (pair_case_compare.py).
PAIR_MESSAGES = {c.name: c.expect.contains for c in PAIR_CASES if isinstance(c.expect, PairError)}
# Documented deliberate differences: the native tests hold cuGeo to `expect`.
PAIR_DIFFERENCES = {c.name: c for c in PAIR_CASES if c.postgis is not None}
DELIVERY_ERRORS = {c.name: c.delivery_errors for c in PAIR_CASES if c.delivery_errors}
# The allowed leniency (contracts/expressions.md, "Qual order", and
# contracts/limit.md, items no sort key reads under ORDER BY ... LIMIT): the
# header records PostgreSQL's error beside cuGeo's rows.
LENIENT = {c.name for c in PAIR_CASES if c.lenient} | set(WINNER_ROWS) | set(UNIT_RESULT_ROWS)

def reply_rows(statement: str, reply: str, width: int, rows: str = 'some',
               header: bool = False) -> list[list[str | None]]:
    """The lines of `psql`'s `reply` to `statement` as cell lists, NULL as None.

    An empty `reply` has no lines; any other reply is newline-terminated, and each
    line, a blank one included, is a row. `width` is the column count of every line.
    `rows` is the number of data lines the reply must hold: 'some' (at least one),
    'none' (zero) or 'any'. With `header` the first line is the column names
    (`\\pset tuples_only off`), returned first and never counted as a row. Raises
    SystemExit on an unterminated reply, a missing header, a line that is not `width`
    cells or a row count `rows` refuses."""
    if rows not in ('some', 'none', 'any'):
        raise SystemExit(f'{statement}: rows must be some, none or any, not {rows!r}')
    if reply != '' and not reply.endswith('\n'):
        raise SystemExit(f'{statement}: the reply does not end in a newline')
    lines = reply[:-1].split('\n') if reply else []
    if header and not lines:
        raise SystemExit(f'{statement}: PostgreSQL printed no header')
    table = [[None if cell == '\x1e' else cell for cell in line.split('\x1f')] for line in lines]
    for cells in table:
        if len(cells) != width:
            raise SystemExit(f'{statement}: {cells} does not have {width} columns')
    count = len(table) - int(header)
    if (rows == 'some' and count == 0) or (rows == 'none' and count != 0):
        raise SystemExit(f'{statement}: PostgreSQL returned {count} rows, expected {rows}')
    return table

def divergence(reason: str, wording: bool = False, cugeo_message: str | None = None) -> dict:
    """A known difference between cuGeo's error and PostgreSQL's, stated by `reason`.
    `wording` is set where cuGeo's message does not contain PostgreSQL's; `cugeo_message` is
    the part of cuGeo's message that names the cause in its place."""
    if cugeo_message is not None and not wording:
        raise SystemExit(f'{reason}: cuGeo wording is recorded only for a wording divergence')
    return {'reason': reason, 'wording': wording, 'cugeo_message': cugeo_message}

FRONTEND_SQLSTATE = divergence("the SQL frontend's diagnostic carries no SQLSTATE")

def error_case(name: str, raised: dict, expect: str, code: str, sqlstate: str | None,
               known_divergence: dict | None = None) -> dict:
    """A manifest error case (read by crates/execution/tests/support/postgres_errors.rs).

    `raised` is the stored error PostgreSQL raised for the case, {'sqlstate': its SQLSTATE,
    'message': its primary message}, and becomes `postgresql`; its message must contain `expect`.
    `code` is the failure code cuGeo must report: a native status name (`CUGEO_GEOMETRY_CUDF_*`) or an SQL
    frontend `SqlCode` name. `sqlstate` is the SQLSTATE cuGeo must raise, None where it raises
    none. Without `known_divergence` cuGeo's SQLSTATE is PostgreSQL's and cuGeo's
    message contains PostgreSQL's; `known_divergence` (see `divergence`) records where it
    does not, and is refused where nothing diverges."""
    if expect not in raised['message']:
        raise SystemExit(f'{name}: PostgreSQL raised {raised!r}, which does not contain {expect!r}')
    agrees = sqlstate == raised['sqlstate']
    if known_divergence is None and not agrees:
        raise SystemExit(f'{name}: cuGeo SQLSTATE {sqlstate} against PostgreSQL {raised["sqlstate"]} '
                         'needs a recorded divergence')
    if known_divergence is not None and agrees and not known_divergence['wording']:
        raise SystemExit(f'{name}: the recorded divergence does not diverge')
    return {'name': name, 'postgresql': raised, 'code': code, 'sqlstate': sqlstate,
            'divergence': known_divergence}

def sql_literal(value):
    if value is None:
        return 'NULL'
    if isinstance(value, float):
        if math.isnan(value):
            return "'NaN'::float8"
        if math.isinf(value):
            return "'Infinity'::float8" if value > 0 else "'-Infinity'::float8"
        return repr(value) + '::float8'
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)

class Outcome(NamedTuple):
    """One case's statuses as the header records them."""
    name: str
    status: str            # cuGeo's expected native status
    reference_status: str  # the native status of PostgreSQL's own result
    lenient: bool          # the allowed leniency

def leniency_violations(outcomes):
    """The cases that break the one-way invariant (contracts/expressions.md,
    "Qual order", and contracts/limit.md): cuGeo raises where PostgreSQL returns rows or no rows, or
    cuGeo answers where PostgreSQL raises outside the allowed leniency, or a
    case marked lenient is not one."""
    problems = []
    for o in outcomes:
        cugeo_raises = o.status != 'CUGEO_GEOMETRY_CUDF_SUCCESS'
        reference_raises = o.reference_status != 'CUGEO_GEOMETRY_CUDF_SUCCESS'
        if cugeo_raises and not reference_raises:
            problems.append(f'{o.name}: expects {o.status} where PostgreSQL returns rows')
        elif reference_raises and not cugeo_raises and not o.lenient:
            problems.append(f'{o.name}: answers where PostgreSQL raises {o.reference_status}, '
                            'outside the allowed leniency')
        elif o.lenient and (cugeo_raises or not reference_raises):
            problems.append(f'{o.name}: marked lenient, but PostgreSQL gives '
                            f'{o.reference_status} and cuGeo expects {o.status}')
    return problems

CASES_OPEN = 'inline Case const kCases[] = {'
CASES_CLOSE = '};'
DELIVERY_OPEN = 'inline DeliveryError const kDeliveryErrors[] = {'
CASE_ENTRY = re.compile(r'  \{"(?P<name>[^"]+)", ".*", "(?P<status>CUGEO_GEOMETRY_CUDF_\w+)", (?:true|false), '
                        r'"\w*", \d+, \w+, "(?P<reference>CUGEO_GEOMETRY_CUDF_\w+)", '
                        r'(?P<message>nullptr|".*")\},')

def recorded_outcomes(header=None):
    """Each kCases entry as an Outcome, from the retained oracle when `header` is None.
    A case is lenient where the header records PostgreSQL's error text."""
    if header is None:
        header = (HERE / 'stage_oracle.inc').read_text()
    return [Outcome(m['name'], m['status'], m['reference'], m['message'] != 'nullptr')
            for m in CASE_ENTRY.finditer(header)]

def header_violations(header, names):
    """What keeps a stage_oracle.inc text from recording the cases `names`,
    in order, under the one-way invariant: no case to record, a kCases block
    without its opening or closing line, a block line that is no kCases
    entry, an entry without both reference fields, a recorded case list that
    is not `names` (empty, truncated, reordered or extended), and
    leniency_violations of the recorded outcomes. Empty when the header is
    complete and holds the invariant."""
    problems = [] if names else ['no case to record']
    lines = header.split('\n')
    if CASES_OPEN not in lines:
        return problems + ['the header has no kCases block']
    start = lines.index(CASES_OPEN) + 1
    if CASES_CLOSE not in lines[start:]:
        return problems + ['the kCases block is not closed']
    block = lines[start:lines.index(CASES_CLOSE, start)]
    entries = [line for line in block if line.startswith('  {"')]
    unknown = [line for line in block if line.strip() and not line.startswith('  {"')]
    if unknown:
        problems.append(f'{len(unknown)} kCases block lines are not case entries')
    outcomes = recorded_outcomes('\n'.join(entries))
    if len(outcomes) != len(entries):
        problems.append(f'{len(entries) - len(outcomes)} of {len(entries)} kCases entries '
                        'lack a recorded reference status')
    recorded = [o.name for o in outcomes]
    if recorded != list(names):
        problems.append(f'the header records {len(recorded)} cases, not the {len(names)} '
                        'generated ones in order')
    if names and recorded == list(names):
        expected = [f'  {{{cpp_string(name)}, {cpp_string(error_status(error.sqlstate, error.contains))}, '
                    f'{cpp_string(error.sqlstate)}, {cpp_string(error.contains)}}},'
                    for name, errors in DELIVERY_ERRORS.items() for error in errors]
        if DELIVERY_OPEN not in lines:
            problems.append('the header has no delivery-error input models')
        else:
            first = lines.index(DELIVERY_OPEN) + 1
            if CASES_CLOSE not in lines[first:]:
                problems.append('the delivery-error block is not closed')
            elif lines[first:lines.index(CASES_CLOSE, first)] != expected + [
                    '  {nullptr, nullptr, nullptr, nullptr},']:
                problems.append('delivery errors differ from the independent input models')
    return problems + leniency_violations(outcomes)

def cpp_string(value):
    if value is None:
        return 'nullptr'
    out = '"'
    for byte in value.encode('utf-8'):
        if byte in (0x22, 0x5c):
            out += '\\' + chr(byte)
        elif 0x20 <= byte < 0x7f:
            out += chr(byte)
        else:
            out += f'\\x{byte:02x}""'
    return out + '"'


def metric_grading_text():
    """C++ comparison budgets/populations from the independent pair-case model."""
    lines = ['// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.',
             '// SPDX-License-Identifier: Apache-2.0', '', '// Generated by generate.py metric-grading; do not edit.',
             '#pragma once', '#include <cstddef>', '#include <limits>', 'namespace stage_oracle {',
             'struct MetricOrderKey { std::size_t column; bool descending; bool nulls_first; };',
             'struct MetricReference { char const* name; char const* types; std::size_t rows; char const* const* cells; double const* errors; MetricOrderKey const* keys; std::size_t key_count; bool const* signed_columns; double const* minimum_magnitudes; };']
    def number(x):
        return 'std::numeric_limits<double>::infinity()' if math.isinf(x) else repr(x)
    def cell(x):
        return cpp_string(None if x is None else 'NaN' if isinstance(x, float) and math.isnan(x) else
                          'Infinity' if x == math.inf else '-Infinity' if x == -math.inf else str(x))
    cases = [c for c in PAIR_CASES if c.grading is not None]
    if not cases:
        raise ValueError("no metric grading cases")
    for c in cases:
        g = c.grading
        if not set(c.types) <= set('idf'):
            raise ValueError(f'{c.name}: unsupported metric grading types')
        if not g.rows or len(g.rows) != len(g.errors) or any(len(r) != len(c.types) for r in g.errors):
            raise ValueError(f'{c.name}: incomplete metric grading population')
        name = c.name
        if g.minimum_magnitudes is not None:
            if len(g.minimum_magnitudes) != len(g.rows) or any(
                    len(row) != len(c.types) or any(not math.isfinite(x) or x < 0 for x in row)
                    for row in g.minimum_magnitudes):
                raise ValueError(f'{name}: invalid one-sided metric bounds')
            lines.append(f'inline double const {name}_metric_minima[] = {{' + ', '.join(number(x) for row in g.minimum_magnitudes for x in row) + '};')
        lines += [f'inline char const* const {name}_metric_cells[] = {{' + ', '.join(cell(x) for r in g.rows for x in r) + '};',
                  f'inline double const {name}_metric_errors[] = {{' + ', '.join(number(x) for r in g.errors for x in r) + '};',
                  f'inline MetricOrderKey const {name}_metric_keys[] = {{' + ', '.join('{'+str(k)+', '+str(d).lower()+', '+str(n).lower()+'}' for k,d,n in g.keys) + '};',
                  f'inline bool const {name}_metric_signed[] = {{' + ', '.join(str(i in g.signed).lower() for i in range(len(c.types))) + '};']
    lines.append('inline MetricReference const kMetricReferences[] = {')
    for c in cases:
        minima = c.name + '_metric_minima' if c.grading.minimum_magnitudes is not None else 'nullptr'
        lines.append(f'  {{"{c.name}", "{c.types}", {len(c.grading.rows)}, {c.name}_metric_cells, {c.name}_metric_errors, {c.name}_metric_keys, {len(c.grading.keys)}, {c.name}_metric_signed, {minima}}},')
    return '\n'.join(lines + ['};', '}  // namespace stage_oracle', ''])


def metric_grading_file(check=False):
    """Write/check model-derived grading only; retain every captured oracle byte."""
    import json
    import oracle_manifest
    output = HERE / 'pair_metric_grading.inc'
    manifest_path = HERE / 'pair_metric_grading.json'
    rendered = metric_grading_text().encode()
    inputs = [HERE / name for name in ('generate.py', 'oracle_pair_cases.py', 'pair_oracle_model.py', 'stage_oracle.inc')]
    fields = dict(generator=str(Path(__file__).resolve().relative_to(ROOT)),
                  derived_from={str(p.relative_to(ROOT)): oracle_manifest.digest(p.read_bytes()) for p in inputs})
    manifest = oracle_manifest.encode(fields | dict(sha256={output.name: oracle_manifest.digest(rendered)}))
    if check:
        if output.read_bytes() != rendered or manifest_path.read_bytes() != manifest:
            raise ValueError('metric grading differs from its independent model')
    else:
        output.write_bytes(rendered)
        manifest_path.write_bytes(manifest)
    print(f'{len([c for c in PAIR_CASES if c.grading is not None])} metric grading cases')


def main(argv):
    """`metric-grading` writes, and `metric-grading --check` checks, pair_metric_grading.inc and its
    manifest from the independent pair-case model; any other arguments exit with the usage."""
    if argv not in (['metric-grading'], ['metric-grading', '--check']):
        raise SystemExit('usage: generate.py metric-grading [--check]')
    metric_grading_file(check='--check' in argv)

if __name__ == '__main__':
    main(sys.argv[1:])
