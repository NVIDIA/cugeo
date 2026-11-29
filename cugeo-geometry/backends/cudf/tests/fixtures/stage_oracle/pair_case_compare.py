# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare against independent model or captured SQL rows. NaNs compare equal. Signed zero is exact."""
from __future__ import annotations

import math
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pair_oracle_model as model
from oracle_pair_cases import PairCase, PairError  # noqa: E402

RELATIVE_TOLERANCE = 1e-12  # the C++ approx_equal rule

def parse_float(text):
    return float(text)  # also parses PostgreSQL's NaN, Infinity and -Infinity


def same_float(got, want, approximate, metric=False):
    if math.isnan(got) or math.isnan(want):
        return math.isnan(got) and math.isnan(want)
    if metric and math.isfinite(got) and math.isfinite(want):
        if got == 0 or want == 0:
            return got == want and math.copysign(1, got) == math.copysign(1, want)
        return got > 0 and want > 0 and abs(got - want) <= 1e-14 * max(1.0, abs(want))
    if approximate and math.isfinite(got) and math.isfinite(want):
        return abs(got - want) <= RELATIVE_TOLERANCE * max(1.0, abs(want))
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)

def canonical(value, tag):
    """A comparable text for one expected (Python) or observed (PostgreSQL text) cell."""
    if value is None:
        return 'NULL'
    if tag == 'f':
        value = parse_float(value) if isinstance(value, str) else float(value)
        return 'NaN' if math.isnan(value) else repr(value)
    if tag == 'b':
        return {'t': 'true', 'f': 'false', True: 'true', False: 'false'}[value]
    if tag == 'i':
        return str(int(value))
    if tag == 'd':
        return str(Decimal(value))
    return str(value)


def compare_metric_rows(case, got):
    """Reference-population membership, actual-key order and LIMIT boundary proof.

    As in BoundaryTie's widened-reference proof, every occurrence comes from
    the independent uncapped population. An omitted row must be able to sort
    after the actual last row within its own propagated uncertainty.
    """
    grading = case.grading
    minima = grading.minimum_magnitudes or [(0.0,) * len(case.types) for _ in grading.rows]
    pool = {int(row[0]): (row, error, minimum)
            for row, error, minimum in zip(grading.rows, grading.errors, minima)}
    if len(pool) != len(grading.rows):
        return ['metric population has duplicate identities']
    observed, used, problems = [], set(), []
    for index, row in enumerate(got):
        key = int(row[0]) if row[0] is not None else None
        if key not in pool or key in used:
            problems.append(f'row {index}: unknown or repeated identity {key}')
            continue
        used.add(key)
        want, errors, minimum = pool[key]
        values = []
        for c, (cell, reference, tag, error) in enumerate(zip(row, want, case.types, errors)):
            value = None if cell is None else (float(cell) if tag == 'f' else
                    Decimal(cell) if tag == 'd' else int(cell))
            values.append(value)
            if cell is None or reference is None:
                ok = cell is None and reference is None
            elif tag == 'f' and error >= 0 and math.isfinite(value) and math.isfinite(reference):
                ok = (same_float(value, reference, False) if error == 0 else
                      abs(value - reference) <= error and abs(value) >= minimum[c])
                if c in grading.signed:
                    ok = ok and (value == 0) == (reference == 0) and \
                        math.copysign(1, value) == math.copysign(1, reference)
            elif tag == 'f':
                ok = same_float(value, reference, c in case.tolerance)
            else:
                ok = canonical(cell, tag) == canonical(reference, tag)
            if not ok:
                problems.append(f'row {index} col {c}: got {cell}, expected {reference} +/- {error}')
        observed.append(values)
    def key(row):
        return tuple(model.sort_key(row[c], desc, nulls) for c, desc, nulls in grading.keys)
    if any(key(a) > key(b) for a, b in zip(observed, observed[1:])):
        problems.append('rows are not ordered by actual SQL keys and exact tie-breakers')
    if observed:
        for identity, (row, errors, minimum) in pool.items():
            if identity in used:
                continue
            worst = list(row)
            for c, desc, _ in grading.keys:
                if errors[c] > 0 and row[c] is not None and math.isfinite(row[c]):
                    value = math.nextafter(row[c] + (-errors[c] if desc else errors[c]),
                                           -math.inf if desc else math.inf)
                    if c in grading.signed:
                        if row[c] > 0: value = max(math.ulp(0.0), minimum[c], value)
                        if row[c] < 0: value = min(-math.ulp(0.0), -minimum[c], value)
                    worst[c] = max(-sys.float_info.max, min(sys.float_info.max, value))
            if key(worst) < key(observed[-1]):
                problems.append(f'LIMIT omits required identity {identity}')
    return problems


def compare(case, result, expect=None):
    """Mismatches of `result` against `expect` (default: the case's own
    expectation); empty when they match."""
    expect = case.expect if expect is None else expect
    if isinstance(expect, PairError):
        if 'error' not in result:
            return [f'expected SQLSTATE {expect.sqlstate}, got {len(result["rows"])} rows']
        problems = []
        if result['error'] != expect.sqlstate:
            problems.append(f'SQLSTATE {result["error"]}, expected {expect.sqlstate}')
        if expect.contains not in result['message']:
            problems.append(f'message {result["message"]!r} lacks {expect.contains!r}')
        return problems
    if 'error' in result:
        return [f'unexpected error {result["error"]}: {result["message"]}']
    got, want = result['rows'], expect
    if len(got) != len(want):
        return [f'{len(got)} rows, expected {len(want)}']
    for row in got + [list(r) for r in want]:
        if len(row) != len(case.types):
            return [f'row width {len(row)} != types {case.types!r}']
    if case.grading is not None:
        return compare_metric_rows(case, got)
    if not case.ordered:
        def row_key(row):
            exact, metrics = [], []
            for column, (cell, tag) in enumerate(zip(row, case.types)):
                value = canonical(cell, tag)
                if column in case.metrics and cell is not None and math.isfinite(float(cell)):
                    exact.append('metric')
                    metrics.append(float(cell))
                else:
                    exact.append(value)
            return tuple(exact), tuple(metrics)
        got, want = sorted(got, key=row_key), sorted(want, key=row_key)
    problems = []
    for index, (g, w) in enumerate(zip(got, want)):
        for column, (cell, value, tag) in enumerate(zip(g, w, case.types)):
            if (cell is None) != (value is None):
                ok = False
            elif cell is None:
                ok = True
            elif tag == 'f':
                ok = same_float(parse_float(cell), float(value), column in case.tolerance,
                                column in case.metrics)
            else:
                ok = canonical(cell, tag) == canonical(value, tag)
            if not ok:
                problems.append(f'row {index} col {column}: got {cell}, expected '
                                f'{canonical(value, tag)}')
    return problems


def compare_postgis(case: PairCase, result):
    """Compare independent reference rows without candidate metric budgets."""
    return compare(case._replace(grading=None, metrics=()), result, case.postgis)
