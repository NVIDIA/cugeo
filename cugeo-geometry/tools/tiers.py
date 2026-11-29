# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test tiers: the one tier vocabulary of ctest labels, Python tests and live tests (a check helper).

    uv run --no-sync python tools/tiers.py ctest-regex <tier>   prints the ctest -L regular expression of a run of <tier>

Tiers, in order: ``merge`` (every merge gate), ``nightly`` (the nightly run) and ``on-demand`` (only when asked
for). A run selects one tier and runs every test of that tier and of the tiers before it, so a nightly run also
runs the merge tier and an on-demand run runs everything. A test that declares no tier is in ``merge``.

- ctest: the label ``tier:<tier>`` (``backends/cuda/cmake/TestTiers.cmake`` adds ``tier:merge`` to every
  test without one); ``ctest -L`` takes ``ctest_label_regex(selected)``.
- Python (unittest): decorate a test or class with ``@tier("nightly")``; it reports a skip outside a nightly or
  on-demand run. ``@tier("merge", budget_exempt="<reason>")`` exempts a merge-tier test from the ``OVER`` line of
  ``tools/test_membership.py check``. Import with ``sys.path`` holding ``tools/``.
- Live tests: a ``tier:<tier>`` clause of the test's ignore reason, which ``tools/live_tests.py`` reads.

The selected tier comes from the ``CUGEO_TEST_TIER`` environment variable (default ``merge``);
``tools/run_all_suites.sh --tier`` sets it for every suite.
"""

from __future__ import annotations

import os
import sys
import unittest

TIERS = ("merge", "nightly", "on-demand")
ENVIRONMENT = "CUGEO_TEST_TIER"
ATTRIBUTE = "cugeo_test_tier"
EXEMPT_ATTRIBUTE = "cugeo_budget_exempt"


def checked(name: str) -> str:
    """`name` if it is a tier, else ValueError."""
    if name not in TIERS:
        raise ValueError(f"unknown test tier {name!r}; tiers are {', '.join(TIERS)}")
    return name


def selected() -> str:
    """The tier this run selects: CUGEO_TEST_TIER, or merge when it is unset or empty."""
    return checked(os.environ.get(ENVIRONMENT) or "merge")


def runs(test_tier: str, run_tier: str | None = None) -> bool:
    """Whether a run of `run_tier` (default: selected()) runs a test of `test_tier`."""
    return TIERS.index(checked(test_tier)) <= TIERS.index(checked(run_tier or selected()))


def ctest_label_regex(run_tier: str) -> str:
    """The ``ctest -L`` regular expression that selects the tests a run of `run_tier` runs."""
    included = TIERS[: TIERS.index(checked(run_tier)) + 1]
    return "^tier:(" + "|".join(included) + ")$"


def tier(name: str, *, budget_exempt: str = ""):
    """unittest decorator: the test or class belongs to tier `name` and skips in runs that exclude it.

    The decorated object carries the tier as attribute ``ATTRIBUTE``, which ``tools/test_membership.py`` reads.
    A non-empty `budget_exempt`, the reason, sets ``EXEMPT_ATTRIBUTE`` and exempts a merge-tier test from the
    check's ``OVER`` line.
    """
    checked(name)
    if budget_exempt and name != "merge":
        raise ValueError("budget_exempt applies to a merge-tier test")
    skip = unittest.skipUnless(runs(name), f"tier {name}: not in a {selected()} run ({ENVIRONMENT}={name} runs it)")

    def decorate(test):
        test = skip(test)
        setattr(test, ATTRIBUTE, name)
        if budget_exempt:
            setattr(test, EXEMPT_ATTRIBUTE, budget_exempt)
        return test

    return decorate


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "ctest-regex":
        sys.exit("usage: tiers.py ctest-regex <tier>")
    try:
        print(ctest_label_regex(sys.argv[2]))
    except ValueError as error:
        sys.exit(str(error))
