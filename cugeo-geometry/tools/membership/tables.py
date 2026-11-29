# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gate suites whose tests membership checks and the tables under ``tests/membership/``: their columns and
readers.

``suites()`` is every gate suite whose build lists its tests; ``UNCHECKED`` gives each other gate suite with
its reason. The tables are tab-separated with a header row; ``#`` starts a comment line. Readers raise
``Unreadable``, the tool's exit-2 error, on a missing file, a header other than the table's columns, a malformed
row or a row given twice. The declared skips are not a table: each is the file
``tests/membership/skips/<suite>/<test>.txt`` holding its reason (``read_skips``). Paths are relative to the
checkout `root`; ``tracked`` leaves out ``EXCLUDED``.
"""

from __future__ import annotations

import fnmatch
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import tiers

MEMBERSHIP = Path("tests/membership")
SKIPS = MEMBERSHIP / "skips"
SKIP_SUFFIX = ".txt"
UNRUN_COLUMNS = ("path", "reason")
CONTROLS_COLUMNS = ("guard", "suite", "test")
LISTING_COLUMNS = ("suite", "test", "tier")
LISTING = "test-listing.tsv"
# The tier column of a listed test its run reports but does not run.
NOT_RUN = "-"
NONE = "-"
EXCLUDED = ("third_party/",)

# Gate suites whose tests membership does not check one by one, and why.
UNCHECKED = {
    "rust-toolchain": "tools/rust_toolchain.py: the cargo suites' rustc, cargo, clippy and rustfmt against the "
                      "rust-toolchain.toml pin, before the lanes",
    "test-membership-preflight": "the build-free membership rules and the build-tree check, before the lanes",
    "build-native-parity": "builds cugeo_geometry_cudf_native_parity; its tests run in ctest-cugeo-geometry-cudf",
    "cargo-fmt": "formatting check of the whole workspace",
    "cargo-clippy": "lint check of the whole workspace",
    "cargo-build-no-default": "builds the no-default-features tests; runs none",
    "raster-host": "cugeo-raster's host-format and host-native lanes; their summary grades the suite",
    "raster-gpu": "Raster merge delegate grades its ordered native, libtest, pytest and GDAL selections and completion",
    "proj-gpu": "cugeo-proj's merge GPU delegate grades native, CUDA Python and runtime-PROJ oracle reports",
    "build-live-tests": "builds the live-test binaries; runs none",
    "tier2-references": "SpatialBench references; tier2 grades them",
    "tier2-run": "SpatialBench runs; tier2 grades them",
    "tier2-generic": "SpatialBench --force-generic runs; tier2 grades them (report --differential)",
    "tier2": "run.py report --gate fails a missing, crashed or wrong case",
    "test-membership": "this check",
}


class Unreadable(Exception):
    """An input the check cannot read: a usage error, exit 2."""


@dataclass(frozen=True)
class Suite:
    """A gate suite whose tests membership checks. ``argv`` follows ``python -m unittest``; ``tree`` is under the build dir,
    configured from ``source`` (relative to the checkout). A ``prebuilt`` tree is built before the gate starts
    (tools/build_native.sh, or the builder ``recipe`` names); the gate configures and builds the others itself.
    ``recipe`` is what the refusal of a missing tree tells the caller to run. ``select`` holds the ctest label
    options that pick a ctest suite's tests out of its tree, beside the tier filter and any ``-R``; the suites of
    one tree partition its tests, and the gate's run, the on-demand inventory and the CI identity record all apply
    them (``ctest_selection``). A ``whole_device`` suite runs after the gate's lanes, with every slot of the
    device, and each test it selects must execute and pass: no skip of it passes, waived or not, and the skips
    directory holds no declaration for it. ``required`` anchors a partial qualification scope to test identities that must
    exist and execute successfully, even when a skip declaration exists."""

    name: str
    kind: str
    argv: tuple[str, ...] = ()
    tree: str = ""
    source: str = ""
    prebuilt: bool = False
    recipe: str = ""
    select: tuple[str, ...] = ()
    whole_device: bool = False
    required: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observed:
    """A test of a run record: its tier (None when the record gives none), whether it ran (passed or failed)
    rather than skipped, its skip reason or outcome, and whether it passed. A ctest record also gives, for a test
    that skipped, the external defect of each waiver line its output holds (``records.WAIVED``), the seconds it
    took (``time`` of its JUnit case) and whether its registration carries the ``budget:exempt`` label."""

    tier: str | None
    ran: bool
    detail: str
    passed: bool
    waivers: tuple[str, ...] = ()
    seconds: float = 0.0
    exempt: bool = False


# The ctest label of the tests that need the device to themselves (backends/cudf-interop/README.md, "Sanitizer
# checks").
WHOLE_GPU = "^whole-gpu$"
INSTALLED_TRANSFORM = "tests.test_cugeo.InstalledTransform.test_wheel_uses_selected_native_transform_capability"
# The Python tests an explicit ON qualification runs: the installed capability and the projected taxi workflow's
# end-to-end completion, which an OFF build refuses at its transform stages.
TRANSFORM_PYTHON = (INSTALLED_TRANSFORM, *(f"tests.test_taxi_projected_public.TaxiProjectedSession.{name}" for name in (
    "test_complete_full_rows", "test_named_stages_full_rows", "test_complete_and_staged_forms_agree")))
NATIVE_TRANSFORM = "cugeo_geometry_cudf_live_stage_transform_test"


def transform_qualification() -> bool:
    """Whether this run qualifies only the explicit installed projection capability."""
    return bool(os.environ.get("CUGEO_CI_PROJ_PREFIX"))


def suites() -> dict[str, Suite]:
    """Every gate suite whose tests membership checks, by name."""
    oracle = "backends/cudf/tests/fixtures/stage_oracle"
    found = [
        Suite("cargo-test", "cargo"),
        Suite("python-qualification", "unittest", ("discover", "-s", "tests/qualification")),
        Suite("python-documentation", "unittest", ("discover", "-s", "tests/documentation")),
        Suite("python-stage-oracle", "unittest", ("discover", "-s", oracle, "-t", oracle)),
        Suite("descriptor-ctest", "ctest", tree="cugeo-geometry-cudf-descriptor", source="backends/cudf"),
        Suite("ctest-cugeo-geometry-cuda", "ctest", tree="cugeo-geometry-cuda-build", source="backends/cuda", prebuilt=True),
        Suite("ctest-cugeo-geometry-cudf-interop", "ctest", tree="cugeo-geometry-cudf-interop-build", source="backends/cudf-interop",
              prebuilt=True, select=("-LE", WHOLE_GPU)),
        Suite("ctest-cugeo-geometry-cudf-interop-whole-gpu", "ctest", tree="cugeo-geometry-cudf-interop-build", source="backends/cudf-interop",
              prebuilt=True, select=("-L", WHOLE_GPU), whole_device=True),
        Suite("ctest-cugeo-geometry-cudf", "ctest", tree="cugeo-geometry-cudf-build", source="backends/cudf",
              prebuilt=True),
        Suite("ctest-cugeo-geometry-velox", "ctest", tree="cugeo-geometry-velox/adapter-build", source="backends/velox",
              prebuilt=True, recipe="tools/build_native.sh --prefix <build-dir> --velox-rapids <patched-cudf>/rapids velox "
              "(backends/velox/DEVELOPMENT.md)"),
        Suite("live-tests", "live"),
        Suite("python-api", "unittest", ("tests/test_cugeo.py",)),
        Suite("python-workflows", "unittest", ("tests/test_pilot_parcel.py",
                                                "tests/test_pilot_site.py", "tests/test_flood_exposure_public.py",
                                                "tests/test_insurance_flood_public.py",
                                                "tests/test_zip_stop_counts_public.py",
                                                "tests/test_pilot_network.py", "tests/test_pilot_transit.py",
                                                "tests/test_pilot_corridor.py", "tests/test_pilot_form_agreement.py",
                                                "tests/test_pilot_value_controls.py",
                                                "tests/test_pilot_notebooks.py",
                                                "tests/test_vegetation_corridor_public.py",
                                                "tests/test_retail_trade_area_screening_public.py",
                                                "tests/test_redevelopment_screening_public.py",
                                                "tests/test_habitat_corridor_compliance_public.py",
                                                "tests/test_emergency_response_catchments_public.py",
                                                "tests/test_taxi_reverse_geocoding_public.py",
                                                "tests/test_taxi_projected_public.py")),
    ]
    registry = {suite.name: suite for suite in found}
    if transform_qualification():
        registry["python-api"] = replace(registry["python-api"], argv=TRANSFORM_PYTHON, required=TRANSFORM_PYTHON)
        registry["ctest-cugeo-geometry-cudf"] = replace(registry["ctest-cugeo-geometry-cudf"],
            select=("-R", f"^{NATIVE_TRANSFORM}(_(memcheck|initcheck|racecheck))?$"), required=tuple(NATIVE_TRANSFORM + suffix for suffix in ("", "_memcheck", "_initcheck")))
    return registry


def ctest_selection(suite: Suite, tier: str, regex: str | None = None) -> list[str]:
    """The ctest options that select `suite`'s tests of tier `tier` and the tiers before it, and of those the ones
    `regex` (ctest -R) matches: what the gate runs and the identity and on-demand inventories list."""
    if transform_qualification() and suite.name == "ctest-cugeo-geometry-cudf" and regex is not None:
        raise Unreadable("Transform qualification fixes its native test selection")
    return ["-L", tiers.ctest_label_regex(tier), *suite.select, *(["-R", regex] if regex is not None else [])]


def clean(text: str) -> str:
    return " ".join(str(text).split())


def read_table(path: Path, columns: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Rows of a tab-separated file after its header row `columns`, without comment lines; Unreadable on a
    missing file, a missing or different header, a malformed row, or a row given twice."""
    if not path.is_file():
        raise Unreadable(f"missing {path}")
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = tuple(line.split("\t"))
        if not rows and fields != columns:
            raise Unreadable(f"{path}:{number}: header {fields!r}, expected {columns!r}")
        if len(fields) != len(columns) or not fields[0].strip():
            raise Unreadable(f"{path}:{number}: expected {len(columns)} tab-separated fields: {line!r}")
        if fields in rows:
            raise Unreadable(f"{path}:{number}: row given twice: {line!r}")
        rows.append(fields)
    if not rows:
        raise Unreadable(f"{path}: no header row {columns!r}")
    return rows[1:]


def read_listing(path: Path) -> dict[str, dict[str, str | None]]:
    """The tests and tiers of each suite a listing file (``LISTING_COLUMNS``) lists; Unreadable as ``read_table``
    and when it lists no test."""
    listings: dict[str, dict[str, str | None]] = {}
    for name, test, tier in read_table(path, LISTING_COLUMNS):
        listings.setdefault(name, {})[test] = tier
    if not listings:
        raise Unreadable(f"{path} lists no test")
    return listings


def write_listing(path: Path, listings: dict[str, dict[str, str | None]]) -> None:
    """Writes `listings` as the listing file ``read_listing`` reads: its header, then one row per test sorted by
    suite and test, ``NOT_RUN`` for a tier of None."""
    rows = [(name, test, tier or NOT_RUN) for name, listed in sorted(listings.items())
            for test, tier in sorted(listed.items())]
    path.write_text("".join("\t".join(row) + "\n" for row in [LISTING_COLUMNS, *rows]))


def tracked(root: Path) -> list[str]:
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return sorted(p for p in listed.decode().split("\0") if p and not p.startswith(EXCLUDED))


def relative_file(root: Path, value: str) -> str | None:
    """`value` as a path relative to `root` when it is absolute and names a file inside it. A relative `value`
    names nothing: ctest resolves it against a test's working directory, not this process's."""
    if not os.path.isabs(value):
        return None
    try:
        path = Path(value).resolve()
        if not path.is_file():
            return None
        return path.relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):  # fail-open-ok: an argument that is no repository file names nothing to cover
        return None


def read_skips(root: Path) -> dict[tuple[str, str], str]:
    """The declared skips by (suite, test), reasons read from ``tests/membership/skips/<suite>/<test>.txt`` in
    sorted path order; a ``/`` of a test name is a subdirectory, and a test name with ``*``, ``?`` or ``[`` is a
    glob. Unreadable on a missing directory, a suite directory that is no gate suite, a file directly in the
    directory or not named ``*.txt``, and a reason that is empty, ``NONE`` or longer than one line."""
    directory = root / SKIPS
    if not directory.is_dir():
        raise Unreadable(f"missing {directory}")
    skips: dict[tuple[str, str], str] = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.is_dir():
            if len(relative.parts) == 1 and path.name not in suites():
                raise Unreadable(f"{path}: {path.name} is no gate suite of membership")
            continue
        if len(relative.parts) < 2 or not path.is_file() or path.is_symlink() \
                or not path.name.endswith(SKIP_SUFFIX) or path.name == SKIP_SUFFIX:
            raise Unreadable(f"{path}: not a <suite>/<test>{SKIP_SUFFIX} file of a declared skip")
        reason = path.read_text().strip()
        if not reason or reason == NONE or "\n" in reason:
            raise Unreadable(f"{path}: a declared skip needs one non-empty one-line reason")
        skips[(relative.parts[0], "/".join(relative.parts[1:]).removesuffix(SKIP_SUFFIX))] = reason
    return skips


def is_glob(test: str) -> bool:
    return any(character in test for character in "*?[")


def skip_matches(pattern: str, test: str) -> bool:
    """Whether the declared skip named `pattern` covers `test`: the same name, or a glob that matches it."""
    return pattern == test or (is_glob(pattern) and fnmatch.fnmatchcase(test, pattern))


def skip_reason(skips: dict[tuple[str, str], str], suite: str, test: str) -> str:
    """The reason of `test`'s declared skip: its exact declaration, else the first glob declaration of `suite`, in
    ``read_skips`` order, that matches it; empty when it has none."""
    if (suite, test) in skips:
        return skips[(suite, test)]
    for (declared_suite, pattern), reason in skips.items():
        if declared_suite == suite and is_glob(pattern) and fnmatch.fnmatchcase(test, pattern):
            return reason
    return ""
