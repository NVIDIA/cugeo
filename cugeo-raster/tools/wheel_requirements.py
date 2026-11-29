# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a wheel's ``Requires-Dist`` entries against expected requirements.

Requirements compare as parsed PEP 508 requirements: canonical project name,
canonical extras set and specifier set. Markers compare as parsed markers, so
the spacing and quoting a build backend renders do not matter.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping
from email.parser import HeaderParser

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

LISTED_FIELDS = ("requires-dist:", "provides-extra:")


def parse_metadata(metadata: str) -> tuple[list[Requirement], set[str]]:
    """Return the ``Requires-Dist`` requirements and canonical ``Provides-Extra`` names.

    The body after the header block is the long description. Raises
    ``ValueError`` when the email parser reports a defect, such as a header
    line without a colon, or when a body line starts a ``Requires-Dist`` or
    ``Provides-Extra`` field that the header block therefore does not hold.
    """
    headers = HeaderParser().parsestr(metadata)
    if headers.defects:
        raise ValueError(f"malformed metadata: {headers.defects}")
    for line in headers.get_payload().splitlines():
        if line.lower().startswith(LISTED_FIELDS):
            raise ValueError(f"metadata body holds a field: {line!r}")
    requirements = [Requirement(value) for value in headers.get_all("Requires-Dist", [])]
    extras = {canonicalize_name(value) for value in headers.get_all("Provides-Extra", [])}
    return requirements, extras


def requirement_key(requirement: Requirement):
    """Return the hashable identity of a requirement, ignoring its marker."""
    return (
        canonicalize_name(requirement.name),
        frozenset(canonicalize_name(extra) for extra in requirement.extras),
        requirement.specifier,
    )


def describe(key) -> str:
    """Render a ``requirement_key`` in PEP 508 form."""
    name, extras, specifier = key
    return f"{name}[{','.join(sorted(extras))}]{specifier}" if extras else f"{name}{specifier}"


def extra_marker(extra: str) -> Marker:
    """Return the marker that selects a requirement for ``extra`` alone."""
    return Marker(f'extra == "{extra}"')


def selected_by(requirement: Requirement, extra: str) -> bool:
    """Return whether installing with ``extra`` (``""`` for none) selects the requirement."""
    return requirement.marker is None or requirement.marker.evaluate({"extra": extra})


def mismatches(metadata: str, expected: Mapping[str, Iterable[str]]) -> list[str]:
    """Compare a wheel METADATA text with the requirements each extra must add.

    ``expected`` maps an extra name to the requirement strings that extra adds
    beyond the unconditional requirements. Each listed extra must add exactly
    those requirements, compared by ``requirement_key``. A requirement naming
    a project that ``expected`` lists must carry exactly the marker
    ``extra == "<name>"`` for an extra that lists that project, so it is
    never unconditional, never selected by another or undeclared extra and
    never conditioned on the environment. Returns one message per
    difference; an empty list means the metadata matches. Raises
    ``ValueError`` when ``expected`` is empty or the metadata is malformed.
    """
    if not expected:
        raise ValueError("no expected requirements to compare")
    requirements, provided = parse_metadata(metadata)
    expected_keys = {
        canonicalize_name(extra): collections.Counter(
            requirement_key(Requirement(value)) for value in values
        )
        for extra, values in expected.items()
    }
    problems = []
    for extra, keys in expected_keys.items():
        if extra not in provided:
            problems.append(f"extra {extra!r} is not a Provides-Extra")
        added = collections.Counter(
            requirement_key(requirement)
            for requirement in requirements
            if selected_by(requirement, extra) and not selected_by(requirement, "")
        )
        if added != keys:
            problems.append(
                f"extra {extra!r} adds {sorted(map(describe, added.elements()))}, "
                f"expected {sorted(map(describe, keys.elements()))}"
            )
    owners = collections.defaultdict(set)
    for extra, keys in expected_keys.items():
        for name, _, _ in keys:
            owners[name].add(extra)
    for requirement in requirements:
        name = canonicalize_name(requirement.name)
        if name not in owners:
            continue
        allowed = [extra_marker(extra) for extra in sorted(owners[name])]
        if requirement.marker not in allowed:
            problems.append(
                f"{requirement} has marker {str(requirement.marker)!r}, "
                f"expected one of {[str(marker) for marker in allowed]}"
            )
    return problems
