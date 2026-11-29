#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracker-reference lint (read-only check) over every tracked file of a repository; the gate's test-membership
preflight runs it.

    python tools/tracker_references.py [--root <project directory>]

A tracked file is self-contained: it names no issue of cuGeo's tracker, whose content does not move with the
repository.

T1: a tracked file, binary or text, holding this project's issue, merge-request or milestone references.
The repository's ``.gitlab/issues.json`` supplies the host and first project's identity, as for the tracker
client's default selection. Other configured paths with that project ID are aliases. Every configured-host
occurrence is checked independently, including adjacent and nested URLs, scheme-free references, JSON slash
escaping and a hostname's trailing root dot. Web paths (with or without ``/-``), the ``work_items`` issue alias,
and API v4 paths (project ID or URL-encoded project path) are checked, including Atom, ICS and JSON
representations of tracker resources. Repository blob/tree filenames are source paths. Plain qualified ``project/path#IID``,
``project/path!IID`` and ``project/path%IID`` references are checked outside URI spans, where percent escapes
are URI data. External projects and repository/source URLs are allowed. ``.gitlab/issues.json`` itself is exempt
from T1. Default HTTP/HTTPS ports identify the configured server; a configured nondefault port matches only
that port, and another nondefault port is a different authority.

T2: a bare ``#IID`` in a tracked UTF-8 text file: ``#`` and digits (``BARE``), preceded by no letter, digit, ``_``,
``&``, ``#``, ``/``, ``\\``, ``.``, ``@``, ``$``, ``%``, ``+``, ``-`` or closing bracket, and followed by no
letter, digit or ``_``; so ``owner/repo#12``, ``&#12;`` and ``lambda()#1`` are none. Context decides nothing:
an all-digit hex colour and a numeric fragment are references too, written instead as ``rgb()`` and as a named
anchor. T2 does not read ``TRACKER_DATA``, the tracker tools and their tests, whose ``#IID`` values are closing
references and note text they parse or write.

T0: a tracked regular file or symlink that the checkout does not hold as one, such as a deletion not staged or a file
replaced by a directory, is an error: its content was not read. A gitlink (a submodule) holds no content of this
repository and is not read. A symlink is read as its target path, its tracked content.

The tracked files are every file of the repository that holds the root (default: the project this tool belongs to,
``project_root.ROOT``), every library's included, as ``git ls-files`` lists them; findings name them relative to
the repository's top level. It prints one line per finding; exit 0 when there is none, 1 on a finding, 2 when git
lists no file, a tracked file is missing or unreadable (T0) or ``.gitlab/issues.json`` is unreadable or names no
valid host or project identity.

A repository with no ``.gitlab/issues.json`` at all, tracked or on disk, configures no tracker: T1 has no tracker to
match and is skipped, and T2 still runs. A tracked configuration that the checkout lacks is an error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

from project_root import ROOT

TRACKER_CONFIG = ".gitlab/issues.json"
USERINFO = rb"(?:[-A-Za-z0-9._~!$&'()*+,;=:]|%[0-9A-Fa-f]{2})*"
BARE = re.compile(r"(?<![\w&#/\\.@$%+\-)\]}])#\d+(?!\w)")
T2_FIX = "state the gap or reason instead, write a colour as rgb(), or give an anchor a name"
GITLINK, SYMLINK = "160000", "120000"
TRACKER_DATA = (
    "tools/gitlab_issues.py",
    "tools/lane_merge.py",
    "tools/lane_queue.py",
    "tools/lane_review.py",
    "tools/lane_train.py",
    "tools/publish_result.py",
    "tools/review_check.py",
    "cugeo-geometry/tests/qualification/test_agent_tools.py",
    "cugeo-geometry/tests/qualification/test_lane_merge.py",
    "cugeo-geometry/tests/qualification/test_publish_result.py",
)


def top_level(root: Path) -> Path:
    """The top level of the repository that holds `root`; ValueError when git cannot name it."""
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"{root} is in no git repository: {done.stderr.decode(errors='replace').strip()}")
    return Path(done.stdout.decode().strip())


def tracked(top: Path) -> list[tuple[str, str]]:
    """Every tracked entry of the repository at `top` as (mode, path relative to it), sorted by path; ValueError when
    git cannot list them or lists none."""
    listed = subprocess.run(["git", "-C", str(top), "ls-files", "-z", "--stage"], capture_output=True, check=False)
    if listed.returncode != 0:
        raise ValueError(f"git ls-files failed in {top}: {listed.stderr.decode(errors='replace').strip()}")
    entries = {}
    for record in filter(None, listed.stdout.decode().split("\0")):
        meta, path = record.split("\t", 1)
        entries[path] = meta.split(" ", 1)[0]
    if not entries:
        raise ValueError(f"{top} tracks no file")
    return sorted((mode, path) for path, mode in entries.items())


def content(top: Path, mode: str, path: str) -> bytes:
    """The tracked content of `path` in the checkout: a symlink's target path, a regular file's bytes; ValueError
    when the checkout does not hold the entry as its mode says or it cannot be read."""
    file = top / path
    try:
        if mode == SYMLINK:
            if not file.is_symlink():
                raise ValueError(f"T0 {path}: the tracked symlink is not a symlink in the checkout")
            return os.fsencode(os.readlink(file))
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"T0 {path}: the tracked file is missing from the checkout or is no regular file")
        return file.read_bytes()
    except OSError as error:
        raise ValueError(f"T0 {path}: the tracked file cannot be read: {error}") from None


class TrackerScope(NamedTuple):
    """Validated server authority, exact tracker routes and lexical reference boundaries."""

    identity: tuple[str, int | None]
    tracker_path: re.Pattern[str]
    qualified: re.Pattern[bytes]
    host_reference: re.Pattern[bytes]


def tracker_scope(top: Path, entries: list[tuple[str, str]]) -> TrackerScope | None:
    """The configured host, project tracker paths and qualified references; None when the repository configures no
    tracker (module docstring); ValueError on unreadable or unknown host/project identity. The first configured
    project is the tracker client's default; equal IDs are aliases."""
    path = top / TRACKER_CONFIG
    if not path.exists() and not path.is_symlink() and all(entry != TRACKER_CONFIG for _, entry in entries):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{TRACKER_CONFIG} is not readable JSON: {error}") from None
    try:
        host = data["host"]
        if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", host):
            raise ValueError("invalid host")
        authority = urlsplit("//" + host)
        if (not authority.hostname or authority.path or authority.query or authority.fragment
                or authority.username is not None or authority.password is not None):
            raise ValueError("invalid host")
        hostname = authority.hostname.removesuffix(".")
        label = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        if (len(hostname) > 253 or not all(re.fullmatch(label, part) for part in hostname.split("."))
                or authority.port == 0):
            raise ValueError("invalid host")
        identity = (hostname, authority.port)
        projects = data["projects"]
        if not isinstance(projects, dict) or not projects:
            raise ValueError("no projects")
        project_id = next(iter(projects.values()))["project_id"]
        if type(project_id) is not int or project_id <= 0:
            raise ValueError("invalid project ID")
        paths = []
        for project in projects.values():
            if type(project["project_id"]) is not int or project["project_id"] <= 0:
                raise ValueError("invalid project ID")
            project_path = project["project_path"]
            if not isinstance(project_path, str) or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)+", project_path,
                                                                    flags=re.ASCII):
                raise ValueError("invalid project path")
            if any(part in (".", "..") for part in project_path.split("/")):
                raise ValueError("invalid project path")
            if project["project_id"] == project_id:
                paths.append(re.escape(project_path))
    except (KeyError, TypeError, ValueError, StopIteration, AttributeError):
        raise ValueError(f"{TRACKER_CONFIG} names no valid tracker host or project identity") from None
    aliases = "(?:" + "|".join(paths) + ")"
    routes = rf"(?:/{aliases}(?:/-)?|/api/v4/projects/(?:{project_id}|{aliases}))"
    tracker_path = re.compile(
        routes + r"/(?:issues|merge_requests|milestones|work_items)(?:\.(?:atom|ics|json))?(?=$|[/#?]|[^\w.%-])",
        re.IGNORECASE)
    qualified = re.compile(rb"(?<![\w./-])" + aliases.encode() + rb"[#!%][0-9]+(?![\w-])", re.IGNORECASE)
    host_reference = re.compile(
        rb"(?:(?P<scheme>https?)://(?:" + USERINFO + rb"@)?|"
        rb"//(?:" + USERINFO + rb"@)?|(?<![\w.@/\\-]))"
        rb"(?P<authority>" + re.escape(hostname.encode()) + rb"\.?(?::[0-9]+)?)(?=/)", re.IGNORECASE)
    return TrackerScope(identity, tracker_path, qualified, host_reference)


URI = re.compile(
    rb"(?=((?:[A-Za-z][A-Za-z0-9+.-]*://|//)(?:" + USERINFO + rb"@)?(?P<body>[^\x00-\x20<>\"'`]+)))")


def uri_spans(text: bytes) -> list[tuple[int, int]]:
    """URI byte spans with opaque RFC userinfo; an unmatched closing body delimiter ends a span."""
    if b"//" not in text:
        return []
    spans = []
    for uri in URI.finditer(text):
        brackets = []
        end = uri.end(1)
        for offset, byte in enumerate(uri.group("body")):
            if byte in b"([{":
                brackets.append(byte)
            elif byte in b")]}":
                if not brackets or b"([{".find(brackets[-1]) != b")]}".find(byte):
                    end = uri.start("body") + offset
                    break
                brackets.pop()
        spans.append((uri.start(1), end))
    return spans


def project_reference(line: bytes, scope: TrackerScope) -> bool:
    """Whether raw tracked bytes hold a project tracker reference, including JSON slash escaping. Each host
    occurrence is checked independently; qualified references outside URI spans retain decimal milestone IDs."""
    text = line.replace(rb"\/", b"/")
    for found in scope.host_reference.finditer(text):
        try:
            authority = urlsplit("//" + found.group("authority").decode("ascii"))
            port = authority.port
        except ValueError:  # fail-open-ok: an invalid port identifies no server authority
            continue
        if port == 0:
            continue
        scheme = (found.group("scheme") or b"").lower()
        defaults = (80,) if scheme == b"http" else (443,) if scheme == b"https" else (80, 443)
        ports = defaults if port is None else (port,)
        expected = defaults if scope.identity[1] is None else (scope.identity[1],)
        if not set(ports).intersection(expected):
            continue
        path = text[found.end():].decode("utf-8", errors="surrogateescape")
        if scope.tracker_path.match(unquote(path)):
            return True
    uris = uri_spans(text)
    return any(not any(start <= found.start() < end for start, end in uris)
               for found in scope.qualified.finditer(text))


def tracker_references(root: Path, problems: list[str]) -> None:
    """Appends a line per T1 and T2 finding (module docstring) in the repository that holds `root` to `problems`;
    ValueError when git lists no file or a configured tracker's host/project identity is unknown."""
    top = top_level(root)
    entries = tracked(top)
    scope = tracker_scope(top, entries)
    unread = []
    for mode, path in entries:
        if mode == GITLINK:
            continue
        try:
            data = content(top, mode, path)
        except ValueError as error:  # fail-open-ok: every unread entry is raised after the loop
            unread.append(str(error))
            continue
        if scope is not None and path != TRACKER_CONFIG:
            problems += [f"T1 {path}:{number}: links to the issue tracker; state the gap or reason itself"
                         for number, line in enumerate(data.split(b"\n"), 1) if project_reference(line, scope)]
        if path in TRACKER_DATA or b"\0" in data:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:  # fail-open-ok: a file that is not UTF-8 text is binary data, which T1 reads
            continue
        lines = sorted({text.count("\n", 0, found.start()) + 1 for found in BARE.finditer(text)})
        problems += [f"T2 {path}:{number}: a bare #IID reference; {T2_FIX}" for number in lines]
    if unread:
        raise ValueError("; ".join(unread))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args(argv).root.resolve()
    problems: list[str] = []
    try:
        tracker_references(root, problems)
    except ValueError as error:
        print(f"tracker-references: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
