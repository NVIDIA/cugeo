# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check published Sphinx literal-block inventory, classification and execution receipts.

Owns block classification and receipt validation in each published section's
native Sphinx environment. Classification alone establishes no execution.
Registered pages fail on unclassified blocks; legacy blocks remain uncovered.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import docutils_namespace, patch_docutils

from docs_examples import ROOT, REGISTRY, STATUS_LABELS, digest, read_registry, validate_build
from docs_sphinx import node_provenance

sys.path.insert(0, str(ROOT / "cugeo-geometry/tools"))
import docs_site  # noqa: E402


def current_commit(value: str | None = None) -> str:
    commit = value if value is not None else subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("commit must be a full lowercase Git SHA")
    return commit


def validate_results(registry: dict, results: dict | None, commit: str) -> dict:
    by_id = {case["id"]: case for case in registry["cases"]}
    outcomes = {}
    if results is not None:
        if results["commit"] != commit or not results["cases"]:
            raise ValueError("empty or foreign-commit execution results")
        for result in results["cases"]:
            if result["id"] in outcomes:
                raise ValueError("duplicate execution result")
            if result["status"] not in STATUS_LABELS:
                raise ValueError("unknown execution result")
            case = by_id[result["id"]]
            if result["source"] != case["source"]:
                raise ValueError("execution source path mismatch")
            if type(result["gpu"]) is not bool or result["gpu"] != case["gpu"] or result["args"] != case["args"]:
                raise ValueError("execution mode/argument mismatch")
            if result["sha256"] != digest(ROOT / case["source"]) or result["inputs"] != {
                    name: digest(ROOT / name) for name in case["inputs"]}:
                raise ValueError("execution source/input mismatch")
            outcomes[result["id"]] = result
            if result["status"] == "passed":
                validate_build(result["build"], case["libraries"], case["gpu"], commit)
                if result["returncode"] != 0:
                    raise ValueError("missing successful execution identity")
            if case.get("kind") == "sphinx" and result["status"] == "passed":
                receipt = result["sphinx"]
                groups = receipt["groups"]
                if (receipt["page"] != case["source"] or receipt["page_sha256"] != result["sha256"]
                        or receipt["group"] != case["group"] or receipt["status"] != "passed"
                        or receipt["returncode"] != 0 or len(groups) != 1):
                    raise ValueError("missing successful Sphinx page/group receipt")
                group = groups[0]
                if (group["page"] != case["source"] or group["group"] != case["group"]
                        or group["status"] != "passed" or not group["blocks"]
                        or group["counts"]["tests"]["attempted"] <= 0
                        or any(count["failed"] != 0 for count in group["counts"].values())):
                    raise ValueError("empty or unsuccessful Sphinx execution/comparison")
        selected = results["selected"]
        if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) \
                or set(selected) != set(outcomes):
            raise ValueError("missing selected execution results")
    return outcomes


def inventory(source: Path, work: Path, registry: dict, results: dict | None = None,
              commit: str | None = None) -> list[dict]:
    with patch_docutils(source), docutils_namespace():
        return _inventory(source, work, registry, results, commit)


def _inventory(source: Path, work: Path, registry: dict, results: dict | None,
               commit: str | None) -> list[dict]:
    warnings = io.StringIO()
    app = Sphinx(str(source), str(source), str(work / "out"), str(work / "trees"),
                 "dummy", status=io.StringIO(), warning=warnings, freshenv=True)
    app.build(force_all=True)
    work.mkdir(parents=True, exist_ok=True)
    (work / "parse-warnings.log").write_text(warnings.getvalue())
    if app.statuscode:
        raise ValueError(warnings.getvalue())
    pages = [Path(app.env.doc2path(name)).resolve().relative_to(ROOT).as_posix()
             for name in sorted(app.env.found_docs)]
    (work / "pages.json").write_text(json.dumps(pages, indent=2) + "\n")
    rows = []
    by_id = {case["id"]: case for case in registry["cases"]}
    outcomes = validate_results(registry, results, commit or (current_commit() if results is not None else ""))
    for docname in sorted(app.env.found_docs):
        path = Path(app.env.doc2path(docname)).resolve()
        page = path.relative_to(ROOT).as_posix()
        tree = app.env.get_doctree(docname)
        problems = [node.astext() for node in tree.findall(nodes.system_message) if node["level"] >= 2]
        if problems:
            raise ValueError(f"{page}: document parse failed: {problems}")
        blocks = tree.findall(lambda node: isinstance(node, (nodes.literal_block, nodes.doctest_block))
                              or isinstance(node, nodes.Element) and "testnodetype" in node)
        for index, node in enumerate(blocks, 1):
            classification = "uncovered"
            reason = "legacy block has no execution or illustrative declaration"
            execution = "not-run"
            required = []
            classes = node.get("classes", [])
            marker = [name.removeprefix("docs-example-") for name in classes if name.startswith("docs-example-")]
            if marker:
                if len(marker) != 1 or marker[0] not in by_id:
                    raise ValueError(f"{page}:{node.line}: unknown example marker")
                case = by_id[marker[0]]
                if case.get("kind", "program") != "program":
                    raise ValueError("program marker requires a program registration")
                text = (ROOT / case["source"]).read_bytes()
                if node.astext().encode("utf-8") != text or str((ROOT / case["source"]).resolve()) not in {
                        str(Path(dep).resolve()) for dep in app.env.dependencies[docname]}:
                    raise ValueError(f"{page}:{node.line}: displayed program differs from executed source")
                classification, reason = "program", case["id"]
                required = [item["id"] for item in registry["cases"] if item["source"] == case["source"]]
                execution = "passed" if all(outcomes.get(name, {}).get("status") == "passed"
                                            for name in required) else "not-run-or-incomplete"
            elif node.get("testnodetype") in ("testcode", "doctest", "testsetup", "testcleanup", "testoutput"):
                classification = "expected-output" if node["testnodetype"] == "testoutput" else "doctest"
                reason = "native Sphinx page/group execution and output comparison"
                groups = node.get("groups", [app.config.doctest_test_doctest_blocks])
                required = [case["id"] for case in registry["cases"] if case.get("kind") == "sphinx"
                            and case["source"] == page and (case["group"] in groups or "*" in groups)]
                key = node_provenance(source, node, docname)
                matched = [name for name in required if outcomes.get(name, {}).get("status") == "passed"
                           and key in outcomes[name]["sphinx"]["groups"][0]["blocks"]]
                execution = "passed" if required and set(matched) == set(required) else "not-run-or-incomplete"
            else:
                declared = [name.removeprefix("docs-illustrative-").replace("-", " ")
                            for name in classes if name.startswith("docs-illustrative-")]
                if declared and all(declared):
                    classification, reason = "illustrative", "; ".join(declared)
            disposition = classification
            if classification in ("program", "doctest", "expected-output"):
                disposition = ("tested-program" if classification == "program" else
                               "expected-output" if classification == "expected-output" else "executed") \
                    if execution == "passed" else "uncovered"
            rows.append({"page": page, "block": index, "line": node.line,
                         "source": str(node.source),
                         "sha256": hashlib.sha256(node.astext().encode("utf-8")).hexdigest(),
                         "language": node.get("language", ""), "declaration": classification,
                         "disposition": disposition,
                         "execution": execution, "reason": reason,
                         "cases": {name: outcomes.get(name, {}).get("status", "not-run") for name in required}})
    return rows


def collect(out: Path, registry: dict, results: dict | None, commit: str | None = None) -> list[dict]:
    rows = []
    published = docs_site.libraries(ROOT)
    for index, source in enumerate(["docs/site", *published.values()]):
        rows += inventory(ROOT / source, out / str(index), registry, results, commit=commit)
    if not rows:
        raise ValueError("inventory found no code blocks")
    pages = {row["page"] for row in rows}
    if set(registry["pages"]) - pages:
        raise ValueError("registered page missing or contains no blocks")
    sources = {case["id"]: case["source"] for case in registry["cases"] if case.get("kind", "program") == "program"}
    displayed = {sources[row["reason"]] for row in rows if row["declaration"] == "program"}
    if set(sources.values()) - displayed:
        raise ValueError("registered program missing from displayed blocks")
    for case in registry["cases"]:
        if case.get("kind") == "sphinx" and not any(case["id"] in row["cases"] for row in rows):
            raise ValueError("registered Sphinx page/group missing from displayed blocks")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--commit", help="verified checkout SHA supplied by CI, without requiring Git in the image")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "coverage.json"
    report.unlink(missing_ok=True)
    try:
        registry = read_registry(REGISTRY)
        results = json.loads(args.results.read_text()) if args.results else None
        if args.results and not isinstance(results, dict):
            raise ValueError("unrecognized execution results")
        commit = current_commit(args.commit)
        rows = collect(args.out, registry, results, commit)
        report.write_text(json.dumps({"kind": "inventory", "commit": commit, "blocks": rows}, indent=2) + "\n")
        missing = [row for row in rows if row["page"] in registry["pages"] and (
            row["declaration"] == "uncovered"
            or row["declaration"] in ("doctest", "expected-output") and not row["cases"]
            or results is not None and row["disposition"] == "uncovered" and row["cases"]
            and all(status == "passed" for status in row["cases"].values()))]
        print(json.dumps(dict(Counter(row["disposition"] for row in rows)), sort_keys=True))
        if missing:
            raise ValueError(f"registered pages contain {len(missing)} unclassified blocks; see {report}")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"docs_inventory: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
