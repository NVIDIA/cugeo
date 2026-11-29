# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test runner owning per-page/group Sphinx doctest execution receipts.

The doctest builder owns compilation, page-order namespaces, assertions and
output comparison. This adapter selects one registered group and records its
native counters and the provenance of the code/output that Sphinx consumed.
"""
from __future__ import annotations

import argparse
import doctest
import hashlib
import io
import json
from pathlib import Path
import sys

from sphinx.application import Sphinx
from sphinx.config import Config
from sphinx.ext.doctest import DocTestBuilder, parser
from sphinx.util.docutils import docutils_namespace, patch_docutils
from sphinx.util.tags import Tags

from docs_examples import ROOT, digest


def provenance(source: Path, filename: str, line: int | None, kind: str, text: str) -> dict:
    return {"source": (source / filename).resolve().relative_to(ROOT).as_posix(),
            "line": line, "type": kind,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def node_provenance(source: Path, node, docname: str) -> dict:
    return provenance(source, node.source or docname, DocTestBuilder.get_line_number(node),
                      node.get("testnodetype", "doctest"), node.get("test", node.astext()))


class ReceiptBuilder(DocTestBuilder):
    name = "doctest"

    def test_doc(self, docname, doctree):
        if docname != self.config.docs_example_docname:
            return True
        self.page = Path(self.env.doc2path(docname)).resolve().relative_to(ROOT).as_posix()
        self.has_skip = False
        return super().test_doc(docname, doctree)

    def skipped(self, node):
        groups = node.get("groups", [self.config.doctest_test_doctest_blocks])
        if self.config.docs_example_group not in groups and "*" not in groups:
            return True
        skipped = super().skipped(node)
        if skipped:
            self.has_skip = True
        return skipped

    def test_group(self, group):
        if group.name != self.config.docs_example_group:
            return True
        runners = [self.setup_runner, self.test_runner, self.cleanup_runner]
        before = [(runner.tries, runner.failures) for runner in runners]
        expected = 0
        skipped = self.has_skip or bool(self.opt & doctest.SKIP)
        for pair in group.tests:
            examples = parser.get_examples(pair[0].code) if len(pair) == 1 else [None]
            expected += len(examples)
            skipped |= not examples
            skipped |= any(example is not None and example.options.get(doctest.SKIP, False)
                           for example in examples)
            skipped |= any(code and code.options and code.options.get(doctest.SKIP, False) for code in pair)
        success = super().test_group(group)
        counts = {name: {"attempted": runner.tries - old[0], "failed": runner.failures - old[1]}
                  for name, runner, old in zip(("setup", "tests", "cleanup"), runners, before)}
        codes = [*group.setup, *(code for pair in group.tests for code in pair if code), *group.cleanup]
        blocks = [provenance(Path(self.srcdir), code.filename, code.lineno, code.type, code.code)
                  for code in codes if not code.filename.startswith("<")]
        passed = (success and not skipped and expected > 0 and counts["tests"]["attempted"] == expected
                  and all(counts[name]["attempted"] == len(codes_) for name, codes_ in
                          (("setup", group.setup), ("cleanup", group.cleanup)))
                  and all(count["failed"] == 0 for count in counts.values()))
        self.receipts.append({"page": self.page, "group": group.name, "blocks": blocks,
                              "counts": counts, "status": "passed" if passed else "failed"})
        return passed

    def init(self):
        super().init()
        self.receipts = []


def setup(app):
    app.add_config_value("docs_example_docname", "", "env")
    app.add_config_value("docs_example_group", "", "env")
    app.add_builder(ReceiptBuilder, override=True)


def run_page(page: str, group: str, out: Path) -> dict:
    import docs_site

    out.mkdir(parents=True, exist_ok=True)
    published = ["docs/site", *docs_site.libraries(ROOT).values()]
    sources = [ROOT / path for path in published if (ROOT / page).is_relative_to(ROOT / path)]
    if not sources:
        raise ValueError("page has no Sphinx section")
    source = max(sources, key=lambda path: len(path.parts))
    with patch_docutils(source), docutils_namespace():
        config = Config.read(source, overrides={}, tags=Tags())
        overrides = {"extensions": list(dict.fromkeys([*config.extensions, "sphinx.ext.doctest", "docs_sphinx"])),
                     "docs_example_docname": (ROOT / page).relative_to(source).with_suffix("").as_posix(),
                     "docs_example_group": group}
        warnings, status = io.StringIO(), io.StringIO()
        app = Sphinx(str(source), str(source), str(out), str(out / "trees"), "doctest",
                     confoverrides=overrides, status=status, warning=warnings, freshenv=True,
                     warningiserror=True)
        app.build(force_all=True)
        (out / "sphinx.log").write_text(status.getvalue() + warnings.getvalue())
        receipts = app.builder.receipts
        passed = (app.statuscode == 0 and len(receipts) == 1 and receipts[0]["status"] == "passed")
        return {"page": page, "page_sha256": digest(ROOT / page), "group": group,
                "status": "passed" if passed else "failed", "returncode": app.statuscode,
                "groups": receipts}


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--page", required=True)
    cli.add_argument("--group", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    sys.path.insert(0, str(ROOT / "cugeo-geometry/tools"))
    result = run_page(args.page, args.group, args.out)
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
