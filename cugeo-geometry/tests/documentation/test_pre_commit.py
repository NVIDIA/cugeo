# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of `.githooks/pre-commit`, `.githooks/pre-merge-commit` and `tools/pre_commit.py`: the
check-only hook that runs the generator checks a staged change selects, on a snapshot of the index.

Each case runs `git commit` or `git merge` in a temporary repository whose `core.hooksPath` is
`.githooks`, so the real hook, `uv` and the real generators run; the checkout's git configuration
is never touched. The repository holds the hooks at its root, as the checkout does, and a copy of
the files the checks read under the project directory. The environment drops
`UV_PYTHON` and `VIRTUAL_ENV`, so the hook chooses its own interpreter as it does in a fresh
clone. uv is required: without it these tests fail rather than skip.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = ROOT.parent
PROJECT = ROOT.name
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests/qualification"))

import engine_layers  # noqa: E402
import fail_open  # noqa: E402
import pre_commit  # noqa: E402
import python_floor  # noqa: E402
from pre_commit_selection import assert_fixture_check, local_closure, tracked, tracked_paths  # noqa: E402
from pre_commit_checks import fail_open as fail_open_check  # noqa: E402
from pre_commit_checks import srid_catalog as srid_catalog_check  # noqa: E402

DRIVER = "tools/pre_commit.py"
CHECK_PACKAGE = "tools/pre_commit_checks"
ENGINE_CHECK = f"{CHECK_PACKAGE}/engine_layers.py"
ENGINE_DOC = "backends/cuda/architecture.md"
ENGINE_SOURCE = "backends/cuda/src/geometry/region_view.cuh"
ENGINE_INCLUDE = '#include "geometry_column.h"\n'
ENGINE_MOVED = "backends/cuda/src/geometry/ring_area.cuh"
CUDF_HEADER = "backends/cudf/include/cugeo/geometry/cudf/api.h"
MARKED_SOURCE = "common/metadata/src/srid_authority_rows.inc"
MARKED_COPY = "crates/plan/src/marker_copy.inc"
UNRELATED = "README.md"
GIT = shutil.which("git")
UV = shutil.which("uv")
HOOK_FILES = (".githooks/pre-commit", ".githooks/pre-merge-commit")
REPOSITORY_FILES = (*HOOK_FILES, ".githooks/bootstrap.py", "tools/spdx_headers.py")
FIXED_FILES = ("pyproject.toml", "uv.lock", UNRELATED)
ENGINE_PACKAGE = "backends/cuda"
SPDX_HASH = ("# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
           "# SPDX-License-Identifier: Apache-2.0\n\n")


def fixture_files() -> list[str]:
    """Project files the temporary repository holds: what the generators read and the tools."""
    engine = tracked(f"{ENGINE_PACKAGE}/src/", f"{ENGINE_PACKAGE}/include/")
    engine += [f"{ENGINE_PACKAGE}/engine-layers.toml", ENGINE_DOC]
    tools = [p for p in tracked_paths() if p.startswith("tools/") and p.count("/") == 1]
    tools += [DRIVER, *tracked(f"{CHECK_PACKAGE}/")]
    pilot = tracked("tests/fixtures/pilot-workflow-inputs/", "tests/fixtures/pilot-workflows/transit/")
    pilot += [path for path in tracked("backends/cudf/tests/fixtures/stage_oracle/")
              if path.endswith(".py")]
    pilot += ["tests/fixtures/reference-environment.json"]
    pilot += tracked("crates/plan/tests/fixtures/srid-authority-catalog/",
                     "common/metadata/src/srid_authority_rows.inc",
                     "common/metadata/src/srid_authority_data/")
    return sorted({*FIXED_FILES, CUDF_HEADER, *engine, *tools, *pilot})


def clean_env(**changes: str | None) -> dict[str, str]:
    """The test's environment without git state of an enclosing repository, hook, interpreter or
    sync choice, with `changes` applied (None removes a variable)."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_")
        and key not in ("UV_PYTHON", "UV_NO_SYNC", "VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE",
                        "UV_PROJECT_ENVIRONMENT")
    }
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.com",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.com",
    )
    if HookTests.venv is not None:
        env["UV_PROJECT_ENVIRONMENT"] = str(HookTests.venv)
    for key, value in changes.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def without_nvcc(path: str) -> str:
    kept = [entry for entry in path.split(os.pathsep) if entry and not (Path(entry) / "nvcc").exists()]
    return os.pathsep.join(kept)


def tree_digest(root: Path) -> dict[str, str]:
    """Content hash of every file outside `.git`."""
    digest = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".git" not in path.relative_to(root).parts:
            digest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def output(result: subprocess.CompletedProcess) -> str:
    """Hook output; git relays a hook's stdout on its own stderr."""
    return result.stdout + result.stderr


class HookTests(unittest.TestCase):
    template: Path
    venv: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        assert UV and GIT, "uv and git are required"
        cls.template = Path(tempfile.mkdtemp(prefix="pre-commit-template-"))
        cls.addClassCleanup(shutil.rmtree, cls.template)
        for source, path in [(REPOSITORY / path, path) for path in REPOSITORY_FILES] + [
            (ROOT / path, f"{PROJECT}/{path}") for path in fixture_files()
        ]:
            target = cls.template / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        env = clean_env()
        for command in (
            ["init", "-q", "-b", "main"],
            ["add", "-A"],
            ["commit", "-q", "-m", "baseline"],
        ):
            subprocess.run([GIT, *command], cwd=cls.template, env=env, check=True)
        venv_parent = Path(tempfile.mkdtemp(prefix="pre-commit-venv-"))
        cls.addClassCleanup(shutil.rmtree, venv_parent)
        cls.addClassCleanup(setattr, cls, "venv", None)
        cls.venv = venv_parent / "venv"
        subprocess.run(
            [UV, "run", "--frozen", "--only-group", "dev", "--python", ">=3.12", "python", "-c", "import markdown_it"],
            cwd=cls.template / PROJECT, env=clean_env(), check=True, capture_output=True,
        )

    def setUp(self) -> None:
        self.repo = Path(tempfile.mkdtemp(prefix="pre-commit-repo-"))
        self.addCleanup(shutil.rmtree, self.repo)
        shutil.copytree(self.template, self.repo, symlinks=True, dirs_exist_ok=True)
        self.project = self.repo / PROJECT
        self.git("config", "core.hooksPath", ".githooks")

    def git(self, *args: str, env: dict[str, str] | None = None, check: bool = True):
        return subprocess.run(
            [GIT, *args], cwd=self.project, env=env or clean_env(), capture_output=True, text=True, check=check
        )

    def head(self) -> str:
        return self.git("rev-parse", "HEAD").stdout.strip()

    def edit(self, path: str, old: str, new: str) -> None:
        target = self.project / path
        text = target.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{path}: {old!r} is not unique")
        target.write_text(text.replace(old, new), encoding="utf-8")

    def append(self, path: str, text: str) -> None:
        target = self.project / path
        target.write_text(target.read_text(encoding="utf-8") + text, encoding="utf-8")

    def stage(self, *paths: str) -> None:
        self.git("add", *paths)

    def commit(self, env: dict[str, str] | None = None):
        return self.git("commit", "-q", "-m", "change", env=env, check=False)

    def commit_unchecked(self, message: str = "unchecked") -> None:
        self.git("-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", message)

    def regenerate(self, *args: str, env: dict[str, str] | None = None) -> None:
        subprocess.run(
            [UV, "run", "--frozen", "--only-group", "dev", "python", *args],
            cwd=self.project, env=env or clean_env(PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, check=True,
        )

    def copy_marked_file(self) -> None:
        """A file outside every selecting path entry that carries the SRID catalog generator's marker."""
        (self.project / MARKED_COPY).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.project / MARKED_SOURCE, self.project / MARKED_COPY)

    def assertSelectsTheMarkedCheck(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("srid-catalog: ok", output(result))

    def stale_engine_doc(self) -> None:
        """Remove a generated include edge from the doc and add a prose line, so regenerating
        leaves a real change to commit."""
        self.remove_engine_edge()
        self.append(ENGINE_DOC, "\nNote.\n")

    def remove_engine_edge(self) -> None:
        text = (self.project / ENGINE_DOC).read_text(encoding="utf-8")
        # The generated line of an L0 file without includes; regenerating restores it.
        edges = [line for line in text.splitlines(keepends=True)
                 if line.split()[:1] == ["L0"] and line.split()[2:] == ["-"]]
        self.assertTrue(edges, "the engine doc lists no L0 file without includes")
        self.edit(ENGINE_DOC, edges[0], "")

    def tool_dir(self, *names: str) -> Path:
        """A directory holding symlinks to the named executables."""
        directory = Path(tempfile.mkdtemp(prefix="pre-commit-bin-"))
        self.addCleanup(shutil.rmtree, directory)
        for name in names:
            (directory / name).symlink_to(shutil.which(name))
        return directory

    def test_a_stale_engine_doc_fails_the_commit_and_prints_the_regeneration_command(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        before, staged = self.head(), self.git("write-tree").stdout
        files = tree_digest(self.repo)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)
        self.assertIn(f"regenerate with `uv run python tools/engine_layers.py --write-doc` in {PROJECT}/,",
                      result.stderr)
        self.assertEqual(self.head(), before)
        self.assertEqual(self.git("write-tree").stdout, staged)
        self.assertEqual(tree_digest(self.repo), files, "a failed check rewrote a file")

    def test_a_commit_in_a_linked_worktree_selects_the_checks_of_its_project_paths(self) -> None:
        linked = Path(tempfile.mkdtemp(prefix="pre-commit-linked-"))
        self.addCleanup(shutil.rmtree, linked)
        self.git("worktree", "add", "-q", "--detach", str(linked / "tree"))
        self.project = linked / "tree" / PROJECT
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        before = self.head()
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("pre-commit: engine-layers: STALE", result.stderr)
        self.assertEqual(self.head(), before)

    def test_regenerating_a_stale_engine_doc_lets_the_commit_through(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.assertNotEqual(self.commit().returncode, 0)
        self.regenerate("tools/engine_layers.py", "--write-doc")
        self.stage(ENGINE_DOC)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))
        self.assertNotEqual(self.head(), self.git("rev-parse", "HEAD~1").stdout.strip())

    def test_a_fresh_engine_doc_passes(self) -> None:
        self.append(ENGINE_DOC, "\nA closing paragraph.\n")
        self.stage(ENGINE_DOC)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))

    def test_a_fresh_clone_with_no_project_environment_runs_the_engine_check(self) -> None:
        fresh = Path(tempfile.mkdtemp(prefix="pre-commit-fresh-venv-"))
        self.addCleanup(shutil.rmtree, fresh)
        self.append(ENGINE_DOC, "\nA closing paragraph.\n")
        self.stage(ENGINE_DOC)
        result = self.commit(clean_env(UV_PROJECT_ENVIRONMENT=str(fresh / "venv")))
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))
        self.assertNotIn("markdown_it", output(result))

    def test_a_staged_engine_source_that_changes_an_include_edge_fails_until_the_doc_is_regenerated(self) -> None:
        self.edit(ENGINE_SOURCE, ENGINE_INCLUDE, "")
        self.stage(ENGINE_SOURCE)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)
        self.regenerate("tools/engine_layers.py", "--write-doc")
        self.stage(ENGINE_DOC)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))

    def test_a_source_outside_the_layer_table_that_includes_a_covered_file_selects_the_engine_check(self) -> None:
        extra = "backends/cuda/src/api/probe_includes_region_union.cu"
        (self.project / extra).parent.mkdir(parents=True, exist_ok=True)
        (self.project / extra).write_text('#include "../device/region_union.h"\n', encoding="utf-8")
        self.stage(extra)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("has no layer", result.stderr)

    def test_a_staged_fail_open_line_outside_the_project_directory_fails_the_commit(self) -> None:
        hook = self.repo / ".githooks/bootstrap.py"
        text = hook.read_text(encoding="utf-8")
        hook.write_text(text + "# probe " + "|" + "| true\n", encoding="utf-8")
        self.stage("../.githooks/bootstrap.py")
        before = self.head()
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("fail-open: FINDINGS", result.stderr)
        self.assertIn(f"R1 ../.githooks/bootstrap.py:{text.count(chr(10)) + 1}", result.stderr)
        self.assertNotIn("engine-layers", output(result))
        self.assertEqual(self.head(), before)
        hook.write_text(text + "# probe\n", encoding="utf-8")
        self.stage("../.githooks/bootstrap.py")
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("fail-open: ok", output(result))
        self.assertNotEqual(self.head(), before)

    def test_a_staged_fail_open_line_fails_the_commit_until_it_is_fixed(self) -> None:
        script = "tools/probe_build.sh"
        (self.project / script).write_text(SPDX_HASH + "make " + "|" + "| true\n", encoding="utf-8")
        self.stage(script)
        before = self.head()
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("fail-open: FINDINGS", result.stderr)
        self.assertIn(f"R1 {script}:4", result.stderr)
        self.assertNotIn("regenerate with", result.stderr)
        self.assertEqual(self.head(), before)
        (self.project / script).write_text(SPDX_HASH + "make\n", encoding="utf-8")
        self.stage(script)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("fail-open: ok", output(result))

    def test_a_staged_source_file_without_the_header_is_committed_with_it(self) -> None:
        script = "tools/headerless_probe.py"
        (self.project / script).write_text("print(1)\n", encoding="utf-8")
        self.stage(script)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn(f"fixed {PROJECT}/{script}", output(result))
        committed = self.git("show", f"HEAD:{PROJECT}/{script}").stdout
        self.assertEqual(committed, SPDX_HASH + "print(1)\n")
        self.assertEqual((self.project / script).read_text(encoding="utf-8"), committed)
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_a_staged_file_with_unstaged_edits_fails_the_commit_and_is_not_rewritten(self) -> None:
        script = "tools/headerless_probe.py"
        (self.project / script).write_text("print(1)\n", encoding="utf-8")
        self.stage(script)
        (self.project / script).write_text("print(2)\n", encoding="utf-8")
        before = self.head()
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn(f"{PROJECT}/{script}: unstaged", result.stderr)
        self.assertIn(f"uv run tools/spdx_headers.py fix {PROJECT}/{script}", result.stderr)
        self.assertEqual(self.head(), before)
        self.assertEqual((self.project / script).read_text(encoding="utf-8"), "print(2)\n")
        self.assertEqual(self.git("show", f":{PROJECT}/{script}").stdout, "print(1)\n")

    def test_a_staged_malformed_header_fails_the_commit(self) -> None:
        script = "tools/headerless_probe.py"
        (self.project / script).write_text(SPDX_HASH.replace("2026", "2025") + "print(1)\n", encoding="utf-8")
        self.stage(script)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn(f"{PROJECT}/{script}: malformed", result.stderr)

    def test_an_unrelated_commit_runs_no_generator(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.commit_unchecked("stale doc committed")
        (self.project / UNRELATED).write_text("unrelated\n", encoding="utf-8")
        self.stage(UNRELATED)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("no staged change selects a generator check", output(result))
        self.assertNotIn("engine-layers", output(result))
        self.assertNotIn("srid-catalog", output(result))

    def oracle_fixture(self, name: str, rows: bytes = b"1\n", generator: str = "probe_fixture.py") -> str:
        """A fixture directory under tests/fixtures holding rows.tsv and a manifest sealed over it, with the
        reference identity of the transit fixture, and the tracked generator `probe_fixture.py`; returns the manifest's
        path."""
        identity = json.loads((self.project / "tests/fixtures/pilot-workflows/transit/manifest.json").read_text())["reference"]
        directory = self.project / "tests/fixtures" / name
        directory.mkdir(parents=True)
        (directory / "rows.tsv").write_bytes(rows)
        (self.project / "probe_fixture.py").touch()
        self.stage("probe_fixture.py")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"generator": generator, "reference": identity,
                                        "sha256": {"rows.tsv": hashlib.sha256(rows).hexdigest()}}))
        self.stage(f"tests/fixtures/{name}")
        return f"tests/fixtures/{name}/manifest.json"

    def test_a_commit_runs_verify_only_on_the_manifests_it_stages_or_whose_files_it_stages(self) -> None:
        failing = self.oracle_fixture("failing", generator="")
        self.commit_unchecked("a manifest that fails verify is already committed")
        self.oracle_fixture("passing")
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("oracle-manifests: ok", output(result))
        rows = self.project / "tests/fixtures/passing/rows.tsv"
        rows.write_bytes(b"2\n")
        self.stage("tests/fixtures/passing/rows.tsv")
        result = self.commit()
        self.assertEqual(result.returncode, 1, output(result))
        self.assertIn("passing/manifest.json: stored files", output(result))
        self.assertNotIn("failing", output(result))
        self.git("reset", "-q", "HEAD", "--", "tests/fixtures/passing/rows.tsv")
        rows.write_bytes(b"1\n")
        stray = self.project / "tests/fixtures/passing/stray.tsv"
        stray.write_bytes(b"x\n")
        self.stage("tests/fixtures/passing/stray.tsv")
        result = self.commit()
        self.assertEqual(result.returncode, 1, output(result))
        self.assertIn("unsealed", output(result))
        self.git("reset", "-q", "HEAD", "--", "tests/fixtures/passing/stray.tsv")
        stray.unlink()
        self.append(failing, "\n")
        self.stage(failing)
        result = self.commit()
        self.assertEqual(result.returncode, 1, output(result))
        self.assertIn("failing/manifest.json: provenance: records no generator", output(result))
        self.assertNotIn("passing/manifest.json", output(result))

    def test_a_commit_deleting_a_manifest_reads_what_it_sealed_from_head(self) -> None:
        self.oracle_fixture("passing")
        sealed = self.project / "tests/fixtures/passing/answers.json"
        sealed.write_text('{"reference": "x"}')
        manifest = self.project / "tests/fixtures/passing/manifest.json"
        recorded = json.loads(manifest.read_text())
        recorded["sha256"]["answers.json"] = hashlib.sha256(sealed.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(recorded))
        self.stage("tests/fixtures/passing")
        self.commit_unchecked("a fixture sealing a JSON file")
        self.git("rm", "-q", "tests/fixtures/passing/manifest.json")
        result = self.commit()
        self.assertEqual(result.returncode, 1, output(result))
        self.assertIn("passing/answers.json: provenance", output(result))
        self.assertNotIn("cannot be read at HEAD", output(result))

    def sentinel_records(self) -> Path:
        directory = Path(tempfile.mkdtemp(prefix="pre-commit-ran-"))
        self.addCleanup(shutil.rmtree, directory)
        return directory

    def add_sentinel_check(self, name: str) -> None:
        """Write the module of a check `name` that runs the sentinel script on a staged
        `<name>-input/` path."""
        stem = name.replace("-", "_")
        (self.project / f"{CHECK_PACKAGE}/{stem}.py").write_text(
            "from pre_commit_checks import Check, Inputs\n\n"
            f"CHECK = Check({name!r}, ('tools/sentinel_check.py', {name!r}), 'regenerate-{name}',\n"
            f"              (Inputs(('{name}-input/**',)),))\n",
            encoding="utf-8",
        )

    def add_sentinel_script(self) -> None:
        """Write `tools/sentinel_check.py`: it records its working directory and git variables in
        `$SENTINEL_RAN/<check name>.json` and exits 1 when `SENTINEL_FAIL` is set."""
        (self.project / "tools/sentinel_check.py").write_text(
            textwrap.dedent(
                """
                import json
                import os
                import sys
                from pathlib import Path
                Path(os.environ["SENTINEL_RAN"], f"{sys.argv[1]}.json").write_text(
                    json.dumps(
                        {
                            "cwd": str(Path.cwd()),
                            "git_env": sorted(k for k in os.environ if k.startswith("GIT_")),
                        }
                    )
                )
                sys.exit(1 if os.environ.get("SENTINEL_FAIL") else 0)
                """
            ),
            encoding="utf-8",
        )

    def test_a_check_module_of_the_index_runs_only_when_a_staged_input_selects_it(self) -> None:
        self.add_sentinel_script()
        self.add_sentinel_check("sentinel")
        self.git("add", "-A")
        self.commit_unchecked("sentinel check")
        ran = self.sentinel_records()
        env = clean_env(SENTINEL_RAN=str(ran), SENTINEL_REPO=str(self.repo), SENTINEL_FAIL="1")
        (self.project / UNRELATED).write_text("unrelated\n", encoding="utf-8")
        self.stage(UNRELATED)
        result = self.commit(env)
        self.assertEqual(result.returncode, 0, output(result))
        self.assertEqual(list(ran.iterdir()), [])
        (self.project / "sentinel-input").mkdir()
        (self.project / "sentinel-input/a.txt").write_text("a\n", encoding="utf-8")
        self.stage("sentinel-input/a.txt")
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        record = json.loads((ran / "sentinel.json").read_text(encoding="utf-8"))
        self.assertNotEqual(Path(record["cwd"]).resolve(), self.project.resolve(), "the check ran in the worktree")
        self.assertEqual(record["git_env"], [], "a check inherited the committing process's git state")
        self.assertIn("sentinel: STALE", result.stderr)
        self.assertIn("regenerate-sentinel", result.stderr)

    def test_two_branches_that_each_add_a_check_merge_without_conflict_and_both_checks_run(self) -> None:
        self.add_sentinel_script()
        self.git("add", "-A")
        self.commit_unchecked("sentinel script")
        base = self.head()
        names = ("alpha-fixture", "beta-fixture")
        for name in names:
            self.git("checkout", "-q", "-b", name, base)
            self.add_sentinel_check(name)
            (self.project / f"{name}-input").mkdir()
            (self.project / f"{name}-input/a.txt").write_text("a\n", encoding="utf-8")
            self.git("add", "-A")
            self.commit_unchecked(name)
        merged = self.git("merge-tree", "--write-tree", "--name-only", *names, check=False)
        self.assertEqual(merged.returncode, 0, f"the two additions conflict: {merged.stdout}{merged.stderr}")
        ran = self.sentinel_records()
        env = clean_env(SENTINEL_RAN=str(ran))
        self.git("checkout", "-q", names[0])
        result = self.git("merge", "-q", "--no-ff", "-m", "merge", names[1], env=env, check=False)
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("beta-fixture: ok", output(result))
        self.assertEqual(sorted(path.name for path in ran.iterdir()), ["beta-fixture.json"])
        for name in names:
            self.append(f"{name}-input/a.txt", "b\n")
            self.stage(f"{name}-input/a.txt")
        result = self.commit(env)
        self.assertEqual(result.returncode, 0, output(result))
        for name in names:
            self.assertIn(f"{name}: ok", output(result))

    def test_a_malformed_check_module_in_the_index_fails_the_commit_by_name(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        (self.project / f"{CHECK_PACKAGE}/misnamed.py").write_text(
            (self.project / ENGINE_CHECK).read_text(encoding="utf-8"), encoding="utf-8")
        self.stage(f"{CHECK_PACKAGE}/misnamed.py")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("pre-commit: error: misnamed.py declares check 'engine-layers'", result.stderr)
        self.git("rm", "-q", "--cached", f"{CHECK_PACKAGE}/misnamed.py")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_an_unstaged_removal_of_a_check_module_does_not_skip_it(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        (self.project / ENGINE_CHECK).unlink()
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)

    def test_an_unstaged_check_module_edit_cannot_make_the_hook_rewrite_a_file(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.edit(ENGINE_CHECK, 'command=("tools/engine_layers.py",),', 'command=("tools/engine_layers.py", "--write-doc"),')
        files = tree_digest(self.repo)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertEqual(tree_digest(self.repo), files)

    def test_a_stale_staged_doc_fails_although_the_working_copy_is_fresh(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.regenerate("tools/engine_layers.py", "--write-doc")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_a_fresh_staged_doc_passes_although_the_working_copy_is_stale(self) -> None:
        self.append(ENGINE_DOC, "\nNote.\n")
        self.stage(ENGINE_DOC)
        self.remove_engine_edge()
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))

    def test_untracked_files_do_not_reach_a_check(self) -> None:
        (self.project / "backends/cuda/src/device").mkdir(parents=True, exist_ok=True)
        (self.project / "backends/cuda/src/device/region_union_untracked.cu").write_text("", encoding="utf-8")
        self.append(ENGINE_DOC, "\nNote.\n")
        self.stage(ENGINE_DOC)
        result = self.commit()
        self.assertEqual(result.returncode, 0, output(result))

    def test_assume_unchanged_does_not_hide_a_stale_staged_doc(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.regenerate("tools/engine_layers.py", "--write-doc")
        self.git("update-index", "--assume-unchanged", ENGINE_DOC)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)

    def test_a_staged_deletion_of_an_input_fails_even_when_its_working_copy_is_ignored(self) -> None:
        self.git("rm", "--cached", "-q", ENGINE_DOC)
        (self.repo / ".git/info/exclude").write_text(f"{PROJECT}/{ENGINE_DOC}\n", encoding="utf-8")
        self.assertTrue((self.project / ENGINE_DOC).exists())
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ERROR", result.stderr)
        self.assertNotIn("regenerate with", result.stderr)

    def test_a_renamed_input_selects_the_check_by_its_old_path(self) -> None:
        (self.project / "experimental").mkdir(exist_ok=True)
        self.git("mv", ENGINE_MOVED, "experimental/ring_area.cuh")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)

    def test_a_deletion_only_commit_selects_the_check(self) -> None:
        self.git("rm", "-q", ENGINE_MOVED)
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)

    def test_a_skip_worktree_marked_file_still_selects_its_check(self) -> None:
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        self.git("update-index", "--skip-worktree", MARKED_COPY)
        (self.project / MARKED_COPY).unlink()
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_checkout_filter_cannot_replace_the_staged_content_of_a_checked_file(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.regenerate("tools/engine_layers.py", "--write-doc")
        fresh = self.repo.parent / f"{self.repo.name}-fresh-doc"
        self.addCleanup(lambda: fresh.unlink(missing_ok=True))
        shutil.copy2(self.project / ENGINE_DOC, fresh)
        self.git("config", "filter.fresh.smudge", f"cat {fresh}")
        (self.repo / ".git/info/attributes").write_text(f"{PROJECT}/{ENGINE_DOC} filter=fresh\n", encoding="utf-8")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_a_crlf_conversion_cannot_change_what_a_check_reads(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        (self.repo / ".git/info/attributes").write_text("* text eol=crlf\n", encoding="utf-8")
        self.git("config", "core.autocrlf", "true")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_uv_variables_cannot_point_the_hook_at_another_repository(self) -> None:
        other = Path(tempfile.mkdtemp(prefix="pre-commit-other-"))
        self.addCleanup(shutil.rmtree, other)
        shutil.copytree(self.template, other, symlinks=True, dirs_exist_ok=True)
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        for variable, value in (
            ("UV_WORKING_DIR", str(other)),
            ("UV_PROJECT", str(other / PROJECT)),
            ("UV_NO_PROJECT", "1"),
            ("UV_NO_DEV", "1"),
            ("UV_NO_GROUP", "dev"),
            ("UV_ISOLATED", "1"),
            ("UV_CONFIG_FILE", str(other / PROJECT / "pyproject.toml")),
        ):
            with self.subTest(variable):
                result = self.commit(clean_env(**{variable: value}))
                self.assertNotEqual(result.returncode, 0, output(result))
                self.assertIn("engine-layers: STALE", result.stderr)

    def test_a_marked_symlink_selects_its_check(self) -> None:
        link = self.project / MARKED_COPY
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(self.project / MARKED_SOURCE, link.parent))
        self.stage(MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_marker_moved_into_the_scanned_prefix_without_changing_its_count_selects_its_check(self) -> None:
        marker = srid_catalog_check.CHECK.content_markers[0].text
        target = self.project / MARKED_COPY
        target.parent.mkdir(parents=True, exist_ok=True)
        padding = "// padding\n" * 500
        target.write_text(padding + f"// {marker}\n", encoding="utf-8")
        self.stage(MARKED_COPY)
        self.commit_unchecked("a file whose marker is beyond the scanned prefix")
        target.write_text(f"// {marker}\n" + padding, encoding="utf-8")
        self.stage(MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_symlink_repointed_at_a_marked_file_selects_its_check(self) -> None:
        link = self.project / MARKED_COPY
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(self.project / UNRELATED, link.parent))
        self.stage(MARKED_COPY)
        self.commit_unchecked("a link to an unmarked file")
        link.unlink()
        link.symlink_to(os.path.relpath(self.project / MARKED_SOURCE, link.parent))
        self.stage(MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_mode_change_of_a_marked_file_selects_its_check(self) -> None:
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        self.commit_unchecked("an obsolete generated file")
        self.git("update-index", "--chmod=+x", MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_textconv_driver_cannot_hide_a_new_marker_from_selection(self) -> None:
        (self.repo / ".git/info/attributes").write_text("*.inc diff=hide\n", encoding="utf-8")
        self.git("config", "diff.hide.textconv", "true")
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_marked_file_in_a_directory_named_build_selects_its_check(self) -> None:
        nested = "crates/plan/src/build/marker_copy.inc"
        (self.project / nested).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.project / MARKED_SOURCE, self.project / nested)
        self.stage(nested)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_an_unstaged_edit_of_the_driver_changes_nothing(self) -> None:
        self.stale_engine_doc()
        self.stage(ENGINE_DOC)
        self.edit(DRIVER, "            selected.append((check, sorted(matched)))\n", "")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, "an unstaged selection edit skipped a check: " + output(result))
        self.assertIn("engine-layers: STALE", result.stderr)
        self.git("checkout", "--", DRIVER)
        self.edit(DRIVER, "import argparse\n", "import sys\nsys.exit(0)\nimport argparse\n")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, "an unstaged driver edit skipped a check: " + output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_a_staged_gitlink_is_refused_by_name_and_no_check_passes_silently(self) -> None:
        self.git("update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},vendor/lib")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("vendor/lib", result.stderr)
        self.assertIn("gitlink", result.stderr)

    def test_a_staged_copy_of_a_generated_file_selects_its_check_through_its_marker(self) -> None:
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_stale_native_catalog_table_fails_and_restores_exactly(self) -> None:
        table = "common/metadata/src/srid_authority_rows.inc"
        directory = (self.project / table).parent / "srid_authority_data"
        retained = {path: path.read_bytes() for path in [self.project / table,
                    *sorted(directory.iterdir())]}
        fragment = next(iter(sorted(directory.iterdir())))
        for change in ("aggregate", "fragment", "missing", "extra"):
            with self.subTest(change=change):
                if change == "aggregate":
                    self.append(table, "\n")
                elif change == "fragment":
                    fragment.write_bytes(retained[fragment] + b"\n")
                elif change == "missing":
                    fragment.unlink()
                else:
                    (directory / "extra.inc").write_text("unexpected\n")
                self.stage("-A")
                result = self.commit()
                self.assertNotEqual(result.returncode, 0, output(result))
                self.assertIn("srid-catalog: STALE", result.stderr)
                self.assertIn("native catalog", result.stderr)
                self.regenerate("tools/srid_catalog_fixture.py", "render-native")
                self.assertEqual({path: path.read_bytes() for path in
                                  [self.project / table, *sorted(directory.iterdir())]}, retained)
                self.regenerate("tools/srid_catalog_fixture.py", "check")
                self.stage("-A")

    def test_a_marked_file_replaced_in_the_working_tree_still_selects_by_the_staged_copy(self) -> None:
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        (self.project / MARKED_COPY).write_text("// an ordinary comment\n", encoding="utf-8")
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_removing_a_marked_file_selects_its_check_and_passes(self) -> None:
        self.copy_marked_file()
        self.stage(MARKED_COPY)
        self.commit_unchecked("an obsolete generated file")
        self.git("rm", "-q", MARKED_COPY)
        self.assertSelectsTheMarkedCheck(self.commit())

    def test_a_generator_error_is_not_reported_as_drift(self) -> None:
        self.append(f"{ENGINE_PACKAGE}/engine-layers.toml", "\n[unterminated\n")
        self.stage(f"{ENGINE_PACKAGE}/engine-layers.toml")
        result = self.commit()
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ERROR", result.stderr)
        self.assertNotIn("regenerate with", result.stderr)
        self.assertNotIn("STALE", result.stderr)

    def test_a_missing_uv_is_reported_by_name(self) -> None:
        bin_dir = self.tool_dir("git")
        env = clean_env(PATH=str(bin_dir))
        self.assertIsNone(shutil.which("uv", path=env["PATH"]))
        (self.project / UNRELATED).write_text("unrelated\n", encoding="utf-8")
        self.stage(UNRELATED)
        before = self.head()
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("uv is not on PATH", result.stderr)
        self.assertEqual(self.head(), before)

    def test_a_missing_python_is_named_and_none_is_downloaded(self) -> None:
        bin_dir = self.tool_dir("git", "uv")
        no_pythons = Path(tempfile.mkdtemp(prefix="no-pythons-"))
        self.addCleanup(shutil.rmtree, no_pythons)
        env = clean_env(PATH=str(bin_dir), UV_PYTHON_INSTALL_DIR=str(no_pythons))
        (self.project / UNRELATED).write_text("unrelated\n", encoding="utf-8")
        self.stage(UNRELATED)
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("no Python 3.12 or newer is installed", result.stderr)
        self.assertEqual(list(no_pythons.iterdir()), [])

    def downloadable_python_outside_the_hook_environment(self) -> str:
        """The newest stable CPython minor that uv can download for this host and that the
        project environment does not hold. With PATH holding only git and uv and an empty
        managed-install directory, the project environment holds the hook's only interpreter."""
        held = subprocess.run(
            [str(HookTests.venv / "bin" / "python"), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            env=clean_env(), capture_output=True, text=True, check=True,
        ).stdout.strip()
        listed = subprocess.run(
            [UV, "python", "list", "--only-downloads", "--output-format", "json"],
            env=clean_env(), capture_output=True, text=True, check=True,
        ).stdout
        stable = sorted(
            {
                (entry["version_parts"]["major"], entry["version_parts"]["minor"])
                for entry in json.loads(listed)
                if entry["implementation"] == "cpython" and re.fullmatch(r"\d+\.\d+\.\d+", entry["version"])
            },
            reverse=True,
        )
        candidates = [f"{major}.{minor}" for major, minor in stable if f"{major}.{minor}" != held]
        self.assertTrue(candidates, f"uv lists no CPython download other than the environment's {held}: {listed}")
        return candidates[0]

    def test_a_python_that_is_not_installed_is_not_downloaded_at_commit_time(self) -> None:
        version = self.downloadable_python_outside_the_hook_environment()
        bin_dir = self.tool_dir("git", "uv")
        install_dir = Path(tempfile.mkdtemp(prefix="no-pythons-"))
        self.addCleanup(shutil.rmtree, install_dir)
        env = clean_env(PATH=str(bin_dir), UV_PYTHON=version, UV_PYTHON_INSTALL_DIR=str(install_dir))
        (self.project / UNRELATED).write_text("unrelated\n", encoding="utf-8")
        self.stage(UNRELATED)
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn(f"No interpreter found for Python {version}", result.stderr)
        self.assertEqual(list(install_dir.iterdir()), [])

    def test_the_hook_runs_with_no_gpu_visible_and_no_nvcc_or_cuda_toolkit(self) -> None:
        no_cuda = Path(tempfile.mkdtemp(prefix="no-cuda-"))
        self.addCleanup(shutil.rmtree, no_cuda)
        env = clean_env(
            CUDA_VISIBLE_DEVICES="",
            CUDA_HOME=str(no_cuda),
            CUDA_PATH=str(no_cuda),
            PATH=without_nvcc(os.environ["PATH"]),
        )
        self.assertIsNone(shutil.which("nvcc", path=env["PATH"]))
        self.assertIsNotNone(shutil.which("uv", path=env["PATH"]))
        self.append(ENGINE_DOC, "\nNote.\n")
        self.copy_marked_file()
        self.stage(ENGINE_DOC, MARKED_COPY)
        result = self.commit(env)
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))
        self.assertIn("srid-catalog: ok", output(result))

    def test_the_hook_runs_from_a_subdirectory_and_for_commit_a(self) -> None:
        self.stale_engine_doc()
        before = self.head()
        result = subprocess.run(
            [GIT, "commit", "-q", "-a", "-m", "change"],
            cwd=(self.project / ENGINE_DOC).parent, env=clean_env(), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers", result.stderr)
        self.assertEqual(self.head(), before)

    def test_the_hook_removes_its_snapshot_and_writes_no_bytecode_on_every_exit(self) -> None:
        scratch = Path(tempfile.mkdtemp(prefix="pre-commit-tmpdir-"))
        self.addCleanup(shutil.rmtree, scratch)
        env = clean_env(TMPDIR=str(scratch))
        self.append(ENGINE_DOC, "\nNote.\n")
        self.stage(ENGINE_DOC)
        result = self.commit(env)
        self.assertEqual(result.returncode, 0, output(result))
        self.assertEqual(self.snapshots(scratch), [], "a passing run left its snapshot")
        self.remove_engine_edge()
        self.stage(ENGINE_DOC)
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertEqual(self.snapshots(scratch), [], "a failing run left its snapshot")
        self.git("rm", "--cached", "-q", DRIVER)
        result = self.commit(env)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("pre-commit: error", result.stderr)
        self.assertEqual(self.snapshots(scratch), [], "an erroring run left its snapshot")
        self.assertEqual(list(self.repo.rglob("__pycache__")), [])

    @staticmethod
    def snapshots(scratch: Path) -> list[str]:
        return sorted(path.name for path in scratch.glob("cugeo-pre-commit-*"))

    def merge_with_stale_doc_on_the_side(self, fresh: bool) -> subprocess.CompletedProcess:
        self.git("switch", "-q", "-c", "side")
        self.append(ENGINE_DOC, "\nNote.\n")
        if not fresh:
            self.remove_engine_edge()
        self.stage(ENGINE_DOC)
        self.commit_unchecked("side")
        self.git("switch", "-q", "main")
        (self.project / UNRELATED).write_text("main moves\n", encoding="utf-8")
        self.stage(UNRELATED)
        self.commit_unchecked("main")
        return self.git("merge", "--no-ff", "-q", "-m", "merge", "side", check=False)

    def test_a_clean_merge_that_makes_the_engine_doc_stale_is_refused(self) -> None:
        result = self.merge_with_stale_doc_on_the_side(fresh=False)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)
        self.assertEqual(self.head(), self.git("rev-parse", "main").stdout.strip())

    def test_a_conflicted_merge_finished_with_commit_is_refused_when_the_doc_is_stale(self) -> None:
        self.git("switch", "-q", "-c", "side")
        self.remove_engine_edge()
        (self.project / UNRELATED).write_text("side\n", encoding="utf-8")
        self.stage(ENGINE_DOC, UNRELATED)
        self.commit_unchecked("side")
        self.git("switch", "-q", "main")
        (self.project / UNRELATED).write_text("main\n", encoding="utf-8")
        self.stage(UNRELATED)
        self.commit_unchecked("main")
        conflicted = self.git("merge", "--no-ff", "-q", "-m", "merge", "side", check=False)
        self.assertNotEqual(conflicted.returncode, 0, output(conflicted))
        self.assertNotIn("engine-layers", output(conflicted))
        (self.project / UNRELATED).write_text("resolved\n", encoding="utf-8")
        self.stage(UNRELATED)
        result = self.git("commit", "-q", "-m", "merge", check=False)
        self.assertNotEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: STALE", result.stderr)

    def test_a_clean_merge_of_a_fresh_doc_runs_the_check_and_passes(self) -> None:
        result = self.merge_with_stale_doc_on_the_side(fresh=True)
        self.assertEqual(result.returncode, 0, output(result))
        self.assertIn("engine-layers: ok", output(result))
        self.assertEqual(len(self.git("rev-list", "--parents", "-n1", "HEAD").stdout.split()), 3)


class SnapshotTests(unittest.TestCase):
    """`.githooks/bootstrap.py` builds the tree the checks read."""

    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("hook_bootstrap", REPOSITORY / ".githooks/bootstrap.py")
        cls.bootstrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bootstrap)

    def test_the_snapshot_of_this_checkout_has_the_marked_files_of_the_checkout(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pre-commit-snapshot-") as scratch:
            tree = Path(scratch) / "tree"
            count = self.bootstrap.snapshot(REPOSITORY, tree)
            self.assertGreater(count, 1000)
            marker = srid_catalog_check.CHECK.content_markers[0].text.encode()
            real = [path for path in tracked_paths() if path.endswith(".inc")
                    and marker in (ROOT / path).read_bytes()[:4096]]
            self.assertGreater(len(real), 5)
            for path in real:
                self.assertEqual((tree / PROJECT / path).read_bytes(), (ROOT / path).read_bytes(), path)

    def test_the_snapshot_keeps_modes_and_links_and_refuses_a_gitlink_by_name(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pre-commit-snapshot-") as scratch:
            repo = Path(scratch) / "repo"
            repo.mkdir()
            run = lambda *a: subprocess.run([GIT, *a], cwd=repo, env=clean_env(), check=True, capture_output=True)
            run("init", "-q")
            (repo / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (repo / "run.sh").chmod(0o755)
            (repo / "plain.txt").write_text("x\n", encoding="utf-8")
            (repo / "link").symlink_to("plain.txt")
            run("add", ".")
            tree = Path(scratch) / "tree"
            self.bootstrap.snapshot(repo, tree)
            self.assertTrue(os.access(tree / "run.sh", os.X_OK))
            self.assertFalse(os.access(tree / "plain.txt", os.X_OK))
            self.assertEqual(os.readlink(tree / "link"), "plain.txt")
            sub = "1" * 40
            run("update-index", "--add", "--cacheinfo", f"160000,{sub},vendor/lib")
            with self.assertRaises(OSError) as raised:
                self.bootstrap.snapshot(repo, Path(scratch) / "tree2")
            self.assertIn("vendor/lib", str(raised.exception))
            self.assertIn("gitlink", str(raised.exception))


class GlobTests(unittest.TestCase):
    def matches(self, pattern: str, path: str) -> bool:
        return pre_commit.compile_glob(pattern).fullmatch(path) is not None

    def test_star_stays_in_one_segment_and_double_star_crosses(self) -> None:
        self.assertTrue(self.matches("a/*/c.h", "a/b/c.h"))
        self.assertFalse(self.matches("a/*/c.h", "a/b/d/c.h"))
        self.assertTrue(self.matches("a/**", "a/b/d/c.h"))
        self.assertFalse(self.matches("a/**", "a"))
        self.assertTrue(self.matches("a/**/c.h", "a/c.h"))
        self.assertTrue(self.matches("a/**/c.h", "a/b/d/c.h"))

    def test_a_pattern_without_a_slash_matches_the_name_at_any_depth(self) -> None:
        self.assertTrue(self.matches("*.cu", "x.cu"))
        self.assertTrue(self.matches("*.cu", "a/b/x.cu"))
        self.assertFalse(self.matches("*.cu", "a/b/x.cuh"))
        self.assertFalse(self.matches("*.cu", "a/x.cu/y.h"))
        self.assertFalse(self.matches("Cargo.lock", "a/Cargo.lock.bak"))

    def test_question_mark_is_one_character_inside_a_segment(self) -> None:
        self.assertTrue(self.matches("a/?.h", "a/b.h"))
        self.assertFalse(self.matches("a/?.h", "a//.h"))
        self.assertFalse(self.matches("a/?.h", "a/bc.h"))

    def test_metacharacters_other_than_the_glob_ones_are_literal(self) -> None:
        self.assertTrue(self.matches("a/b+c.h", "a/b+c.h"))
        self.assertFalse(self.matches("a/b.c", "a/bxc"))


class DiscoveryTests(unittest.TestCase):
    """`pre_commit_checks.discover` over a temporary check package."""

    VALID = "from pre_commit_checks import Check, Inputs\n\nCHECK = Check({name!r}, ('x.py',), None, (Inputs(('x',)),))\n"

    def package(self, modules: dict[str, str]) -> str:
        """An importable package of `modules` (relative path to source); its name."""
        parent = Path(tempfile.mkdtemp(prefix="pre-commit-checks-"))
        self.addCleanup(shutil.rmtree, parent)
        name = f"probe_checks_{len(sys.modules)}_{parent.name.replace('-', '_')}"
        (parent / name).mkdir()
        (parent / name / "__init__.py").write_text("", encoding="utf-8")
        for path, text in modules.items():
            (parent / name / path).parent.mkdir(parents=True, exist_ok=True)
            (parent / name / path).write_text(text, encoding="utf-8")
        sys.path.insert(0, str(parent))
        self.addCleanup(sys.path.remove, str(parent))
        return name

    def test_each_module_declares_one_check_in_name_order(self) -> None:
        name = self.package({"zeta_fixture.py": self.VALID.format(name="zeta-fixture"),
                             "alpha.py": self.VALID.format(name="alpha"), "notes.txt": "not a module\n"})
        self.assertEqual([check.name for check in pre_commit.discover(name)], ["alpha", "zeta-fixture"])

    def test_the_project_package_declares_the_checks_its_modules_name(self) -> None:
        modules = sorted(path.stem for path in (ROOT / CHECK_PACKAGE).glob("*.py") if path.name != "__init__.py")
        self.assertEqual([check.name.replace("-", "_") for check in pre_commit.discover()], modules)

    def test_a_malformed_package_is_refused_by_module(self) -> None:
        cases = {
            "binds no Check as CHECK": {"loose.py": "CHECK = None\n"},
            "declares check 'other'": {"mine.py": self.VALID.format(name="other")},
            "is a Python identifier": {"two-words.py": self.VALID.format(name="two-words")},
            "not a subpackage": {"nested/__init__.py": "", "ok.py": self.VALID.format(name="ok")},
            "declares no pre-commit check": {"notes.txt": "\n"},
        }
        for message, modules in cases.items():
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, re.escape(message)):
                    pre_commit.discover(self.package(modules))


class InputCoverageTests(unittest.TestCase):
    """Each check's `inputs` cover what its generator reads and writes, and each glob of them matches
    a tracked path."""

    def setUp(self) -> None:
        self.all = pre_commit.discover()
        self.checks = {check.name: check for check in self.all}

    def test_a_path_outside_the_project_directory_selects_only_repository_wide_checks(self) -> None:
        outside = ["../.githooks/bootstrap.py", f"../{ENGINE_SOURCE}", f"../{CUDF_HEADER}", f"../{DRIVER}"]
        selected = pre_commit.select_checks(self.all, outside)
        self.assertEqual([(check.name, paths) for check, paths in selected],
                         [("fail-open", ["../.githooks/bootstrap.py", f"../{DRIVER}"])])
        self.assertEqual([check.name for check in self.all if check.repository_wide], ["fail-open"])
        for wide in (False, True):
            with self.subTest(repository_wide=wide):
                probe = pre_commit.Check("probe", (DRIVER,), None, (pre_commit.Inputs(("*.h",)),),
                                         repository_wide=wide)
                selected = pre_commit.select_checks([probe], ["../include/outside.h", "include/inside.h"])
                self.assertEqual(selected[0][1], ["../include/outside.h", "include/inside.h"] if wide
                                 else ["include/inside.h"])

    def assertSelects(self, name: str, paths: list[str]) -> None:
        selected = pre_commit.select_checks([self.checks[name]], paths)
        covered = set(selected[0][1]) if selected else set()
        self.assertEqual(sorted(set(paths) - covered), [], f"{name} does not select these inputs")

    def test_engine_layers_selects_every_file_the_generator_reads(self) -> None:
        package = ROOT / ENGINE_PACKAGE
        table = engine_layers.load(package)
        tracked_set = set(tracked_paths())
        files = [f"{ENGINE_PACKAGE}/{path}" for path in table["files"]]
        for pattern in table["coverage"]["patterns"]:
            files += [
                path.relative_to(ROOT).as_posix()
                for path in package.glob(pattern)
                if path.is_file() and path.relative_to(ROOT).as_posix() in tracked_set
            ]
        files += [
            path
            for path in tracked_set
            if path.startswith(f"{ENGINE_PACKAGE}/src/")
            and Path(path).suffix in engine_layers.SOURCE_SUFFIXES
        ]
        files += [path for path in tracked_set if path.startswith(f"{ENGINE_PACKAGE}/include/")]
        self.assertGreater(len(files), 100)
        self.assertSelects(
            "engine-layers",
            files
            + [f"{ENGINE_PACKAGE}/engine-layers.toml", ENGINE_DOC]
            + local_closure("tools/engine_layers.py"),
        )

    def test_every_check_is_a_tracked_script(self) -> None:
        tracked_set = set(tracked_paths())
        self.assertEqual(len(self.checks), len(self.all), "check names are not unique")
        for check in self.all:
            with self.subTest(check.name):
                self.assertIn(check.command[0], tracked_set)

    def test_flatgeobuf_checks_select_their_consumed_assets(self) -> None:
        fixture = "crates/execution/tests/fixtures/flatgeobuf/"
        self.assertSelects("flatgeobuf-geometry", [
            fixture + name for name in ("native_oracle.py", "expected.json", "expected_geometry.tsv")])
        self.assertEqual(pre_commit.select_checks([self.checks["flatgeobuf-geometry"]], [UNRELATED]), [])

    def test_osm_pbf_check_selects_its_stored_oracle_authorities(self) -> None:
        assert_fixture_check(self, "osm-pbf", "tools/osm_pbf_fixture.py", "tests/fixtures/osm_pbf/",
                             shared_inputs=False)
        self.assertSelects("osm-pbf", ["tests/fixtures/filegdb/producer-wheels.json"])

    @staticmethod
    def dead_globs(checks, paths: list[str]) -> list[str]:
        """The input globs of `checks` that match none of `paths`, except the `fail-open` check's group derived
        from `fail_open.SOURCE_SUFFIXES`, the one list of suffixes the lint reads; another check's glob of the same
        text is reported."""
        derived = tuple(f"*{suffix}" for suffix in fail_open.SOURCE_SUFFIXES)
        return [
            glob
            for check in checks
            for inputs in check.inputs
            for glob in inputs.globs
            if not (check is fail_open_check.CHECK and inputs.globs == derived)
            and not any(pre_commit.compile_glob(glob).fullmatch(path) for path in paths)
        ]

    def test_every_input_glob_matches_a_tracked_path(self) -> None:
        self.assertEqual(self.dead_globs(self.all, tracked_paths()), [])

    def test_the_lint_is_selected_for_every_suffix_it_reads_and_a_tracked_one_exists(self) -> None:
        for suffix in fail_open.SOURCE_SUFFIXES:
            with self.subTest(suffix=suffix):
                selected = pre_commit.select_checks(self.all, [f"src/loop{suffix}", f"../src/loop{suffix}"])
                self.assertEqual([(check.name, paths) for check, paths in selected],
                                 [("fail-open", [f"src/loop{suffix}"])])
        self.assertTrue(any(path.endswith(fail_open.SOURCE_SUFFIXES) for path in tracked_paths()))

    def test_a_dead_suffix_glob_of_another_check_is_found(self) -> None:
        other = pre_commit.Check("other", (DRIVER,), None, (pre_commit.Inputs(("*.hh", "*.inl")),))
        self.assertEqual(self.dead_globs([other], tracked_paths()), ["*.hh", "*.inl"])
        same_name = pre_commit.Check("fail-open", (DRIVER,), None, other.inputs)
        self.assertEqual(self.dead_globs([same_name], tracked_paths()), ["*.hh", "*.inl"])

    def test_a_glob_that_matches_no_tracked_path_is_found(self) -> None:
        dead = pre_commit.Check("dead", (DRIVER,), "-", (pre_commit.Inputs((DRIVER, "no/such/**")),))
        self.assertEqual(self.dead_globs([dead], tracked_paths()), ["no/such/**"])

    def test_an_exclude_drops_a_path_its_globs_select(self) -> None:
        inputs = pre_commit.Inputs(("docs/**",), ("*.md",))
        self.assertTrue(pre_commit.selects(inputs, "docs/a/b.json"))
        self.assertFalse(pre_commit.selects(inputs, "docs/a/b.md"))

    def test_the_hook_names_the_python_floor_of_requires_python_in_each_of_its_three_copies(self) -> None:
        floor = python_floor.floor_of(ROOT)
        hook = (REPOSITORY / ".githooks/pre-commit").read_text(encoding="utf-8")
        active = "".join(line + "\n" for line in hook.splitlines() if not line.lstrip().startswith("#"))
        preflight = (
            'if [ -z "${UV_PYTHON:-}" ]; then\n'
            f"""    if ! uv --directory "$root" python find '>={floor}' >/dev/null 2>&1; then\n"""
            f'        echo "pre-commit: no Python {floor} or newer is installed; install one or set UV_PYTHON to it." >&2\n'
            "        exit 1\n"
            "    fi\n"
            f"    set -- --python '>={floor}'\n"
            "else\n"
        )
        self.assertEqual(
            active.count(preflight),
            1,
            f"the hook's interpreter preflight must be this active block, once, with the search bound, "
            f"message and `--python` argument all naming the `>={floor}` of requires-python:\n{preflight}",
        )
        self.assertEqual(re.findall(r">=\d+\.\d+", active), [f">={floor}"] * 2, "a stray floor copy in the hook")

    def test_the_merge_hook_runs_the_commit_hook(self) -> None:
        merge = (REPOSITORY / ".githooks/pre-merge-commit").read_text(encoding="utf-8")
        self.assertIn('exec "$(dirname "$0")/pre-commit"', merge)
        for name in HOOK_FILES:
            self.assertTrue(os.access(REPOSITORY / name, os.X_OK), f"{name} is not executable")


if __name__ == "__main__":
    unittest.main()
