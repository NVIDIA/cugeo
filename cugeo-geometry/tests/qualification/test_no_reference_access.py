# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No tool or test runs PostgreSQL, PostGIS or Docker. The reference's answers are stored files that
tools/oracle_manifest.py checks; this scan finds a Python file, this scan included, that names `docker`,
`psql`, `pg_dump`, `pg_restore` or `postgres` as an executable (a string constant whose basename is that
name, the first element of a literal list or tuple, or a command string that starts with it), runs
`docker exec`, `docker run` or `docker inspect`, imports a PostgreSQL driver (`psycopg`, `psycopg2`,
`pg8000`, `asyncpg`, `sqlalchemy`) or names port 5432 in a module that imports `socket`, and a shell script
that names `docker`, `psql`, `pg_dump` or `pg_restore`, names a path that ends in `/postgres`, or runs
`postgres` as a command: at the start of a command, after leading `NAME=value` assignments, after `env`,
`sudo` or `exec` and their options, quoted or not.

Within a single file, a string constant directly in a module-level literal assigned to a single name
registered for that path in `DETECTOR_DATA` is inert only when every load is the container of an
`in` or `not in` test. This scanner also allows its own set/list/tuple detector samples as `for`
iterables. The runtime guard allows only its immutable tuple denylist and no iteration. PostgreSQL
driver imports never receive an exemption. Review covers detector names read from another module
or through `globals()` or `vars()`, and membership operands that run code through custom equality.
Review also covers argument vectors built at runtime from non-literal strings and PostgreSQL
clients outside the list above. Elsewhere the bare word `postgres` names the role and database of the
reference's captures. Merge tier.
"""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
OWN = Path(__file__).resolve().relative_to(ROOT).as_posix()
PRUNED = {".venv", "target", "build", ".git", ".worktrees", "node_modules", "__pycache__", "datasets",
          "scratch", "benchmark-results", "third_party"}
ROOTS = ("tools", "tests", "backends", "crates")
SERVERS = {"docker", "psql", "pg_dump", "pg_restore", "postgres"}
DRIVERS = {"psycopg", "psycopg2", "pg8000", "asyncpg", "sqlalchemy"}
REACHES = ("import subprocess\nsubprocess.run(['docker', 'exec'])", "x = ['psql']",
           "run(['/usr/bin/docker', 'ps'])", "run(['/usr/bin/psql'])",
           "run(['/usr/lib/postgresql/18/bin/postgres'])", "run(['pg_dump'])", "run(['pg_restore'])",
           "run(['postgres', '-D', data])", "run(('postgres',))", "run('postgres -D data')",
           "run('docker exec -i x')", "run('/usr/bin/psql -c select')",
           "import psycopg as db", "from psycopg2 import connect", "import pg8000.native",
           "import asyncpg", "import sqlalchemy", "from sqlalchemy.engine import create_engine",
           "import socket\nsocket.create_connection(('localhost', 5432))",
           "import socket\nsocket.create_connection(('localhost:5432',))",
           "SERVERS = ['docker', 'ps']", "def f():\n    SERVERS = ['docker']", "SERVERS = run(['docker'])",
           "x = SERVERS = ['docker']")
INERT = ("import socket\nsocket.create_connection(('localhost', 80))", "x = 5432",
         "role = 'postgres'", "connect(user='postgres', dbname='postgres')", "run(['psql_x', '-U', 'postgres'])",
         "run(['perl', '-e'])", '"""docker exec in a docstring"""')
SHELL_REACHES = ("docker run --rm image", "psql -c 'select 1'", "postgres -D /data",
                 "cd /data && postgres -D .", "exec postgres", "  postgres", "x=$(postgres --version)",
                 "PG=/usr/lib/postgresql/18/bin/postgres", '"$BIN/postgres" -D data', "PGDATA=/data postgres",
                 "env PGDATA=/data postgres", "env -i PGDATA=/data postgres", "sudo -u dbuser postgres",
                 "sudo -E -u dbuser postgres -D /data", '"postgres" -D /data', "'postgres'")
SHELL_INERT = ("echo none", "psql_user=x", "export PGUSER=postgres", "run -U postgres -d postgres",
               "ls /var/lib/postgresql", "echo postgres_data", "sudo -u postgres whoami",
               "PGUSER=postgres make", "echo 'postgres'")
QUALIFICATION = "tools/membership/qualification.py"
DETECTOR_DATA = {OWN: {"SERVERS", "REACHES", "INERT", "SHELL_REACHES", "SHELL_INERT"},
                 QUALIFICATION: {"TOOLS"}}


def parsed(top: Path = ROOT) -> dict[str, ast.Module]:
    """Every Python file under ROOTS of `top`, by path relative to `top`; a file that does not parse
    raises."""
    found = {}
    for root in ROOTS:
        for directory, directories, names in os.walk(top / root):
            directories[:] = sorted(d for d in directories if d not in PRUNED)
            for name in sorted(names):
                if name.endswith(".py"):
                    path = Path(directory) / name
                    found[path.relative_to(top).as_posix()] = ast.parse(path.read_text(), filename=str(path))
    return found


def scan(top: Path = ROOT) -> dict[str, list[str]]:
    """The findings of `direct_access` for each file `parsed(top)` returns, by path; only registered paths under
    ROOT get their detector-data exemption."""
    return {path: direct_access(tree, path if top == ROOT else "") for path, tree in parsed(top).items()}


def imported(tree: ast.AST) -> set[str]:
    """The top-level names `tree` imports, under whatever alias."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            found.add(id(node.body[0].value))
    return found


def detector_data(tree: ast.Module, path: str) -> set[int]:
    """Ids of direct literal detector elements whose registered name has only permitted inert loads."""
    inert = {id(node.comparators[0]) for node in ast.walk(tree) if isinstance(node, ast.Compare)
             and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn))}
    if path == OWN:
        inert |= {id(node.iter) for node in ast.walk(tree) if isinstance(node, ast.For)}
    kinds = (ast.Set, ast.List, ast.Tuple) if path == OWN else (ast.Tuple,)
    declarations = [node for node in tree.body
                    if isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in DETECTOR_DATA.get(path, set())
                    and isinstance(node.value, kinds)]
    inert |= {id(node.targets[0]) for node in declarations}
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in inert
            and (path != OWN or isinstance(node.ctx, ast.Load))}
    return {id(element) for node in declarations if node.targets[0].id not in used
            for element in node.value.elts if isinstance(element, ast.Constant)}


def direct_access(tree: ast.Module, path: str = "") -> list[str]:
    """How a module reaches PostgreSQL or Docker: a string constant that names a server or client
    executable, absolute path included, a bare `postgres` that opens a literal list or tuple, a command
    string that starts with one or runs `docker exec`, `docker run` or `docker inspect`, a PostgreSQL
    driver, or port 5432 in a module that imports `socket`. `path` selects only registered inert detector data."""
    exempt, found = docstrings(tree) | detector_data(tree, path), []
    sockets = "socket" in imported(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exempt:
            value, words = node.value, node.value.split()
            if (PurePosixPath(value.strip()).name in SERVERS and value != "postgres") \
                    or (len(words) > 1 and PurePosixPath(words[0]).name in SERVERS) \
                    or re.search(r"\bdocker\s+(exec|run|inspect)\b", value) or (sockets and "5432" in value):
                found.append(f"line {node.lineno}: {value[:40]!r}")
        elif isinstance(node, ast.Constant) and node.value == 5432 and sockets:
            found.append(f"line {node.lineno}: port 5432")
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and isinstance(node.elts[0], ast.Constant) \
                and node.elts[0].value == "postgres" and id(node.elts[0]) not in exempt:
            found.append(f"line {node.lineno}: argument vector of 'postgres'")
        if isinstance(node, (ast.Import, ast.ImportFrom)) and imported(node) & DRIVERS:
            found.append(f"line {node.lineno}: a PostgreSQL driver")
    return found


def shell_access(text: str) -> bool:
    """Whether a shell script names a client executable, names a path that ends in `/postgres`, or runs
    `postgres` as a command, after leading assignments and `env`, `sudo` or `exec` with their options,
    quoted or not."""
    clients = r"\b(docker|psql|pg_dump|pg_restore)\b"
    path = r"/postgres(?![\w./-])"
    prefix = r"(\w+=\S*\s+|(env|sudo|exec)(\s+-[ug]\s+\S+|\s+-[^\sug]\S*)*\s+)*"
    command = r"(^|[;&|(`]|\b(then|do|else)\s)\s*" + prefix + r"[\"']?postgres(?![\w.-])"
    return any(re.search(pattern, text, re.MULTILINE) for pattern in (clients, path, command))


class NoReferenceAccessTests(unittest.TestCase):
    def test_no_python_file_reaches_docker_or_postgresql(self) -> None:
        found = scan()
        self.assertTrue(found)
        for path, findings in found.items():
            with self.subTest(path=path):
                self.assertEqual(findings, [])

    def test_no_shell_script_reaches_docker_or_postgresql(self) -> None:
        scripts = []
        for directory, directories, names in os.walk(ROOT):
            directories[:] = [d for d in directories if d not in PRUNED]
            scripts += [Path(directory) / name for name in names if name.endswith(".sh")]
        self.assertTrue(scripts)
        for path in scripts:
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                self.assertFalse(shell_access(path.read_text()))

    def test_the_scan_reads_its_own_code(self) -> None:
        source = Path(__file__).read_text()
        self.assertTrue(OWN in parsed(), OWN)
        self.assertEqual(direct_access(ast.parse(source), path=OWN), [])
        for appended in ("def inert():\n    import psycopg\n", "def inert():\n    run(SERVERS)\n",
                         "ARGV = SERVERS\n", "def inert():\n    return [*SHELL_REACHES]\n"):
            with self.subTest(appended=appended):
                self.assertNotEqual(direct_access(ast.parse(source + "\n\n" + appended), path=OWN), [])

    def test_runtime_denylist_is_data_only_when_every_use_is_a_membership_test(self) -> None:
        source = (ROOT / QUALIFICATION).read_text()
        declarations = ("TOOLS = ('psql',)", "TOOLS = ('/usr/bin/psql',)",
                        "TOOLS = ('psql -c select',)", "TOOLS = ('postgres',)")
        mutations = ("subprocess.run(TOOLS)", "subprocess.run([TOOLS[0]])",
                     "subprocess.run(' '.join(TOOLS), shell=True)",
                     "command = TOOLS; subprocess.run(command)",
                     "for command in TOOLS:\n    subprocess.run([command])",
                     "__import__(TOOLS[0])", "importlib.import_module(TOOLS[0])",
                     "exec(TOOLS[0])", "eval(TOOLS[0])", "os.execv(TOOLS[0], TOOLS)",
                     "os.system(TOOLS[0])", "TOOLS += Launcher()",
                     "name in TOOLS in sink",
                     "subprocess.run(['psql'])", "import psycopg")
        for declaration in (*declarations, source):
            for comparison in ("name in TOOLS", "name not in TOOLS"):
                inert = declaration + "\ndef check(name):\n    return " + comparison + "\n"
                with self.subTest(declaration=declaration[:80], comparison=comparison):
                    self.assertEqual(direct_access(ast.parse(inert), path=QUALIFICATION), [])
                for mutation in mutations:
                    with self.subTest(declaration=declaration[:80], comparison=comparison, mutation=mutation):
                        self.assertNotEqual(direct_access(ast.parse(inert + mutation), path=QUALIFICATION), [])

    def test_runtime_detector_exception_requires_its_exact_path_name_and_literal_shape(self) -> None:
        declaration = "TOOLS = ('psql',)\n"
        for path in ("", OWN, "tools/another.py", "tests/qualification.py"):
            with self.subTest(path=path):
                self.assertNotEqual(direct_access(ast.parse(declaration), path=path), [])
        for source in ("OTHER = ('psql',)", "TOOLS = ['psql']", "TOOLS = {'psql'}",
                       "TOOLS = frozenset(('psql',))", "TOOLS = tuple(('psql',))",
                       "TOOLS = (('psql',),)", "TOOLS = other = ('psql',)",
                       "def f():\n    TOOLS = ('psql',)",
                       "TOOLS = ('psql',)\nTOOLS += Launcher()",
                       "TOOLS = ('psql',)\nTOOLS = replacement",
                       "TOOLS = ('psql',)\ndel TOOLS"):
            with self.subTest(source=source):
                self.assertNotEqual(direct_access(ast.parse(source), path=QUALIFICATION), [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / QUALIFICATION
            path.parent.mkdir(parents=True)
            path.write_text(declaration)
            self.assertTrue(scan(Path(directory))[QUALIFICATION])

    def test_selected_runner_command_fixture_is_a_detectable_reference_executable(self) -> None:
        detector = json.loads((ROOT / "tests/fixtures/qualification/refusal.json").read_text())
        self.assertTrue(direct_access(ast.parse(f"subprocess.run({[detector['executable']]!r})")))

    def test_another_module_gets_no_detector_data_exemption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "tools").mkdir()
            (Path(directory) / "tools" / "tool.py").write_text(
                "import subprocess\nSERVERS = ['docker', 'ps']\nsubprocess.run(SERVERS)\n")
            found = scan(Path(directory))
        self.assertEqual(list(found), ["tools/tool.py"])
        self.assertNotEqual(found["tools/tool.py"], [])

    def test_the_scan_sees_each_way_in(self) -> None:
        for source in REACHES:
            with self.subTest(source=source):
                self.assertNotEqual(direct_access(ast.parse(source)), [])
        for source in INERT:
            with self.subTest(source=source):
                self.assertEqual(direct_access(ast.parse(source)), [])
        for text in SHELL_REACHES:
            with self.subTest(shell=text):
                self.assertTrue(shell_access(text))
        for text in SHELL_INERT:
            with self.subTest(shell=text):
                self.assertFalse(shell_access(text))


if __name__ == "__main__":
    unittest.main()
