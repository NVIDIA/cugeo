# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tests of a unittest suite read from its sources, without importing or running them: ``unittest_tests``.

It loads the modules ``python -m unittest <argv>`` from the checkout loads: ``discover -s START [-t TOP]
[-p PATTERN]`` finds every module whose file name matches the pattern (default ``test*.py``) under START and
under each package below it (a directory with ``__init__.py``), named from TOP (default START); any other argument
is a ``.py`` path, named from the checkout. Imports resolve against TOP and the checkout, as the module search
path of ``python -m unittest`` from the checkout begins. A module's tests are those of each ``unittest.TestCase``
subclass bound at its top level, defined there or imported: every name in the class's method resolution order
that starts with ``test`` and names a function that is no property, else ``runTest``. A test's ID is
``<defining module>.<class>.<method>``, and its tier is the ``tier`` decorator of its method, else of the first
class in that order that carries one, else ``merge``, as ``membership.unittests.test_tier`` reads it at run time.

This is a fail-closed pre-filter: it reads what it can prove from the sources and refuses the rest, and the
membership check of a run (``test_membership.py check``), which reads the tests the runner loaded, stays the
authority. A base class is ``unittest.TestCase`` or ``unittest.IsolatedAsyncioTestCase``, a class of a module the
imports resolve to, or a builtin; a name imported from any other module, the standard library's included, is no
test case and adds no test.

Unreadable, naming the file and line, on a file that does not parse and on anything that defines tests at run
time, which only an import would show:

- a ``load_tests`` function, at the top level or under a compound statement; a module ``__getattr__`` or
  ``__dir__``; a class's ``__init_subclass__``, ``__set_name__``, ``__mro_entries__`` or ``__class_getitem__``;
- a star import anywhere; any ``global`` statement; the names ``globals``, ``vars`` and ``locals``; ``__name__``
  other than in ``__name__ == "__main__"``;
- a top-level class under a compound statement; a top-level ``setattr``, ``exec`` or three-argument ``type``
  call;
- a test case's class keyword such as a metaclass, a class decorator other than ``unittest.skip*``,
  ``expectedFailure``, ``tier`` and ``mock.patch*``, or a body statement other than a definition, an
  assignment, a docstring or ``pass``; a class attribute named ``test*`` assigned anything but ``None``; a
  ``tier`` argument that is no literal tier; a base it cannot resolve;
- a name rebound or deleted after it names a test case, by an assignment, an assignment expression, a ``def``,
  a class, an import or ``del``. A top-level compound statement (``if``, ``try``, ``for``, ``while``, ``with``,
  ``match``) binds, as an unknown value, every name any of its branches or nested bodies may bind or delete, so
  a test case it may rebind is unreadable and a name it binds resolves to nothing;
- a write that code an import may run makes through a receiver it cannot clear, and a ``nonlocal`` statement in
  that code. Code an import may run is each module's top level and class bodies, the decorators and defaults of
  its functions, and, to a fixed point, the body of each function a reference in that code names, each method
  of a class it calls or passes on (not one it only names as a base or reads an attribute of), every function
  of a module it passes on as a value, and each function or lambda nested in such a body. A write is an
  attribute or item assigned or deleted, or a ``setattr``, ``delattr``, ``__setattr__`` or ``__delattr__``
  call; its receiver clears only as a plain name: a local every binding of which makes a new container or
  constant, or a top-level name every binding of which is a class that is no test case and no class of one's
  method resolution order, or a module that this check does not read and that is not ``unittest``,
  ``importlib``, ``sys`` or ``builtins``. Three narrow forms clear besides: a method's write through its first
  parameter of an attribute named by a literal that is no ``test*``, ``runTest``, tier attribute or dunder,
  unless that code passes a module this check reads on as a value; ``sys.dont_write_bytecode = <constant>``;
  and ``sys.modules[<key>] = <module>`` or ``del sys.modules[<key>]`` where ``<module>`` is a local made only
  by ``module_from_spec`` and ``<key>`` is no literal name of a module this check reads.

Unreadable as well when the suite loads no test. What it does not see, which the run's check catches: an entry of
``sys.modules`` that one module's import-time code replaces under a computed key that names another module
before discovery imports it; code of a module this check reads that runs only through a module object a
computed import (``importlib.import_module``, ``__import__``) returns; and an import that resolves through a
``sys.path`` entry added at import time to a module other than the one TOP or the checkout holds.
"""

from __future__ import annotations

import ast
import builtins
import fnmatch
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import tiers
from membership.tables import Suite, Unreadable

TEST_CASES = {("unittest", "TestCase"), ("unittest", "IsolatedAsyncioTestCase"), ("unittest.case", "TestCase"),
              ("unittest.async_case", "IsolatedAsyncioTestCase")}
CLASS_DECORATORS = re.compile(r"(unittest\.)?(skip|skipIf|skipUnless|expectedFailure)|(tiers\.)?tier|"
                              r"(unittest\.)?(mock\.)?patch(\.\w+)?")
MODULE_NAME = re.compile(r"[_a-z]\w*\.py$", re.IGNORECASE)
DYNAMIC_CALLS = ("setattr", "exec")
TESTCASE = ("testcase", "unittest.TestCase")
NAMESPACES = ("globals", "vars", "locals")
WRITERS = ("setattr", "delattr", "__setattr__", "__delattr__")
GUARDED = ("unittest", "importlib", "sys", "builtins")
CONTAINERS = ("dict", "list", "set", "bytearray", "object")
MODULE_HOOKS = ("__getattr__", "__dir__")
CLASS_HOOKS = ("__init_subclass__", "__set_name__", "__mro_entries__", "__class_getitem__")
DYNAMIC = "may rebind the module's names at run time"
COMPOUND = tuple(getattr(ast, name) for name in ("If", "Try", "TryStar", "For", "AsyncFor", "While", "With",
                                                 "AsyncWith", "Match") if hasattr(ast, name))
MATCH_CAPTURES = tuple(getattr(ast, name) for name in ("MatchAs", "MatchStar") if hasattr(ast, name))
MATCH_MAPPINGS = tuple(getattr(ast, name) for name in ("MatchMapping",) if hasattr(ast, name))


@dataclass(eq=False)
class Case:
    """A top-level class of a module: its definition and the module it is defined in; equal only to itself."""

    module: Module
    node: ast.ClassDef


@dataclass(eq=False)
class Module:
    """A parsed module: its dotted name, file, and the top-level names it binds, each a Case, a module
    (``("module", name)``) or a name imported from a module (``("from", module, name)``), and every value each name
    held, in statement order."""

    name: str
    path: Path
    tree: ast.Module
    names: dict[str, object] = field(default_factory=dict)
    held: dict[str, list[object]] = field(default_factory=dict)
    functions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = field(default_factory=dict)
    parents: dict[int, ast.AST] = field(default_factory=dict)


def where(module: Module, node: ast.AST) -> str:
    return f"{module.path}:{getattr(node, 'lineno', 0)}"


def dotted(node: ast.expr) -> list[str] | None:
    """`a.b.c` as ["a", "b", "c"]; None for any other expression."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return [node.id, *reversed(parts)]


class Loader:
    """The modules of one suite, parsed once each; `paths` are the directories its imports resolve against, first
    first."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.modules: dict[str, Module | None] = {}

    def module(self, name: str, path: Path | None = None) -> Module | None:
        """The module `name`, from `path` or from the first of `paths` that holds it; None when it is no file there."""
        if name in self.modules:
            return self.modules[name]
        if path is None:
            relative = Path(*name.split("."))
            found = [candidate for base in self.paths
                     for candidate in (base / relative.with_suffix(".py"), base / relative / "__init__.py")
                     if candidate.is_file()]
            path = found[0] if found else None
        if path is None:
            self.modules[name] = None
            return None
        try:
            tree = ast.parse(path.read_text(), str(path))
        except (SyntaxError, ValueError) as error:
            raise Unreadable(f"{path}: does not parse: {error}") from error
        module = Module(name, path, tree)
        self.modules[name] = module
        self.bind(module)
        return module

    def bind(self, module: Module) -> None:
        """The top-level names of `module`, in statement order. Unreadable on what defines tests at run time."""
        dynamic(module)
        for statement in module.tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == "load_tests":
                raise Unreadable(f"{where(module, statement)}: load_tests decides the module's tests at run time")
            for node in ast.walk(statement):
                if isinstance(node, ast.ClassDef) and node is not statement and not isinstance(
                        statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    raise Unreadable(f"{where(module, node)}: a class defined under a top-level "
                                     f"{type(statement).__name__.lower()} statement")
                if isinstance(node, ast.Call) and not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                             ast.ClassDef)):
                    name = dotted(node.func)
                    if name and (name[-1] in DYNAMIC_CALLS or (name == ["type"] and len(node.args) == 3)):
                        raise Unreadable(f"{where(module, node)}: a top-level {name[-1]} call may define tests")
            for name, node in walrus_targets(statement):
                self.rebind(module, name, None, node)
            if isinstance(statement, COMPOUND):
                for name, node in bound_names(statement):
                    if name == "load_tests":
                        raise Unreadable(f"{where(module, node)}: load_tests decides the module's tests at run time")
                    self.rebind(module, name, None, node)
            elif isinstance(statement, ast.ClassDef):
                self.rebind(module, statement.name, Case(module, statement), statement)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.rebind(module, statement.name, None, statement)
                module.functions.setdefault(statement.name, []).append(statement)
            elif type_alias(statement):
                self.rebind(module, statement.name.id, None, statement)
            elif isinstance(statement, ast.Import):
                for alias in statement.names:
                    if alias.asname:
                        self.rebind(module, alias.asname, ("module", alias.name), statement)
                    else:
                        top = alias.name.split(".")[0]
                        self.rebind(module, top, ("module", top), statement)
            elif isinstance(statement, ast.ImportFrom):
                source = self.absolute(module, statement)
                for alias in statement.names:
                    self.rebind(module, alias.asname or alias.name, ("from", source, alias.name), statement)
            elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                value = statement.value
                for target in targets:
                    for node in ast.walk(target):
                        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                            alias = self.resolve(module, value) if isinstance(target, ast.Name) and value else None
                            self.rebind(module, node.id, alias if isinstance(alias, Case) else None, statement)
            elif isinstance(statement, ast.Delete):
                for target in statement.targets:
                    for node in ast.walk(target):
                        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                            self.rebind(module, node.id, None, statement)
                            module.names.pop(node.id, None)

    def rebind(self, module: Module, name: str, value: object, statement: ast.stmt) -> None:
        """Binds `name`; Unreadable when it named a test case, since which class the loader then sees, if any,
        depends on the order of statements an import runs."""
        previous = module.names.get(name)
        if previous is not None and previous is not value and self.is_case(previous):
            raise Unreadable(f"{where(module, statement)}: rebinds or deletes {name}, a test case")
        module.names[name] = value
        module.held.setdefault(name, []).append(value)

    def absolute(self, module: Module, statement: ast.ImportFrom) -> str:
        if not statement.level:
            return statement.module or ""
        package = module.name.split(".")
        if module.path.name != "__init__.py":
            package = package[:-1]
        base = package[:len(package) - statement.level + 1]
        return ".".join([*base, *([statement.module] if statement.module else [])])

    def resolve(self, module: Module, node: ast.expr) -> object:
        """What the expression `node` names in `module`: a Case; TESTCASE for unittest's own test cases;
        ``("other", name)`` for a builtin or a name of a module that is neither of the suite nor beside it, which
        this check takes for no test case; None when it is not known."""
        parts = dotted(node)
        if parts is None:
            return None
        bound = module.names.get(parts[0])
        if bound is None:
            if parts[0] in module.names or not hasattr(builtins, parts[0]):
                return None
            return ("other", ".".join(parts))
        return self.through(bound, parts)

    def through(self, bound: object, parts: list[str]) -> object:
        """What the dotted name `parts` is, as `resolve` gives it, when its first name is bound to `bound`."""
        if bound is None:
            return None
        if isinstance(bound, Case):
            return bound if len(parts) == 1 else None
        if bound[0] == "module":
            if len(parts) == 1:
                return ("other", bound[1])
            return self.attribute(".".join([bound[1], *parts[1:-1]]), parts[-1])
        _, source, name = bound
        if len(parts) == 1:
            return self.attribute(source, name)
        return self.attribute(".".join([source, name, *parts[1:-1]]), parts[-1])

    def attribute(self, source: str, name: str) -> object:
        """What `name` of the module `source` is, as `resolve` gives it."""
        if (source, name) in TEST_CASES:
            return TESTCASE
        other = self.module(source)
        if other is None:
            return ("other", f"{source}.{name}")
        bound = other.names.get(name)
        if isinstance(bound, Case):
            return bound
        if bound is None:
            return ("other", f"{source}.{name}") if name not in other.names else None
        if bound[0] == "module":
            return ("other", bound[1])
        return self.attribute(bound[1], bound[2])

    def is_case(self, value: object) -> bool:
        """Whether `value`, a binding, is a test case. Unreadable when a base of a class cannot be resolved."""
        if not isinstance(value, Case):
            return False
        return TESTCASE in self.mro(value)

    def bases(self, case: Case) -> list[object]:
        found = []
        for node in case.node.bases:
            base = self.resolve(case.module, node)
            if base is None:
                raise Unreadable(f"{where(case.module, node)}: {case.node.name}'s base {ast.unparse(node)} is not "
                                 "a class this check can read")
            found.append(base)
        return found

    def mro(self, case: Case) -> list[object]:
        """The C3 method resolution order of `case`, each class as `resolve` gives it."""
        bases = self.bases(case)
        sequences = [self.mro(base) if isinstance(base, Case) else [base] for base in bases]
        sequences.append(bases)
        order: list[object] = [case]
        while any(sequences):
            sequences = [sequence for sequence in sequences if sequence]
            for sequence in sequences:
                head = sequence[0]
                if not any(head in other[1:] for other in sequences):
                    break
            else:
                raise Unreadable(f"{where(case.module, case.node)}: {case.node.name} has no consistent method "
                                 "resolution order")
            order.append(head)
            sequences = [sequence[1:] if sequence[0] == head else sequence for sequence in sequences]
        return order

    def check_writes(self) -> None:
        """Unreadable on a write that code an import may run makes through a receiver this check cannot clear, and
        on a hook that runs at import or loading without a reference this check follows (module docstring).
        Reads every module parsed so far and each one the references it follows lead to."""
        done: set[int] = set()
        pending: list[tuple[Module, ast.AST | None, list[ast.AST]]] = []
        seen: set[str] = set()
        through_self: list[tuple[Module, ast.AST]] = []
        passed: list[tuple[Module, ast.AST, str]] = []
        while True:
            for module in [module for module in list(self.modules.values()) if module and module.name not in seen]:
                seen.add(module.name)
                hooks(module)
                pending.append((module, None, list(module.tree.body)))
            if not pending:
                if through_self and passed:
                    owner, node, name = passed[0]
                    raise Unreadable(f"{where(owner, node)}: code an import may run passes {name}, a module this "
                                     "check reads, as a value, which a method may then write through")
                return
            module, function, body = pending.pop()
            parents = module.parents or {id(child): node for node in ast.walk(module.tree)
                                         for child in ast.iter_child_nodes(node)}
            module.parents = parents
            for node in executed(body):
                if function is not None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) \
                        or function is None and isinstance(node, ast.Lambda):
                    self.reach(module, node, done, pending)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    for found, code in self.ran(module, node, parents):
                        self.reach(found, code, done, pending)
                    if isinstance(parents.get(id(node)), ast.Attribute):
                        continue
                    for bound in module.held.get(node.id, []):
                        if isinstance(bound, tuple) and bound[0] in ("module", "from") and \
                                self.module(".".join(bound[1:])) is not None:
                            passed.append((module, node, ".".join(bound[1:])))
                elif isinstance(node, ast.Nonlocal):
                    raise Unreadable(f"{where(module, node)}: a nonlocal statement in code an import may run")
                receiver = written(node)
                if receiver is not None and own_attribute(function, receiver, node, parents):
                    through_self.append((module, node))
                elif receiver is not None and self.loading_entry(module, function, node, parents):
                    pass
                elif receiver is not None and not self.cleared(module, function, receiver):
                    raise Unreadable(f"{where(module, node)}: code an import may run writes through "
                                     f"{ast.unparse(receiver)}, which may reach a test case, a module this check "
                                     "reads or the loader")

    def reach(self, module: Module, code: ast.AST, done: set[int],
              pending: list[tuple[Module, ast.AST | None, list[ast.AST]]]) -> None:
        """Queues the body of the function, lambda or class method `code` of `module` once."""
        if id(code) in done:
            return
        done.add(id(code))
        pending.append((module, code, code.body if isinstance(code.body, list) else [code.body]))

    def ran(self, module: Module, name: ast.Name, parents: dict[int, ast.AST]) -> list[tuple[Module, ast.AST]]:
        """The functions of modules this check reads that the use of `name` in `module` may run: a function it
        names, called or passed on; each method of a class it names unless the use only reads an attribute of the
        class or names it as a base; and every function and method of a module this check reads that it names
        as a whole."""
        expression: ast.AST = name
        while isinstance(parent := parents.get(id(expression)), ast.Attribute) and parent.value is expression:
            expression = parent
        parent = parents.get(id(expression))
        called = isinstance(parent, ast.Call) and parent.func is expression
        based = isinstance(parent, ast.ClassDef) and expression in parent.bases
        parts = dotted(expression)
        found: list[tuple[Module, ast.AST]] = []
        if len(parts) == 1:
            found += [(module, function) for function in module.functions.get(parts[0], [])]
        for bound in module.held.get(parts[0], []):
            for owner, target, exact in self.named(bound, parts):
                if isinstance(target, Case):
                    if based or not exact and not called:
                        continue
                    found += [(case.module, method) for case in self.mro(target) if isinstance(case, Case)
                              for method in ast.walk(case.node)
                              if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))]
                else:
                    found.append((owner, target))
        return found

    def named(self, bound: object, parts: list[str]) -> list[tuple[Module, object, bool]]:
        """What the dotted name `parts` may name when its first name is bound to `bound`, each with whether
        `parts` ends at it: a class, each definition of a function, every function and class method of a module
        this check reads when `parts` names the module itself, and nothing for a value a statement made, which
        is made by code this check already reaches and names nothing that code does not."""
        if isinstance(bound, Case):
            return [(bound.module, bound, len(parts) == 1)]
        if not isinstance(bound, tuple) or bound[0] not in ("module", "from"):
            return []
        source, path = (bound[1], parts[1:]) if bound[0] == "module" else (bound[1], [bound[2], *parts[1:]])
        while True:
            other = self.module(source)
            if not path:
                return [(owner, code, True) for owner, code in everything(other)] if other is not None else []
            if other is None:
                if self.module(f"{source}.{path[0]}") is None:
                    return []
                source, path = f"{source}.{path[0]}", path[1:]
                continue
            name, rest = path[0], path[1:]
            if name in other.functions:
                return [(other, function, not rest) for function in other.functions[name]]
            value = other.names.get(name)
            if isinstance(value, Case):
                return [(other, value, not rest)]
            if isinstance(value, tuple) and value[0] == "module":
                source, path = value[1], rest
            elif isinstance(value, tuple) and value[0] == "from":
                source, path = value[1], [value[2], *rest]
            elif self.module(f"{source}.{name}") is not None:
                source, path = f"{source}.{name}", rest
            else:
                return []

    def cleared(self, module: Module, function: ast.AST | None, receiver: ast.expr) -> bool:
        """Whether a write through `receiver`, in `function` of `module` or at its top level, cannot reach a test
        case, a module this check reads or the loader: a plain name that is a local of `function` every binding
        of which makes a new value, or a name of `module` every binding of which is a class no test case derives
        from and that is no test case, or a module neither this check reads nor in GUARDED."""
        if not isinstance(receiver, ast.Name):
            return False
        name = receiver.id
        if function is not None and isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if name in parameters(function):
                return False
            bindings = local_bindings(function, name)
            if bindings:
                return all(fresh(module, value) for value in bindings)
        values = module.held.get(name, [])
        if not values or name in module.functions:
            return False
        for value in values:
            if isinstance(value, Case):
                if value in self.tested():
                    return False
            elif isinstance(value, tuple) and value[0] == "module":
                if value[1].split(".")[0] in GUARDED or self.module(value[1]) is not None:
                    return False
            else:
                return False
        return True

    def loading_entry(self, module: Module, function: ast.AST | None, node: ast.AST,
                      parents: dict[int, ast.AST]) -> bool:
        """Whether `node` is one of the two writes to ``sys`` that loading a tool by its path makes:
        ``sys.dont_write_bytecode = <constant>``, and ``sys.modules[<key>] = <module>`` or ``del
        sys.modules[<key>]`` where ``<module>`` is a local of `function` every binding of which is a
        ``module_from_spec`` call and ``<key>`` is no literal name of a module this check reads."""
        held = module.held.get("sys", [])
        if not held or any(value != ("module", "sys") for value in held):
            return False
        statement = parents.get(id(node))
        if isinstance(node, ast.Attribute) and dotted(node) == ["sys", "dont_write_bytecode"]:
            return isinstance(statement, ast.Assign) and statement.targets == [node] \
                and isinstance(statement.value, ast.Constant)
        if not isinstance(node, ast.Subscript) or dotted(node.value) != ["sys", "modules"]:
            return False
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and self.module(key.value) is not None:
            return False
        if isinstance(node.ctx, ast.Del):
            return True
        if not isinstance(statement, ast.Assign) or statement.targets != [node] \
                or not isinstance(statement.value, ast.Name) or function is None:
            return False
        bindings = local_bindings(function, statement.value.id)
        return bool(bindings) and all(isinstance(value, ast.Call) and (dotted(value.func) or [""])[-1] ==
                                      "module_from_spec" for value in bindings)

    def tested(self) -> set[Case]:
        """Every class in the method resolution order of a test case of a module parsed so far."""
        found: set[Case] = set()
        for module in [module for module in self.modules.values() if module]:
            for value in [value for values in module.held.values() for value in values]:
                if isinstance(value, Case) and self.is_case(value):
                    found |= {entry for entry in self.mro(value) if isinstance(entry, Case)}
        return found

    def tests(self, case: Case) -> dict[str, str]:
        """The tests of the test case `case`, ID -> tier."""
        order = [entry for entry in self.mro(case) if isinstance(entry, Case)]
        for entry in order:
            readable(entry)
        members: dict[str, ast.stmt] = {}
        for entry in reversed(order):
            for statement in entry.node.body:
                for name in defined(statement):
                    members[name] = statement
        names = sorted(name for name, statement in members.items() if name.startswith("test") and callable_member(
            statement))
        if not names and "runTest" in members:
            names = ["runTest"]
        class_tier = next((tier for entry in order if (tier := decorated_tier(entry.module, entry.node))), "merge")
        module = case.module.name
        found = {}
        for name in names:
            owner = next(entry for entry in order if any(name in defined(statement) for statement in entry.node.body))
            method = members[name]
            found[f"{module}.{case.node.name}.{name}"] = decorated_tier(owner.module, method) or class_tier
        return found


def dynamic(module: Module) -> None:
    """Unreadable on what may bind the module's names where no statement of its own shows it: a star import, a
    ``global`` statement, ``globals``, ``vars`` or ``locals``, and ``__name__`` other than in
    ``__name__ == "__main__"``, which reaches the module object."""
    guards = {id(node.left) for node in ast.walk(module.tree)
              if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "__name__"
              and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
              and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == "__main__"}
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            raise Unreadable(f"{where(module, node)}: a star import binds names only an import shows")
        if isinstance(node, ast.Global):
            raise Unreadable(f"{where(module, node)}: a global statement {DYNAMIC}")
        if isinstance(node, ast.Name) and (node.id in NAMESPACES or node.id == "__name__" and id(node) not in guards):
            raise Unreadable(f"{where(module, node)}: {node.id} {DYNAMIC}")


def executed(nodes: list[ast.AST]) -> Iterator[ast.AST]:
    """Each node that runs when `nodes` run: the decorators and defaults of a function or lambda but not its body,
    and the bases, keywords, decorators and body of a class."""
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack += [*getattr(node, "decorator_list", []), *node.args.defaults,
                      *[default for default in node.args.kw_defaults if default is not None]]
        else:
            stack += list(ast.iter_child_nodes(node))


def written(node: ast.AST) -> ast.expr | None:
    """The receiver `node` writes through: of an attribute or item assigned or deleted, or of a setattr,
    delattr, __setattr__ or __delattr__ call; None when `node` writes through none."""
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return node.value
    if isinstance(node, ast.Call) and (dotted(node.func) or [""])[-1] in WRITERS:
        return node.args[0] if node.args else node.func
    return None


def own_attribute(function: ast.AST | None, receiver: ast.expr, node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether `node` writes, through `receiver`, an attribute of the instance or class a method is called on: the
    first parameter of `function`, a method that is no static method and does not rebind it, and an attribute
    named by a literal that is no ``test*``, ``runTest``, tier attribute or dunder, none of which decides what the
    loader loads from a class or at what tier."""
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or not isinstance(receiver, ast.Name) \
            or not isinstance(parents.get(id(function)), ast.ClassDef):
        return False
    if any((dotted(decorator) or [""])[-1] == "staticmethod" for decorator in function.decorator_list):
        return False
    first = [*function.args.posonlyargs, *function.args.args][:1]
    if not first or first[0].arg != receiver.id or local_bindings(function, receiver.id):
        return False
    if isinstance(node, ast.Attribute):
        attribute = node.attr
    elif isinstance(node, ast.Call) and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
        attribute = node.args[1].value
    else:
        return False
    return isinstance(attribute, str) and not (attribute.startswith("test") or attribute == "runTest"
                                               or attribute == tiers.ATTRIBUTE
                                               or attribute.startswith("__") and attribute.endswith("__"))


def parameters(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    arguments = function.args
    return {argument.arg for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                          *[arguments.vararg, arguments.kwarg]] if argument is not None}


def local_bindings(function: ast.AST, name: str) -> list[ast.expr | None]:
    """The value of each binding of `name` in the body of `function`, outside nested functions and classes; None
    for a binding whose value is not one expression (a loop, ``with``, ``except``, import, ``del``, augmented
    assignment or a target unpacked from a value)."""
    found: list[ast.expr | None] = []
    stack = list(function.body) if isinstance(function.body, list) else [function.body]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found += [None] if node.name == name else []
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and any(
                isinstance(target, ast.Name) and target.id == name
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])):
            found.append(node.value)
            stack += [node.value]
            continue
        if isinstance(node, ast.NamedExpr) and node.target.id == name:
            found.append(node.value)
        elif isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            found.append(None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (alias.asname or alias.name.split(".")[0]) == name for alias in node.names):
            found.append(None)
        elif isinstance(node, ast.ExceptHandler) and node.name == name:
            found.append(None)
        stack += list(ast.iter_child_nodes(node))
    return found


def fresh(module: Module, value: ast.expr | None) -> bool:
    """Whether `value` makes a new container or constant, which no test case, module or loader is; a call of a
    builtin container that `module` does not rebind."""
    if isinstance(value, (ast.Dict, ast.List, ast.Set, ast.Tuple, ast.DictComp, ast.ListComp, ast.SetComp,
                          ast.Constant, ast.JoinedStr)):
        return True
    return isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in CONTAINERS \
        and value.func.id not in module.held and value.func.id not in module.functions


def everything(module: Module) -> list[tuple[Module, ast.AST]]:
    """Every function and class method of `module`."""
    return [(module, node) for node in ast.walk(module.tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def hooks(module: Module) -> None:
    """Unreadable on a function the loader or class creation runs without a reference: a module ``__getattr__``
    or ``__dir__``, and a class's ``__init_subclass__``, ``__set_name__``, ``__mro_entries__`` or
    ``__class_getitem__``."""
    for node in module.tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in MODULE_HOOKS:
            raise Unreadable(f"{where(module, node)}: a module {node.name} changes what the loader reads")
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name in CLASS_HOOKS:
                    raise Unreadable(f"{where(module, member)}: {node.name}.{member.name} runs when a class is "
                                     "made")


def walrus_targets(statement: ast.stmt) -> list[tuple[str, ast.AST]]:
    """(name, node) of each assignment expression in the top-level `statement`, function bodies included, so that it
    reads more module names than run time binds and never fewer."""
    return [(node.target.id, node) for node in ast.walk(statement)
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name)]


def bound_names(statement: ast.stmt) -> list[tuple[str, ast.AST]]:
    """(name, node) of each name the compound `statement` may bind or delete, read over every branch and nested
    body, function and class bodies included, so that it reads more names than run time binds and never fewer."""
    found = []
    for node in ast.walk(statement):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            found.append((node.id, node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.name, node))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found += [(alias.asname or alias.name.split(".")[0], node) for alias in node.names]
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.append((node.name, node))
        elif isinstance(node, MATCH_CAPTURES) and getattr(node, "name", None):
            found.append((node.name, node))
        elif isinstance(node, MATCH_MAPPINGS) and node.rest:
            found.append((node.rest, node))
        elif type_alias(node):
            found.append((node.name.id, node))
    return found


def type_alias(node: ast.AST) -> bool:
    return type(node).__name__ == "TypeAlias"


def defined(statement: ast.stmt) -> list[str]:
    """The class attribute names `statement`, a statement of a class body, binds."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [statement.name]
    targets = statement.targets if isinstance(statement, ast.Assign) else \
        [statement.target] if isinstance(statement, (ast.AnnAssign, ast.AugAssign)) else []
    return [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)]


def callable_member(statement: ast.stmt) -> bool:
    """Whether the class attribute `statement` binds is callable on the class: a function that is no property."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return not any((dotted(node) or [""])[-1] in ("property", "cached_property") for node in
                       statement.decorator_list)
    return False


def readable(case: Case) -> None:
    """Unreadable when `case`'s tests depend on what only running its class body or its decorators shows."""
    node, module = case.node, case.module
    if node.keywords:
        raise Unreadable(f"{where(module, node)}: {node.name} passes class keywords such as a metaclass")
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if not CLASS_DECORATORS.fullmatch(".".join(dotted(target) or ["?"])):
            raise Unreadable(f"{where(module, decorator)}: {node.name}'s decorator {ast.unparse(target)} may add "
                             "tests")
    for statement in node.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        if isinstance(statement, ast.ClassDef) and statement.name.startswith("test"):
            raise Unreadable(f"{where(module, statement)}: the class {statement.name} is a callable test attribute")
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tested = [name for name in defined(statement) if name.startswith("test")]
            value = getattr(statement, "value", None)
            if tested and not (isinstance(value, ast.Constant) and value.value is None
                               and not isinstance(statement, ast.AugAssign)):
                raise Unreadable(f"{where(module, statement)}: {tested[0]} is assigned a value that may be a test")
            continue
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
            raise Unreadable(f"{where(module, statement)}: {node.name}'s body runs a "
                             f"{type(statement).__name__.lower()} statement, which may define tests")


def decorated_tier(module: Module, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str | None:
    """The tier of `node`'s ``tier`` decorator, None without one; Unreadable when it has more than one or its
    argument is no literal tier."""
    declared = [decorator for decorator in node.decorator_list
                if isinstance(decorator, ast.Call) and (dotted(decorator.func) or [""])[-1] == "tier"]
    if len(declared) > 1:
        raise Unreadable(f"{where(module, declared[1])}: more than one tier decorator on {node.name}")
    for decorator in declared:
        arguments = decorator.args
        if len(arguments) != 1 or not isinstance(arguments[0], ast.Constant) or arguments[0].value not in tiers.TIERS:
            raise Unreadable(f"{where(module, decorator)}: a tier decorator whose argument is no literal tier of "
                             f"{', '.join(tiers.TIERS)}")
        for keyword in decorator.keywords:
            reason = keyword.value
            if (keyword.arg != "budget_exempt" or arguments[0].value != "merge" or not isinstance(reason, ast.Constant)
                    or not isinstance(reason.value, str) or not reason.value.strip()):
                raise Unreadable(f"{where(module, decorator)}: a tier decorator's only keyword is budget_exempt, "
                                 "a literal reason on a merge-tier test")
        return arguments[0].value
    return None


def discovered(start: Path, top: Path, pattern: str) -> list[tuple[str, Path]]:
    """(module name, file) of each module and package ``unittest`` discovery loads under `start`, named from
    `top`."""
    found = []
    for path in sorted(start.iterdir()):
        if path.is_file() and MODULE_NAME.fullmatch(path.name) and fnmatch.fnmatchcase(path.name, pattern):
            found.append((".".join(path.relative_to(top).with_suffix("").parts), path))
        elif path.is_dir() and (path / "__init__.py").is_file():
            found.append((".".join(path.relative_to(top).parts), path / "__init__.py"))
            found += discovered(path, top, pattern)
    return found


def suite_modules(root: Path, suite: Suite) -> tuple[list[tuple[str, Path]], list[Path]]:
    """The modules `suite`'s ``python -m unittest`` arguments load, and the directories their imports resolve
    against. Unreadable on arguments other than discovery, ``.py`` paths or dotted test names, or missing sources."""
    argv = list(suite.argv)
    if argv[:1] != ["discover"]:
        modules = []
        for argument in argv:
            if argument.endswith(".py") and (root / argument).is_file():
                modules.append((".".join(Path(argument).with_suffix("").parts), root / argument))
                continue
            parts = argument.split(".")
            for end in range(len(parts), 0, -1):
                path = root.joinpath(*parts[:end]).with_suffix(".py")
                if path.is_file():
                    modules.append((".".join(parts[:end]), path))
                    break
            else:
                raise Unreadable(f"{suite.name}: no source module for {argument!r}")
        if not modules:
            raise Unreadable(f"{suite.name}: no unittest arguments")
        return list(dict.fromkeys(modules)), [root]
    options = dict(zip(argv[1::2], argv[2::2]))
    if len(argv) % 2 == 0 or set(options) - {"-s", "-t", "-p"}:
        raise Unreadable(f"{suite.name}: reads only discover -s START [-t TOP] [-p PATTERN], not {' '.join(argv)!r}")
    start = root / options.get("-s", ".")
    top = root / options.get("-t", options.get("-s", "."))
    if not start.is_dir():
        raise Unreadable(f"{suite.name}: no directory {start}")
    return discovered(start, top, options.get("-p", "test*.py")), [top, root]


def unittest_tests(root: Path, suite: Suite) -> dict[str, str]:
    """The tests ``python -m unittest`` loads for the unittest suite `suite` in the checkout `root`, test ID ->
    tier, read from the sources (module docstring)."""
    modules, paths = suite_modules(root, suite)
    loader = Loader(paths)
    found: dict[str, str] = {}
    for name, path in modules:
        module = loader.module(name, path)
        for bound in list(module.names.values()):
            if isinstance(bound, Case) or (isinstance(bound, tuple) and bound[0] == "from"):
                case = bound if isinstance(bound, Case) else loader.attribute(bound[1], bound[2])
                if isinstance(case, Case) and loader.is_case(case):
                    found |= loader.tests(case)
    loader.check_writes()
    if suite.argv[:1] != ("discover",) and not all(argument.endswith(".py") for argument in suite.argv):
        selected = {}
        for argument in suite.argv:
            prefix = ".".join(Path(argument).with_suffix("").parts) if argument.endswith(".py") else argument
            matches = {name: tier for name, tier in found.items() if name == prefix or name.startswith(prefix + ".")}
            if not matches or set(matches) & set(selected):
                raise Unreadable(f"{suite.name}: missing or repeated unittest selection {argument!r}")
            selected.update(matches)
        found = selected
    if not found:
        raise Unreadable(f"{suite.name}: its sources define no test")
    if set(suite.required) - set(found):
        raise Unreadable(f"{suite.name}: its sources lack required tests {suite.required}")
    return found
