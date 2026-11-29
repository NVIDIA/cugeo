# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command forms the SDK test tree's tests may take, and the libraries they may load.

``tools/test_membership.py preflight`` applies ``tree_problems`` to the ``ctest --show-only=json-v1`` listing of
the gate's ``ctest-cugeo-geometry-cuda`` tree, before any suite runs: each test's registered command must be a form
``command_artifacts`` recognizes, and every library it names an approved injector or the SDK library. It reads the
listing and the tree's ``CMakeCache.txt``, never a binary.

A ``cmake -E env`` or ``cmake -P`` wrapper must run the ``CMAKE_COMMAND`` of the tree's ``CMakeCache.txt``
(``tree_cmake``), and the controller of a ``ctest_environment`` test is its ``CMAKE_CTEST_COMMAND``
(``tree_ctest``); neither is the program of that name on PATH. A skip stub, a test the tree registers as
``/bin/sh -c 'echo "SKIP <reason>" && exit 77'`` because its toolchain or host cannot run it, is a recognized
form.
"""

from pathlib import Path
import re

from membership import ctest as membership_ctest


# The only libraries a test may preload, by path relative to the build tree.
INJECTORS = frozenset((
    'libcugeo_geometry_cuda_fence_faults.so', 'libcugeo_geometry_cuda_allocation_faults.so',
    'libcugeo_geometry_cuda_preparation_faults.so', 'libcugeo_geometry_cuda_runtime_faults.so',
    'libcugeo_geometry_cuda_host_allocator_preload.so', 'libcugeo_geometry_cuda_late_h2d_copies.so',
    'libcugeo_geometry_cuda_stream_wait_faults.so',
))
# The measured SDK library's build copy, which a test may name as an input file but never preload.
MEASURED_LIBRARY = re.compile(r'libcugeo_geometry_cuda\.so(?:\.\d+)*')
SHARED_LIBRARY = re.compile(r'[^/]+\.so(?:\.\d+)*')
ASSIGNMENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*=')
# A preload declaration: the loader's variable, or the -D variable a CMake script hands to it.
PRELOAD = re.compile(r'(?:-D)?(?:LD_)?PRELOAD=')
# The registration of a test the configured toolchain cannot run: IoTargets.cmake and ComputeSanitizer.cmake
# write it with SKIP_RETURN_CODE 77. The reason is literal text: no character the shell expands or interprets
# inside double quotes ($, `, \, ") and no other shell metacharacter.
SKIP_STUB = re.compile(r'echo "SKIP [A-Za-z0-9 _.,:/=+@%-]+" && exit 77')
ROOT = Path(__file__).resolve().parents[2]
REPLAY_STUDY = ROOT / 'backends/cuda/benchmarks/coverage-study'
CI_STEP_METADATA_FILES = tuple(ROOT.parent / 'tools' / name for name in
                               ('ci_image_run.py', 'ci_image.py', 'ci_image_build.py', 'ci_image_registry.py'))
SANITIZER_RUNNER = membership_ctest.SANITIZER_RUNNER
SANITIZER_OPTIONS = {'--tool': r'memcheck|racecheck|initcheck|synccheck',
                     '--error-exitcode': r'[1-9]|[1-9]\d|1\d\d|2[0-4]\d|25[0-5]', '--leak-check': r'full'}


def sanitizer_wrapper(command):
    """The checker argument of a registered ``/bin/sh <runner> [<waiver> --] <checker>`` command, else None.
    Raises ValueError on a malformed waiver (``membership.ctest.sanitizer_waiver``)."""
    waiver = membership_ctest.sanitizer_waiver(command)
    if waiver:
        return waiver[1][0] if waiver[1] else None
    return command[2] if len(command) > 2 and command[0] == '/bin/sh' \
        and Path(command[1]).name == SANITIZER_RUNNER else None


def selected_checker_paths(tests):
    """Checker paths in selected CTest commands, including ``--sanitizer=`` script arguments."""
    paths = set()
    for test in tests:
        command = test['command']
        if checker := sanitizer_wrapper(command):
            paths.add(checker)
        paths.update(part.partition('=')[2] for part in command if part.startswith('--sanitizer=')
                     and part.partition('=')[2])
    return paths


def preloads(tokens):
    """The elements of each preload declaration (``LD_PRELOAD=``, ``PRELOAD=``, ``-DLD_PRELOAD=`` or
    ``-DPRELOAD=``) among `tokens`, a ctest entry's command and ``ENVIRONMENT`` elements, each value split on
    ``:`` and spaces as the loader splits ``LD_PRELOAD``, in order; empty elements dropped."""
    return [element for token in tokens if (match := PRELOAD.match(token))
            for element in re.split(r'[: ]', token[match.end():]) if element]


def loaded_libraries(test, build):
    """``(preloaded, named)``: the build-relative paths of every preloaded library (``preloads``), and of every
    other shared library the test's command, the value of a ``NAME=value`` or ``-DNAME=value`` token, or an
    ``ENVIRONMENT`` value names, each also split on ``:``. Raises ValueError on a preload element or a named
    shared library that is not an absolute path under `build`."""
    name = test['name']
    properties = {p['name']: p['value'] for p in test.get('properties', ())}
    assignments = [*test['command'], *properties.get('ENVIRONMENT', ())]
    preloaded = set()
    for element in preloads(assignments):
        if not Path(element).is_absolute() or not Path(element).is_relative_to(build):
            raise ValueError('native test preloads a library outside the measured build: ' + name + ': ' + element)
        preloaded.add(Path(element).relative_to(build).as_posix())
    found = set()
    values = list(test['command']) + [token.split('=', 1)[-1] for token in assignments]
    for part in {part for value in values for part in (value, *value.split(':')) if part}:
        path = Path(part)
        if not path.is_absolute() or not SHARED_LIBRARY.fullmatch(path.name):
            continue
        if not path.is_relative_to(build):
            raise ValueError('native test loads a library outside the measured build: ' + name + ': ' + part)
        found.add(path.relative_to(build).as_posix())
    return preloaded, found - preloaded


def client_in(argv, build):
    if not argv or not Path(argv[0]).is_absolute() or not Path(argv[0]).resolve().is_relative_to(build):
        raise ValueError('native test client is outside the measured build')
    return argv


def sanitizer_client(command, name):
    """The client argv after ``<dir>/compute-sanitizer``: `command` past ``--tool``, ``--error-exitcode`` and
    ``--leak-check`` pairs with the values the tree registers (``SANITIZER_OPTIONS``), each option at most once and
    ``--error-exitcode`` exactly once with a status in 1..255, so a detected error fails the test. Raises
    ValueError on any other option, such as ``--injection-path`` or ``--suppressions``, a repeated option, or a
    missing ``--error-exitcode``."""
    index, seen = 1, set()
    while index < len(command) and command[index].startswith('-'):
        option = command[index]
        if option not in SANITIZER_OPTIONS or option in seen or index + 1 >= len(command) \
                or not re.fullmatch(SANITIZER_OPTIONS[option], command[index + 1]):
            raise ValueError('unrecognized native sanitizer option: ' + name + ': ' + option)
        seen.add(option)
        index += 2
    if '--error-exitcode' not in seen:
        raise ValueError('native sanitizer test has no nonzero --error-exitcode: ' + name)
    return command[index:]


def skip_stub(test):
    """Whether the discovered `test` has the skip stub's command, ``/bin/sh -c 'echo "SKIP <reason>" && exit 77'``
    with ``SKIP_STUB`` reason text; ``command_artifacts`` also requires its ``SKIP_RETURN_CODE`` 77 and no injector."""
    command = test['command']
    return command[:2] == ['/bin/sh', '-c'] and len(command) > 2 and SKIP_STUB.fullmatch(command[2]) is not None


def tree_program(build, entry):
    """The absolute path that cache entry `entry` names in the ``CMakeCache.txt`` of the SDK tree `build`. Raises
    ValueError naming `entry` when the cache is missing or unreadable, or records no absolute path for it."""
    cache = Path(build) / 'CMakeCache.txt'
    try:
        value = membership_ctest.cmake_cache(cache).get(entry, '')
    except OSError as error:
        raise ValueError(f'native tree CMakeCache.txt is unreadable, so its {entry} is unknown: {cache}: {error}') from error
    if not Path(value).is_absolute():
        raise ValueError(f'native tree CMakeCache.txt records no absolute {entry}: {cache}')
    return value


def tree_cmake(build):
    """The ``CMAKE_COMMAND`` of the SDK tree `build` (``tree_program``): the cmake that configured it and the one
    its ``cmake -E env`` and ``cmake -P`` tests run. Raises ValueError naming ``CMAKE_COMMAND``."""
    return tree_program(build, 'CMAKE_COMMAND')


def tree_ctest(build):
    """The ``CMAKE_CTEST_COMMAND`` of the SDK tree `build` (``tree_program``): the ctest that runs its tests and
    controls a ``ctest_environment`` test. Raises ValueError naming ``CMAKE_CTEST_COMMAND``."""
    return tree_program(build, 'CMAKE_CTEST_COMMAND')


def replay_protocol(test, build):
    """The configured uv/Python protocol or context diagnostic and complete checkout input files.

    Only the canonical stdlib-only wrappers and their fixed fixture domains are admitted. Both executables come
    from the tree's cache; uv selects and runs that same Python without project or user configuration.
    The namespace diagnostic takes only the build directory for its receipt and runs no SDK executable.
    """
    command = test['command']
    refused = 'unrecognized native replay protocol: ' + test['name']
    uv = Path(tree_program(build, 'CUGEO_GEOMETRY_CUDA_TEST_UV')).resolve()
    python = Path(tree_program(build, 'CUGEO_GEOMETRY_CUDA_TEST_PYTHON')).resolve()
    if len(command) not in (9, 10) or command[1:5] != ['run', '--no-project', '--no-config', '--python']:
        raise ValueError(refused)
    script = Path(command[7]).resolve()
    if script == REPLAY_STUDY / 'relate_namespace.py':
        expected = {0: uv, 5: python, 6: python, 7: script, 8: build}
        files = [uv, python, script, REPLAY_STUDY / 'relate_concurrency.py', ROOT / 'tools/gpu_run', *CI_STEP_METADATA_FILES]
        if len(command) != 9 or any(not Path(command[i]).is_absolute() or Path(command[i]).resolve() != path
                                    for i, path in expected.items()) or any(not path.is_file() for path in files):
            raise ValueError(refused)
        return [], files, dict(method='uv_python_protocol', wrapper=str(uv), injector=None)
    if len(command) != 10:
        raise ValueError(refused)
    protocols = {
        REPLAY_STUDY / 'replay_checks.py': ('replay-fixture', ('rows.tsv', 'pairs.tsv', 'oracle.tsv')),
        REPLAY_STUDY / 'relate_checks.py': ('relate-fixture', ('rows.tsv', 'pairs.tsv', 'intersects.tsv', 'within.tsv', 'contains.tsv', 'covers.tsv',
             'coveredby.tsv', 'touches.tsv', 'manifest.json', 'capture.sql', 'numeric-pairs.tsv',
             'numeric-intersects.tsv', 'numeric-within.tsv', 'numeric-contains.tsv', 'numeric-covers.tsv',
             'numeric-coveredby.tsv', 'numeric-touches.tsv', 'null-pairs.tsv', 'null-intersects.tsv',
             'null-within.tsv', 'null-contains.tsv', 'null-covers.tsv', 'null-coveredby.tsv', 'null-touches.tsv')),
        REPLAY_STUDY / 'point_checks.py': ('point-fixture', ('rows.tsv', 'oracle.tsv', 'locations.tsv',
                                                         'manifest.json', 'capture.sql')),
    }
    protocols[REPLAY_STUDY / 'relate_concurrency.py'] = protocols[REPLAY_STUDY / 'relate_checks.py']
    if script not in protocols:
        raise ValueError(refused)
    directory, names = protocols[script]
    fixture = REPLAY_STUDY / directory
    expected = {0: uv, 5: python, 6: python, 7: script,
                8: build / 'cugeo_geometry_cuda_preparation_coverage_study', 9: fixture}
    if any(not Path(command[i]).is_absolute() or Path(command[i]).resolve() != path
           for i, path in expected.items()):
        raise ValueError(refused)
    files = [uv, python, script, *(fixture / name for name in names)]
    if script == REPLAY_STUDY / 'relate_concurrency.py':
        files += [REPLAY_STUDY / 'relate_checks.py', ROOT / 'tools/gpu_run', *CI_STEP_METADATA_FILES]
    if any(not path.is_file() for path in files):
        raise ValueError('native replay protocol dependency is missing: ' + test['name'])
    return [command[8]], files, dict(method='uv_python_protocol', wrapper=str(uv), injector=None)


def command_artifacts(test, build, *, cmake, ctest):
    """Recognize one discovered test's command form and the files it runs and loads.

    Returns ``(command, extra, wrapper)``. ``command`` is the argv of the executable under `build` the test runs
    (its client) with its arguments, or ``[]`` for a CMake script that runs none, a context diagnostic or a skip stub. ``extra``
    lists the other files the run reads: the wrapper program, a CMake script, the injector. ``wrapper`` is None
    for a client ctest runs directly without an injector, else ``dict(method, wrapper, injector)``:

    - ``ctest_environment``: the client runs directly and ``ENVIRONMENT`` preloads the injector; the wrapper is ctest;
    - ``cmake_env``: ``cmake -E env [NAME=value]... <client> [arguments]``;
    - ``cmake_script``: ``cmake [-DNAME=value]... -P <script> [-- <client> [arguments]]``;
    - ``compute_sanitizer``: ``/bin/sh <dir>/run_compute_sanitizer.sh [<waiver> --] <dir>/compute-sanitizer
      [option value]... <client> [arguments]`` with the options ``sanitizer_client`` admits and no
      ``SKIP_REGULAR_EXPRESSION``, and ``SKIP_RETURN_CODE`` 77 exactly when it has an external-defect waiver
      (``membership.ctest.sanitizer_waiver``); a
      compute-sanitizer outside that script is refused;
    - ``uv_python_protocol``: the fixed ``replay_protocol`` command, with configured uv/Python, canonical
      wrapper, exact native client and fixture paths, or the context diagnostic's exact build directory;
    - ``skip_stub``: ``/bin/sh -c 'echo "SKIP <reason>" && exit 77' [ignored]...`` with ``SKIP_RETURN_CODE`` 77,
      a test the configured toolchain cannot run; it loads nothing.

    ``injector`` is the absolute path of the one ``INJECTORS`` library the entry names (``loaded_libraries``), or
    None. `cmake` and `ctest` are the tree's ``CMAKE_COMMAND`` and ``CMAKE_CTEST_COMMAND`` (``tree_cmake``,
    ``tree_ctest``), each None for a tree that names none. A ``cmake`` wrapper must run `cmake` itself, never another
    cmake. A command shaped like one (``<program> -E env`` or ``<program> ... -P``) is refused with a message that
    names ``CMAKE_COMMAND`` when `cmake` is None, and a ``ctest_environment`` test with one that names
    ``CMAKE_CTEST_COMMAND`` when `ctest` is None. Raises ValueError on any other
    form, a client outside `build`, ``LD_LIBRARY_PATH`` in an assignment or ``ENVIRONMENT``, an
    ``ENVIRONMENT_MODIFICATION`` property, a preload that is not an ``INJECTORS`` library under `build` (the measured
    SDK library included), a named library under `build` that is neither an injector nor the measured SDK library,
    or a second injector."""
    name, command = test['name'], test['command']
    properties = {p['name']: p['value'] for p in test.get('properties', ())}
    environment = properties.get('ENVIRONMENT', [])
    if properties.get('ENVIRONMENT_MODIFICATION'):
        raise ValueError('native test modifies its environment: ' + name)
    if any(entry.startswith('LD_LIBRARY_PATH') for entry in [*environment, *command]):
        raise ValueError('test overrides installed-library selection: ' + name)
    preloaded, named = loaded_libraries(test, build)
    injectors = []
    for library in sorted(preloaded | named):
        if library in INJECTORS:
            injectors.append(library)
        elif library in preloaded or not MEASURED_LIBRARY.fullmatch(library):
            raise ValueError('native test loads an unapproved library: ' + name + ': ' + library)
    if len(injectors) > 1:
        raise ValueError('native test loads more than one injector: ' + name)
    injector = (build / injectors[0]).resolve() if injectors else None
    if injector is not None and not injector.is_relative_to(build):
        raise ValueError('native injector escapes the measured build')
    if skip_stub(test):
        if str(properties.get('SKIP_RETURN_CODE')) != '77' or injector is not None:
            raise ValueError('unrecognized native test command wrapper: ' + name)
        return [], [], dict(method='skip_stub', wrapper='/bin/sh', injector=None)
    if checker := sanitizer_wrapper(command):
        runner, sanitizer = Path(command[1]).resolve(), Path(checker).resolve()
        if not (runner.is_file() and sanitizer.name == 'compute-sanitizer' and sanitizer.is_file()):
            raise ValueError('unrecognized native test command wrapper: ' + name)
        waiver = membership_ctest.sanitizer_waiver(command)
        skip = properties.get('SKIP_RETURN_CODE')
        if 'SKIP_REGULAR_EXPRESSION' in properties or (str(skip) != '77' if waiver else skip is not None):
            raise ValueError('native sanitizer test can report a skip other than its waiver: ' + name)
        client = client_in(sanitizer_client(waiver[1] if waiver else command[2:], name), build)
        return client, [sanitizer, runner, *([injector] if injector else [])], dict(
            method='compute_sanitizer', wrapper=str(sanitizer), injector=str(injector) if injector else None)
    executable = Path(command[0]).resolve()
    cmake = None if cmake is None else Path(cmake).resolve()
    ctest = None if ctest is None else Path(ctest).resolve()
    extra = [injector] if injector else []
    cache = build / 'CMakeCache.txt'
    configured_uv = membership_ctest.cmake_cache(cache).get('CUGEO_GEOMETRY_CUDA_TEST_UV', '') if cache.is_file() else ''
    if command[1:3] == ['run', '--no-project'] or (configured_uv and executable == Path(configured_uv).resolve()):
        if injector is not None or environment or 'SKIP_RETURN_CODE' in properties or 'SKIP_REGULAR_EXPRESSION' in properties:
            raise ValueError('native replay protocol overrides its environment or outcome: ' + name)
        return replay_protocol(test, build)
    if executable.is_relative_to(build):
        if injector is None:
            return command, [], None
        if ctest is None:
            raise ValueError('native test is a ctest_environment test but the tree names no CMAKE_CTEST_COMMAND: ' + name)
        if not preloads(environment):
            raise ValueError('native environment injection lacks its preload: ' + name)
        return command, [ctest, *extra], dict(method='ctest_environment', wrapper=str(ctest), injector=str(injector))
    if cmake is None and (command[1:3] == ['-E', 'env'] or '-P' in command):
        raise ValueError('native test runs a cmake wrapper but the tree names no CMAKE_COMMAND: ' + name)
    if executable == cmake and command[1:3] == ['-E', 'env']:
        index = 3
        while index < len(command) and ASSIGNMENT.match(command[index]):
            index += 1
        client, method, files = client_in(command[index:], build), 'cmake_env', []
    elif executable == cmake and '-P' in command:
        index = command.index('-P')
        if index + 1 >= len(command) or not all(token.startswith('-D') and ASSIGNMENT.match(token[2:])
                                                for token in command[1:index]):
            raise ValueError('unrecognized native test command wrapper: ' + name)
        rest = command[index + 2:]
        if rest and rest[0] != '--':
            raise ValueError('unrecognized native test command wrapper: ' + name)
        client, method, files = client_in(rest[1:], build) if rest else [], 'cmake_script', [Path(command[index + 1])]
    else:
        raise ValueError('unrecognized native test command wrapper: ' + name)
    return client, [executable, *files, *extra], dict(
        method=method, wrapper=str(executable), injector=str(injector) if injector else None)


def tree_problems(discovery, build, *, cmake, ctest):
    """The refusals ``discovery_tests`` and ``command_artifacts`` (with the tree's `cmake` and `ctest`, from
    ``tree_cmake`` and ``tree_ctest``) give for the ``ctest --show-only=json-v1`` document `discovery` of the tree
    `build`: one string per refused test, in discovery order, or the one refusal of the whole listing. Reads no
    binary."""
    try:
        tests = discovery_tests(discovery)
    except ValueError as error:  # fail-open-ok: returned as the tree's problem
        return [str(error)]
    problems = []
    for test in tests:
        try:
            command_artifacts(test, Path(build).resolve(), cmake=cmake, ctest=ctest)
        except ValueError as error:  # fail-open-ok: returned as the tree's problem
            problems.append(str(error))
    return problems


def discovery_tests(value):
    """The tests of the ``ctest --show-only=json-v1`` document `value`. Raises ValueError on another protocol, an
    invalid or duplicate name, a test without a command, a disabled test, a test that turns a failed process
    into a pass, a per-test override of library selection, and an empty listing: ctest succeeds on each."""
    if value.get('kind') != 'ctestInfo' or value.get('version', {}).get('major') != 1:
        raise ValueError('unsupported CTest discovery protocol')
    tests = value.get('tests', [])
    names = []
    for test in tests:
        name = test.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.+-]+', name):
            raise ValueError('invalid native test name')
        names.append(name)
        command = test.get('command')
        if not isinstance(command, list) or not command or any(not isinstance(v, str) for v in command):
            raise ValueError('native test has no executable command: ' + name)
        properties = {p['name']: p['value'] for p in test.get('properties', [])}
        if properties.get('DISABLED'):
            raise ValueError('disabled native test: ' + name)
        if properties.get('WILL_FAIL') or properties.get('PASS_REGULAR_EXPRESSION'):
            raise ValueError('native test reinterprets a failed process as success: ' + name)
        # A per-test override could change which library a test loads; command_artifacts admits an
        # ENVIRONMENT preload only of an approved injector.
        for key in ('ENVIRONMENT', 'ENVIRONMENT_MODIFICATION'):
            entries = properties.get(key, [])
            if not isinstance(entries, list) or any(not isinstance(v, str) for v in entries):
                raise ValueError('unsupported per-test environment declaration')
            if any(v.startswith('LD_LIBRARY_PATH') or key != 'ENVIRONMENT' and v.startswith('LD_') for v in entries):
                raise ValueError('test overrides installed-library selection: ' + name)
    if not tests:
        raise ValueError('empty native discovery')
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError('duplicate native tests: ' + ', '.join(repeated))
    return tests
