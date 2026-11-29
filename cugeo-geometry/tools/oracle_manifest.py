#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one model of a stored reference fixture: its stored output is the authority.

Kind: shared helper of the fixture generators' `check` modes, and through `verify` the offline check of
every stored oracle. A stored oracle's outputs were produced outside this repository by the pinned
reference (tests/fixtures/reference-environment.json) and are committed beside the SQL and inputs that
produced them. Its manifest records what this module owns:

  `reference`  the machine-independent identity of the reference that ran (`IDENTITY`): the
               observed versions that `check_pin` compares with the pin, `pin_image`,
               the image the pin names, `build`, the image that ran (the pinned digest, or the
               recorded tag of the aarch64 build), and `initdb`, the cluster's
               locale and encoding settings;
  `sha256`     the sha256 of every stored file of the fixture by its name relative to the
               fixture directory: its SQL, its inputs and its outputs; absent for a fixture whose
               manifest holds its answers and that stores no other file;
  `input_sha256`  only for a fixture that reads inputs stored outside its directory: the sha256 of
               each, by its name relative to cugeo-geometry/;
  `capture_sha256`  only for a generator that builds the SQL that produced the answers: the sha256
               of its capture SQL as the generator's pure renderer writes it (see below).

No digest covers the other fields: `check` compares the fields a generator passes as `fields`
with its output (`rendered files`); the rest are protected by review.

Native PostGIS captures use `reference.kind = native` with server_version,
postgis (release and revision), geos, proj, build, initdb, and artifacts. The
artifacts map portable filenames to SHA-256 digests of native packages and
runtime libraries. Native identities have no image fields or data-directory
paths.

A generator's capture SQL is the SQL text that produced the stored answers, in send order: the
loads, the answer queries, the column descriptions and the queries whose errors are stored. It
leaves out what stores nothing: the identity, pin and database attestation queries, cleanup,
readbacks that only verify a load, and a shared helper's session settings. Where an earlier answer
decides what was sent next (a radius, a member list, a branch on an error), the renderer reads that
answer from the stored file `sha256` checks, so `check` renders the same text offline.

Nothing records the tooling that writes a fixture. A change to a generator or a shared helper that
leaves every stored file and the capture SQL the same needs no new capture; a change to a case's SQL
or inputs, or to the pin, fails `check` until the answers are captured again outside the repository
and committed with their manifest.

The manifest records `build`, which must be the pinned digest or `RECORDED_BUILD`, the tag of the
aarch64 image that earlier captures recorded. An external capture-environment.json input must match
`EXTERNAL_ENVIRONMENT`, the independently approved image and execution environment; its own digest
alone establishes only file integrity. Without that input, the data directory must be at or below the
pin's `data_mount` and initdb must equal `INITDB_ARGS`. With that input, the build, data directory and
initdb command must match the approved environment exactly. Both cases check the pin's versions and
image. A capture that differs from a compared pin field or names an unrecognized build fails.

`check` is every fixture's offline check. It reads files only and needs no reference, CUDA or
product parser. It raises StoredOracleError, a ValueError whose message begins with the refused
part:
  `reference identity`  the identity is absent or malformed, differs from the pin as
                        `check_pin` compares the versions, names another pin image, names a
                        build that is neither the pinned digest nor `RECORDED_BUILD`, or
                        differs from the standard cluster settings or the exact approved external
                        environment (build, data directory and initdb command included);
  `stored files`        no file is recorded, a recorded name is not a relative POSIX path, the
                        stored files or outside inputs differ from the recorded names, the
                        fixture directory holds a file nobody recorded, or a file's sha256
                        differs from its record;
  `rendered files`      a file the generator renders without the reference (its SQL or inputs) is
                        not recorded or differs from the stored file, a stored table differs in
                        value from the generator's (`check_table`), the capture SQL differs from
                        its record or only one of them exists, or the manifest's other fields
                        differ from the generator's.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'manifest.json'
README = 'README.md'
STORED_ONLY = 'not in the repository: '
PIN = json.loads((ROOT / 'tests/fixtures/reference-environment.json').read_text())
INITDB_ARGS = '--locale=C --encoding=UTF8'


def _release(observed, recorded):
    return observed.split(' ')[0] == recorded


def _equal(observed, recorded):
    return observed == recorded


def _libraries(observed, recorded):
    def libraries(text):
        return re.sub(r'(?: [A-Z_]+)+$', '', text)
    return libraries(observed) == libraries(recorded)


def _under(observed, recorded):
    return observed == recorded or observed.startswith(recorded.rstrip('/') + '/')


# Every pin field a capture's server exposes: pin field -> (identity key, comparison). The pin's
# `image` is compared through `pin_image` and `build`.
COMPARED = {
    'data_mount': ('data_directory', _under),
    'postgresql': ('server_version', _release),
    'postgis': ('postgis', _equal),
    'geos': ('geos', _equal),
    'proj': ('proj', _release),
    'postgis_full_version': ('postgis_full_version', _libraries),
}
# Every other pin field, with why a capture's identity is not compared on it.
NOT_COMPARED = {
    'schema_version': 'the layout of the pin file',
    'image': 'compared through `pin_image` and `build`',
    'image_tag': 'a name for the digest in `image`',
    'gpu': 'the machine that measured, not the reference server',
    'compute_capability': 'the machine that measured, not the reference server',
    'gpu_memory_mib': 'the machine that measured, not the reference server',
    'driver': 'the machine that measured, not the reference server',
    'cuda_compiler': 'the machine that measured, not the reference server',
    'host_compiler': 'the machine that measured, not the reference server',
    'cpu_baseline': 'what the pin is used for',
    'status': 'what the pin is used for',
}
OBSERVED = tuple(sorted(key for key, _ in COMPARED.values()))
IDENTITY = (*OBSERVED, 'pin_image', 'build', 'initdb')
DIGESTS = ('sha256', 'input_sha256', 'capture_sha256')
MODEL = ('reference', *DIGESTS)
SHA256 = re.compile(r'[0-9a-f]{64}')


class StoredOracleError(ValueError):
    """A fixture's stored files or recorded reference identity differ from its manifest or the pin."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


RECORDED_BUILD = 'cugeo-geometry/postgis-reference:62b9158a63f88517'
EXTERNAL_ENVIRONMENT = {
    'producer': 'External capture operator attestation for the retained aarch64 captures',
    'image_id': 'sha256:a7698f8665a6a346eb79b199f08cb10b1e990a203d83cb41caa6f4a3c8ec0f0c',
    'recipe_tag': RECORDED_BUILD,
    'data_directory': '/tmp/m13-db',
    'initdb': 'initdb -D /tmp/m13-db --no-locale --encoding=UTF8 --auth-local=trust --auth-host=reject',
    'network': 'none',
    'listen_addresses': '',
    'socket_directory': '/tmp',
    'proj_network': 'OFF',
}


def builds() -> tuple:
    """The builds a stored capture may record: the pinned digest and `RECORDED_BUILD`, the tag of
    the aarch64 image that the manifests of earlier captures record."""
    return PIN['image'], RECORDED_BUILD


def fields_of(manifest: dict) -> dict:
    """The fields of `manifest` that its generator owns: every field but `reference` and the digest
    records."""
    return {key: value for key, value in manifest.items() if key not in MODEL}


def canonical(value) -> bytes:
    """The canonical JSON of a manifest field: sorted keys, no whitespace, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def encode(manifest: dict) -> bytes:
    """`manifest` encoded as the manifest file: sorted keys, one-space indent, a final newline."""
    return (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode()


def digests(files: dict) -> dict:
    """The `sha256` record of `files` (name -> bytes), sorted by name."""
    return {name: digest(files[name]) for name in sorted(files)}


def input_digests(names) -> dict:
    """The `input_sha256` record of `names`, files named relative to ROOT, sorted by name."""
    return {name: digest((ROOT / name).read_bytes()) for name in sorted(names)}


def stored(directory: Path, exclude=(MANIFEST,)) -> set:
    """The names of every regular file under `directory`, relative POSIX paths, except `exclude` and
    the files of a nested fixture: a subdirectory that holds its own manifest."""
    nested = [path.parent for path in directory.rglob(MANIFEST) if path.parent != directory]
    return {path.relative_to(directory).as_posix() for path in directory.rglob('*')
            if path.is_file() and path.relative_to(directory).as_posix() not in exclude
            and not any(path.is_relative_to(fixture) for fixture in nested)}


def seal(directory: Path, manifest: dict, names=None, *, capture: str | None = None) -> bytes:
    """`encode` of `manifest` with the `sha256` record of the stored files of `directory` (default:
    every file under it but the manifest; none for an explicitly empty `names`) and, when given, the
    `capture_sha256` of `capture`, the SQL text that produced the answers as the generator's
    renderer writes it."""
    names = stored(directory) if names is None else names
    sealed = dict(manifest)
    if names:
        sealed['sha256'] = digests({name: (directory / name).read_bytes() for name in names})
    if capture is not None:
        sealed['capture_sha256'] = digest(capture.encode())
    return encode(sealed)


def check_pin(recorded: dict, pin: dict = PIN) -> None:
    """Raises StoredOracleError unless `recorded`'s observed fields equal `pin`'s (default: the current
    pin) in every field of COMPARED, and `pin` records only fields COMPARED or NOT_COMPARED names."""
    problems = [f'{field}: the pin records a field this check neither compares nor excludes'
                for field in sorted(set(pin) - set(COMPARED) - set(NOT_COMPARED))]
    for field, (key, same) in COMPARED.items():
        if field not in pin:
            problems.append(f'{field}: the pin records no value')
        elif not same(recorded[key], pin[field]):
            problems.append(f'{field}: the capture ran {recorded[key]!r}, the pin records {pin[field]!r}')
    if problems:
        raise StoredOracleError('reference identity: the capture differs from the pin: ' + '; '.join(problems))


def check_identity(recorded, *, environment: dict | None = None) -> None:
    """Raises StoredOracleError unless `recorded` identifies a native capture or is an identity record
    (`IDENTITY`) of the current pin (tests/fixtures/reference-environment.json), run by a build in
    `builds()`. For an identity record, an external `environment` must equal `EXTERNAL_ENVIRONMENT`
    and attest the exact build, data directory and initdb command instead of the standard cluster
    settings; every engine version and the pin image remain checked."""
    if isinstance(recorded, dict) and recorded.get('kind') == 'native':
        if problems := _native_identity(recorded):
            raise StoredOracleError('reference identity: ' + '; '.join(problems))
        return
    if (not isinstance(recorded, dict) or set(recorded) != set(IDENTITY)
            or not all(isinstance(value, str) and value for value in recorded.values())):
        raise StoredOracleError('reference identity: the manifest records no identity record')
    pin = PIN
    initdb = INITDB_ARGS
    if environment is not None:
        if environment != EXTERNAL_ENVIRONMENT:
            raise StoredOracleError('reference identity: capture environment differs from approved external environment')
        if (recorded['build'] != environment['recipe_tag']
                or recorded['data_directory'] != environment['data_directory']):
            raise StoredOracleError('reference identity: external build/cluster differs from sealed environment')
        pin = {**PIN, 'data_mount': environment['data_directory']}
        initdb = environment['initdb']
    check_pin(recorded, pin)
    if recorded['pin_image'] != PIN['image']:
        raise StoredOracleError(f'reference identity: pin_image {recorded["pin_image"]!r} is not the pin\'s image '
                                f'{PIN["image"]!r}')
    if recorded['build'] not in builds():
        raise StoredOracleError(f'reference identity: build {recorded["build"]!r} is not one of '
                                f'{" or ".join(builds())}')
    if recorded['initdb'] != initdb:
        raise StoredOracleError(f'reference identity: the capture ran initdb {recorded["initdb"]!r}, '
                                f'the stored captures ran {initdb!r}')


def capture_environment(manifest: dict, root: Path) -> dict | None:
    """Read the unique capture-environment.json input only after checking its recorded digest.

    Absent means the standard cluster. An ambiguous, malformed or unreadable attestation fails.
    """
    inputs = manifest.get('input_sha256', {})
    if not isinstance(inputs, dict):
        raise StoredOracleError('stored files: malformed input_sha256')
    names = [name for name in inputs if _name(name) and PurePosixPath(name).name == 'capture-environment.json']
    if not names:
        return None
    if len(names) != 1:
        raise StoredOracleError('reference identity: ambiguous capture environment')
    name = names[0]
    try:
        raw = (root / name).read_bytes()
        if digest(raw) != inputs[name]:
            raise ValueError('digest differs')
        environment = json.loads(raw)
        if not isinstance(environment, dict):
            raise ValueError('not an object')
    except (OSError, ValueError) as error:
        raise StoredOracleError(f'reference identity: invalid capture environment: {error}') from None
    return environment


def _name(name) -> bool:
    path = PurePosixPath(name) if isinstance(name, str) else None
    return (path is not None and name == path.as_posix() and not path.is_absolute()
            and '..' not in path.parts and '.' not in path.parts)


def check_records(recorded, key: str) -> None:
    """Raises StoredOracleError unless `recorded`, a manifest's `key` record, is a non-empty map of
    relative POSIX names to sha256 hex digests."""
    if not isinstance(recorded, dict) or not recorded:
        raise StoredOracleError(f'stored files: the manifest records no {key}')
    for name, value in recorded.items():
        if not _name(name) or not isinstance(value, str) or SHA256.fullmatch(value) is None:
            raise StoredOracleError(f'stored files: malformed {key} record {name!r}')


def _check_files(root: Path, recorded, names, key: str) -> None:
    check_records(recorded, key)
    if set(recorded) != names:
        raise StoredOracleError(f'stored files: {key} lacks {sorted(names - recorded.keys())}, '
                                f'records {sorted(recorded.keys() - names)}, which the fixture does not store')
    for name, value in recorded.items():
        try:
            data = (root / name).read_bytes()
        except OSError as error:
            raise StoredOracleError(f'stored files: {name} is unreadable: {error}') from None
        if digest(data) != value:
            raise StoredOracleError(f'stored files: {name} differs from its recorded sha256')


def _exact(array) -> list:
    """The values of `array` as Python values compared bit for bit: floating point and fixed-width
    temporal values as their integer bits (so -0.0, NaN payloads and sub-unit ticks differ), nested
    values recursively, NULL as None."""
    import pyarrow as pa

    kind = array.type
    if pa.types.is_dictionary(kind):
        return _exact(array.dictionary_decode())
    if pa.types.is_floating(kind) or (pa.types.is_temporal(kind) and not pa.types.is_interval(kind)):
        return array.view(pa.int16() if kind.bit_width == 16 else
                          pa.int32() if kind.bit_width == 32 else pa.int64()).to_pylist()
    valid = array.is_valid().to_pylist()
    if pa.types.is_struct(kind):
        fields = [_exact(array.field(index)) for index in range(kind.num_fields)]
        return [tuple(field[row] for field in fields) if valid[row] else None for row in range(len(array))]
    if (pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind)
            or pa.types.is_map(kind)):
        return [_exact(array[row].values) if valid[row] else None for row in range(len(array))]
    return array.to_pylist()


def same_table(stored, generated) -> bool:
    """Whether the pyarrow table `stored` holds `generated`'s schema, field metadata and schema metadata included, and
    its values in its row order, compared bit for bit (`_exact`)."""
    return (stored.schema.equals(generated.schema, check_metadata=True) and
            stored.num_rows == generated.num_rows and
            all(_exact(stored.column(index).combine_chunks()) == _exact(generated.column(index).combine_chunks())
                for index in range(stored.num_columns)))


def check_table(name: str, stored, generated) -> None:
    """Raises StoredOracleError unless the stored table `name` is `same_table` as the one its
    generator renders without the reference."""
    if not same_table(stored, generated):
        raise StoredOracleError(f'rendered files: {name} differs in value from the generator')


def check(directory: Path, manifest: dict, *, names=None, inputs=(), rendered=None, tables=None, fields=None,
          unrecorded=frozenset(), capture: str | Callable[[], str] | None = None,
          identity: Callable[[object], None] | None = None) -> None:
    """Raises StoredOracleError unless the stored files of `directory` are the ones `manifest` records.

    `manifest['reference']` must pass `identity`, which raises StoredOracleError on a reference it does
    not accept (default: `check_identity`, the SQL oracle pin, using the digest-bound capture
    environment input when present). `names` are the fixture's stored files
    (default: every file under `directory` but the manifest and `unrecorded`); `manifest['sha256']`
    must name exactly them, each with its file's sha256. An explicitly empty `names` declares a
    fixture whose answers are manifest fields; its manifest records no `sha256`. `inputs` are the files, named relative to ROOT, the fixture
    reads from outside `directory`; `manifest['input_sha256']` must name exactly them in the same
    way, and is absent when there are none. Every file under `directory` (see `stored`) must be one
    of `names`, the manifest or `unrecorded`: files such as a README, or a projection the caller
    checks against the stored files; `unrecorded` is None for a directory other fixtures share.
    `rendered` maps a stored name to the bytes the generator renders for it without the reference;
    each must be recorded and equal its file. `tables` maps a stored Parquet name to the pyarrow
    table the generator renders for it without the reference; each must be recorded and its file
    must hold that table (`check_table`), whatever bytes its writer produced. `fields`, when given,
    are the manifest's other fields as the generator renders them without the reference; the
    manifest must hold exactly them besides `reference` and the digest records. `capture` is the
    SQL text that produced the answers as the generator's renderer writes
    it, or that renderer, which `check` calls only after the stored files and inputs pass, as a renderer that reads stored answers needs; its sha256 must be
    `capture_sha256`, and either both or neither exist.
    """
    if not isinstance(manifest, dict):
        raise StoredOracleError('reference identity: the manifest is not a JSON object')
    if 'derived_from' in manifest:
        raise StoredOracleError('reference identity: capture check requires a reference, not derived_from')
    if identity is not None:
        identity(manifest.get('reference'))
    else:
        check_identity(manifest.get('reference'), environment=capture_environment(manifest, ROOT))
    declared = names is not None
    names = stored(directory) - set(unrecorded or ()) if names is None else set(names)
    if names or not declared:
        _check_files(directory, manifest.get('sha256'), names, 'sha256')
    elif 'sha256' in manifest:
        raise StoredOracleError('stored files: the manifest records sha256 for a fixture that stores no file')
    if unrecorded is not None and (extra := stored(directory) - names - set(unrecorded)):
        raise StoredOracleError(f'stored files: {sorted(extra)} are under the fixture directory but not recorded')
    if inputs or 'input_sha256' in manifest:
        _check_files(ROOT, manifest.get('input_sha256'), set(inputs), 'input_sha256')
    recorded = manifest.get('sha256', {})
    for name, data in (rendered or {}).items():
        if name not in recorded:
            raise StoredOracleError(f'rendered files: {name} is not recorded')
        if digest(data) != recorded[name]:
            raise StoredOracleError(f'rendered files: {name} differs from the generator')
    if tables:
        import pyarrow.parquet as pq

        for name, table in tables.items():
            if name not in recorded:
                raise StoredOracleError(f'rendered files: {name} is not recorded')
            check_table(name, pq.read_table(directory / name), table)
    if capture is not None or 'capture_sha256' in manifest:
        if capture is None:
            raise StoredOracleError('rendered files: the manifest records capture SQL the generator does not render')
        if not isinstance(manifest.get('capture_sha256'), str):
            raise StoredOracleError('rendered files: the manifest records no capture SQL')
        if callable(capture):
            capture = capture()
        if digest(capture.encode()) != manifest['capture_sha256']:
            raise StoredOracleError('rendered files: the capture SQL differs from the generator')
    if fields is not None and fields_of(manifest) != fields:
        raise StoredOracleError(f'rendered files: {MANIFEST} fields differ from the generator')


MARKERS = ('reference', 'reference_pin', 'gdal', 'authorship', 'generator', 'sha256', 'input_sha256',
           'capture_sha256', 'derived_from', 'hand_built')
COUNTY_COUNT = 'tools/spatialbench_generalization/cases/novel-dwithin/nv-dw-county-zone-count'
NOT_ORACLES = {
    'tools/spatialbench_generalization/schema-manifest.json':
        'the pin of the SpatialBench case table schema, read from the native build; it records no reference answer',
    'tools/ci_image/raster-reference.json':
        'the CI image configuration of the raster reference environment, read by tools/ci_image/raster-reference.py;'
        ' it records no reference answer',
    f'{COUNTY_COUNT}/reference-defect.raw.json':
        'a SpatialBench runner reference-cache entry; reference-defect.json beside it seals it by sha256, and'
        ' tools/spatialbench_generalization/reference_defects.py check checks that seal',
    f'{COUNTY_COUNT}/witness-geometries.raw.json':
        'a SpatialBench runner reference-cache entry; witness.json beside it seals it by sha256, and'
        ' tests/qualification/test_spatialbench_generalization_defects.py checks that seal',
    f'{COUNTY_COUNT}/witness-pairs.raw.json':
        'a SpatialBench runner reference-cache entry; witness.json beside it seals it by sha256, and'
        ' tests/qualification/test_spatialbench_generalization_defects.py checks that seal',
}
GDAL_IDENTITY = ('gdal', 'driver')
NATIVE_IDENTITY = ('kind', 'server_version', 'postgis', 'geos', 'proj', 'build', 'initdb', 'artifacts')
SHAPELY_IDENTITY = ('shapely', 'geos')
ENGINES = {'gdal': GDAL_IDENTITY, 'shapely': SHAPELY_IDENTITY}
LINK = '120000'


def tracked(root: Path) -> dict:
    """The files git tracks under `root`, relative POSIX path -> index mode; raises StoredOracleError when
    git cannot list them."""
    listed = subprocess.run(['git', 'ls-files', '-s', '-z', '--', '.'], cwd=root, capture_output=True, check=False)
    if listed.returncode != 0:
        raise StoredOracleError(f'manifests: git ls-files failed: {listed.stderr.decode(errors="replace").strip()}')
    entries = (record.partition(b'\t') for record in listed.stdout.split(b'\0') if record)
    return {os.fsdecode(name): meta.split()[0].decode() for meta, _, name in entries}


def _under(name: str, directory: PurePosixPath) -> bool:
    return PurePosixPath(name).parts[:len(directory.parts)] == directory.parts


def _linked(root: Path, name: str, files: dict) -> bool:
    """Whether `name` is a tracked symbolic link or has a symbolic link as a component under `root`."""
    parts = PurePosixPath(name).parts
    return files.get(name) == LINK or any(root.joinpath(*parts[:end]).is_symlink() for end in range(1, len(parts) + 1))


def _stored_only(generator) -> bool:
    """Whether `generator` is a stored-only declaration: STORED_ONLY and then the tool's name and why it is gone."""
    return isinstance(generator, str) and generator.startswith(STORED_ONLY) and bool(generator[len(STORED_ONLY):].strip())


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _native_identity(recorded: dict) -> list[str]:
    """Native PostGIS identity errors; artifact names are portable labels, never image digests.

    PostgreSQL and PostGIS releases match the semantic pin. GEOS and PROJ
    versions identify the distinct native build and are not image versions.
    """
    if set(recorded) != set(NATIVE_IDENTITY) or recorded.get('kind') != 'native':
        return ['native reference requires exactly ' + ', '.join(NATIVE_IDENTITY)]
    problems = ['native reference records no ' + key for key in NATIVE_IDENTITY
                if key != 'artifacts' and not _text(recorded.get(key))]
    try:
        pin = json.loads((ROOT / 'tests/fixtures/reference-environment.json').read_bytes())
        versions = {key: pin[key] for key in ('postgresql', 'postgis')}
        if not all(_text(value) for value in versions.values()):
            raise ValueError('missing semantic versions')
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f'native reference semantic pin is unreadable: {error}']
    for key, pin_key in (('server_version', 'postgresql'), ('postgis', 'postgis')):
        value = recorded.get(key)
        expected = versions[pin_key]
        actual = value.split(' ', 1)[0] if key == 'server_version' and isinstance(value, str) else value
        if actual != expected:
            problems.append(f'native {key} differs from the semantic pin {expected!r}')
    artifacts = recorded.get('artifacts')
    if (not isinstance(artifacts, dict) or not artifacts
            or not all(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_+.-]+', name)
                       and name not in ('.', '..') and isinstance(value, str)
                       and SHA256.fullmatch(value) for name, value in artifacts.items())):
        problems.append('native reference records no valid named artifact sha256s')
    return problems


def _sealed(root: Path, base: PurePosixPath, recorded, key: str, files: dict) -> list:
    if not isinstance(recorded, dict) or not recorded:
        return [('stored files', f'records no {key}')]
    problems = []
    for name, value in sorted(recorded.items()):
        path = (base / name).as_posix() if _name(name) else None
        if path is None or not isinstance(value, str) or SHA256.fullmatch(value) is None:
            problems.append(('stored files', f'malformed {key} record {name!r}'))
        elif path not in files:
            problems.append(('stored files', f'{key} records {path}, which git does not track'))
        elif _linked(root, path, files):
            problems.append(('stored files', f'{key} records {path}, a symbolic link or under one'))
        else:
            try:
                data = (root / path).read_bytes()
            except OSError as error:
                problems.append(('stored files', f'{path} is unreadable: {error}'))
            else:
                if digest(data) != value:
                    problems.append(('stored files', f'{path} differs from its recorded sha256'))
    return problems


def _identity(identity, environment=None) -> list:
    if not isinstance(identity, dict):
        return [('provenance', 'records no reference')]
    if identity.get('kind') == 'native':
        return [('provenance', problem) for problem in _native_identity(identity)]
    engines = [engine for engine in ('postgis', 'gdal') if engine in identity] or (
        ['shapely'] if 'shapely' in identity else [])
    if len(engines) != 1:
        return [('provenance', 'reference names no single engine: postgis, gdal or shapely')]
    if engines[0] in ENGINES:
        missing = [key for key in ENGINES[engines[0]] if not _text(identity.get(key))]
        artifacts = identity.get('artifacts')
        if (not isinstance(artifacts, dict) or not artifacts
                or not all(isinstance(value, str) and SHA256.fullmatch(value) for value in artifacts.values())):
            missing.append('artifacts')
    else:
        missing = [key for key in IDENTITY if not _text(identity.get(key))]
        if not missing:
            try:
                check_identity(identity, environment=environment)
            except StoredOracleError as error:
                return [('provenance', str(error))]
    return [('provenance', f'reference records no {", ".join(missing)}')] if missing else []


def _owns(name: str, path: str, fixtures: set) -> bool:
    """Whether the manifest `name` owns `path`: it is named MANIFEST and `path` lies under its directory,
    outside a nested fixture, and is not the manifest."""
    directory = PurePosixPath(name).parent
    return (PurePosixPath(name).name == MANIFEST and path != name and _under(path, directory)
            and not any(fixture != directory and _under(fixture.as_posix(), directory) and _under(path, fixture)
                        for fixture in fixtures))


def _stored_files(name: str, files: dict, fixtures: set) -> set:
    """The tracked files the manifest `name` owns (`_owns`)."""
    return {file for file in files if _owns(name, file, fixtures)}


def _json_at(root: Path, rev: str, path: str) -> tuple:
    """The JSON value of `path` at `rev` (None when it is not JSON), read with git in `root` or in the
    directory `PRE_COMMIT_REPO` names, and the text of git's error when it cannot supply the file (else None)."""
    shown = subprocess.run(['git', 'show', f'{rev}:./{path}'], cwd=os.environ.get('PRE_COMMIT_REPO') or root,
                           capture_output=True, check=False)
    if shown.returncode != 0:
        return None, shown.stderr.decode(errors='replace').strip()
    try:
        return json.loads(shown.stdout), None
    except ValueError:
        return None, None


def _sealed_by_deleted(root: Path, files: dict, paths: set, rev: str = 'HEAD') -> tuple:
    """The files recorded in `sha256` at `rev` by the deleted JSON files among `paths` that were manifests,
    named relative to `root`, and a (path, part, detail) problem for each deleted JSON file `rev` cannot
    supply: what it sealed is then unknown, so the check fails."""
    sealed, problems = set(), []
    for path in sorted(paths):
        if path in files or not path.endswith('.json'):
            continue
        value, error = _json_at(root, rev, path)
        if error is not None:
            problems.append((path, 'manifests', f'a deleted JSON file cannot be read at {rev}: {error}'))
            continue
        digests = value.get('sha256') if isinstance(value, dict) else None
        sealed |= {(PurePosixPath(path).parent / file).as_posix() for file in digests if _name(file)} \
            if isinstance(digests, dict) else set()
    return sealed, problems


def _deleted_since(root: Path, files: dict, base: str | None) -> tuple:
    """The manifests `base` has under `root` that the tracked tree has lost, as (path, tracked files they
    sealed at `base`) pairs, and the (path, part, detail) problems of a `base` that cannot be read: `base` is a
    revision, or None for the merge base of HEAD and origin/main. A JSON file is a manifest at `base` as `verify`
    classifies it: it holds a marker and no other manifest records it in `sha256`."""
    where = os.environ.get('PRE_COMMIT_REPO') or root
    if base is None:
        found = subprocess.run(['git', 'merge-base', 'HEAD', 'origin/main'], cwd=where, capture_output=True, check=False)
        if found.returncode != 0:
            upstream = subprocess.run(['git', 'show-ref', '--verify', '--quiet', 'refs/remotes/origin/main'],
                                      cwd=where, check=False)
            head = subprocess.run(['git', 'cat-file', 'commit', 'HEAD'], cwd=where,
                                  capture_output=True, check=False)
            if (upstream.returncode == 1 and head.returncode == 0
                    and not any(line.startswith(b'parent ') for line in head.stdout.split(b'\n\n', 1)[0].splitlines())):
                # In a parentless checkout, compare tracked changes with the only commit.
                base = 'HEAD'
            else:
                return [], [('.', 'manifests', 'the merge base of HEAD and origin/main cannot be read: '
                             + found.stderr.decode(errors='replace').strip())]
        else:
            base = found.stdout.decode().strip()
    listed = subprocess.run(['git', 'ls-tree', '-r', '-z', '--name-only', base, '--', '.'], cwd=where,
                            capture_output=True, check=False)
    if listed.returncode != 0:
        return [], [('.', 'manifests', f'the base {base} cannot be read: '
                     + listed.stderr.decode(errors='replace').strip())]
    named = {os.fsdecode(name) for name in listed.stdout.split(b'\0') if name.endswith(b'.json')}
    candidates, problems = {}, []
    for path in sorted(named - NOT_ORACLES.keys()):
        value, error = _json_at(root, base, path)
        if error is not None:
            problems.append((path, 'manifests', f'cannot be read at {base}: {error}'))
        elif isinstance(value, dict) and not value.keys().isdisjoint(MARKERS):
            candidates[path] = value
    lost = []
    for path in sorted(_unsealed_roots(candidates).keys() - files.keys()):
        sealed, unreadable = _sealed_by_deleted(root, files, {path}, base)
        problems += unreadable
        lost += [(path, sorted(sealed & files.keys()))] if sealed & files.keys() else []
    return lost, problems


def _touched(name: str, manifest: dict, files: dict, fixtures: set, paths: set, sealed: set) -> bool:
    """Whether a change to `paths`, deleted files included, touches the manifest `name`: it is one, records
    one in `sha256`, `input_sha256` or `derived_from`, owns one (`_owns`; a deleted nested manifest leaves its files to the
    parent), or is in `sealed`, a file a deleted manifest recorded (`_sealed_by_deleted`)."""
    directory = PurePosixPath(name).parent
    recorded = {(directory / file).as_posix() for file in manifest.get('sha256', ()) if _name(file)} \
        if isinstance(manifest.get('sha256'), dict) else set()
    inputs = {file for key in ('input_sha256', 'derived_from') if isinstance(manifest.get(key), dict)
              for file in manifest[key] if _name(file)}
    return bool({name} & paths or recorded & paths or inputs & paths or name in sealed
                or any(_owns(name, path, fixtures) for path in paths))


def _documentation(root: Path, directory: PurePosixPath, manifest: dict, files: dict) -> tuple:
    """The files of `directory` that `manifest` declares documentation, and the problems of that declaration."""
    if 'documentation' not in manifest:
        return set(), []
    listed = manifest['documentation']
    if not isinstance(listed, list) or not listed:
        return set(), [('stored files', 'records a malformed documentation list')]
    problems, names = [], set()
    for name in listed:
        path = (directory / name).as_posix() if _name(name) else None
        if path is None or PurePosixPath(name).name != README:
            problems.append(('stored files', f'documentation {name!r} is not a {README} under the fixture directory'))
        elif path not in files or _linked(root, path, files):
            problems.append(('stored files', f'documentation {path} is not a tracked regular file'))
        else:
            names.add(path)
    return names, problems


def verify_manifest(root: Path, name: str, manifest: dict, files: dict, fixtures: set) -> list:
    """The problems of the stored-oracle manifest `name` under `root`, as (part, detail) pairs; see `verify`."""
    problems = []
    if 'hand_built' in manifest:
        if not _text(manifest['hand_built']):
            problems.append(('provenance', 'records a malformed hand_built'))
        problems += [('provenance', f'records both hand_built and {key}') for key in ('generator', 'reference')
                     if key in manifest]
    else:
        if not _text(manifest.get('generator')):
            problems.append(('provenance', 'records no generator'))
        elif not (_stored_only(manifest['generator']) or (_name(manifest['generator']) and manifest['generator'] in files)):
            problems.append(('provenance', f'generator {manifest["generator"]!r} is neither a file git tracks nor a '
                                           f'{STORED_ONLY!r} declaration'))
        if 'derived_from' not in manifest:
            try:
                problems += _identity(manifest.get('reference'), capture_environment(manifest, root))
            except StoredOracleError as error:
                problems.append(('provenance', str(error)))
        elif 'reference' in manifest:
            problems.append(('provenance', 'records both a reference and derived_from'))
    if 'authorship' in manifest and not _text(manifest['authorship']):
        problems.append(('provenance', 'records a malformed authorship'))
    generator = manifest.get('generator')
    directory = PurePosixPath(name).parent
    owned = PurePosixPath(name).name == MANIFEST
    stored_files = _stored_files(name, files, fixtures)
    documentation, declared = _documentation(root, directory, manifest, files)
    problems += declared
    if 'sha256' in manifest or stored_files - documentation or not (owned or set(manifest) - set(MARKERS)):
        problems += _sealed(root, directory, manifest.get('sha256'), 'sha256', files)
    recorded = manifest.get('sha256') if isinstance(manifest.get('sha256'), dict) else {}
    problems += [('stored files', f'documentation {file} is also recorded in sha256')
                 for file in sorted(documentation) if PurePosixPath(file).relative_to(directory).as_posix() in recorded]
    problems += [('unsealed', f'{file} is under the fixture directory but not recorded')
                 for file in sorted(stored_files - documentation)
                 if PurePosixPath(file).relative_to(directory).as_posix() not in recorded]
    for key in ('input_sha256', 'derived_from'):
        if key in manifest:
            problems += _sealed(root, PurePosixPath(), manifest[key], key, files)
    return problems


def _unsealed_roots(candidates: dict) -> dict:
    """`candidates` without the JSON files another candidate records in its `sha256`: stored data that
    holds a marker key is that candidate's answers, sealed and provenance-bearing through it; `verify` still
    checks the digests such a file records itself. A candidate another records is dropped only through one
    no candidate records, so two that record each other stay."""
    recorded = {}
    for name, manifest in candidates.items():
        digests = manifest.get('sha256')
        for file in digests if isinstance(digests, dict) else ():
            if _name(file):
                recorded.setdefault((PurePosixPath(name).parent / file).as_posix(), set()).add(name)
    return {name: manifest for name, manifest in candidates.items()
            if not any(owner != name and owner not in recorded for owner in recorded.get(name, ()))}


def read_manifests(root: Path, files: dict) -> tuple:
    """The stored-oracle manifests among the tracked `files` under `root` (see `verify`): ([(name, 'manifests',
    detail)] for each tracked `.json` file that is a symbolic link or not readable JSON, {name: manifest})."""
    problems, manifests = [], {}
    for name in sorted(files):
        if not name.endswith('.json') or name in NOT_ORACLES:
            continue
        if _linked(root, name, files):
            problems.append((name, 'manifests', 'a symbolic link or under one'))
            continue
        try:
            value = json.loads((root / name).read_bytes())
        except (OSError, ValueError) as error:
            problems.append((name, 'manifests', f'not readable JSON: {error}'))
        else:
            if isinstance(value, dict) and not value.keys().isdisjoint(MARKERS):
                manifests[name] = value
    return problems, manifests


def sealed_files(root: Path) -> set:
    """The files every stored-oracle manifest under `root` records in `sha256`, relative POSIX paths from `root`:
    the stored files of the fixtures, generated or rendered by their generators. Raises StoredOracleError when git
    cannot list the files, a tracked `.json` file is a symbolic link or unreadable, or no manifest is read."""
    problems, manifests = read_manifests(root, tracked(root))
    if problems:
        raise StoredOracleError('manifests: ' + '; '.join(f'{name}: {detail}' for name, _, detail in problems))
    if not manifests:
        raise StoredOracleError('manifests: no stored-oracle manifest was read')
    return {(PurePosixPath(name).parent / file).as_posix() for name, manifest in manifests.items()
            for file in (manifest['sha256'] if isinstance(manifest.get('sha256'), dict) else ()) if _name(file)}


def verify(root: Path = ROOT, paths=None, base: str | None = None) -> tuple:
    """Checks every stored-oracle manifest under `root` offline, reading files only: no network, Docker
    or reference. Returns (manifests checked, [(manifest, part, detail)]); a run that reads no manifest
    fails with part `manifests`. With `paths`, files named relative to `root`, only the manifests a change
    to them touches are checked, deleted paths included: each named, each recording one in `sha256`,
    `input_sha256` or `derived_from`, each named MANIFEST that owns one, and each file a deleted manifest recorded in `sha256`,
    read from HEAD (`git show` in `root`, or in the directory `PRE_COMMIT_REPO` names, which the pre-commit
    driver sets because its snapshot has no history); a deleted JSON file HEAD cannot supply fails with part `manifests`,
    so a tree that is no git checkout with commits fails closed. A named file that touches none passes.
    When a manifest of another name stops recording a sealed JSON file in its directory, that file is not
    selected unless it is staged; it fails as a manifest of its own only in a full run. Every
    manifest is still read, so a tree with none fails.

    A full run also reads the manifests of the revision `base` (default: the merge base of HEAD and
    origin/main). A parentless checkout without origin/main uses HEAD as its base.
    A manifest at `base`, classified as in the next paragraph, that is absent from the current tracked tree fails
    with part `manifests` when any file it recorded in `sha256` is still tracked: deleting a manifest with
    every file it sealed passes, and so does deleting a sealed data file another manifest recorded. A `base` that cannot be read, or a deleted JSON file `base` cannot supply, fails with part
    `manifests`. A run with `paths` reads no base.

    A stored-oracle manifest is a file git tracks under `root`, not in NOT_ORACLES, whose name ends in
    `.json` and whose content is a JSON object holding any of MARKERS, so a manifest that loses one
    field still fails on it. A tracked `.json` file that is not readable JSON, or that is a symbolic
    link or lies under one, fails as part `manifests`, since nothing shows it is not a manifest. A file that
    another manifest records in its `sha256` is that manifest's stored data, not a manifest (a manifest
    that no other records is checked even when it records files).

    Each manifest must record, as part `provenance`: `generator`, the producing tool: a tracked file named
    relative to `root`, or, for a capture whose tool is not in the repository, a declaration that begins
    with STORED_ONLY and names the tool and why it is gone, ; any other `generator` fails; and `reference`, the identity of the one engine that produced the answers, named by its key,
    unless it declares `derived_from`: a fixture derived from other stored files, not from a reference, records
    no `reference` and records in `derived_from` the sha256 of each file it derives from, named relative to
    `root` and checked like `input_sha256`. A fixture written by hand, with no generator and no reference,
    declares `hand_built` instead of both: a non-empty string naming the oracle that produced its answers;
    `hand_built` with a `generator` or a `reference` fails with part `provenance`, as does a manifest with
    neither a generator nor `hand_built`.
    A manifest without `authorship` has inputs written by cuGeo; one records `authorship`, a non-empty
    string, only when its inputs come from outside, naming the dataset or corpus. A SQL capture
    (`postgis`) records every IDENTITY field as a non-empty string and passes `check_identity`, the
    comparison with the pin (tests/fixtures/reference-environment.json); a GDAL reference (`gdal`) records the GDAL version
    `gdal` and the `driver` as non-empty strings and `artifacts`, the sha256 of each file of the GDAL
    build that ran, by name; a geometry capture run through shapely (`shapely`) records the `shapely` and
    `geos` versions as non-empty strings and `artifacts`, the sha256 of each shapely and linked geometry library
    file that ran, by name. A GDAL reference may record the shapely it ran with; shapely is the engine
    only when neither `postgis` nor `gdal` is named.

    As part `stored files`: `sha256`, the sha256 of each stored file named relative to the manifest's
    directory, and `input_sha256` when present, of each input named relative to `root`; each recorded
    file must be tracked, be no symbolic link nor lie under one, and match. A manifest named MANIFEST
    owns its directory, the fixture directory: every tracked file under it but the manifest and the
    files of a nested fixture (a subdirectory holding its own stored-oracle MANIFEST) must be in
    `sha256`, else part `unsealed`, and a fixture whose answers are its manifest's fields, the only
    file of its directory, records no `sha256`. A manifest of another name shares its directory and
    must record `sha256` unless it holds a field besides provenance and digest keys: its answers are its fields. `documentation`,
    when present, lists the README.md files of the fixture directory that hold no oracle data, by name
    relative to it; each must be a tracked regular file, is not recorded in `sha256` and is exempt from
    `unsealed`. `verify` checks no manifest field beyond provenance and digests: a generator's `check`
    compares the fields it owns.
    """
    try:
        files = tracked(root)
    except StoredOracleError as error:
        return 0, [('.', 'manifests', str(error).removeprefix('manifests: '))]
    problems, manifests = read_manifests(root, files)
    candidates, manifests = manifests, _unsealed_roots(manifests)
    fixtures = {PurePosixPath(name).parent for name in manifests if PurePosixPath(name).name == MANIFEST}
    if not manifests:
        problems.append(('.', 'manifests', 'no stored-oracle manifest was read'))
    if paths is not None:
        paths = set(paths)
        sealed, unreadable = _sealed_by_deleted(root, files, paths)
        manifests = {name: manifest for name, manifest in manifests.items()
                     if _touched(name, manifest, files, fixtures, paths, sealed)}
        problems = [problem for problem in problems if problem[0] in paths or problem[0] == '.'] + unreadable
    else:
        lost, unreadable = _deleted_since(root, files, base)
        problems += unreadable + [(name, 'manifests', 'deleted since the base, but still tracked: ' + ', '.join(kept))
                                  for name, kept in lost]
    for name, manifest in manifests.items():
        problems += [(name, part, detail) for part, detail in verify_manifest(root, name, manifest, files, fixtures)]
    for name in sorted(candidates.keys() - manifests.keys()):
        if paths is None or name in paths:
            for key, base in (('sha256', PurePosixPath(name).parent), ('input_sha256', PurePosixPath()),
                              ('derived_from', PurePosixPath())):
                if key in candidates[name]:
                    problems += [(name, part, detail)
                                 for part, detail in _sealed(root, base, candidates[name][key], key, files)]
    return len(manifests), problems


def main(argv=None) -> int:
    """`verify [--root DIR] [--base REV] [PATH ...]`: prints each problem as `<manifest>: <part>: <detail>` to stderr and a
    summary with the count of each part to stdout; exits 0 when every manifest passes and at least one
    was read, 1 otherwise; PATH arguments limit the check as in `verify`."""
    parser = argparse.ArgumentParser(description='Check the stored oracles offline.')
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('verify', help='check every stored-oracle manifest; see verify()')
    command.add_argument('--root', type=Path, default=ROOT, help='the directory to walk (default: cugeo-geometry)')
    command.add_argument('--base', help='the revision whose manifests a full run also reads (default: the merge base '
                         'of HEAD and origin/main)')
    command.add_argument('paths', nargs='*', help='check only the manifests these files, relative to ROOT, touch')
    arguments = parser.parse_args(argv)
    count, problems = verify(arguments.root, arguments.paths or None, arguments.base)
    for name, part, detail in problems:
        print(f'{name}: {part}: {detail}', file=sys.stderr)
    failed = len({name for name, _, _ in problems if name != '.'})
    parts = Counter(part for _, part, _ in problems)
    print(f'oracle_manifest verify: {count} manifests, {failed} failed'
          + ''.join(f'; {part} {parts[part]}' for part in sorted(parts)))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
