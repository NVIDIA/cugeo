# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the source-derived reference includes for the cuGeo guide."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[4]
GEOMETRY = ROOT / 'cugeo-geometry'
RASTER = ROOT / 'cugeo-raster'
PROJ = ROOT / 'cugeo-proj'
HEADER = """<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
"""

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def emit(path, source, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = HEADER + f'<!-- Generated from {source}. -->\n\n' + body.strip() + '\n'
    if not path.exists() or path.read_text(encoding='utf-8') != content:
        path.write_text(content, encoding='utf-8')

def fmt(value):
    if isinstance(value, (list, dict, bool)) or value is None:
        return json.dumps(value, ensure_ascii=False, separators=(', ', ': '))
    return str(value)

def pre(value):
    raw = fmt(value).replace('|', '\\|').replace('\n', ' ')
    delimiter = '``' if '`' in raw else '`'
    return delimiter + raw + delimiter

def table(names, rows):
    return '\n'.join([
        '| ' + ' | '.join(names) + ' |',
        '| ' + ' | '.join('---' for _ in names) + ' |',
        *('| ' + ' | '.join(row) + ' |' for row in rows),
    ])

def geometry_tables():
    matrix = GEOMETRY / 'crates/sql/tests/fixtures/spatial-sql-support.json'
    args = [sys.executable, "-B", str(GEOMETRY / 'tools/sql_support_page.py')]
    output = subprocess.check_output(args, text=True)
    emit(GEOMETRY / 'docs/site/guide/reference/_generated/sql-admission.md',
         'cugeo-geometry/tools/sql_support_page.py and the SQL support fixture',
         f'SQL support fixture SHA-256: {pre(sha(matrix))}\n\n' + output)
    print('Geometry SQL admission:', len(load(matrix)['expressions']), 'expression entries')

def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load repository helper {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

class Surface:
    def __init__(self, *libraries):
        self.modules = {}
        for library in libraries:
            for path in sorted((library / 'cugeo').rglob('*.py')):
                parts = path.relative_to(library).with_suffix('').parts
                is_package = parts[-1] == '__init__'
                module = '.'.join(parts[:-1] if is_package else parts)
                tree = ast.parse(path.read_text(), filename=str(path))
                self.modules[module] = (path, is_package, tree)

    def trace(self, module, name, visited=frozenset()):
        if (module, name) in visited:
            raise ValueError(f'circular source re-export {module}.{name}')
        visited = visited | {(module, name)}
        if module not in self.modules:
            return f'{module}.{name}', None, None
        path, is_package, tree = self.modules[module]
        if f'{module}.{name}' in self.modules:
            return f'{module}.{name}', None, self.modules[f'{module}.{name}'][0]
        for node in reversed(tree.body):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return f'{module}.{name}', node, path
            if isinstance(node, ast.ImportFrom):
                matching = next((item for item in node.names if (item.asname or item.name) == name), None)
                if matching is None:
                    continue
                if node.level:
                    package = module if is_package else module.rpartition('.')[0]
                    parts = package.split('.')
                    prefix = parts[:len(parts) - node.level + 1]
                    target = '.'.join(prefix + ([node.module] if node.module else []))
                else:
                    target = node.module
                return self.trace(target, matching.name, visited)
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                if isinstance(node.value, ast.Name):
                    return self.trace(module, node.value.id, visited)
                if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                    owner, _, _ = self.trace(module, node.value.value.id, visited)
                    if owner in self.modules:
                        return self.trace(owner, node.value.attr, visited)
                return f'{module}.{name}', node, path
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
                return f'{module}.{name}', node, path
        raise ValueError(f'cannot resolve declaration {module}.{name}')

    @staticmethod
    def sig(name, node, *, method=False):
        args = ast.unparse(node.args)
        qualifier = ''
        if method:
            decorator_names = {ast.unparse(item) for item in node.decorator_list}
            qualifier = 'property' if 'property' in decorator_names else ''
            if qualifier:
                return f'{name} — {qualifier}'
        signature = f'{name}({args})'
        if node.returns:
            signature += ' -> ' + ast.unparse(node.returns)
        return signature

    def render(self, names):
        namespaces = defaultdict(list)
        class_entries = {}
        for name in names:
            module, _, symbol = name.rpartition('.')
            origin, node, path = self.trace(module, symbol)
            detail = ''
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                detail = self.sig(symbol, node)
            elif isinstance(node, ast.ClassDef):
                detail = 'Class'
                public = []
                if origin not in class_entries:
                    for member in node.body:
                        if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            continue
                        if member.name.startswith('_') and member.name != '__init__':
                            continue
                        signature = self.sig(member.name, member, method=True)
                        if signature not in public:
                            public.append(signature)
                    if public:
                        class_entries[origin] = (name, public)
            elif origin in self.modules:
                detail = 'Module'
            elif path is None:
                detail = 'Imported binding'
            else:
                detail = 'Attribute'
            binding = pre(origin) if origin != name else '—'
            namespaces[module].append((pre(symbol), pre(detail) if '(' in detail else detail, binding))
        sections = [
            '## Generated export index',
            '\n'.join([
                'The index follows the literal public exports in the Python source. Function signatures',
                'preserve parameter names, defaults, and annotations. The binding column identifies',
                're-exports and imported definitions. Runtime route conditions belong with each operation.',
            ]),
        ]
        for module, rows in sorted(namespaces.items()):
            sections += [f'### {pre(module)}', table(('Export', 'Declaration', 'Binding'), rows)]
        sections += ['## Generated direct class declarations',
                     'These entries list public methods declared on the class. Source signatures may show a '
                     'receiver parameter. Inherited methods and generated constructors follow the class or '
                     'external binding named in the export index.']
        for origin, (export, members) in sorted(class_entries.items(), key=lambda entry: entry[1][0]):
            sections += [f'### {pre(export)}', '\n'.join(f'- {pre(member)}' for member in members)]
        return '\n\n'.join(sections), len(class_entries)

def api_tables():
    inventory = subprocess.check_output(
        [sys.executable, "-B", str(RASTER / 'tests/api/inspect_public_api.py'), 'python'],
        text=True,
    )
    snapshot = (RASTER / 'tests/api/snapshots/python-exports.txt').read_text()
    if inventory != snapshot:
        raise ValueError('Raster public bindings differ from checked inventory')
    api = Surface(RASTER, PROJ)
    raster_names = [line.split()[1] for line in inventory.splitlines()]
    data = import_source('api_inspector', RASTER / 'tests/api/inspect_public_api.py')
    proj_names = ['cugeo.proj.'+name for name in data.literal_all(PROJ / 'cugeo/proj/__init__.py')]
    for library, names, source in [
        (RASTER, raster_names, 'cugeo-raster/cugeo/raster Python sources and tests/api/inspect_public_api.py'),
        (PROJ, proj_names, 'cugeo-proj/cugeo/proj/__init__.py and source declarations'),
    ]:
        content, classes = api.render(names)
        emit(library / 'docs/guide/reference/_generated/python-exports.md', source, content)
        print(library.name, len(names), 'exports or attributes;', classes, 'classes with direct declarations')

def proj_registry():
    sys.path.insert(0, str(PROJ / 'tools'))
    from cugeo_proj_dev.generation.registry_validation import validate_registry

    path = PROJ / 'registry/operations.json'
    registry = load(path)
    errors = validate_registry(registry)
    if errors:
        raise ValueError(errors)
    projections = []
    coordinate = []
    scope = []
    observed = set()
    for family in (*registry['operations'], *registry['coordinate_operations']):
        for profile in family['profiles']:
            name = profile['id']
            if name in observed:
                raise ValueError(f'duplicate profile ID: {name}')
            observed.add(name)
            target = profile.get('target', profile.get('targets'))
            if isinstance(target, dict):
                target = ', '.join(f'{k}: {v}' for k, v in target.items())
            implementations = profile.get('implementations') or (
                [profile['implementation']] if 'implementation' in profile else []
            )
            if 'method' in family:
                methods = profile.get('method_identifiers', family['method']['authority_ids'])
                aliases = family['method']['proj_aliases']
                row = projections
            else:
                methods = [profile['method']] if 'method' in profile else []
                aliases = []
                row = coordinate
            profile_kind = family['family']
            profile_id = pre(name)
            row.append((
                f'{pre(profile_kind)} / {profile_id}',
                f'{pre(profile["source"])} → {pre(target)}' if target else '—',
                ', '.join(pre(value) for value in (*methods, *aliases)) or '—',
                ', '.join(profile.get('directions', ())) or '—',
                f'{pre(profile["scope"])} / {pre(profile["status"])}',
            ))
            impl_text = ', '.join(
                f'{pre(impl["id"])} ({pre(impl["backend"])}, {pre(impl["status"])})'
                for impl in implementations
            ) or '—'
            requirements = '<br>'.join(
                f'{pre(impl["id"])}: {pre(impl["setup_predicate"])}'
                for impl in implementations if 'setup_predicate' in impl
            )
            qualifications = '<br>'.join(
                f'{pre(impl["id"])}: '
                f'{pre(impl["qualification_lanes"]) if "qualification_lanes" in impl else "—"}; '
                f'{pre(impl["qualification_records"]) if "qualification_records" in impl else "—"}'
                for impl in implementations if 'qualification_lanes' in impl or 'qualification_records' in impl
            )
            manifests = ', '.join(pre(i['artifact_manifest']) for i in implementations if 'artifact_manifest' in i)
            notes = []
            for key in ('area_of_use', 'axis_policy', 'storage_dtype', 'implementation_limits', 'unsupported_reason', 'numerical_budget'):
                if key in profile:
                    notes.append(f'{pre(key)}: {pre(profile[key])}')
            scope.append((profile_id, impl_text, requirements or '—', '<br>'.join(notes) or '—',
                          qualifications or '—', manifests or '—'))
    profile_columns = ('Family and profile ID', 'Source and target', 'Method IDs and family aliases', 'Directions', 'Scope and status')
    parts = [
        '## Generated profile index',
        f'Source registry SHA-256: {pre(sha(path))}.',
        'The profile list includes unsupported and port-target entries. Runtime admission and qualification have separate fields.',
        '### Projections', table(profile_columns, projections),
        '### Typed coordinate operations', table(profile_columns, coordinate),
        '## Generated implementation and limits index',
        'Setup predicates and limits reproduce the registry values. The qualification column lists lanes followed by records.',
        table(('Profile ID', 'Implementation', 'Setup predicate', 'Profile scope', 'Qualification lanes and records', 'Artifact manifest'), scope),
    ]
    emit(PROJ / 'docs/guide/reference/_generated/operation-registry.md',
         'cugeo-proj/registry/operations.json', '\n\n'.join(parts))
    print('Proj registry:', len(projections), 'projection profiles and', len(coordinate), 'typed coordinate profiles')

def raster_jpeg():
    contract = RASTER / 'config/jpeg2000-prepared-contract-v1.json'
    subprocess.run([sys.executable, "-B", str(RASTER / 'tools/check-jpeg2000-prepared-contract.py')], check=True)
    data = load(contract)
    blocks = [
        '## Generated prepared JPEG 2000 lookup',
        f'Source contract SHA-256: {pre(sha(contract))}.',
        'This table applies to the prepared lifecycle. Its contract status is '
        f'{pre(data["status"])}.',
        '### Selection, output, and backend policy',
        table(('Category', 'Field', 'Value'), [
            (key.replace('_',' '), pre(name), pre(value))
            for key in ('backend_policy', 'selection', 'output') for name, value in data[key].items()
        ]),
        '### Rejection reason codes',
        table(('Reason', 'Code'), [(pre(row['name']), pre(row['value'])) for row in data['rejection_reasons']]),
        '### Receipt fields',
        table(('Field', 'Type', 'Phase'), [
            (pre(row['name']), pre(row['type']), pre(row['phase'])) for row in data['receipt_fields']
        ]),
    ]
    emit(RASTER / 'docs/guide/reference/_generated/prepared-jpeg2000.md',
         'cugeo-raster/config/jpeg2000-prepared-contract-v1.json', '\n\n'.join(blocks))
    print('Raster prepared JPEG 2000:', len(data['rejection_reasons']), 'codes and', len(data['receipt_fields']), 'receipt fields')


class GeometrySurface(Surface):
    def trace(self, module, name, visited=frozenset()):
        if (module, name) == ('cugeo.geometry', '_rust'):
            return 'cugeo.geometry._rust', None, None
        if (module, name) == ('cugeo.geometry', 'QueryError'):
            return 'cugeo.geometry._rust.QueryError', None, None
        return super().trace(module, name, visited)

def geometry_python():
    inventory = import_source('raster_api_inspector', RASTER / 'tests/api/inspect_public_api.py')
    namespace = GEOMETRY / 'python/cugeo/geometry/__init__.py'
    declared = inventory.literal_all(namespace)
    tree = ast.parse(namespace.read_text(), filename=str(namespace))
    version = inventory.literal_assignment(tree, namespace, '__version__')
    if not isinstance(ast.literal_eval(version.value), str):
        raise ValueError('Geometry __version__ must be a literal string')
    names = [f'cugeo.geometry.{name}' for name in (*declared, '__version__')]
    error_alias = inventory.literal_assignment(tree, namespace, 'QueryError')
    if ast.unparse(error_alias.value) != '_rust.QueryError':
        raise ValueError('Geometry QueryError no longer aliases the native exception')
    surface = GeometrySurface(GEOMETRY / 'python')
    content, classes = surface.render(names)
    protocol_entries = []
    for name in names:
        module, _, symbol = name.rpartition('.')
        _, node, _ = surface.trace(module, symbol)
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name in {
                    '__array_ufunc__', '__arrow_c_schema__', '__arrow_c_device_array__',
                    '__arrow_c_device_stream__', '__arrow_c_stream__', '__getitem__',
                    '__len__', '__iter__', '__next__'
                }:
                    protocol_entries.append((pre(symbol), pre(surface.sig(member.name, member, method=True))))
    content += '\n\n## Generated class protocol declarations\n\n' + table(
        ('Class', 'Declaration'), protocol_entries)
    dest = GEOMETRY / 'docs/site/guide/reference/_generated/geometry-python-exports.md'
    emit(dest, 'the public bindings in cugeo-geometry/python/cugeo/geometry and their Python declarations',
         content)
    print(f'Geometry Python: {len(declared)} literal exports plus __version__, {classes} classes with direct public declarations')

def raster_native():
    header_tools = import_source('raster_header_inspector', RASTER / 'tests/abi/inspect_header.py')
    header = RASTER / 'include/cugeo/raster/raster.h'
    declarations = header_tools.signatures(header_tools.clean_header(header))
    symbols = [name for name, _ in declarations]
    if len(symbols) != len(set(symbols)):
        raise ValueError('duplicate Raster C declarations')
    content = '\n\n'.join([
        '## Generated C declaration index',
        'These declarations come from the installed public header '
        f'{pre("include/cugeo/raster/raster.h")}. Header SHA-256: {pre(sha(header))}. '
        'Use the feature and route references to check runtime availability.',
        table(('Symbol', 'C declaration'), [(pre(name), pre(signature)) for name, signature in declarations]),
    ])
    dest = RASTER / 'docs/guide/reference/_generated/raster-c-declarations.md'
    emit(dest, 'cugeo-raster/include/cugeo/raster/raster.h using tests/abi/inspect_header.py', content)
    print(f'Raster native: {len(declarations)} installed raster.h function declarations')


if __name__ == '__main__':
    geometry_tables()
    geometry_python()
    api_tables()
    raster_native()
    raster_jpeg()
    proj_registry()
