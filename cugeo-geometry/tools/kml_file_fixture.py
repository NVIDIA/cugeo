# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check test-owned KML inputs and full-row pinned LIBKML captures.

Owns tests/fixtures/kml: inputs and the captures of the locked pyogrio wheel and
bundled GDAL LIBKML driver, with all exposed contract fields and ordered ISO WKB.
`check` verifies input membership, bytes, stored reference answers and the
locked producer inventory without a reference service or a GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import filegdb_file_fixture as producer
import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/kml"
PIN = {"pyogrio": "0.13.0", "gdal": "3.12.4", "driver": "LIBKML"}

SCHEMA = ('<Schema id="s"><SimpleField name="integer" type="int"/>'
          '<SimpleField name="unsigned" type="uint"/><SimpleField name="fraction" type="double"/>'
          '<SimpleField name="flag" type="bool"/><SimpleField name="label" type="string"/></Schema>')


def corpus() -> dict[str, str]:
    point = '<Point><coordinates>1.25,-2.5</coordinates></Point>'
    line = '<LineString><coordinates>0,0 3,4 3,4 -2,1</coordinates></LineString>'
    polygon = ('<Polygon><outerBoundaryIs><LinearRing><coordinates>0,0 10,0 10,10 0,10 0,0</coordinates>'
               '</LinearRing></outerBoundaryIs><innerBoundaryIs><LinearRing><coordinates>2,2 2,4 4,4 4,2 2,2</coordinates>'
               '</LinearRing></innerBoundaryIs></Polygon>')
    rows = [
        '<Placemark id="ident-é"><name>A &amp; B &#x1F6F0;</name>'
        '<description><![CDATA[<b>& kept</b> <Placemark/>]]><!-- <Point/> --></description>'
        '<ExtendedData><Data name="text"><value>é 水 &quot;quoted&quot; &apos; &#10;line</value></Data>'
        '<SchemaData schemaUrl="#s"><SimpleData name="integer">-2147483648</SimpleData>'
        '<SimpleData name="unsigned">4294967295</SimpleData><SimpleData name="fraction">1.125</SimpleData>'
        '<SimpleData name="flag">true</SimpleData><SimpleData name="label">typed &amp; text</SimpleData>'
        '</SchemaData></ExtendedData>' + point + '</Placemark>',
        '<Placemark id=""><name/><description/><ExtendedData><Data name="text"><value/></Data></ExtendedData></Placemark>',
        '<Placemark><name>line</name>' + line + '</Placemark>',
        '<Placemark><name>hole</name>' + polygon + '</Placemark>',
        '<Placemark><name>multipoint</name><MultiGeometry>' + point + point + '</MultiGeometry></Placemark>',
        '<Placemark><name>multiline</name><MultiGeometry>' + line + '<LineString/>' + line + '</MultiGeometry></Placemark>',
        '<Placemark><name>multipolygon</name><MultiGeometry>' + polygon + '<Polygon/>' + polygon + '</MultiGeometry></Placemark>',
        '<Placemark><name>empty line</name><LineString/></Placemark>',
        '<Placemark><name>empty polygon</name><Polygon/></Placemark>',
        '<Placemark><name>duplicate</name>' + point + '</Placemark>',
        '<Placemark><name>duplicate</name>' + point + '</Placemark>',
    ]
    xml = lambda content: '<kml xmlns="http://www.opengis.net/kml/2.2">' + content + '</kml>\n'
    scalars = []
    for index, (boolean, integer, unsigned, real) in enumerate([
        ('TRUE', ' 7 ', ' 9 ', ' 2.5 '), ('yes', '3000000000', '4294967296', '-3.5tail'),
        (' true ', '-3000000000', '-1', '+.125'), ('false', '+8suffix', '9223372036854775808', '1e2'),
        ('FALSE', '', '', ''), ('no', '2147483647', '0', '0'), ('off', '-2147483648', '1', '-0'),
        ('0', '999999999999999999999999999', '18446744073709551615', '2'),
        (' 0 ', '-99999999999999999999999999', '-9223372036854775809', '3'),
        (' false ', 'words', 'words', 'words'), ('NO', '09', '+23suffix', '4'),
        ('OFF', '1.9', '1.9', '5'), ('2', '-1.9', '-1.9', '6'), ('-1', '\t12\n', '\t12\n', '\t7.5\n'),
        ('garbage', '13', '13', '8'), ('', '14', '14', '9'), (' ', '15', '15', '10'),
    ]):
        scalars.append(f'<Placemark><name>scalar {index}</name><ExtendedData><SchemaData schemaUrl="#s">'
                       f'<SimpleData name="flag">{boolean}</SimpleData><SimpleData name="integer">{integer}</SimpleData>'
                       f'<SimpleData name="unsigned">{unsigned}</SimpleData><SimpleData name="fraction">{real}</SimpleData>'
                       '</SchemaData></ExtendedData>' + point + '</Placemark>')
    return {
        "ordinary": xml('<Document><name>Features</name>' + SCHEMA + ''.join(rows) + '</Document>'),
        "layers": xml('<Document><name>Root</name><Placemark><name>root</name>' + point + '</Placemark>'
                      '<Folder><name>F</name><Folder><name>G</name><Placemark><name>inner</name>' + line + '</Placemark>'
                      '</Folder></Folder><Folder><name>F</name><Placemark><ExtendedData>'
                      '<Data name="folder_value"><value>only here</value></Data></ExtendedData></Placemark></Folder></Document>'),
        "namespace-identity": ('<?xml version="1.0"?><k:kml xmlns:k="http://www.opengis.net/kml/2.2" xmlns:q="urn:other">'
                       '<k:Document><k:name>Names</k:name><q:Placemark><q:Point/></q:Placemark>'
                       '<k:Placemark id="quoted&gt;value"><q:Point/><k:name>prefix</k:name>'
                       '<k:Point><k:coordinates><![CDATA[-1.25,2e1]]></k:coordinates></k:Point></k:Placemark>'
                       '<q:Folder xmlns:k="urn:shadow"><k:Placemark/></q:Folder></k:Document></k:kml>'),
        "namespaces": ('<?xml version="1.0"?><x:kml xmlns:x="http://www.opengis.net/kml/2.2">'
                       '<x:Document><x:name>Prefix</x:name><x:Placemark id="quoted&gt;value">'
                       '<x:name>prefix &amp; entity</x:name><x:description><![CDATA[& <Placemark>]]></x:description>'
                       '<x:Point><x:coordinates><![CDATA[-1.25,2e1]]></x:coordinates></x:Point>'
                       '</x:Placemark></x:Document></x:kml>'),
        "untyped": xml('<Document><Placemark><ExtendedData><Data name="text"><value>123</value></Data>'
                       '<Data name="empty"><value/></Data></ExtendedData>' + point + '</Placemark>'
                       '<Placemark><ExtendedData><Data name="text"><value>é &amp; 水</value></Data></ExtendedData></Placemark></Document>'),
        "elevation": xml('<Document><Placemark><name>altitude</name><Point><coordinates>12.125,45.25,-6.5</coordinates></Point></Placemark>'
                         '<Placemark><name>mixed dimensions</name><MultiGeometry><Point><coordinates>1,2</coordinates></Point>'
                         '<Point><coordinates>3,4,5</coordinates></Point></MultiGeometry></Placemark>'
                         '<Placemark><name>extra ordinates</name><Point><coordinates>1,2,3,4</coordinates></Point></Placemark></Document>'),
        "collections": xml('<Document><Placemark><name>mixed</name><MultiGeometry>' + point + line + '</MultiGeometry></Placemark>'
                           '<Placemark><name>nested</name><MultiGeometry><MultiGeometry>' + point + '</MultiGeometry>' + point + '</MultiGeometry></Placemark>'
                           '<Placemark><name>empty collection</name><MultiGeometry/></Placemark></Document>'),
        "empty-point": xml('<Document><Placemark><name>empty point</name><Point/></Placemark>'
                           '<Placemark><name>empty coordinates</name><Point><coordinates/></Point></Placemark>'
                           '<Placemark><name>blank coordinates</name><Point><coordinates> \t </coordinates></Point></Placemark></Document>'),
        "scalar-coercions": xml('<Document><name>Scalars</name>' + SCHEMA + ''.join(scalars) + '</Document>'),
        "schema-layers": xml('<Document>' + SCHEMA + '<Folder><name>Used</name><Placemark><ExtendedData>'
                             '<SchemaData schemaUrl="#s"><SimpleData name="integer">7</SimpleData></SchemaData>'
                             '</ExtendedData>' + point + '</Placemark></Folder><Folder><name>Unused</name><Placemark>'
                             + point + '</Placemark></Folder><Folder><name>Empty schema use</name><Placemark><ExtendedData>'
                             '<SchemaData schemaUrl="#s"/></ExtendedData></Placemark></Folder>'
                             '<Folder><name>Data only</name><Placemark><ExtendedData><Data name="integer"><value>9</value></Data>'
                             '<Data name="local"><value>text</value></Data></ExtendedData></Placemark></Folder></Document>'),
        "lenient-coordinates": xml('<Document><Placemark><name>extra tuples</name><Point><coordinates>1,2 3,4</coordinates></Point></Placemark>'
                                   '<Placemark><name>number prefix</name><Point><coordinates>1x,2</coordinates></Point></Placemark>'
                                   '<Placemark><name>spaced tuple</name><Point><coordinates> 1, 2 </coordinates></Point></Placemark></Document>'),
        "raw-description": xml('<Document><Placemark><name>markup</name><description>a<b>bold</b>c</description>' + point + '</Placemark>'
                               '<Placemark><name>attributes</name><description>a<b title="a&amp;b">bold &amp; text</b>c</description>' + point + '</Placemark>'
                               '<Placemark><name>comments</name><description>a<!--comment--><b/>c</description>' + point + '</Placemark>'
                               '<Placemark id="]]> "><name>cdata boundaries</name><description><![CDATA[a ]]]]><![CDATA[> b]]><!-- ]]> --></description>'
                               + point + '</Placemark></Document>'),
        "unnamed": xml('<Document><Placemark/><Folder><Placemark/></Folder><Folder><Placemark/></Folder></Document>'),
    }


def rejection_inputs():
    """Mixed per-occurrence faults with exact geometry from independent input coordinates."""
    import struct
    point = '<Point><coordinates>1.25,-2.5</coordinates></Point>'
    line = '<LineString><coordinates>0,0 3,4</coordinates></LineString>'
    empty = '<LineString><coordinates/></LineString>'
    point_wkb = struct.pack('<BIdd', 1, 1, 1.25, -2.5).hex()
    line_wkb = struct.pack('<BIIdddd', 1, 2, 2, 0.0, 0.0, 3.0, 4.0).hex()
    rows = [
        (1, point, 'é 水', point_wkb, 1, 0),
        (2, '<LineString><coordinates>bad,2</coordinates></LineString>', 'conversion', None, None, 23),
        (3, '<LineString><coordinates>1,2</coordinates></LineString>', 'decode', None, None, 7),
        (4, '', None, None, None, 0),
        (5, empty, '', struct.pack('<BII', 1, 2, 0).hex(), 0, 0),
        (6, point, 'é 水', point_wkb, 1, 0),
        (7, line, 'line', line_wkb, 2, 0),
    ]
    schema = '<Schema id="d"><SimpleField name="ordinal" type="int"/><SimpleField name="label" type="string"/></Schema>'
    for reverse in (False, True):
        selected = [rows[0], *(rows[1:3][::-1] if reverse else rows[1:3]), *rows[3:]]
        features, expected = [], []
        for ordinal, geometry, label, wkb, points, code in selected:
            identifier = ' id="repeat"' if ordinal != 4 else ''
            payload = '' if label is None else '<SimpleData name="label">' + label + '</SimpleData>'
            features.append(f'<Placemark{identifier}><name>same</name><ExtendedData><SchemaData schemaUrl="#d">'
                f'<SimpleData name="ordinal">{ordinal}</SimpleData>{payload}</SchemaData></ExtendedData>{geometry}</Placemark>')
            expected.append({'id': 'repeat' if identifier else None, 'Name': 'same', 'ordinal': ordinal,
                             'label': label, 'geometry': wkb, 'npoints': points, 'status': code})
        xml = '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Demand</name>' + schema + ''.join(features) + '</Document></kml>'
        yield {'name': f'mixed-{int(reverse)}', 'xml': xml, 'rows': expected, 'fatal': None}
        unsupported = xml.replace('</Document>', '<Placemark><Model/></Placemark></Document>')
        yield {'name': f'unsupported-{int(reverse)}', 'xml': unsupported, 'rows': expected, 'fatal': 25}
    yield {'name': 'coordinate-entity', 'xml': xml.replace('bad,2', '1,&unknown;'), 'rows': expected, 'fatal': 23}


def work_inputs(scales=(2048, 4096, 8192)):
    """Per family, the layer to read, one document per scale of its repeated unit, and whether its
    device work is linear in the document's bytes.

    Tokenizer families end in incomplete markup or hold markup inside a processing instruction,
    CDATA section or comment. Scope families nest Folders, namespace declarations and
    MultiGeometry elements, or give one element many attributes, one of them a duplicate expanded
    name. Nested namespaces also shadow the KML prefix in a closed sibling scope at each level.
    Long namespaces grow the attribute count and the length of one URI that two prefixes declare in
    different entity spellings, with or without a duplicate expanded name across the two prefixes.
    Inflated references grow the count of short declarations and the leading zeroes of one character
    reference in another declaration's URI. Inflated Data names and schema URLs grow the count of
    one Placemark's metadata keys and the leading zeroes of one character reference in its last
    Data name, which sorts before the others, or in the schemaUrl that every SimpleData key shares.
    A long schema URL grows the count of SimpleData keys and the length of the literal schemaUrl
    they share. An inflated Schema id grows the count of SimpleFields and the leading zeroes of one
    character reference in the id that they share.
    Expected outcomes come from an independent XML parser.
    """
    kml = '<kml xmlns="http://www.opengis.net/kml/2.2">'
    kept = '<Document><Placemark><name>kept</name></Placemark></Document></kml>'
    markup = '<a b="< <?q <![CDATA[ '
    families = {
        'quoted-tags': lambda n: kml + '<Document>' + '<a b="' * n,
        'open-tags': lambda n: kml + '<Document>' + '<a ' * n,
        'instructions': lambda n: kml + '<?p ' * n,
        'cdata-sections': lambda n: kml + '<Document><name>' + '<![CDATA[' * n,
        'comments': lambda n: kml + '<!-- ' * n,
        'markup-in-instruction': lambda n: kml + '<?p ' + (markup + '<!-- ') * n + '?>' + kept,
        'markup-in-cdata': lambda n: (kml + '<Document><Placemark><name>kept</name><description><![CDATA['
                                      + (markup + '<!-- ') * n + ']]></description></Placemark></Document></kml>'),
        'markup-in-comment': lambda n: kml + '<!-- ' + markup * n + '-->' + kept,
    }
    linear = set(families)
    folders = lambda n, open_folder, close: ''.join(open_folder(i) for i in range(n)) + close * n
    layer = lambda i, n: 'inner' if i == n - 1 else f'F{i}'
    attributes = lambda n: ' '.join(f'a{i}="{i}" p:a{i}="{i}"' for i in range(n))
    prefixed = kml[:-1] + ' xmlns:p="urn:p" xmlns:q="urn:p"><Document><Placemark '
    long_namespace = lambda n: (kml[:-1] + f' xmlns:p="urn:{"u&amp;" * (n // 4)}" xmlns:q="urn:{"u&#38;" * (n // 4)}">'
                                '<Document><Placemark ' + attributes(n))
    families.update({
        'nested-folders': lambda n: kml + '<Document>' + folders(
            n, lambda i: f'<Folder><name>{layer(i, n)}</name><Placemark><name>P{i}</name></Placemark>',
            '</Folder>') + '</Document></kml>',
        'nested-namespaces': lambda n: (
            '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:k="http://www.opengis.net/kml/2.2"><k:Document>'
            + folders(n, lambda i: (
                f'<k:Folder xmlns:q{i}="urn:q{i}"' + (' xmlns:k="http://www.opengis.net/kml/2.2"' if i % 2 else '')
                + f' k:level="{i}" q{i}:level="{i}"><k:name>{layer(i, n)}</k:name>'
                f'<q{i}:shadow xmlns:k="urn:shadow"><k:Placemark><k:name>S{i}</k:name></k:Placemark></q{i}:shadow>'
                f'<k:Placemark><k:name>P{i}</k:name></k:Placemark>'), '</k:Folder>') + '</k:Document></kml>'),
        'nested-multigeometry': lambda n: kml + '<Document><Placemark><name>multi</name>' + folders(
            n, lambda i: '<MultiGeometry><Point><coordinates>1,2</coordinates></Point>', '</MultiGeometry>')
            + '</Placemark></Document></kml>',
        'attributes': lambda n: prefixed + attributes(n) + '><name>kept</name></Placemark></Document></kml>',
        'duplicate-attributes': lambda n: (prefixed + attributes(n) + ' q:a0="0"><name>kept</name></Placemark>'
                                           '</Document></kml>'),
        'long-namespace': lambda n: long_namespace(n) + ' q:b="0"><name>kept</name></Placemark></Document></kml>',
        'long-namespace-duplicate': lambda n: (long_namespace(n) + ' q:a0="0"><name>kept</name></Placemark>'
                                               '</Document></kml>'),
        'inflated-reference': lambda n: (kml[:-1] + f' xmlns:z="urn:&#{"0" * (16 * n)}119;"><Document><Placemark '
                                         + ' '.join(f'xmlns:p{i}="urn:x"' for i in range(n))
                                         + '><name>kept</name></Placemark></Document></kml>'),
        'inflated-data-name': lambda n: (kml + '<Document><Placemark><name>kept</name><ExtendedData>'
                                         + ''.join(f'<Data name="d{i}"><value>{i}</value></Data>' for i in range(n))
                                         + f'<Data name="&#{"0" * (16 * n)}97;"><value>a</value></Data>'
                                         '</ExtendedData></Placemark></Document></kml>'),
        'inflated-schema-url': lambda n: (kml + '<Document><Placemark><name>kept</name><ExtendedData>'
                                          f'<SchemaData schemaUrl="#&#{"0" * (16 * n)}115;">'
                                          + ''.join(f'<SimpleData name="d{i}">{i}</SimpleData>' for i in range(n))
                                          + '</SchemaData></ExtendedData></Placemark></Document></kml>'),
        'long-schema-url': lambda n: (kml + '<Document><Placemark><name>kept</name><ExtendedData>'
                                      f'<SchemaData schemaUrl="#{"s" * (16 * n)}">'
                                      + ''.join(f'<SimpleData name="d{i}">{i}</SimpleData>' for i in range(n))
                                      + '</SchemaData></ExtendedData></Placemark></Document></kml>'),
        'inflated-schema-id': lambda n: (kml + f'<Document><Schema id="&#{"0" * (16 * n)}115;">'
                                         + ''.join(f'<SimpleField name="f{i}" type="string"/>' for i in range(n))
                                         + '</Schema><Placemark><name>kept</name></Placemark></Document></kml>'),
    })
    for name, build in families.items():
        yield {'family': name, 'layer': 'inner' if name in ('nested-folders', 'nested-namespaces') else '',
               'documents': [build(n) for n in scales], 'linear': name in linear}


def invalids() -> dict[str, tuple[str, int, bool]]:
    xml = lambda body: '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><name>kept</name>' + body + '</Placemark></Document></kml>'
    return {
        "truncated": (xml('<Point><coordinates>1,2</coordinates></Point>')[:-5], 23, False),
        "mismatched": (xml('<Point></LineString>'), 23, False),
        "unbound-prefix": (xml('<missing:Point/>'), 23, False),
        "external-entity": ('<!DOCTYPE kml SYSTEM "file:///absent"><kml/>', 23, False),
        "truncated-cdata": (xml('<description><![CDATA[broken'), 23, False),
        "cdata-terminator-in-text": (xml('<description>a ]]> b</description>'), 23, False),
        "invalid-entity": (xml('<description>&unknown;</description>'), 23, True),
        "invalid-coordinate-entity": (xml('<Point><coordinates>1,&unknown;</coordinates></Point>'), 23, True),
    }


def capabilities() -> dict[str, tuple[str, int, bool]]:
    return {"unsupported-model": ('<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><name>kept</name>'
                                   '<Model/></Placemark></Document></kml>', 25, True)}


def manifest_sets() -> dict:
    return {FIXTURE: {"cases": list(corpus()), "invalid": list(invalids()), "capabilities": list(capabilities())}}


def consumer_sql(rows: list) -> str:
    expressions = ["NULL::geometry" if row['wkb'] is None else
                   "ST_GeomFromWKB(decode('" + row['wkb'] + "','hex'),4326)" for row in rows]
    values = ','.join(f"({i},{expression})" for i, expression in enumerate(expressions))
    return ("SELECT json_agg(json_build_object('npoints',ST_NPoints(g),'area',ST_Area(g),'length',ST_Length(g)) ORDER BY i) "
            "FROM (VALUES " + values + ") AS v(i,g)")


def capture_sql(manifest: dict) -> str:
    layers = []
    for case in manifest['cases']:
        if case['name'] == 'namespace-identity':
            layers.extend(manifest['reference_defects'][case['name']]['observed_layers'])
        layers.extend(case['layers'])
    for case in manifest['invalid'] + manifest['capabilities']:
        layers.extend(case['reference'].get('layers', []))
    return '\n'.join(consumer_sql(layer['rows']) for layer in layers if layer['rows']) + '\n'


def check() -> dict:
    manifest = json.loads((FIXTURE / 'manifest.json').read_text())
    manifest_cases.check(FIXTURE / 'manifest.json', manifest_sets()[FIXTURE])
    if manifest['pin'] != PIN: raise ValueError('KML oracle pin differs')
    identity = manifest['producer']
    expected_versions = {**PIN, 'gdal_release': PIN['gdal'], 'geos': [3, 14, 1],
                         **{name: producer._locked_package(name)['version'] for name in ('pyarrow', 'shapely')}}
    if (set(identity) != {*expected_versions, 'artifacts'} or
            any(identity[name] != value for name, value in expected_versions.items()) or
            not any(identity['artifacts'] == entry['artifacts'] for entry in producer._wheel_inventories().values())):
        raise ValueError('KML current-lock producer identity differs')
    expected = {name + '.kml': xml.encode() for name, xml in corpus().items()}
    expected.update({name + '.kml': xml.encode() for name, (xml, _, _) in invalids().items()})
    expected.update({name + '.kml': xml.encode() for name, (xml, _, _) in capabilities().items()})
    oracle_manifest.check(FIXTURE, manifest, names=expected, rendered=expected, capture=lambda: capture_sql(manifest))
    return manifest




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=['check'])
    args = parser.parse_args()
    check()
    print('PASS KML fixture ' + args.command)


if __name__ == '__main__':
    main()
