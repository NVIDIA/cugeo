# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check tests/fixtures/osm_pbf: tiny encoded inputs and their retained locked GDAL Arrow rows.

Check verifies stored reference/producer identity, corpus membership,
capture SQL and every input/output hash without importing the producer. No external dataset is consumed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import oracle_manifest
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/osm_pbf'
CONF = 'a0e81bb3a04086b2440558774bf41ccd693191e5978d8f7f1be79a0441e5f198'
LAYERS = ('points', 'lines', 'multilinestrings', 'multipolygons', 'other_relations')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def varint(n):
    n &= (1 << 64) - 1
    data = bytearray()
    while n >= 128:
        data.append((n & 127) | 128)
        n >>= 7
    data.append(n)
    return bytes(data)


def zz(n):
    return (n << 1) ^ (n >> 63)


def scalar(f, n):
    return varint(f << 3) + varint(n)


def field(f, data):
    if isinstance(data, str):
        data = data.encode()
    return varint(f << 3 | 2) + varint(len(data)) + data


def packed(f, values, split=False):
    values = list(values)
    if split:
        return b''.join(field(f, varint(v)) if i % 2 else scalar(f, v)
                        for i, v in enumerate(values))
    return field(f, b''.join(map(varint, values)))


def delta(values):
    return [((v - p + (1 << 63)) % (1 << 64)) - (1 << 63)
            for v, p in zip(values, [0, *values[:-1]])]


class Block:
    def __init__(self, *, dense=False, split=False, unknown=False, dense_fragments=False, granularity=100,
                 lon_offset=0, lat_offset=0):
        self.strings = ['']
        self.nodes, self.ways, self.relations = [], [], []
        self.dense, self.split, self.unknown = dense, split, unknown
        self.dense_fragments = dense_fragments
        self.granularity, self.lon_offset, self.lat_offset = granularity, lon_offset, lat_offset

    def sid(self, text):
        if text not in self.strings:
            self.strings.append(text)
        return self.strings.index(text)

    def tags(self, tags):
        if not tags:
            return b''
        return (packed(2, [self.sid(k) for k in tags], self.split) +
                packed(3, [self.sid(v) for v in tags.values()], self.split))

    def node(self, identifier, x, y, **tags):
        self.nodes.append((identifier, x, y, tags))

    def way(self, identifier, refs, **tags):
        self.ways.append(field(3, scalar(1, identifier) + self.tags(tags) +
                               packed(8, map(zz, delta(refs)), self.split)))

    def relation(self, identifier, members, **tags):
        self.relations.append(field(4, scalar(1, identifier) + self.tags(tags) +
            packed(8, [self.sid(m[2]) for m in members], self.split) +
            packed(9, map(zz, delta([m[1] for m in members])), self.split) +
            packed(10, [m[0] for m in members], self.split)))

    def encode(self):
        if self.dense:
            tags = []
            for _, _, _, t in self.nodes:
                for k, v in t.items():
                    tags += [self.sid(k), self.sid(v)]
                tags.append(0)
            parts = [packed(f, map(zz, delta([n[i] for n in self.nodes])), self.split)
                     for f, i in ((1, 0), (8, 2), (9, 1))]
            parts.append(packed(10, tags, self.split))
            nodes = (b''.join(field(2, part) for part in parts) if self.dense_fragments
                     else field(2, b''.join(parts)))
        else:
            nodes = b''.join(field(1, scalar(1, zz(i)) + self.tags(tags) +
                                  scalar(8, zz(y)) + scalar(9, zz(x)) +
                                  (field(8, b'unknown wire') + varint(2 << 3 | 5) + b'abcd' if self.unknown else b''))
                             for i, x, y, tags in self.nodes)
        strings = field(1, b''.join(field(1, s) for s in self.strings) +
                        (scalar(1, 17) if self.unknown else b''))
        groups = b''.join(field(2, g) for g in (nodes, b''.join(self.ways), b''.join(self.relations)) if g)
        extra = (scalar(123, 456) + field(17, 'unknown wire') + field(124, 'unknown') + varint(125 << 3 | 1) + b'12345678' +
                 varint(126 << 3 | 5) + b'abcd' + varint(127 << 3 | 3) + scalar(1, 99) +
                 varint(127 << 3 | 4)) if self.unknown else b''
        return strings + groups + scalar(17, self.granularity) + scalar(19, self.lat_offset) + scalar(20, self.lon_offset) + extra


def blob(kind, data, codec='raw'):
    body = field(1, data) if codec == 'raw' else scalar(2, len(data)) + field(3, zlib.compress(data))
    header = field(1, kind) + scalar(3, len(body))
    return len(header).to_bytes(4, 'big') + header + body


def file(blocks, codec='raw', header_codec='raw', features=('OsmSchema-V0.6', 'DenseNodes')):
    h = b''.join(field(4, f) for f in features) + field(16, 'cuGeo generated oracle input')
    return blob('OSMHeader', h, header_codec) + b''.join(blob('OSMData', b.encode(), codec) for b in blocks)


def framing_unknown():
    chunks=[]
    for kind,payload in [('OSMHeader',scalar(4,17)+field(4,'OsmSchema-V0.6')),
                         ('OSMData',baseline()[0].encode())]:
        unknown_group=varint(99 << 3 | 3)+field(1,'ignored')+varint(99 << 3 | 4)
        body=scalar(1,17)+field(2,'unknown wire')+scalar(3,42)+unknown_group+field(1,payload)
        header=scalar(1,7)+field(1,kind)+field(3,'ignored')+scalar(3,len(body))
        chunks.append(len(header).to_bytes(4,'big')+header+body)
    return b''.join(chunks)


def baseline(**kwargs):
    b = Block(**kwargs)
    for i, (x, y) in enumerate(((1,1),(5,1),(5,5),(1,5),(2,2),(2,3),(3,3),(3,2)), 1):
        b.node(i, x * 10_000_000, y * 10_000_000,
               **({'name': 'Tagged', 'custom': 'a"b\\c', 'empty': ''} if i == 1 else {}))
    b.node(20, 0, 0, name='Origin')
    b.node(21, 10_000_000, 0)
    b.node(22, 0, 10_000_000)
    b.node(23, 8_000_000, 8_000_000, source='ignored')
    b.way(100, [1, 2], highway='residential', name='Road', layer='-2', bridge='yes', railway='rail')
    b.way(101, [1, 2, 3, 4, 1], building='yes', name='Outer')
    b.way(102, [5, 6, 7, 8, 5])
    b.way(103, [20, 21, 22], highway='service', name='Origin road')
    b.way(104, [1, 2, 3, 4, 1], landuse='meadow', name='Standalone')
    b.relation(1000, [(1, 101, 'outer'), (1, 102, 'inner')], type='multipolygon', name='With hole', building='yes')
    b.relation(1001, [(1, 100, 'backward'), (1, 103, 'forward')], type='route', name='Route')
    b.relation(1002, [(0, 1, 'label'), (1, 100, '')], type='site', name='Site')
    return [b]


def topology():
    b = Block()
    for i, (x,y) in enumerate(((1,1),(4,1),(4,4),(1,4),(2,2),(2,3),(3,3),(3,2)), 1):
        b.node(i,x*10_000_000,y*10_000_000)
    b.way(10,[1,2],highway='service',name='Resolved')
    b.way(11,[1,999,2],highway='road',name='Missing intermediate')
    b.way(12,[1,2,3,4,1],building='yes',name='Inherited',custom='value')
    b.way(13,[5,6,7,8,5])
    b.way(14,[1,2,3])
    b.way(15,[1,4,3])
    b.way(16,[1,2,3,4,1],building='yes',name='Surviving incomplete outer')
    b.relation(100,[(1,12,'outer'),(1,13,'inner')],type='multipolygon')
    b.relation(101,[(1,12,'outer'),(1,999,'outer')],type='multipolygon',name='Missing outer')
    b.relation(102,[(1,10,''),(1,999,'')],type='route',name='Partial route')
    b.relation(103,[(1,14,'outer'),(1,15,'outer')],type='boundary',name='Chained')
    b.relation(104,[(1,16,'outer'),(1,999,'outer')],type='multipolygon',name='Incomplete only')
    return [b]


def classification():
    b=Block()
    for i,(x,y) in enumerate(((1,1),(3,1),(3,3),(1,3)),1):
        b.node(i,x*10_000_000,y*10_000_000)
    for i,tags in enumerate(({'building':'no'}, {'building':'yes','area':'no'}, {'highway':'platform'},
                             {'area':'yes'}, {'source':'survey'}, {'created_by':'ignored'},
                             {'waterway':'river'}, {'public_transport':'platform'}),10):
        b.way(i,[1,2,3,4,1],**tags)
    return [b]


def nesting():
    b=Block()
    coords=((1,1),(10,1),(10,10),(1,10),(2,2),(2,8),(8,8),(8,2),
            (3,3),(4,3),(4,4),(3,4),(20,20),(22,20),(22,22),(20,22))
    for i,(x,y) in enumerate(coords,1):
        b.node(i,x*10_000_000,y*10_000_000)
    b.way(10,[1,2,3,4,1],building='yes',name='Empty role outer')
    b.way(11,[5,6,7,8,5])
    b.way(12,[9,10,11,12,9])
    b.way(13,[13,14,15,16,13])
    b.relation(100,[(1,10,''),(1,11,'inner'),(1,12,'outer'),(1,13,'outer')],type='multipolygon')
    return [b]


def crossblock(dense=False):
    a=Block(dense=dense);a.node(-1,30_000_000,40_000_000);a.node(-(1<<63),10_000_000,20_000_000,name='Minimum')
    b=Block(dense=dense);b.node(1<<50,50_000_000,60_000_000,name='Sparse')
    b.way(-7,[-1,-(1<<63)],highway='service')
    b.way((1<<63)-1,[-1,1<<50],highway='primary')
    c=Block();c.relation(-11,[(1,-7,''),(1,(1<<63)-1,'backward')],type='route')
    return [a,b,c]


def grid_strides(split=True):
    nodes=Block(dense=True)
    for i,(x,y) in enumerate(((1,1),(2,1),(2,2),(1,2)),1):
        nodes.node(i,x*10_000_000,y*10_000_000)
    blocks=[nodes]
    for i in range(257):
        b=Block(dense=i%2==0)
        b.node(1000+i,10_000_000+i,20_000_000+i,**({'name':str(i)} if i%128==0 else {}))
        blocks.append(b)
    for i in range(257):
        b=Block(split=split and i%2==0)
        b.way(10000+2*i,[1,2,3,4,1],building='yes')
        b.way(10001+2*i,[1,2],highway='service')
        blocks.append(b)
    for i in range(257):
        b=Block(split=split and i%2==0)
        b.relation(20000+2*i,[(1,10000+2*i,'outer')],type='multipolygon')
        b.relation(20001+2*i,[(1,10001+2*i,''),(1,10001+2*i,'backward')],type='route')
        blocks.append(b)
    return blocks


def duplicates():
    a=Block()
    a.node(1,10_000_000,10_000_000,name='First node')
    a.node(2,30_000_000,10_000_000)
    a.node(3,30_000_000,30_000_000)
    a.way(10,[1,2],highway='service',name='First way')
    a.relation(100,[(1,10,'')],type='route',name='First relation')
    b=Block()
    b.node(1,20_000_000,20_000_000,name='Second node')
    b.way(10,[2,3],highway='primary',name='Second way')
    b.relation(100,[(1,10,''),(1,10,'')],type='route',name='Second relation')
    return [a,b]


def membership():
    b=Block()
    b.node(1,10_000_000,10_000_000)
    b.node(2,30_000_000,10_000_000)
    b.node(3,30_000_000,30_000_000);b.node(4,10_000_000,30_000_000)
    b.way(10,[1,2],highway='service')
    b.way(11,[1,2,3,4,1],building='yes')
    b.way(12,[998,997])
    b.way(13,[1,998])
    b.relation(200,[(0,1,'label')],type='site',name='Node member')
    b.relation(201,[(1,10,'')],type='site',name='Way member')
    b.relation(202,[(1,999,'')],type='site',name='Missing way')
    b.relation(203,[(2,201,'')],type='route_master',name='Only relation')
    b.relation(204,[(0,1,''),(0,999,''),(1,999,'')],type='site',name='Partial nodes')
    b.relation(205,[(0,999,'')],type='site',name='Missing node')
    b.relation(206,[(1,11,'outer')],type='multipolygon',name='Repeated outer A')
    b.relation(207,[(1,11,'outer')],type='multipolygon',name='Repeated outer B')
    b.relation(208,[(1,12,'')],type='site',name='Zero-coordinate way')
    b.relation(209,[(1,13,'')],type='site',name='One-coordinate way')
    b.relation(210,[(1,13,''),(0,1,'label')],type='site',name='Short way and resolved node')
    return [b]


def after_empty(include_empty=True):
    b=Block();b.node(1,10_000_000,20_000_000)
    if include_empty:b.relation(101,[],type='site')
    b.relation(102,[(0,1,'')],type='site',name='Resolved after empty')
    return [b]


def short_rings(refs,relation=False):
    b=Block()
    for i,(x,y) in enumerate(((1,1),(3,1),(1,3),(2,3),(3,3)),1):
        b.node(i,x*10_000_000,y*10_000_000)
    b.way(10,refs,**({} if relation else {'building':'yes','name':'Short ring'}))
    b.way(20,[3,4,5,3],building='yes',name='Four-coordinate collinear control')
    if relation:b.relation(100,[(1,10,'outer')],type='multipolygon',name='Short relation')
    return [b]


def geometry_sql(row):
    raw=row['geometry'];bytes.fromhex(raw)
    return f"SELECT ST_NPoints(ST_GeomFromWKB(decode('{raw}','hex')))"


def consumer_sql(rows):
    values=','.join(f"({i},decode('{row['geometry']}','hex'))" for i,row in enumerate(rows))
    return ("WITH inputs(i,b) AS (VALUES "+values+") SELECT json_agg(json_build_array(i,"
            "ST_NPoints(g),ST_Area(g),ST_Length(g)) ORDER BY i) FROM "
            "(SELECT i,ST_GeomFromWKB(b,4326) g FROM inputs) t")


def capture_sql(manifest):
    queries=[]
    for case in manifest['cases']:
        layers=json.loads((FIXTURE/case['rows']).read_text())
        if case['group']=='invalid-geometry':
            queries.extend(geometry_sql(row) for row in layers['multipolygons']['rows'])
        else:
            queries.extend(consumer_sql(layers[name]['rows']) for name in LAYERS
                           if name!='other_relations' and layers[name]['rows'])
    return '\n'.join(queries)+'\n'


def offset():
    b=Block(granularity=1000,lon_offset=2_000_000_000,lat_offset=-1_000_000_000)
    b.node(1,123456,654321,name='Offset');return [b]


def corpus():
    return {
      'ordinary-raw': ('core',file(baseline())),
      'ordinary-zlib': ('core',file(baseline(),'zlib','zlib')),
      'dense-split': ('wire',file(baseline(dense=True,split=True,unknown=True),'zlib')),
      'ordinary-split': ('wire',file(baseline(split=True,unknown=True))),
      'framing-unknown': ('wire',framing_unknown()),
      'dense-fragments': ('wire',file(baseline(dense=True,dense_fragments=True,split=True,unknown=True),'zlib')),
      'relations': ('topology',file(topology(),'zlib')),
      'duplicate-ids': ('topology',file(duplicates(),'zlib')),
      'membership': ('topology',file(membership())),
      'after-empty': ('topology',file(after_empty())),
      'classification': ('topology',file(classification())),
      'nesting': ('topology',file(nesting(),'zlib')),
      'signed-crossblock': ('wire',file(crossblock(),'zlib')),
      'dense-signed': ('wire',file(crossblock(dense=True),'zlib')),
      'offsets': ('wire',file(offset())),
      'short-standalone': ('invalid-geometry',file(short_rings([1,2,1]))),
      'short-relation': ('invalid-geometry',file(short_rings([1,2,1],True))),
      'short-missing': ('invalid-geometry',file(short_rings([1,999,1]))),
      'short-relation-missing': ('invalid-geometry',file(short_rings([1,999,1],True))),
      'short-repeated': ('invalid-geometry',file(short_rings([1,1,1]))),
      'empty': ('core',file([])),
      'grid-strides': ('grid',file(grid_strides(),'zlib')),
    }


def manifest_sets():
    return {FIXTURE: {'cases': list(corpus())}}


def check():
    from manifest_cases import problems
    data=json.loads((FIXTURE/'manifest.json').read_text())
    errors=problems(data,manifest_sets()[FIXTURE])
    if errors or data['osmconf_sha256']!=CONF or data['configuration']!={'OSM_USE_CUSTOM_INDEXING':'NO'}:
        raise ValueError((errors,'configuration identity differs'))
    from filegdb_file_fixture import _check_reference
    _check_reference({**data['producer'],'driver':'OpenFileGDB'},live=True)
    expected={name+'.osm.pbf':content for name,(_,content) in corpus().items()}
    names={*expected,*(name+'.rows.json' for name in corpus())}
    oracle_manifest.check(FIXTURE,data,names=names,rendered=expected,capture=lambda:capture_sql(data))
    for case in data['cases']:
        tier,content=corpus()[case['name']]
        path=FIXTURE/(case['name']+'.osm.pbf')
        if content!=path.read_bytes() or sha(content)!=case['sha256'] or tier!=case['group']:
            raise ValueError(f'input differs: {path}')
        rows=json.loads((FIXTURE/case['rows']).read_text())
        if sha((FIXTURE/case['rows']).read_bytes())!=case['rows_sha256'] or set(rows)!=set(LAYERS):
            raise ValueError(f'oracle rows differ: {path}')
    print(f'PASS {len(data["cases"])} OSM PBF inputs and complete oracle row sets')


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0]);parser.add_argument('command',choices=('check',));parser.parse_args()
    check()


if __name__=='__main__':
    main()
