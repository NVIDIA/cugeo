#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier embedded metadata fixtures and GDAL 3.8.4 snapshots.

The tiny classic TIFF encoder supplies bytes, not expected metadata. GDAL
opens each IFD independently; PAM and derived subdataset discovery are excluded.
Malformed admitted XML/roles have native IO_ERROR expectations from the contract.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "tests/data/dataset_metadata"


def tiff(images):
    """Encode source-order UInt8 image directories with optional embedded text."""
    offsets, cursor = [], 8
    for image in images:
        tags = 10 + ("xml" in image) + ("matrix" in image) + ("role" in image) + len(image.get("extra_tags", []))
        offsets.append(cursor)
        cursor += 2 + 12 * tags + 4
    result = bytearray(cursor)
    result[:8] = struct.pack("<2sHI", b"II", 42, 8)
    for index, (offset, image) in enumerate(zip(offsets, images)):
        bands = image.get("bands", 2)
        tags = [(256, 4, 1, 8), (257, 4, 1, 6), (258, 3, 1, 8),
                (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 0),
                (277, 3, 1, bands), (278, 4, 1, 6), (279, 4, 1, 8*6*bands),
                (284, 3, 1, 1)]
        for key, tag, field, payload in (
                ("xml", 42112, 2, lambda x: (x if isinstance(x, bytes) else x.encode())+b"\0"),
                ("matrix", 34264, 12, lambda x: struct.pack("<16d", *x))):
            if key in image:
                data = payload(image[key])
                tags.append((tag, field, len(data) if field == 2 else 16, len(result)))
                result.extend(data)
        for tag, field, data in image.get("extra_tags", []):
            value = int.from_bytes(data.ljust(4, b"\0"), "little") if len(data) <= 4 else len(result)
            tags.append((tag, field, len(data), value))
            if len(data) > 4:
                result.extend(data)
        if "role" in image:
            tags.append((254, 4, 1, image["role"]))
        tags = [(tag, field, count, len(result) if tag == 273 else value)
                for tag, field, count, value in tags]
        result.extend(bytes(8*6*bands))
        struct.pack_into("<H", result, offset, len(tags))
        for i, tag in enumerate(sorted(tags)):
            struct.pack_into("<HHII", result, offset+2+12*i, *tag)
        struct.pack_into("<I", result, offset+2+12*len(tags),
                         offsets[index+1] if index+1 < len(offsets) else 0)
    return bytes(result)


def sources():
    xml = '''<GDALMetadata>
<Item name="héllo">a=b&amp;lt;&amp;amp;&amp;gt;&amp;quot;雪</Item>
<Item name="empty"></Item><Item name="dup">first</Item><Item name="dup">last=x</Item>
<Item name="payload" domain="xmlish">x=y</Item>
<Item name="Z" domain="science">µ=3</Item><Item name="A" domain="science">one</Item>
<Item name="doc" domain="xml:embedded">&amp;lt;root a=&amp;quot;é&amp;quot;/&amp;gt;</Item>
<Item name="doc" domain="xml:empty"></Item>
<Item name="empty" domain="empty-domain"></Item>
<Item name="a&amp;b" domain="科研&amp;map">value=é</Item>
<Item name="band" sample="0" domain="science">first=1</Item>
<Item name="band" sample="1" domain="science">second=2</Item>
<Item name="SCALE" sample="0" role="scale">0.25</Item>
<Item name="OFFSET" sample="1" role="offset">-2</Item>
<Item name="DESCRIPTION" sample="0" role="description">Bänd &amp;amp; 雪</Item>
<Item name="DESCRIPTION" sample="1" role="description"></Item>
<Item name="UNITTYPE" sample="0" role="unittype">m</Item>
<Item name="UNITTYPE" sample="1" role="unittype"></Item>
</GDALMetadata>'''
    rotated = [2, .5, 0, 100, -.25, -3, 0, 200, 0, 0, 1, 0, 0, 0, 0, 1]
    cases = {
        "domains": ([{"xml": xml}], None),
        "absent": ([{}], None),
        "empty": ([{"xml": "<GDALMetadata/>"}], None),
        "directories": ([{"xml": xml, "matrix": rotated}, {"xml": '<GDALMetadata><Item name="DESCRIPTION" sample="1" role="description">other</Item><Item name="id" domain="second">2</Item></GDALMetadata>', "role": 1}, {"bands": 1, "role": 4}], None),
        "duplicate_text": ([{"xml": '<GDALMetadata><Item name="DESCRIPTION" sample="0" role="description">first</Item><Item name="DESCRIPTION" sample="0" role="description">last</Item></GDALMetadata>'}], None),
        "duplicate_scale": ([{"xml": '<GDALMetadata><Item name="SCALE" sample="0" role="scale">1</Item><Item name="SCALE" sample="0" role="scale">2</Item></GDALMetadata>'}], 4),
        "malformed": ([{"xml": '<GDALMetadata><Item name="x">broken</GDALMetadata>'}], 4),
        "malformed_number": ([{"xml": '<GDALMetadata><Item name="SCALE" sample="0" role="scale">not-a-number</Item></GDALMetadata>'}], 4),
        "external_entity": ([{"xml": '<!DOCTYPE GDALMetadata [<!ENTITY x SYSTEM "file:///nonexistent">]><GDALMetadata><Item name="x">&x;</Item></GDALMetadata>'}], 4),
        "unsupported_sample": ([{"native_divergence": {"reason": "GDAL ignores out-of-range sample roles; native preserves unsupported association for every affected band.", "bands": [{"image": 0, "bidx": n, "description": "unsupported", "scale": "unsupported"} for n in (1, 2)]}, "xml": '<GDALMetadata><Item name="SCALE" sample="10" role="scale">1</Item><Item name="DESCRIPTION" sample="10" role="description">x</Item></GDALMetadata>'}], None),
        "role_case": ([{"xml": '<GDALMetadata><Item name="SCALE" sample="0" role="SCALE">2</Item><Item name="DESCRIPTION" sample="1" role="DESCRIPTION">Upper</Item><Item name="A" domain="case">first</Item><Item name="a" domain="case">last</Item><Item name="b" domain="case">middle</Item><Item name="Z" domain="case">end</Item></GDALMetadata>'}], None),
        "malformed_utf8": ([{"xml": b'<GDALMetadata><Item name="x">\xff</Item></GDALMetadata>'}], 4),
        "malformed_nul": ([{"xml": b'<GDALMetadata><Item name="x">a\0b</Item></GDALMetadata>'}], 4),
    }
    cases.update({
        "domain_case": ([{"bands": 1, "xml": '<GDALMetadata><Item name="x" domain="Foo">1</Item><Item name="y" domain="FOO">2</Item><Item name="doc" domain="XML:up">&amp;lt;a/&amp;gt;</Item><Item name="INTERLEAVE" domain="image_structure">wrong</Item><Item name="AB" domain="punctuation">1</Item><Item name="A_B" domain="punctuation">2</Item><Item name="A[B" domain="punctuation">3</Item><Item name="Ab" domain="punctuation">4</Item></GDALMetadata>'}], None),
        "ascii_multistring": ([{"bands": 1, "extra_tags": [(270, 2, b"first\0second\0")]}], None),
        "ascii_latin1": ([{"bands": 1, "extra_tags": [(270, 2, b"caf\xe9X\0")], "native_divergence": {"reason": "The Unicode catalog cannot represent libtiff's non-UTF-8 text bytes.", "domains": [{"image": 0, "bidx": 0, "name": "", "status": "unsupported"}]}}], None),
        "xmp_raw": ([{"bands": 1, "extra_tags": [(700, 1, b"plain text a < b\0ignored")]}], None),
        "xmp_latin1": ([{"bands": 1, "extra_tags": [(700, 1, b"caf\xe9X\0")], "native_divergence": {"reason": "Raw non-UTF-8 TIFF XMP cannot be copied as a Unicode catalog string.", "domains": [{"image": 0, "bidx": 0, "name": "xml:XMP", "status": "unsupported", "kind": "xml"}]}}], None),
        "colorinterp_roles": ([{"bands": 2, "xml": '<GDALMetadata><Item name="BK" sample="0">first</Item><Item name="COLORINTERP" sample="0" role="colorinterp">Red</Item><Item name="BK" sample="1">second</Item><Item name="COLORINTERP" sample="1" role="COLORINTERP">Undefined</Item></GDALMetadata>'}], None),
    })
    return cases


def json_value(value):
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    return value


def facts(owner):
    source_names = owner.GetMetadataDomainList() or []
    names = [name for name in source_names if name not in ("", "DERIVED_SUBDATASETS")]
    domains = []
    queries = ["", *names]
    if "IMAGE_STRUCTURE" not in queries:
        queries.append("IMAGE_STRUCTURE")
    for name in queries:
        value = owner.GetMetadata(name)
        if not value and name not in source_names:
            continue
        # GDAL's dictionary wrapper discards native list order; both are pinned.
        raw = owner.GetMetadata_List(name) or []
        if name[:4].upper() == "XML:":
            value = raw
        domains.append({"name": name, "listed": name in names, "values": value, "raw": raw})
    result = {"domains": domains, "names": names}
    if hasattr(owner, "GetUnitType"):
        result.update(description=owner.GetDescription() or None, unit=owner.GetUnitType() or None,
                      scale=owner.GetScale(), offset=owner.GetOffset())
    return json_value(result)


def jpeg2000_sources(directory, gdal):
    import ctypes as ct
    codec = ct.CDLL("libopenjp2.so.7")
    codec.opj_version.restype = ct.c_char_p
    if codec.opj_version() != b"2.5.0":
        raise RuntimeError("metadata fixtures require OpenJPEG 2.5.0")
    xml = '''<GDALMultiDomainMetadata>
<Metadata><MDI key="plain">雪=é&amp;X</MDI><MDI key="empty"/></Metadata>
<Metadata domain="science"><MDI key="Z">µ=3</MDI><MDI key="A">one</MDI></Metadata>
<Metadata domain="xmlish"><MDI key="Z">first=1</MDI><MDI key="A">second=2</MDI></Metadata>
<Metadata domain="xml:payload" format="xml"><root a="é">x=y&amp;z</root></Metadata>
<Metadata domain="xml:namespace" format="xml"><root xmlns:x="urn:example" a='one &amp; two'><x:child v="&quot;"/></root></Metadata>
<Metadata domain="xml:mixed" format="xml"><root>Hello<child/>there</root></Metadata>
<Metadata domain="xml:empty" format="xml"><root/></Metadata>
<Metadata domain="xml:comment" format="xml"><root><!--comment--><a><![CDATA[x=y&z]]></a></root></Metadata>
</GDALMultiDomainMetadata>'''.encode()
    raw = '<extra a="x=y">Unicode 雪</extra>'.encode()
    xmp = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><label>é=雪&amp;x</label></x:xmpmeta>'.encode()
    def box(kind, data):
        return struct.pack(">I4s", len(data)+8, kind)+data
    for name, bands, georef in (("jp2_domains", 3, False), ("jp2_georeference", 1, True), ("jp2_xml_declared", 1, False), ("jp2_unknown_uuid", 1, False)):
        source = gdal.GetDriverByName("MEM").Create("", 12, 8, bands, gdal.GDT_UInt16)
        for band in range(bands):
            pixels = struct.pack("<96H", *(band*100+i for i in range(96)))
            source.GetRasterBand(band+1).WriteRaster(0, 0, 12, 8, pixels)
        if georef:
            source.SetGeoTransform([100, 2, .5, 200, -.25, -3])
            source.SetProjection('EPSG:32631')
        path = directory / (name+".jp2")
        target = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), source, options=[
            "REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2", "YCC=NO",
            "GeoJP2="+("YES" if georef else "NO"), "GMLJP2=NO"])
        target = None
        source = None
        if not georef:
            payload = b'<?xml version="1.0"?>'+xml if name == "jp2_xml_declared" else xml
            path.write_bytes(path.read_bytes()+box(b"xml ", payload)+box(b"xml ", raw)+box(b"uuid", bytes.fromhex("be7acfcb97a942e89c71999491e3afac")+xmp))
        if name == "jp2_unknown_uuid":
            path.write_bytes(path.read_bytes()+box(b"uuid", b"\x01"*16+b"opaque metadata"))
        data = path.read_bytes()
        owner = gdal.Open(str(path))
        yield {"path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "native_error": None,
               "native_discovery": "unavailable" if name == "jp2_unknown_uuid" else "present",
               "driver": "JP2OpenJPEG", "images": [{"dataset": facts(owner), "bands": [facts(owner.GetRasterBand(n+1)) for n in range(bands)]}],
               "transform": owner.GetGeoTransform(can_return_null=True)}


def regression_sources(directory, gdal):
    def observe(path, divergence=None, error=None):
        owner = gdal.Open(str(path))
        images = [{"dataset": facts(owner), "bands": [facts(owner.GetRasterBand(n+1)) for n in range(owner.RasterCount)]}]
        if path.suffix == ".tif":
            data = path.read_bytes()
            offset = struct.unpack_from("<I", data, 4)[0]
            while offset:
                count = struct.unpack_from("<H", data, offset)[0]
                offset = struct.unpack_from("<I", data, offset+2+12*count)[0]
                if offset:
                    image = gdal.Open(f"GTIFF_DIR:off:{offset}:{path}")
                    images.append({"dataset": facts(image), "bands": [facts(image.GetRasterBand(n+1)) for n in range(image.RasterCount)]})
        record = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "native_error": error, "driver": owner.GetDriver().ShortName,
                  "images": images, "transform": owner.GetGeoTransform(can_return_null=True)}
        if divergence:
            record["native_divergence"] = divergence
        return record

    def source(width=32, height=32, bands=1):
        image = gdal.GetDriverByName("MEM").Create("", width, height, bands, gdal.GDT_Byte)
        for n in range(bands):
            image.GetRasterBand(n+1).Fill(0)
        return image

    def create(path, driver, image, options):
        target = gdal.GetDriverByName(driver).CreateCopy(str(path), image, options=options)
        target = None

    for name, options, divergence in (
            ("jpeg", ["COMPRESS=JPEG", "JPEG_QUALITY=75"], {"reason": "JPEG table/quality metadata is not interpreted by the native encoding catalog.", "domains": [{"image": 0, "bidx": 0, "name": "IMAGE_STRUCTURE", "status": "unsupported"}]}),
            ("nbits", ["NBITS=4"], {"reason": "Sub-byte TIFF samples are inspectable but their storage interpretation is unsupported.", "domains": [{"image": 0, "bidx": n, "name": "IMAGE_STRUCTURE", "status": "unsupported"} for n in (0, 1)]})):
        path = directory/(name+".tif")
        create(path, "GTiff", source(), options)
        yield observe(path, divergence)
    image = gdal.GetDriverByName("MEM").Create("", 32, 32, 1, gdal.GDT_UInt32)
    image.GetRasterBand(1).Fill(0)
    path = directory/"nbits24.tif"
    create(path, "GTiff", image, ["NBITS=24"])
    yield observe(path, {"reason": "TIFF precision outside the native scalar widths is unsupported, including byte-aligned 24-bit storage.", "domains": [{"image": 0, "bidx": n, "name": "IMAGE_STRUCTURE", "status": "unsupported"} for n in (0, 1)]})
    image = source(bands=3)
    for n in range(3):
        image.GetRasterBand(n+1).SetMetadataItem("BK", "v"+str(n+1))
        image.GetRasterBand(n+1).SetColorInterpretation(gdal.GCI_Undefined)
    path = directory/"gdal_colorinterp.tif"
    create(path, "GTiff", image, ["COMPRESS=DEFLATE", "INTERLEAVE=BAND"])
    yield observe(path)
    image = source(512, 512)
    image.BuildOverviews("NEAREST", [2, 4])
    path = directory/"cog_overviews.tif"
    create(path, "COG", image, ["BLOCKSIZE=128", "COMPRESS=DEFLATE", "OVERVIEWS=FORCE_USE_EXISTING"])
    yield observe(path)

    image = source()
    image.SetMetadataItem("x", "dataset=value")
    image.SetMetadataItem("key", "domain=value", "dom")
    jp2_options = ["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2", "GeoJP2=NO", "GMLJP2=NO"]
    path = directory/"jp2_gdal_written.jp2"
    create(path, "JP2OpenJPEG", image, jp2_options+["WRITE_METADATA=YES"])
    yield observe(path)
    image.SetGeoTransform([100, 2, 0, 200, 0, -2])
    image.SetProjection("EPSG:4326")
    path = directory/"jp2_gml.jp2"
    create(path, "JP2OpenJPEG", image, ["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2", "GeoJP2=NO", "GMLJP2=YES"])
    yield observe(path, error=2)

    path = directory/"jp2_plain_base.jp2"
    create(path, "JP2OpenJPEG", source(), jp2_options)
    plain = path.read_bytes()
    path.unlink()
    def box(kind, payload):
        return struct.pack(">I4s", len(payload)+8, kind)+payload
    xmp_uuid = bytes.fromhex("be7acfcb97a942e89c71999491e3afac")
    for name, kind, payload, divergence in (
            ("jp2_raw", b"xml ", b"plain text a < b\0ignored", None),
            ("jp2_raw_empty", b"xml ", b"\0ignored", None),
            ("jp2_raw_gml_text", b"xml ", b"plain text <gml:not-XML", None),
            ("jp2_raw_fragment", b"xml ", b"<gml", None),
            ("jp2_raw_gmlish", b"xml ", b"<gmlish/>", None),
            ("jp2_nested_gml_metadata", b"xml ", b'<GDALMultiDomainMetadata><Metadata domain="xml:gmlpayload" format="xml"><gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml"><gml:note>example</gml:note></gml:FeatureCollection></Metadata></GDALMultiDomainMetadata>', None),
            ("jp2_structured_latin1", b"xml ", b'<GDALMultiDomainMetadata><Metadata domain="dom"><MDI key="bytes">caf\xe9</MDI></Metadata></GDALMultiDomainMetadata>\0', {"reason": "Non-UTF-8 structured metadata cannot be inspected; unknown domains remain unsupported rather than absent.", "discovery": "unsupported", "omit_domains": [{"image": 0, "bidx": 0, "name": name} for name in ("", "dom")]}),
            ("jp2_serialized_depth", b"xml ", b'<GDALMultiDomainMetadata><Metadata domain="xml:deep" format="xml">'+b'<a>'*60+b'value'+b'</a>'*60+b'</Metadata></GDALMultiDomainMetadata>', None),
            ("jp2_raw_latin1", b"xml ", b"caf\xe9X\0ignored", {"reason": "A raw non-UTF-8 box cannot be copied as a Unicode catalog string.", "domains": [{"image": 0, "bidx": 0, "name": "xml:BOX_0", "status": "unsupported", "kind": "xml"}]}),
            ("jp2_xmp_raw", b"uuid", xmp_uuid+b"plain text a < b\0ignored", None),
            ("jp2_xmp_latin1", b"uuid", xmp_uuid+b"caf\xe9X\0ignored", {"reason": "A raw non-UTF-8 XMP box cannot be copied as a Unicode catalog string.", "domains": [{"image": 0, "bidx": 0, "name": "xml:XMP", "status": "unsupported", "kind": "xml"}]}),
            ("jp2_domain_case", b"xml ", b'<GDALMultiDomainMetadata><Metadata domain="Foo"><MDI key="x">1</MDI></Metadata><Metadata domain="FOO"><MDI key="y">2</MDI></Metadata><Metadata domain="image_structure"><MDI key="COMPRESSION_REVERSIBILITY">wrong</MDI></Metadata></GDALMultiDomainMetadata>\0', None)):
        path = directory/(name+".jp2")
        path.write_bytes(plain+box(kind, payload))
        yield observe(path, divergence)

    empty = b'<GDALMultiDomainMetadata><Metadata/><Metadata domain="empty"/><Metadata domain="empty-value"><MDI key="blank"/></Metadata><Metadata domain="xml:empty" format="xml"/><Metadata domain="merged"><MDI key="x">1</MDI></Metadata><Metadata domain="MERGED"/></GDALMultiDomainMetadata>'
    first = b'<GDALMultiDomainMetadata><Metadata domain="Foo"><MDI key="x">1</MDI></Metadata></GDALMultiDomainMetadata>'
    second = b'<GDALMultiDomainMetadata><Metadata domain="FOO"><MDI key="y">2</MDI></Metadata><Metadata domain="Bar"><MDI key="z">3</MDI></Metadata></GDALMultiDomainMetadata>'
    for name, payloads in (
            ("jp2_empty_domains", [empty]),
            ("jp2_first_box", [first, second]),
            ("jp2_empty_first_box", [b'<GDALMultiDomainMetadata></GDALMultiDomainMetadata>', second]),
            ("jp2_raw_first_box", [b'<GDALMultiDomainMetadata/>', second]),
            ("jp2_ignored_malformed_box", [first, b'<GDALMultiDomainMetadata><broken']),
            ("jp2_same_spelling_boxes", [first, second.replace(b'FOO', b'Foo')])):
        path = directory/(name+".jp2")
        path.write_bytes(plain+b''.join(box(b"xml ", payload) for payload in payloads))
        yield observe(path)
    for label_name, label in (("unlabelled", None), ("other", b"other"), ("gml_data", b"gml.data"), ("gml_root", b"gml.root-instance")):
        association = (b"" if label is None else box(b"lbl ", label))+box(b"xml ", first)
        nested = box(b"asoc", association)
        for order, payload in (("before", nested+box(b"xml ", second)), ("after", box(b"xml ", second)+nested)):
            path = directory/f"jp2_context_{label_name}_{order}.jp2"
            path.write_bytes(plain+payload)
            yield observe(path)
    for name, payload in (
            ("nested_only", box(b"asoc", box(b"xml ", first))),
            ("nested_twice", box(b"asoc", box(b"asoc", box(b"xml ", first)))+box(b"xml ", second)),
            ("nested_malformed", box(b"asoc", box(b"xml ", b'<GDALMultiDomainMetadata><broken'))+box(b"xml ", second))):
        path = directory/f"jp2_context_{name}.jp2"
        path.write_bytes(plain+payload)
        yield observe(path)

    multiline = [
        '<root><child>first\nsecond</child></root>',
        '<root><child>first\n</child></root>',
        '<root><child>\n first \n second \n</child></root>',
        '<root><child a="a&#10;b"/></root>',
        '<root><!--first\nsecond--><child/></root>',
        '<root><?a first\nsecond?><child/></root>',
        '<root>foo\n<child/>bar\n</root>',
        '<root><child/><child><x/>tail</child></root>',
    ]
    attribute_values = [
        '<root a="a\nb"/>',
        '<root a="a\nb\tc\rd"/>',
        '<root a=\'a\r\nb&amp;lt;&#10;&quot;雪\' b=""/>',
        '<root xmlns:x="urn:a\nb"><x:child a="&#xD;&#10;&amp;&quot;"/></root>',
    ]
    text_tails = [
        '<root><x/>a\n <x/></root>',
        '<root><x/>  a\n <x/></root>',
        '<root><x/>a<x/>tail</root>',
        '<root>first<x/>second<x/>tail</root>',
        '<root><child><x/>a\n\t<x/>tail</child></root>',
        '<root><x/>a\r\n <x/></root>',
        '<root><!--start-->a\n <?p next?>tail<x/></root>',
    ]
    text_pieces = [
        '<root><a><![CDATA[]]></a></root>',
        '<root><a> x &amp; <![CDATA[ &amp; ]]> y </a><b>  <![CDATA[]]>  </b></root>',
    ]
    domains = []
    for kind, values in (("multiline", multiline), ("attribute", attribute_values), ("text_tail", text_tails), ("text_piece", text_pieces)):
        for index, value in enumerate(values):
            domains.append(f'<Metadata domain="xml:{kind}_{index}" format="xml">{value}</Metadata>')
    payload = ('<GDALMultiDomainMetadata>'+''.join(domains)+'</GDALMultiDomainMetadata>').encode()
    path = directory/"jp2_xml_formatting.jp2"
    path.write_bytes(plain+box(b"xml ", payload))
    yield observe(path)

    path = directory/"jp2_tiles_base.jp2"
    create(path, "JP2OpenJPEG", source(64, 32), jp2_options+["BLOCKXSIZE=32", "BLOCKYSIZE=32"])
    encoded = bytearray(path.read_bytes())
    path.unlink()
    path = directory/"jp2_tiles_default.jp2"
    path.write_bytes(encoded)
    yield observe(path)
    offset = 0
    while encoded[offset+4:offset+8] != b"jp2c":
        offset += struct.unpack_from(">I", encoded, offset)[0]
    box_size = struct.unpack_from(">I", encoded, offset)[0]
    stream = bytes(encoded[offset+8:offset+box_size])
    first_sot = stream.index(b"\xff\x90")
    cod = stream.index(b"\xff\x52")
    cod_size = 2+struct.unpack_from(">H", stream, cod+2)[0]
    override = bytearray(stream[cod:cod+cod_size])
    override[13] = 0
    first_size = struct.unpack_from(">I", stream, first_sot+6)[0]
    second_sot = first_sot+first_size
    second_sod = stream.index(b"\xff\x93", second_sot)
    second_size = struct.unpack_from(">I", stream, second_sot+6)[0]
    changed = bytearray(stream[:second_sod]+override+stream[second_sod:])
    struct.pack_into(">I", changed, second_sot+6, second_size+len(override))
    coc = b"\xff\x53\x00\x09\x00\x00"+bytes(override[9:14])
    def second_tile(marker):
        result = bytearray(stream[:second_sod]+marker+stream[second_sod:])
        struct.pack_into(">I", result, second_sot+6, second_size+len(marker))
        return result
    comment = b"\x00\x01Created by OpenJPEG LOSSY settings used"
    comment = b"\xff\x64"+struct.pack(">H", len(comment)+2)+comment
    unknown_size = bytearray(stream)
    struct.pack_into(">I", unknown_size, first_sot+6, 0)
    for name, payload in (("jp2_second_tile_cod", changed), ("jp2_second_tile_coc", second_tile(coc)), ("jp2_second_tile_com", second_tile(comment)), ("jp2_unknown_tile_extent", unknown_size), ("jp2_main_coc", stream[:first_sot]+coc+stream[first_sot:])):
        path = directory/(name+".jp2")
        path.write_bytes(encoded[:offset]+box(b"jp2c", payload)+encoded[offset+box_size:])
        yield observe(path, {"reason": "Coding overrides are not interpreted for complete source reversibility.", "domains": [{"image": 0, "bidx": 0, "name": "IMAGE_STRUCTURE", "status": "unsupported", "listed": False}]})


def native_image(record, index):
    image = copy.deepcopy(record["images"][index])
    divergence = record.get("native_divergence", {})
    for unknown in divergence.get("omit_domains", []):
        if unknown["image"] == index:
            scope = image["dataset"] if unknown["bidx"] == 0 else image["bands"][unknown["bidx"]-1]
            scope["domains"] = [domain for domain in scope["domains"] if domain["name"] != unknown["name"]]
            scope["names"] = [name for name in scope["names"] if name != unknown["name"]]
    for override in divergence.get("domains", []):
        if override["image"] != index:
            continue
        scope = image["dataset"] if override["bidx"] == 0 else image["bands"][override["bidx"]-1]
        domain = next((value for value in scope["domains"] if value["name"].upper() == override["name"].upper()), None)
        if domain is None:
            domain = {"name": override["name"], "listed": override.get("listed", bool(override["name"])), "values": [], "raw": []}
            scope["domains"].append(domain)
            if domain["listed"]:
                scope["names"].append(domain["name"])
        domain.update(status=override["status"], raw=[], values=[] if override.get("kind") == "xml" else {})
    for override in divergence.get("bands", []):
        if override["image"] == index:
            band = image["bands"][override["bidx"]-1]
            for field, status in override.items():
                if field not in ("image", "bidx"):
                    band[field] = None
                    band[field+"_status"] = status
    return image


def catalog_text(record):
    def hex_text(value):
        return value.encode().hex() or "~"
    lines = []
    for index in range(len(record["images"])):
        image = native_image(record, index)
        discovery = record.get("native_divergence", {}).get("discovery", record.get("native_discovery", "present"))
        lines.append("discovery "+str({"absent": 0, "present": 1, "unsupported": 2, "unavailable": 3}[discovery]))
        for band, scope in enumerate([image["dataset"], *image["bands"]]):
            lines.append(f"scope {index} {band}")
            lines.append("names"+"".join(" "+(hex_text(name) or "-") for name in scope["names"]))
            for domain in sorted(scope["domains"], key=lambda domain: domain["name"]):
                xml = isinstance(domain["values"], list)
                lines.append(f"domain {hex_text(domain['name'])} {int(xml)} {int(domain['listed'])} {2 if domain.get('status') == 'unsupported' else 1}")
                for raw in domain["raw"]:
                    key, value = (None, raw) if xml else raw.split("=", 1)
                    lines.append(f"item {'-' if key is None else hex_text(key)} {hex_text(value)} {hex_text(raw)}")
            if band:
                for field in ("description", "unit"):
                    value = scope[field]
                    status = 2 if scope.get(field+"_status") == "unsupported" else int(value is not None)
                    lines.append(f"{field} {status} {'-' if value is None else hex_text(value)}")
    return "\n".join(lines)+"\n"


def generate(directory):
    from osgeo import gdal
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("metadata fixture generation requires GDAL 3.8.4")
    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (images, error) in sources().items():
        path = directory / (name+".tif")
        data = tiff(images)
        path.write_bytes(data)
        record = {"path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "native_error": error, "driver": "GTiff"}
        if images[0].get("native_divergence"):
            record["native_divergence"] = images[0]["native_divergence"]
        if error is None:
            dataset = gdal.Open(str(path))
            offsets = [8]
            for image in images[:-1]:
                offsets.append(offsets[-1]+2+12*(10+("xml" in image)+("matrix" in image)+("role" in image)+len(image.get("extra_tags", [])))+4)
            record["images"] = []
            for index, offset in enumerate(offsets):
                image = dataset if index == 0 else gdal.Open(f"GTIFF_DIR:off:{offset}:{path}")
                record["images"].append({"dataset": facts(image), "bands": [facts(image.GetRasterBand(n+1)) for n in range(image.RasterCount)]})
            record["transform"] = dataset.GetGeoTransform(can_return_null=True)
            dataset = None
        else:
            gdal.PushErrorHandler("CPLQuietErrorHandler")
            try:
                gdal.ErrorReset()
                try:
                    reference = gdal.Open(str(path))
                    record["reference_open"] = reference is not None
                    record["reference_error_code"] = gdal.GetLastErrorNo()
                    record["reference_roles"] = [
                        {"scale": reference.GetRasterBand(n+1).GetScale(),
                         "offset": reference.GetRasterBand(n+1).GetOffset()}
                        for n in range(reference.RasterCount)] if reference else None
                    reference = None
                except RuntimeError:
                    record.update(reference_open=False, reference_error_code=gdal.GetLastErrorNo())
            finally:
                gdal.PopErrorHandler()
        records.append(record)
    source = gdal.GetDriverByName("MEM").Create("", 8, 6, 1, gdal.GDT_Byte)
    path = directory/"cog.tif"
    target = gdal.GetDriverByName("COG").CreateCopy(str(path), source, options=["BLOCKSIZE=128", "COMPRESS=DEFLATE", "PREDICTOR=2"])
    target = None
    source = None
    owner = gdal.Open(str(path))
    records.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "native_error": None, "driver": "GTiff",
                    "images": [{"dataset": facts(owner), "bands": [facts(owner.GetRasterBand(1))]}], "transform": owner.GetGeoTransform(can_return_null=True)})
    owner = None
    records.extend(jpeg2000_sources(directory, gdal))
    records.extend(regression_sources(directory, gdal))
    positive = [record for record in records if record["native_error"] is None]
    for record in positive:
        text = catalog_text(record)
        (directory/(record["path"]+".catalog.txt")).write_text(text)
        record["catalog_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (directory/"catalog_cases.txt").write_text("".join(record["path"]+"\n" for record in positive))
    for record in records:
        if "images" in record:
            images = record.pop("images")
            for field in ("scale", "offset"):
                record[field+"s"] = [[band[field] for band in image["bands"]] for image in images]
        if record.get("native_discovery") == "present":
            del record["native_discovery"]
    manifest = {"oracle": {"name": "GDAL", "version": "3.8.4", "drivers": ["GTiff", "JP2OpenJPEG"], "codec": "OpenJPEG 2.5.0", "scope": "embedded metadata; no PAM or synthetic domains"},
                "generator": "scripts/generate_dataset_metadata.py", "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "fixtures": records}
    (directory/"oracle.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            generate(directory)
            expected = {p.name:p.read_bytes() for p in directory.iterdir()}
            actual = {p.name:p.read_bytes() for p in DESTINATION.iterdir() if p.name != "README.md"}
            if actual != expected:
                raise SystemExit("dataset metadata fixtures differ from GDAL regeneration")
        print("dataset metadata fixtures match GDAL 3.8.4 regeneration")
    else:
        previous = {}
        manifest_path = DESTINATION/"oracle.json"
        if manifest_path.exists():
            for record in json.loads(manifest_path.read_text())["fixtures"]:
                previous[record["path"]] = record["sha256"]
                if "catalog_sha256" in record:
                    previous[record["path"]+".catalog.txt"] = record["catalog_sha256"]
        generate(DESTINATION)
        current = json.loads(manifest_path.read_text())["fixtures"]
        retained = {record["path"] for record in current}
        retained.update(record["path"]+".catalog.txt" for record in current if "catalog_sha256" in record)
        for name in previous.keys()-retained:
            if Path(name).name != name or not name.endswith((".tif", ".jp2", ".tif.catalog.txt", ".jp2.catalog.txt")):
                raise RuntimeError("metadata fixture manifest contains an invalid owned path")
            path = DESTINATION/name
            if hashlib.sha256(path.read_bytes()).hexdigest() != previous[name]:
                raise RuntimeError(f"refusing to remove modified obsolete fixture: {name}")
            path.unlink()


if __name__ == "__main__":
    main()
