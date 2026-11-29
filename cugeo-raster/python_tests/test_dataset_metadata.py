# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native catalog inspection against generated GDAL 3.8.4 facts."""

import ctypes as ct
import dataclasses
import hashlib
import json
import subprocess
import sys
import tempfile
import struct
from pathlib import Path
import unittest

import cugeo.raster as raster
from cugeo.raster import _core
from cugeo.raster.io import MetadataStatus
from cugeo.raster.io import _catalog
from scripts.generate_dataset_metadata import tiff

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/data/dataset_metadata"
ORACLE = json.loads((FIXTURES / "oracle.json").read_text())


def catalog_text(test, catalog, image=0):
    def hex_text(value):
        return value.encode().hex() or "~"

    status = {MetadataStatus.ABSENT: 0, MetadataStatus.PRESENT: 1,
              MetadataStatus.UNSUPPORTED: 2, MetadataStatus.UNAVAILABLE: 3}
    bands = len(catalog.descriptions)
    test.assertEqual(len(catalog.units), bands)
    lines = [f"discovery {status[catalog.discovery]}"]
    for domain in catalog.domains:
        test.assertTrue(0 <= domain.bidx <= bands)
        test.assertEqual(catalog.domain(domain.bidx, domain.name), domain)
        test.assertEqual(domain.origin, "encoding" if domain.name.upper() == "IMAGE_STRUCTURE" else "embedded")
    for bidx in range(bands+1):
        domains = [domain for domain in catalog.domains if domain.bidx == bidx]
        lines.append(f"scope {image} {bidx}")
        lines.append("names"+"".join(" "+(hex_text(domain.name) if domain.name else "-") for domain in domains if domain.listed))
        for domain in sorted(domains, key=lambda domain: domain.name):
            kind = {"key-value": 0, "xml": 1}[domain.kind]
            lines.append(f"domain {hex_text(domain.name)} {kind} {int(domain.listed)} {status[domain.status]}")
            for item in domain.items:
                key = "-" if item.key is None else hex_text(item.key)
                lines.append(f"item {key} {hex_text(item.value)} {hex_text(item.raw)}")
        if bidx:
            for field, values in (("description", catalog.descriptions), ("unit", catalog.units)):
                value = values[bidx-1]
                text = "-" if value.value is None else hex_text(value.value)
                lines.append(f"{field} {status[value.status]} {text}")
    return "\n".join(lines)+"\n"


def compare_catalogs(test, catalogs, expected):
    test.assertTrue(catalogs)
    test.assertTrue(expected.strip())
    test.assertEqual("".join(catalog_text(test, catalog, image) for image, catalog in enumerate(catalogs)), expected)


def expected_catalog(name):
    return (FIXTURES/(name+".catalog.txt")).read_text()


class DatasetMetadata(unittest.TestCase):
    def test_generated_native_catalog_and_band_roles(self):
        self.assertTrue(ORACLE["fixtures"])
        self.assertEqual(hashlib.sha256((ROOT/ORACLE["generator"]).read_bytes()).hexdigest(), ORACLE["generator_sha256"])
        cases = (FIXTURES/"catalog_cases.txt").read_text().splitlines()
        self.assertTrue(cases)
        self.assertEqual(cases, [fixture["path"] for fixture in ORACLE["fixtures"] if fixture["native_error"] is None])
        for fixture in ORACLE["fixtures"]:
            path = FIXTURES / fixture["path"]
            with self.subTest(path=path.name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), fixture["sha256"])
                if fixture["native_error"] is not None:
                    with self.assertRaises(_core.CugeoRasterError) as raised:
                        raster.open(path)
                    self.assertEqual(raised.exception.code, fixture["native_error"])
                    continue
                expected = expected_catalog(path.name)
                self.assertEqual(hashlib.sha256(expected.encode()).hexdigest(), fixture["catalog_sha256"])
                with raster.open(path) as dataset:
                    snapshot = dataset.metadata
                    self.assertEqual(len(snapshot.images), len(fixture["scales"]))
                    self.assertEqual(len(snapshot.images), len(fixture["offsets"]))
                    expected_transform = fixture["transform"]
                    self.assertEqual(snapshot.georeference.transform.to_gdal() if snapshot.georeference.transform else None,
                                     tuple(expected_transform) if expected_transform else None)
                    compare_catalogs(self, [image.catalog for image in snapshot.images], expected)
                    for image_index, image in enumerate(snapshot.images):
                        for unknown in fixture.get("native_divergence", {}).get("omit_domains", []):
                            if unknown["image"] == image_index:
                                with self.assertRaises(_core.UnsupportedError):
                                    image.catalog.domain(unknown["bidx"], unknown["name"])
                        if image.catalog.discovery is MetadataStatus.PRESENT:
                            self.assertIsNone(image.catalog.domain(0, "absent-domain"))
                        else:
                            with self.assertRaises(_core.UnsupportedError) as raised:
                                image.catalog.domain(0, "uninspected-domain")
                            self.assertEqual(raised.exception.code, 2)
                        self.assertEqual(len(image.band_info), len(image.catalog.descriptions))
                        for field in ("scale", "offset"):
                            self.assertEqual(len(image.band_info), len(fixture[field+"s"][image_index]))
                        for index, band in enumerate(image.band_info):
                            for field, values in (("description", image.catalog.descriptions), ("unit", image.catalog.units)):
                                self.assertEqual(getattr(band, field), values[index].value)
                                self.assertIs(getattr(band, field+"_status"), values[index].status)
                            for field, default in (("scale", 1.0), ("offset", 0.0)):
                                unsupported = any(override["image"] == image_index and override["bidx"] == index+1 and override.get(field) == "unsupported"
                                                  for override in fixture.get("native_divergence", {}).get("bands", []))
                                if unsupported:
                                    self.assertIs(getattr(band, field+"_status"), MetadataStatus.UNSUPPORTED)
                                else:
                                    value = getattr(band, field)
                                    expected_value = fixture[field+"s"][image_index][index]
                                    self.assertEqual(default if value is None else value,
                                                     default if expected_value is None else expected_value)
                # Returned snapshots remain readable after all native owners close.
                compare_catalogs(self, [image.catalog for image in snapshot.images], expected)

    def test_ascii_domain_identity_and_sort_controls(self):
        with raster.open(FIXTURES / "domain_case.tif") as source:
            catalog = source.metadata.images[0].catalog
        self.assertEqual(catalog.domain(0, "foo"), catalog.domain(0, "FOO"))
        self.assertEqual(catalog.domain(0, "foo").name, "Foo")
        self.assertEqual(catalog.domain(0, "xml:UP").items[0].raw, "<a/>")
        ordered = catalog.domain(0, "punctuation").items
        self.assertEqual([item.raw for item in ordered], ["Ab=4", "A[B=3", "A_B=2"])
        reordered = dataclasses.replace(catalog, domains=tuple(dataclasses.replace(domain, items=tuple(reversed(domain.items))) if domain.name == "punctuation" else domain for domain in catalog.domains))
        with self.assertRaises(AssertionError):
            compare_catalogs(self, [reordered], expected_catalog("domain_case.tif"))
        # Unicode case folding must not alias distinct non-ASCII domain names.
        changed = dataclasses.replace(catalog, domains=(dataclasses.replace(catalog.domains[0], name="Straße"),))
        self.assertIsNone(changed.domain(0, "STRASSE"))

    def test_opaque_association_label_does_not_fail_open(self):
        def box(kind, value):
            return struct.pack(">I4s", len(value)+8, kind)+value
        base = (FIXTURES/"jp2_georeference.jp2").read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            for label in (b"caf\xe9", b"named\0ignored"):
                path = Path(temporary)/"association.jp2"
                path.write_bytes(base+box(b"asoc", box(b"lbl ", label)+box(b"xml ", b"opaque text a < b")))
                with self.subTest(label=label), raster.open(path) as source:
                    catalog = source.metadata.images[0].catalog
                    if b"\xe9" in label:
                        self.assertIs(catalog.discovery, MetadataStatus.UNAVAILABLE)
                        with self.assertRaises(_core.UnsupportedError):
                            catalog.domain(0, "uninspected-association")
                    else:
                        self.assertEqual(catalog.domain(0, "xml:named").items[0].value, "opaque text a < b")

    def test_structured_xml_depth_limits_in_subprocesses(self):
        nested = b"<a>"*20000+b"x"+b"</a>"*20000
        base = (FIXTURES/"jp2_georeference.jp2").read_bytes()
        structured = b'<GDALMultiDomainMetadata><Metadata domain="xml:deep" format="xml">'+nested+b"</Metadata></GDALMultiDomainMetadata>"
        def box(payload):
            return struct.pack(">I4s", len(payload)+8, b"xml ")+payload
        attributes = b"".join(f' a{index}=""'.encode() for index in range(300000))
        flood = b"<root"+attributes+b"/>"
        cases = {
            "namespaces.jp2": (base+box(b'<GDALMultiDomainMetadata><Metadata domain="xml:namespaces" format="xml"><root>'+b''.join(f'<n xmlns:n{index}="urn:{index}"/>'.encode() for index in range(66000))+b'</root></Metadata></GDALMultiDomainMetadata>'), 2),
            "attributes.jp2": (base+box(b'<GDALMultiDomainMetadata><Metadata domain="xml:attributes" format="xml">'+flood+b'</Metadata></GDALMultiDomainMetadata>'), 1),
            "attributes.tif": (tiff([{"xml": b'<GDALMetadata><Item name="x"'+attributes+b'>1</Item></GDALMetadata>'}]), 1),
            "attributes-gml.jp2": (base+box(b'<gml:FeatureCollection xmlns:gml="urn:ogc:gml"'+attributes+b'/>'), 1),
            "nodes.tif": (tiff([{"xml": b'<GDALMetadata>'+b'<Item name="x">1</Item>'*500001+b'</GDALMetadata>'}]), 2),
            "serialization.jp2": (base+box(b'<GDALMultiDomainMetadata><Metadata domain="xml:expanded" format="xml">'+b'<a>'*120+b'<n/>'*300000+b'</a>'*120+b'</Metadata></GDALMultiDomainMetadata>'), 2),
            "cdata.tif": (tiff([{"xml": b'<GDALMetadata><Item name="doc"><![CDATA['+nested+b']]></Item></GDALMetadata>'}]), 0),
            "deep.tif": (tiff([{"xml": b'<GDALMetadata><Item name="doc">'+nested+b"</Item></GDALMetadata>"}]), 2),
            "deep.jp2": (base+box(structured), 2),
            "raw.jp2": (base+box(nested), 0),
            "comment.jp2": (base+box(b'<GDALMultiDomainMetadata><Metadata domain="xml:comment" format="xml"><root><!--'+nested+b'--></root></Metadata></GDALMultiDomainMetadata>'), 0),
            "gml.jp2": (base+box(b'<gml:FeatureCollection xmlns:gml="urn:ogc:gml">'+nested+b'</gml:FeatureCollection>'), 2),
        }
        probe = """import resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import cugeo.raster
try:
    with cugeo.raster.open(sys.argv[1]):
        pass
except cugeo.raster.CugeoRasterError as error:
    sys.exit(error.code)
"""
        with tempfile.TemporaryDirectory() as temporary:
            for name, (data, code) in cases.items():
                with self.subTest(name=name):
                    path = Path(temporary)/name
                    path.write_bytes(data)
                    result = subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, code, result.stderr)

    def test_empty_jp2_domains_and_strings_after_native_source_close(self):
        library, handle, error = _catalog._library(), ct.c_void_p(), _core._error()
        with raster.open(FIXTURES/"jp2_empty_domains.jp2") as source:
            self.assertEqual(library.cugeo_raster_jpeg2000_source_get_metadata_v1(source._source._source, ct.byref(handle), ct.byref(error)), 0)
        try:
            snapshot = _catalog._copy(library, handle)
            for name in ("", "empty", "empty-value"):
                with self.subTest(domain=name):
                    domain = snapshot.domain(0, name)
                    self.assertIs(domain.status, MetadataStatus.PRESENT)
                    self.assertEqual(domain.items, ())
                    index = snapshot.domains.index(domain)
                    required, value = ct.c_size_t(123), ct.create_string_buffer(b"guard")
                    self.assertEqual(library.cugeo_raster_metadata_get_domain_name_v1(handle, index, None, 0, ct.byref(required), ct.byref(error)), 0)
                    self.assertEqual(required.value, len(name.encode())+1)
                    self.assertEqual(library.cugeo_raster_metadata_get_item_v1(handle, index, 0, 1, value, len(value), ct.byref(required), ct.byref(error)), 1)
                    self.assertEqual((required.value, value.value), (0, b""))
            domain = snapshot.domain(0, "xml:empty")
            self.assertIs(domain.status, MetadataStatus.PRESENT)
            self.assertEqual(tuple(item.raw for item in domain.items), ("",))
            index = snapshot.domains.index(domain)
            required = ct.c_size_t(123)
            self.assertEqual(library.cugeo_raster_metadata_get_item_v1(handle, index, 0, 2, None, 0, ct.byref(required), ct.byref(error)), 0)
            self.assertEqual(required.value, 1)
            self.assertIsNone(snapshot.domain(0, "absent-domain"))
        finally:
            library.cugeo_raster_metadata_release_v1(handle)
        self.assertEqual(snapshot.domain(0, "merged").items[0].value, "1")

    def test_c_copy_buffers_and_lifetime(self):
        library = _catalog._library()
        error, handle = _core._error(), ct.c_void_p()
        with raster.open(FIXTURES / "domains.tif") as source:
            self.assertEqual(library.cugeo_raster_dataset_get_metadata_v1(source._source._source, 0, ct.byref(handle), ct.byref(error)), 0)
        try:
            snapshot = _catalog._copy(library, handle)
            index = next(i for i, domain in enumerate(snapshot.domains) if domain.name == "science" and domain.bidx == 0)
            required = ct.c_size_t(123)
            function = library.cugeo_raster_metadata_get_item_v1
            self.assertEqual(function(handle, index, 1, 1, None, 0, ct.byref(required), ct.byref(error)), 0)
            self.assertEqual(required.value, len("µ=3".encode())+1)
            short = ct.create_string_buffer(b"x" * (required.value-1), required.value-1)
            self.assertEqual(function(handle, index, 1, 1, short, len(short), ct.byref(required), ct.byref(error)), 3)
            self.assertEqual(short[0], b"\0")
            self.assertEqual(required.value, len("µ=3".encode())+1)
            copied = ct.create_string_buffer(required.value)
            self.assertEqual(function(handle, index, 1, 1, copied, len(copied), ct.byref(required), ct.byref(error)), 0)
            self.assertEqual(function(handle, index, 1, 99, copied, len(copied), ct.byref(required), ct.byref(error)), 1)
            self.assertEqual(required.value, 0)
            self.assertEqual(copied[0], b"\0")
            self.assertEqual(function(handle, index, 1, 1, None, 1, ct.byref(required), ct.byref(error)), 1)
            self.assertEqual(function(handle, index, 1, 1, None, 0, None, ct.byref(error)), 1)
            self.assertEqual(function(handle, index, 99, 1, None, 0, ct.byref(required), ct.byref(error)), 1)
            self.assertEqual(required.value, 0)
            value = ct.create_string_buffer(len("µ=3".encode())+1)
            self.assertEqual(function(handle, index, 1, 1, value, len(value), ct.byref(required), ct.byref(error)), 0)
        finally:
            library.cugeo_raster_metadata_release_v1(handle)
        self.assertEqual(value.value.decode(), "µ=3")
        compare_catalogs(self, [snapshot], expected_catalog("domains.tif"))

    def test_c_unsupported_band_text_and_failed_creation(self):
        library, handle, error = _catalog._library(), ct.c_void_p(), _core._error()
        with raster.open(FIXTURES / "unsupported_sample.tif") as source:
            invalid = ct.c_void_p(123)
            self.assertEqual(library.cugeo_raster_dataset_get_metadata_v1(source._source._source, 999, ct.byref(invalid), ct.byref(error)), 1)
            self.assertIsNone(invalid.value)
            self.assertEqual(library.cugeo_raster_dataset_get_metadata_v1(source._source._source, 0, ct.byref(handle), ct.byref(error)), 0)
        try:
            required, status, buffer = ct.c_size_t(123), ct.c_uint32(123), ct.create_string_buffer(b"guard")
            self.assertEqual(library.cugeo_raster_metadata_get_band_text_v1(handle, 0, 0, ct.byref(status), buffer, len(buffer), ct.byref(required), ct.byref(error)), 0)
            self.assertEqual((status.value, required.value, buffer.value), (2, 0, b""))
            self.assertEqual(library.cugeo_raster_metadata_get_band_text_v1(handle, 999, 0, ct.byref(status), buffer, len(buffer), ct.byref(required), ct.byref(error)), 1)
            self.assertEqual((status.value, required.value), (3, 0))
        finally:
            library.cugeo_raster_metadata_release_v1(handle)

    def test_c_unsupported_structural_domain_never_returns_empty_success(self):
        library, handle, error = _catalog._library(), ct.c_void_p(), _core._error()
        with raster.open(FIXTURES/"jpeg.tif") as source:
            self.assertEqual(library.cugeo_raster_dataset_get_metadata_v1(source._source._source, 0, ct.byref(handle), ct.byref(error)), 0)
        try:
            snapshot = _catalog._copy(library, handle)
            index = next(index for index, domain in enumerate(snapshot.domains) if domain.name == "IMAGE_STRUCTURE" and domain.bidx == 0)
            self.assertIs(snapshot.domains[index].status, MetadataStatus.UNSUPPORTED)
            required, buffer = ct.c_size_t(123), ct.create_string_buffer(b"guard")
            self.assertEqual(library.cugeo_raster_metadata_get_item_v1(handle, index, 0, 2, buffer, len(buffer), ct.byref(required), ct.byref(error)), 2)
            self.assertEqual((required.value, buffer.value), (0, b""))
        finally:
            library.cugeo_raster_metadata_release_v1(handle)

    def test_canonical_driver_names(self):
        with raster.open(FIXTURES / "domains.tif") as source:
            self.assertEqual(source.driver, "GTiff")
        with raster.open(FIXTURES / "jp2_domains.jp2") as source:
            self.assertEqual(source.driver, "nvJPEG2000")
        arguments = dict(width=1, height=1, count=1, dtype="uint16",
                         transform=raster.Affine(1, 0, 1, 0, -1, 1), crs=raster.CRS.from_epsg(32631),
                         pixel_interpretation="area", colorinterp=("gray",))
        for name in ("nvJPEG2000", "NVJPEG2000", "nvjpeg2000"):
            self.assertEqual(raster.RasterWriteProfile(driver=name, **arguments).driver, "nvJPEG2000")
        for alias in ("JP2", "JP2OpenJPEG", "GEOTIFF", "GTIF", "GTıff"):
            with self.assertRaises(_core.UnsupportedError) as raised:
                raster.RasterWriteProfile(driver=alias, **arguments)
            self.assertEqual(raised.exception.code, 2)

    def test_comparison_rejects_missing_domain_and_swapped_samples(self):
        with raster.open(FIXTURES / "domains.tif") as source:
            catalog = source.metadata.images[0].catalog
        expected = expected_catalog("domains.tif")
        domain = catalog.domain(0, "science")
        wrong = dataclasses.replace(domain, items=(dataclasses.replace(domain.items[0], value="wrong"), *domain.items[1:]))
        changed = dataclasses.replace(catalog, domains=tuple(wrong if value is domain else value for value in catalog.domains))
        with self.assertRaises(AssertionError):
            compare_catalogs(self, [changed], expected)
        dropped = dataclasses.replace(catalog, domains=tuple(domain for domain in catalog.domains if domain.name != "science"))
        with self.assertRaises(AssertionError):
            compare_catalogs(self, [dropped], expected)
        swapped = dataclasses.replace(catalog, domains=tuple(dataclasses.replace(domain, bidx=3-domain.bidx) if domain.bidx else domain for domain in catalog.domains))
        with self.assertRaises(AssertionError):
            compare_catalogs(self, [swapped], expected)

    def test_unavailable_discovery_never_certifies_absence(self):
        with raster.open(FIXTURES / "absent.tif") as source:
            catalog = source.metadata.images[0].catalog
        unavailable = dataclasses.replace(catalog, discovery=MetadataStatus.UNAVAILABLE)
        with self.assertRaises(_core.UnsupportedError) as raised:
            unavailable.domain(0, "uninspected")
        self.assertEqual(raised.exception.code, 2)
        self.assertIsNotNone(unavailable.domain(0, "IMAGE_STRUCTURE"))


if __name__ == "__main__":
    unittest.main()
