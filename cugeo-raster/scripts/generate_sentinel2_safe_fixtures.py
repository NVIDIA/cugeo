#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the tiny UInt16 C1 JP2 band fixtures used by synthetic SAFE tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from osgeo import gdal, osr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "tests/data/sentinel2_safe"
SCHEMA = "https://curaster.local/schemas/fixture-oracle-manifest-v1.json"
EXPECTED_GDAL_RELEASE = "3.8.4"
RETRIEVED_ON = "2026-09-28"
EPSG = 32619
ORIGIN = (300000.0, 4700040.0)
BASE_WIDTH, BASE_HEIGHT = 12, 6

# stem: (resolution metres, embed GeoJP2)
FIXTURES = {
    "band_10m": (10, True),
    "band_20m": (20, True),
    "band_60m": (60, True),
    "band_10m_plain": (10, False),
}


XML_DECLARATION_AND_HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<!--\n"
    "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "SPDX-License-Identifier: Apache-2.0\n"
    "-->\n\n"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path: Path, base: Path, media_type: str) -> dict[str, str]:
    return {
        "path": Path(os.path.relpath(path, base)).as_posix(),
        "sha256": sha256(path),
        "media_type": media_type,
    }


def pixels(width: int, height: int, resolution: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.uint32)
    return (1000 + 7 * resolution + 37 * x + 101 * y).astype(np.uint16)


def dimensions(resolution: int) -> tuple[int, int]:
    factor = resolution // 10
    return BASE_WIDTH // factor, BASE_HEIGHT // factor


L1B_DIMENSIONS = {10: (1568, 48), 20: (784, 24), 60: (261, 8)}
L1B_STEM = "S2A_OPER_MSI_L1B_GR_TEST_20200102T030405_S20200102T030000_D01"
L1B_ROOT = "L1B_SYNTHETIC"


def create(path: Path, resolution: int, georeferenced: bool,
           band: int | None = None, precision: int = 13) -> tuple[np.ndarray, list[str]]:
    width, height = dimensions(resolution) if band is None else L1B_DIMENSIONS[resolution]
    memory = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_UInt16)
    if georeferenced:
        memory.SetGeoTransform((ORIGIN[0], resolution, 0.0, ORIGIN[1], 0.0, -resolution))
        reference = osr.SpatialReference()
        reference.ImportFromEPSG(EPSG)
        memory.SetProjection(reference.ExportToWkt())
    source = pixels(width, height, resolution)
    if band is not None:
        y, x = np.indices((height, width), dtype=np.uint32)
        source = ((x * 317 + y * 719 + band * 113) % 8192).astype(np.uint16)
        source[0, :4] = [0, 4096, 7001, 8191]
        source &= (1 << precision) - 1
    memory.GetRasterBand(1).WriteArray(source)
    options = [
        "CODEC=JP2",
        "REVERSIBLE=YES",
        "QUALITY=100",
        f"RESOLUTIONS={1 if band is None else 3}",
        "YCC=NO",
        f"GeoJP2={'YES' if georeferenced else 'NO'}",
        "GMLJP2=NO",
    ]
    if band is not None:
        options.extend([f"NBITS={precision}", "BLOCKXSIZE=512", "BLOCKYSIZE=16",
                        "@BLOCKSIZE_STRICT=YES", "CODEBLOCK_WIDTH=16", "CODEBLOCK_HEIGHT=16"])
    dataset = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), memory, options=options)
    dataset = None
    for auxiliary in path.parent.glob(f"{path.name}.aux.xml"):
        auxiliary.unlink()
    reopened = gdal.Open(str(path))
    if reopened.GetDriver().ShortName != "JP2OpenJPEG":
        raise RuntimeError(f"GDAL JP2OpenJPEG could not reopen {path}")
    decoded = reopened.ReadAsArray()
    if not np.array_equal(decoded, source):
        raise RuntimeError(f"GDAL oracle mismatch for {path}")
    if band is not None:
        for discard in (1, 2):
            overview = reopened.GetRasterBand(1).GetOverview(discard - 1)
            expected = ((width + (1 << discard) - 1) >> discard,
                        (height + (1 << discard) - 1) >> discard)
            if (overview.XSize, overview.YSize) != expected:
                raise RuntimeError(f"unexpected GDAL reduction shape for {path}")
            overview.ReadAsArray().astype("<u2").tofile(path.with_suffix(f".discard{discard}.u16"))
    return decoded, options


SAFE_NAME = "S2A_MSIL1C_SYNTHETIC.SAFE"
SAFE_IMAGES = {"T_B01": "band_60m", "T_B02": "band_10m", "T_B03": None, "T_B05": "band_20m"}
BAND_NAMES = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
NATIVE_RESOLUTION = {"B02": 10, "B03": 10, "B04": 10, "B08": 10, "B01": 60, "B09": 60, "B10": 60}


def write_l1b(output: Path) -> None:
    """First-party PSD15 metadata; no authentic source bytes are used."""
    root = output / L1B_ROOT
    (root / "IMG_DATA").mkdir(parents=True, exist_ok=True)
    references = []
    masks = []
    for index, name in enumerate(BAND_NAMES):
        filename = f"{L1B_STEM}_{name}.jp2"
        (root / "IMG_DATA" / filename).write_bytes((output / f"l1b_{name}.jp2").read_bytes())
        references.append(f'<dataObject ID="band{index}"><byteStream mimeType="image/jp2">'
                          f'<fileLocation locatorType="URL" href="./IMG_DATA/{filename}"/>'
                          '</byteStream></dataObject>')
        masks.append(f'<MASK_FILENAME bandId="{index}" detectorId="01" type="MSK_QUALIT">'
                     f'S2A_OPER_MSK_QUALIT_TEST_20200102T030405_S20200102T030000_D01_{name}_MSIL1B'
                     '</MASK_FILENAME>')
    references.append('<dataObject ID="qa"><byteStream><fileLocation locatorType="URL" '
                      f'href="./QI_DATA/{L1B_STEM}_B02.jp2"/></byteStream></dataObject>')
    (root / "manifest.safe").write_text(
        '<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1"><dataObjectSection>'
        + ''.join(reversed(references)) + '</dataObjectSection></xfdu:XFDU>\n')
    sizes = ''.join(f'<Size resolution="{r}"><NROWS>{h}</NROWS><NCOLS>{w}</NCOLS></Size>'
                    for r, (w, h) in L1B_DIMENSIONS.items())
    xml = root / f'{L1B_STEM.replace("_MSI_", "_MTD_")}.xml'
    xml.write_text(
        XML_DECLARATION_AND_HEADER +
        '<n1:Level-1B_Granule_ID xmlns:n1="https://psd-15.sentinel2.eo.esa.int/PSD/S2_PDI_Level-1B_Granule_Metadata.xsd">'
        f'<n1:General_Info><GRANULE_ID>{L1B_STEM}_N02.01</GRANULE_ID><DETECTOR_ID>01</DETECTOR_ID>'
        '<DATASTRIP_ID>S2A_OPER_MSI_L1B_DS_TEST_20200102T030405_S20200102T020000_N02.01</DATASTRIP_ID>'
        '<DOWNLINK_PRIORITY>NOMINAL</DOWNLINK_PRIORITY><SENSING_TIME>2020-01-02T03:00:00.000Z</SENSING_TIME>'
        '<Archiving_Info><ARCHIVING_CENTRE>TEST</ARCHIVING_CENTRE>'
        '<ARCHIVING_TIME>2020-01-02T03:04:05.000Z</ARCHIVING_TIME></Archiving_Info></n1:General_Info>'
        '<n1:Geometric_Info><Granule_Footprint><Granule_Footprint><Footprint>'
        '<EXT_POS_LIST>10 20 0 10 21 1 11 21 2 11 20 3 10 20 0</EXT_POS_LIST>'
        '</Footprint></Granule_Footprint><RASTER_CS_TYPE>POINT</RASTER_CS_TYPE><PIXEL_ORIGIN>1</PIXEL_ORIGIN>'
        '</Granule_Footprint><Granule_Position><POSITION>1</POSITION><Geometric_Header>'
        '<GROUND_CENTER>10.5 20.5 1</GROUND_CENTER><Incidence_Angles>'
        '<ZENITH_ANGLE unit="deg">2.5</ZENITH_ANGLE><AZIMUTH_ANGLE unit="deg">100</AZIMUTH_ANGLE>'
        '</Incidence_Angles><Solar_Angles><ZENITH_ANGLE unit="deg">30</ZENITH_ANGLE>'
        '<AZIMUTH_ANGLE unit="deg">150</AZIMUTH_ANGLE></Solar_Angles></Geometric_Header></Granule_Position>'
        f'<Granule_Dimensions>{sizes}</Granule_Dimensions></n1:Geometric_Info>'
        '<n1:Quality_Indicators_Info><Image_Content_QI><CLOUDY_PIXEL_PERCENTAGE>0</CLOUDY_PIXEL_PERCENTAGE>'
        '<DEGRADED_MSI_DATA_PERCENTAGE>0</DEGRADED_MSI_DATA_PERCENTAGE></Image_Content_QI>'
        f'<Pixel_Level_QI geometry="FULL_RESOLUTION">{"".join(masks)}</Pixel_Level_QI>'
        '</n1:Quality_Indicators_Info></n1:Level-1B_Granule_ID>\n')
    for file_class in ("TEST", "T3ST"):
        (output / f"l1b_class_{file_class}.xml").write_text(
            xml.read_text().replace("_OPER_", f"_{file_class}_"))
    document = ET.parse(xml).getroot()
    general = document.find("{*}General_Info")
    footprint = document.find("{*}Geometric_Info/Granule_Footprint")
    source = {key: general.find(key).text for key in
              ("GRANULE_ID", "DETECTOR_ID", "DATASTRIP_ID", "SENSING_TIME")}
    source.update(PROCESSING_BASELINE="02.01", EXT_POS_LIST=footprint.find(
        "Granule_Footprint/Footprint/EXT_POS_LIST").text)
    source.update({key: footprint.find(key).text for key in ("RASTER_CS_TYPE", "PIXEL_ORIGIN")})
    for kind in ("Incidence_Angles", "Solar_Angles"):
        for key in ("ZENITH_ANGLE", "AZIMUTH_ANGLE"):
            source[f"{kind.upper()}_{key}"] = document.find(
                f"{{*}}Geometric_Info/Granule_Position/Geometric_Header/{kind}/{key}").text
    (output / "L1B_SOURCE_METADATA.tsv").write_text(
        ''.join(f"{key}\t{value}\n" for key, value in sorted(source.items())))


def write_safe(output: Path) -> None:
    """Write a compact L1C product whose B03 is referenced but absent."""
    root = output / SAFE_NAME
    images = root / "GRANULE/G/IMG_DATA"
    images.mkdir(parents=True, exist_ok=True)
    for stem, fixture in SAFE_IMAGES.items():
        target = images / f"{stem}.jp2"
        target.unlink(missing_ok=True)
        if fixture is not None:
            target.write_bytes((output / f"{fixture}.jp2").read_bytes())
    references = "".join(
        f"      <IMAGE_FILE>GRANULE/G/IMG_DATA/{stem}</IMAGE_FILE>\n" for stem in SAFE_IMAGES
    )
    offsets = "".join(
        f'      <RADIO_ADD_OFFSET band_id="{index}">-1000</RADIO_ADD_OFFSET>\n'
        for index in range(len(BAND_NAMES))
    )
    spectral = "".join(
        f'      <Spectral_Information bandId="{index}" physicalBand="{name.replace("B0", "B")}">'
        f"<RESOLUTION>{NATIVE_RESOLUTION.get(name, 20)}</RESOLUTION></Spectral_Information>\n"
        for index, name in enumerate(BAND_NAMES)
    )
    (root / "MTD_MSIL1C.xml").write_text(
        XML_DECLARATION_AND_HEADER +
        '<n1:Level-1C_User_Product xmlns:n1="https://cugeo-raster.local/synthetic/L1C">\n'
        "<n1:General_Info>\n  <Product_Info>\n    <PRODUCT_TYPE>S2MSI1C</PRODUCT_TYPE>\n"
        "    <PROCESSING_LEVEL>Level-1C</PROCESSING_LEVEL>\n"
        "    <PROCESSING_BASELINE>05.12</PROCESSING_BASELINE>\n"
        "    <Product_Organisation><Granule_List>\n"
        '    <Granule granuleIdentifier="SYNTHETIC_TL" imageFormat="JPEG2000">\n'
        f"{references}    </Granule>\n    </Granule_List></Product_Organisation>\n  </Product_Info>\n"
        "  <Product_Image_Characteristics>\n"
        "    <Special_Values><SPECIAL_VALUE_TEXT>NODATA</SPECIAL_VALUE_TEXT>"
        "<SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>\n"
        "    <Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>"
        "<SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>\n"
        '    <QUANTIFICATION_VALUE unit="none">10000</QUANTIFICATION_VALUE>\n'
        f"    <Radiometric_Offset_List>\n{offsets}    </Radiometric_Offset_List>\n"
        f"    <Spectral_Information_List>\n{spectral}    </Spectral_Information_List>\n"
        "  </Product_Image_Characteristics>\n</n1:General_Info>\n</n1:Level-1C_User_Product>\n"
    )
    grids = "".join(
        f'    <Size resolution="{r}"><NROWS>{BASE_HEIGHT * 10 // r}</NROWS>'
        f"<NCOLS>{BASE_WIDTH * 10 // r}</NCOLS></Size>\n"
        f'    <Geoposition resolution="{r}"><ULX>{ORIGIN[0]:.0f}</ULX><ULY>{ORIGIN[1]:.0f}</ULY>'
        f"<XDIM>{r}</XDIM><YDIM>-{r}</YDIM></Geoposition>\n"
        for r in (10, 20, 60)
    )
    (root / "GRANULE/G/MTD_TL.xml").write_text(
        XML_DECLARATION_AND_HEADER +
        '<n1:Level-1C_Tile_ID xmlns:n1="https://cugeo-raster.local/synthetic/L1C_TL">\n'
        "<n1:Geometric_Info>\n  <Tile_Geocoding>\n"
        f"    <HORIZONTAL_CS_CODE>EPSG:{EPSG}</HORIZONTAL_CS_CODE>\n{grids}"
        "  </Tile_Geocoding>\n</n1:Geometric_Info>\n</n1:Level-1C_Tile_ID>\n"
    )


TIME = "2020-01-02T03:04:05.000Z"
STAMP = "20200102T030405"
STEM = f"T19TCJ_{STAMP}"
SCHEMA_BASELINES = {"14.9": "05.00", "15.0": "05.11", "15.1": "05.12", "15.2": "05.13"}


def add(parent, name, text=None, **attributes):
    child = ET.SubElement(parent, name, {k: str(v) for k, v in attributes.items()})
    if text is not None:
        child.text = str(text)
    return child


def qualified_section(root, name):
    return add(root, f"n1:{name}")


def fields(parent, **values):
    for name, value in values.items():
        add(parent, name, value)


def tile_id(level, baseline):
    return f"S2A_OPER_MSI_L{level}_TL_TEST_{STAMP}_A000001_T19TCJ_N{baseline}"


def schema_image_quality(quality, version, level, *, tile=False):
    qi = add(quality, "Image_Content_QI")
    if tile:
        fields(qi, CLOUDY_PIXEL_PERCENTAGE=0)
    if level == "2A":
        fields(qi, CLOUDY_PIXEL_OVER_LAND_PERCENTAGE=0)
    if tile:
        fields(qi, DEGRADED_MSI_DATA_PERCENTAGE=0)
    if level == "1C":
        fields(qi, SNOW_PIXEL_PERCENTAGE=0)
    else:
        for prefix in ("NODATA", "SATURATED_DEFECTIVE",
                       "DARK_FEATURES" if version == "14.9" else "CAST_SHADOW", "CLOUD_SHADOW",
                       "VEGETATION", "NOT_VEGETATED", "WATER", "UNCLASSIFIED",
                       "MEDIUM_PROBA_CLOUDS", "HIGH_PROBA_CLOUDS", "THIN_CIRRUS", "SNOW_ICE"):
            add(qi, f"{prefix}_PIXEL_PERCENTAGE" if prefix in ("NODATA", "SATURATED_DEFECTIVE") else f"{prefix}_PERCENTAGE", 0)
        fields(qi, RADIATIVE_TRANSFER_ACCURACY=0, WATER_VAPOUR_RETRIEVAL_ACCURACY=0,
               AOT_RETRIEVAL_ACCURACY=0, AOT_RETRIEVAL_METHOD="DEFAULT",
               GRANULE_MEAN_AOT=0, GRANULE_MEAN_WV=0, OZONE_SOURCE="CONFIG", OZONE_VALUE=0)
    if tile:
        pixels = add(quality, "Pixel_Level_QI", geometry="FULL_RESOLUTION")
        add(pixels, "MASK_FILENAME", f"GRANULE/L{level}_T19TCJ_A000001_{STAMP}/QI_DATA/MSK_QUALIT_B02.jp2",
            type="MSK_QUALIT", bandId=1)
        add(quality, "PVI_FILENAME", f"{STEM}_PVI")


def schema_product(root, version, level, assets, spectral_bands):
    baseline = SCHEMA_BASELINES[version]
    general = qualified_section(root, "General_Info")
    info = add(general, "Product_Info")
    fields(info, PRODUCT_START_TIME=TIME, PRODUCT_STOP_TIME=TIME,
           PRODUCT_URI=f"S2A_MSIL{level}_{STAMP}_N{baseline.replace('.', '')}_R001_T19TCJ_{STAMP}.SAFE",
           PROCESSING_LEVEL=f"Level-{level}", PRODUCT_TYPE=f"S2MSI{level}",
           PROCESSING_BASELINE=baseline, PRODUCT_DOI="10.0000/synthetic", GENERATION_TIME=TIME,
           PREVIEW_IMAGE_URL="https://example.invalid/preview", PREVIEW_GEO_INFO="Not applicable")
    data = add(info, "Datatake", datatakeIdentifier=f"GS2A_{STAMP}_000001_N{baseline}")
    fields(data, SPACECRAFT_NAME="Sentinel-2A", DATATAKE_TYPE="INS-NOBS",
           DATATAKE_SENSING_START=TIME, SENSING_ORBIT_NUMBER=1, SENSING_ORBIT_DIRECTION="DESCENDING")
    query = add(info, "Query_Options", completeSingleTile="true")
    add(query, "PRODUCT_FORMAT", "SAFE_COMPACT")
    organization = add(add(info, "Product_Organisation"), "Granule_List")
    granule = add(organization, "Granule", granuleIdentifier=tile_id(level, baseline), imageFormat="JPEG2000")
    granule_name = f"L{level}_T19TCJ_A000001_{STAMP}"
    for asset in assets:
        add(granule, "IMAGE_FILE", f"GRANULE/{granule_name}/IMG_DATA/{asset}")

    image = add(general, "Product_Image_Characteristics")
    for label, value in (("NODATA", 0), ("SATURATED", 65535)):
        fields(add(image, "Special_Values"), SPECIAL_VALUE_TEXT=label, SPECIAL_VALUE_INDEX=value)
    fields(add(image, "Image_Display_Order"), RED_CHANNEL=3, GREEN_CHANNEL=2, BLUE_CHANNEL=1)
    if level == "1C":
        add(image, "QUANTIFICATION_VALUE", 10000, unit="none")
        offsets = add(image, "Radiometric_Offset_List")
        offset_tag = "RADIO_ADD_OFFSET"
    else:
        quant = add(image, "QUANTIFICATION_VALUES_LIST")
        add(quant, "BOA_QUANTIFICATION_VALUE", 10000, unit="none")
        add(quant, "AOT_QUANTIFICATION_VALUE", 1000, unit="none")
        add(quant, "WVP_QUANTIFICATION_VALUE", 1000, unit="cm")
        offsets = add(image, "BOA_ADD_OFFSET_VALUES_LIST")
        offset_tag = "BOA_ADD_OFFSET"
    for index in range(len(BAND_NAMES)):
        add(offsets, offset_tag, -1000, band_id=index)
    conversion = add(image, "Reflectance_Conversion")
    add(conversion, "U", 1)
    add(add(conversion, "Solar_Irradiance_List"), "SOLAR_IRRADIANCE", 1000, bandId=1, unit="W/m²/µm")
    if spectral_bands:
        spectral = add(image, "Spectral_Information_List")
        for band in spectral_bands:
            band_index = BAND_NAMES.index(band)
            entry = add(spectral, "Spectral_Information",
                        physicalBand=band.replace("B0", "B"), bandId=band_index)
            add(entry, "RESOLUTION", NATIVE_RESOLUTION.get(band, 20))
            wavelength = add(entry, "Wavelength")
            central = 400 + band_index * 120
            for name, value in (("MIN", central - 10), ("MAX", central + 10), ("CENTRAL", central)):
                add(wavelength, name, value, unit="nm")
            response = add(entry, "Spectral_Response")
            add(response, "STEP", 10, unit="nm")
            add(response, "VALUES", "0 1 0")
    add(image, "PHYSICAL_GAINS", 1, bandId=1)
    if level == "2A":
        classes = ("NODATA", "SATURATED_DEFECTIVE",
                   "DARK_FEATURE_SHADOW" if version == "14.9" else "CAST_SHADOW", "CLOUD_SHADOW",
                   "VEGETATION", "NOT_VEGETATED", "WATER", "UNCLASSIFIED",
                   "CLOUD_MEDIUM_PROBA", "CLOUD_HIGH_PROBA", "THIN_CIRRUS", "SNOW_ICE")
        scene = add(image, "Scene_Classification_List")
        for i, name in enumerate(classes):
            fields(add(scene, "Scene_Classification_ID"),
                   SCENE_CLASSIFICATION_TEXT="SC_" + name, SCENE_CLASSIFICATION_INDEX=i)

    geometry = qualified_section(root, "Geometric_Info")
    footprint = add(geometry, "Product_Footprint")
    global_footprint = add(add(footprint, "Product_Footprint"), "Global_Footprint")
    add(global_footprint, "EXT_POS_LIST", "42 -71 42 -70 41 -70 41 -71 42 -71")
    fields(footprint, RASTER_CS_TYPE="POINT", PIXEL_ORIGIN=1)
    crs = add(geometry, "Coordinate_Reference_System")
    add(crs, "GEO_TABLES", "EPSG", version="1.0")
    add(crs, "HORIZONTAL_CS_TYPE", "PROJECTED")

    auxiliary = qualified_section(root, "Auxiliary_Data_Info")
    add(add(auxiliary, "GIPP_List"), "GIPP_FILENAME",
        f"S2A_OPER_GIP_TILPAR_TEST_{STAMP}_V{STAMP}_21000101T000000_B00", type="GIP_TILPAR")
    fields(auxiliary, PRODUCTION_DEM_TYPE="None", IERS_BULLETIN_FILENAME="None")
    add(auxiliary, "GRI_List")
    if level == "2A":
        add(add(auxiliary, "LUT_List"), "LUT_FILENAME", "synthetic")
        fields(auxiliary, SNOW_CLIMATOLOGY_MAP="None", ESACCI_WaterBodies_Map="None",
               ESACCI_LandCover_Map="None", ESACCI_SnowCondition_Map_Dir="None")

    q = qualified_section(root, "Quality_Indicators_Info")
    add(q, "Cloud_Coverage_Assessment", 0)
    if level == "1C":
        add(q, "Snow_Coverage_Assessment", 0)
    fields(add(q, "Technical_Quality_Assessment"),
           DEGRADED_ANC_DATA_PERCENTAGE=0, DEGRADED_MSI_DATA_PERCENTAGE=0)
    inspections = add(q, "Quality_Control_Checks")
    fields(inspections, Quality_Inspections="", Failed_Inspections="")
    if level == "2A":
        schema_image_quality(q, version, level)


def schema_tile(root, version, level, grid_dimensions=dimensions):
    baseline = SCHEMA_BASELINES[version]
    general = qualified_section(root, "General_Info")
    if level == "2A":
        add(general, "L1C_TILE_ID", tile_id("1C", baseline))
    fields(general, TILE_ID=tile_id(level, baseline),
           DATASTRIP_ID=f"S2A_OPER_MSI_L{level}_DS_TEST_{STAMP}_S{STAMP}_N{baseline}",
           DOWNLINK_PRIORITY="NOMINAL", SENSING_TIME=TIME)
    fields(add(general, "Archiving_Info"), ARCHIVING_CENTRE="TEST", ARCHIVING_TIME=TIME)
    geometry = qualified_section(root, "Geometric_Info")
    geocoding = add(geometry, "Tile_Geocoding")
    fields(geocoding, HORIZONTAL_CS_NAME="WGS 84 / UTM zone 19N", HORIZONTAL_CS_CODE=f"EPSG:{EPSG}")
    for r in (10, 20, 60):
        width, height = grid_dimensions(r)
        fields(add(geocoding, "Size", resolution=r), NROWS=height, NCOLS=width)
    for r in (10, 20, 60):
        fields(add(geocoding, "Geoposition", resolution=r), ULX=ORIGIN[0], ULY=ORIGIN[1], XDIM=r, YDIM=-r)
    angles = add(geometry, "Tile_Angles")
    def angle_grid(parent):
        for name in ("Zenith", "Azimuth"):
            axis = add(parent, name)
            add(axis, "COL_STEP", 60, unit="m")
            add(axis, "ROW_STEP", 60, unit="m")
            add(add(axis, "Values_List"), "VALUES", "0 0")
    angle_grid(add(angles, "Sun_Angles_Grid"))
    mean = add(angles, "Mean_Sun_Angle")
    add(mean, "ZENITH_ANGLE", 0, unit="deg")
    add(mean, "AZIMUTH_ANGLE", 0, unit="deg")
    angle_grid(add(angles, "Viewing_Incidence_Angles_Grids", bandId=1, detectorId="01"))
    add(angles, "Mean_Viewing_Incidence_Angle_List")
    schema_image_quality(qualified_section(root, "Quality_Indicators_Info"), version, level, tile=True)


def write_xml(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    path.write_text(XML_DECLARATION_AND_HEADER + xml + "\n", encoding="utf-8")


def write_schema_valid_safe(output: Path) -> dict[str, list[Path]]:
    """Generate controlled compact metadata fixtures and their asset inventories."""
    files_by_asset = {f"band_{resolution}m": [] for resolution in (10, 20, 60)}
    spectral_variants = {"full": BAND_NAMES, "subset": ("B02",), "omitted": ()}
    for version in SCHEMA_BASELINES:
        namespace = f"https://psd-{version.split('.')[0]}.sentinel2.eo.esa.int/PSD"
        for level in ("1C", "2A"):
            granule_name = f"L{level}_T19TCJ_A000001_{STAMP}"
            if level == "1C":
                assets = {f"{STEM}_B{band:02}": resolution
                          for band, resolution in ((2, 10), (5, 20), (1, 60))}
            else:
                assets = {
                    f"R{r}m/{STEM}_B{band:02}_{r}m": r
                    for band, r in ((2, 10), (5, 20), (1, 60), (2, 20), (2, 60))
                }
            for variant, bands in spectral_variants.items():
                safe = output / "SCHEMA_VALID" / version / f"L{level}-{variant}.SAFE"
                granule = safe / "GRANULE" / granule_name
                granule.mkdir(parents=True, exist_ok=True)
                product_path = safe / f"MTD_MSIL{level}.xml"
                product_root = ET.Element(
                    f"n1:Level-{level}_User_Product", {"xmlns:n1": f"{namespace}/User_Product_Level-{level}.xsd"},
                )
                schema_product(product_root, version, level, assets, bands)
                write_xml(product_path, product_root)
                tile_path = granule / "MTD_TL.xml"
                tile_root = ET.Element(
                    f"n1:Level-{level}_Tile_ID",
                    {"xmlns:n1": f"{namespace}/S2_PDI_Level-{level}_Tile_Metadata.xsd"},
                )
                schema_tile(tile_root, version, level)
                write_xml(tile_path, tile_root)
                for location, resolution in assets.items():
                    stem = f"band_{resolution}m"
                    asset = granule / "IMG_DATA" / f"{location}.jp2"
                    asset.parent.mkdir(parents=True, exist_ok=True)
                    asset.write_bytes((output / f"{stem}.jp2").read_bytes())
                    files_by_asset[stem].extend((product_path, tile_path, asset))
    return files_by_asset


def generate(output: Path) -> None:
    gdal.UseExceptions()
    version = gdal.VersionInfo("--version")
    if gdal.VersionInfo("RELEASE_NAME") != EXPECTED_GDAL_RELEASE:
        raise RuntimeError(f"fixture recipe requires GDAL {EXPECTED_GDAL_RELEASE}, found {version}")
    output.mkdir(parents=True, exist_ok=True)
    generator = record(Path(__file__).resolve(), output, "text/x-python")
    fixtures = []
    cases = {**FIXTURES, **{f"l1b_{name}": (NATIVE_RESOLUTION.get(name, 20), False)
                           for name in BAND_NAMES},
             "l1b_B10_12bit": (60, False), "l1b_B10_16bit": (60, False)}
    for stem, (resolution, georeferenced) in cases.items():
        band = BAND_NAMES.index(stem.split('_')[1]) if stem.startswith("l1b_") else None
        precision = int(stem.rsplit('_', 1)[1][:-3]) if stem.endswith('bit') else 13
        path = output / f"{stem}.jp2"
        decoded, options = create(path, resolution, georeferenced, band, precision)
        oracle = output / f"{stem}.u16"
        oracle.write_bytes(decoded.astype("<u2", copy=False).tobytes(order="C"))
        width, height = dimensions(resolution) if band is None else L1B_DIMENSIONS[resolution]
        transform = [ORIGIN[0], float(resolution), 0.0, ORIGIN[1], 0.0, -float(resolution)]
        fixtures.append({
            "id": f"jpeg2000.sentinel2-safe-{stem.replace('_', '-')}",
            "artifact": record(path, output, "image/jp2"),
            "source": {
                "id": "sentinel2-safe-deterministic-u16",
                "file": record(oracle, output, "application/octet-stream"),
                "provenance": {
                    "kind": "first-party",
                    "origin": "scripts/generate_sentinel2_safe_fixtures.py",
                    "revision": "working-tree-2026-09-28",
                    "retrieved_on": RETRIEVED_ON,
                    "description": "Deterministic UInt16 C1 ramp; no random input.",
                },
                "license": {
                    "name": "Apache-2.0",
                    "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "record": record(ROOT / "LICENSE", output, "text/plain"),
                    "redistribution": "allowed-with-notice",
                    "required_notice": "Licensed under the Apache License, Version 2.0.",
                },
            },
            "recipe": {
                "kind": "generation",
                "id": "sentinel2-safe-gdal-jp2-v1",
                "version": "1.0.0",
                "seed": 0,
                "tool": {"name": "GDAL JP2OpenJPEG", "version": version},
                "command": ["python3", "scripts/generate_sentinel2_safe_fixtures.py"],
                "options": {
                    "codec": "JP2",
                    "reversible": True,
                    "quality": 100,
                    "resolutions": 1 if band is None else 3,
                    "ycc": False,
                    "geojp2": georeferenced,
                    "gmljp2": False,
                    "creation_options": options,
                },
                "inputs": [generator],
            },
            "structure": {
                "format_family": "jpeg2000",
                "container": "jp2",
                "width": width,
                "height": height,
                "components": 1,
                "dtype": "uint16",
                "sample_bits": 16 if band is None else precision,
                "byte_order": "not-applicable",
                "interleave": "pixel",
                "organization": "codestream",
                "block": None if band is None else {"kind": "tile", "width": 512, "height": 16},
                "compression": "jpeg2000-reversible",
                "predictor": "none",
                "levels": 1 if band is None else 3,
                "source_window": [0, 0, width, height],
                "metadata": {
                    "authority": "geojp2" if georeferenced else "none",
                    "transform": transform if georeferenced else None,
                    "epsg": EPSG if georeferenced else None,
                    "pixel_interpretation": "area" if georeferenced else None,
                    "nodata": None,
                },
            },
            "oracle": {
                "producer": {"name": "GDAL JP2OpenJPEG", "version": version},
                "driver": {"required": "JP2OpenJPEG", "observed": "JP2OpenJPEG"},
                "options": {"layout": "row-major", "sample_byte_order": "little-endian"},
                "pixels": record(oracle, output, "application/octet-stream"),
                "status": None,
                "expected_error": None,
            },
            "expectation": {
                "support_classification": "required",
                "outcome": "success",
                "failure_phase": None,
                "destination_mutation": "expected-output",
            },
        })
        if band is not None:
            fixtures[-1]["recipe"]["inputs"].extend(
                record(path.with_suffix(f".discard{discard}.u16"), output, "application/octet-stream")
                for discard in (1, 2))
    manifest = {
        "$schema": SCHEMA,
        "manifest_type": "curaster-fixture-oracle-manifest",
        "schema_version": 1,
        "fixtures": fixtures,
    }
    write_safe(output)
    write_l1b(output)
    schema_fixture_files = write_schema_valid_safe(output)
    for fixture in fixtures:
        stem = Path(fixture["artifact"]["path"]).stem
        fixture["recipe"]["inputs"].extend(
            record(path, output, "application/xml" if path.suffix == ".xml" else "image/jp2")
            for path in dict.fromkeys(schema_fixture_files.get(stem, ()))
        )
        if fixture["structure"]["sample_bits"] == 13:
            fixture["recipe"]["inputs"].extend([
                record(next((output / L1B_ROOT).glob("*.xml")), output, "application/xml"),
                record(output / L1B_ROOT / "manifest.safe", output, "application/xml"),
                record(output / L1B_ROOT / "IMG_DATA" /
                       f"{L1B_STEM}_{Path(fixture['artifact']['path']).stem[4:]}.jp2", output, "image/jp2"),
                record(output / "L1B_SOURCE_METADATA.tsv", output, "text/tab-separated-values"),
                *[record(output / f"l1b_class_{value}.xml", output, "application/xml")
                  for value in ("TEST", "T3ST")],
            ])
    (output / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--subdatasets", action="store_true", help="generate the grouped SAFE reference fixtures")
    mode.add_argument("--check-subdatasets", action="store_true", help="replay the grouped SAFE reference capture")
    parser.add_argument("--reference-sources", nargs=2, type=Path, metavar=("RASTERIO_BASE", "GDAL_DRIVER"))
    args = parser.parse_args()
    if args.subdatasets or args.check_subdatasets:
        if __package__:
            from scripts.sentinel2_subdataset_oracle import generate_subdatasets
        else:
            from sentinel2_subdataset_oracle import generate_subdatasets

        if args.reference_sources is None:
            parser.error("grouped SAFE reference capture requires --reference-sources")
        generate_subdatasets(args.output / "SUBDATASETS", args.reference_sources, check=args.check_subdatasets)
    else:
        generate(args.output)
