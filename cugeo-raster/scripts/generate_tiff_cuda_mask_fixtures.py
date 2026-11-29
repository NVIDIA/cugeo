#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate independent GDAL source bytes for TIFF CUDA mask qualification."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np
from osgeo import gdal

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
DEST = ROOT / 'tests/data/tiff_cuda_masks'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, pixels, codec, tiled, alpha=False, interleave='PIXEL'):
    bands, height, width = pixels.shape
    options = ['COMPRESS='+codec, 'INTERLEAVE='+interleave, 'ENDIANNESS=LITTLE']
    options += ['TILED=YES', 'BLOCKXSIZE=16', 'BLOCKYSIZE=16'] if tiled else ['BLOCKYSIZE=5']
    if codec != 'NONE':
        options += ['PREDICTOR=2']
    dtype = gdal.GDT_Byte if pixels.dtype == np.dtype('uint8') else gdal.GDT_UInt16
    image = gdal.GetDriverByName('GTiff').Create(str(path), width, height, bands, dtype, options=options)
    for band, samples in enumerate(pixels, 1):
        image.GetRasterBand(band).WriteArray(samples)
    if alpha:
        colors = [gdal.GCI_GrayIndex, gdal.GCI_AlphaBand] if bands == 2 else [gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand]
        for band, color in enumerate(colors, 1):
            image.GetRasterBand(band).SetColorInterpretation(color)
    return image


def create_internal(path, pixels, mask, *, fill_order=1, rows_per_strip=5, mask_rows_per_strip=None):
    bands, height, width = pixels.shape
    image_tags, mask_tags = 12, 12
    image_ifd = 8
    mask_ifd = image_ifd + 6 + 12*image_tags
    content = bytearray(b'II' + struct.pack('<HI', 42, image_ifd))
    content.extend(bytes(6 + 12*image_tags + 6 + 12*mask_tags))

    def append(data):
        if len(content) % 2:
            content.append(0)
        offset = len(content)
        content.extend(data)
        return offset

    def array(values, kind):
        packed = struct.pack('<'+kind*len(values), *values)
        return int.from_bytes(packed.ljust(4, b'\0'), 'little') if len(packed) <= 4 else append(packed)

    image_rows = pixels.transpose(1, 2, 0).astype('<u2')
    mask_rows = np.packbits(mask != 0, axis=1, bitorder='big' if fill_order == 1 else 'little')
    image_chunks = [image_rows[y:y+rows_per_strip].tobytes() for y in range(0, height, rows_per_strip)]
    mask_rows_per_strip = rows_per_strip if mask_rows_per_strip is None else mask_rows_per_strip
    mask_chunks = [mask_rows[y:y+mask_rows_per_strip].tobytes() for y in range(0, height, mask_rows_per_strip)]
    image_offsets = [append(chunk) for chunk in image_chunks]
    mask_offsets = [append(chunk) for chunk in mask_chunks]
    image = [(256, 4, 1, width), (257, 4, 1, height),
             (258, 3, bands, array([16]*bands, 'H')), (259, 3, 1, 1), (262, 3, 1, 2),
             (273, 4, len(image_chunks), array(image_offsets, 'I')), (277, 3, 1, bands),
             (278, 4, 1, rows_per_strip), (279, 4, len(image_chunks), array(list(map(len, image_chunks)), 'I')),
             (284, 3, 1, 1), (339, 3, bands, array([1]*bands, 'H')), (42113, 2, 2, ord('0'))]
    validity = [(254, 4, 1, 4), (256, 4, 1, width), (257, 4, 1, height),
                (258, 3, 1, 1), (259, 3, 1, 1), (262, 3, 1, 4), (266, 3, 1, fill_order),
                (273, 4, len(mask_chunks), array(mask_offsets, 'I')), (277, 3, 1, 1),
                (278, 4, 1, mask_rows_per_strip), (279, 4, len(mask_chunks), array(list(map(len, mask_chunks)), 'I')),
                (284, 3, 1, 1)]
    for offset, entries, following, count in [(image_ifd, image, mask_ifd, image_tags),
                                             (mask_ifd, validity, 0, mask_tags)]:
        assert len(entries) == count
        directory = struct.pack('<H', count) + b''.join(struct.pack('<HHII', *entry) for entry in sorted(entries))
        directory += struct.pack('<I', following)
        content[offset:offset+len(directory)] = directory
    path.write_bytes(content)


def observe(path):
    gdal.UseExceptions()
    image = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=['GTiff'])
    selected = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=['GTiff'],
                           open_options=['OVERVIEW_LEVEL=NONE'])
    bands = [selected.GetRasterBand(i+1) for i in range(selected.RasterCount)]
    masks = [band.GetMaskBand().ReadAsArray() for band in bands]
    flags = [band.GetMaskFlags() for band in bands]
    colors = [gdal.GetColorInterpretationName(band.GetColorInterpretation()) for band in bands]
    if flags[0] & gdal.GMF_PER_DATASET:
        combined = masks[0]
    elif image.RasterCount == 4 and colors[0] == 'Red':
        combined = masks[3]
    else:
        combined = np.any(np.stack(masks), axis=0).astype('uint8')*255
    storage_path = Path(str(path)+'.msk')
    if storage_path.exists():
        storage = gdal.OpenEx(str(storage_path), gdal.OF_RASTER, allowed_drivers=['GTiff'])
    elif flags[0] & gdal.GMF_PER_DATASET and not flags[0] & gdal.GMF_ALPHA:
        storage = image.GetRasterBand(1).GetMaskBand().GetDataset()
    else:
        storage = image
    storage_band = storage.GetRasterBand(1)
    mask_bands = [band.GetMaskBand() for band in bands]
    if storage_path.exists():
        selected_mask = gdal.OpenEx(str(storage_path), gdal.OF_RASTER,
            allowed_drivers=['GTiff'], open_options=['OVERVIEW_LEVEL=NONE'])
        mask_bands = [selected_mask.GetRasterBand(1 if selected_mask.RasterCount == 1 else i+1)
                      for i in range(len(bands))]
    probes = []
    for window, footprint in [
            ((1, 1, image.RasterXSize-2, image.RasterYSize-2),
             (1, 1, image.RasterXSize-2, image.RasterYSize-2)),
            ((1.25, 1.5, image.RasterXSize-2.5, image.RasterYSize-2.75),
             (1.25, 1.5, image.RasterXSize-2.5, image.RasterYSize-2.75)),
            ((-2, -1, 8, 6), (0, 0, min(6, image.RasterXSize), min(5, image.RasterYSize)))]:
        request = dict(zip(('xoff', 'yoff', 'win_xsize', 'win_ysize'), footprint))
        request.update(buf_xsize=11, buf_ysize=7, resample_alg=gdal.GRIORA_NearestNeighbour)
        sampled = [band.ReadAsArray(**request) for band in mask_bands]
        if flags[0] & gdal.GMF_PER_DATASET:
            dataset_mask = sampled[0]
        elif image.RasterCount == 4 and colors[0] == 'Red':
            dataset_mask = sampled[3]
        else:
            dataset_mask = np.any(np.stack(sampled), axis=0).astype('uint8')*255
        probes.append({'window': list(window), 'shape': [7, 11],
                       'band_masks_hex': [v.tobytes().hex() for v in sampled],
                       'dataset_mask_hex': dataset_mask.tobytes().hex(),
                       'pixels_hex': [band.ReadAsArray(**request).tobytes().hex() for band in bands]})
    overviews = []
    for index in range(image.GetRasterBand(1).GetOverviewCount()):
        reduced = [image.GetRasterBand(i+1).GetOverview(index) for i in range(image.RasterCount)]
        width, height = reduced[0].XSize, reduced[0].YSize
        sampled = []
        for band_index, band in enumerate(bands, 1):
            mask = image.GetRasterBand(band_index).GetMaskBand()
            matching = [mask.GetOverview(i) for i in range(mask.GetOverviewCount())
                        if (mask.GetOverview(i).XSize, mask.GetOverview(i).YSize) == (width, height)]
            sampled.append(matching[0].ReadAsArray() if matching else mask_bands[band_index-1].ReadAsArray(
                buf_xsize=width, buf_ysize=height, resample_alg=gdal.GRIORA_NearestNeighbour))
        combined_overview = (sampled[0] if flags[0] & gdal.GMF_PER_DATASET else sampled[3]
            if image.RasterCount == 4 and colors[0] == 'Red' else
            np.any(np.stack(sampled), axis=0).astype('uint8')*255)
        overviews.append({'shape': [image.RasterCount, height, width],
            'pixels_hex': [band.ReadRaster().hex() for band in reduced],
            'band_masks_hex': [value.tobytes().hex() for value in sampled],
            'dataset_mask_hex': combined_overview.tobytes().hex()})
    return {
        'overviews': overviews,
        'nearest_probes': probes,
        'shape': [image.RasterCount, image.RasterYSize, image.RasterXSize],
        'dtype': str(bands[0].ReadAsArray().dtype),
        'pixels_hex': [band.ReadRaster().hex() for band in bands],
        'band_masks_hex': [mask.tobytes().hex() for mask in masks],
        'dataset_mask_hex': combined.tobytes().hex(),
        'mask_flags': flags, 'color_interpretations': colors,
        'nodata': bands[0].GetNoDataValue(), 'block': bands[0].GetBlockSize(),
        'compression': image.GetMetadataItem('COMPRESSION', 'IMAGE_STRUCTURE') or 'NONE',
        'storage': {'bands': storage.RasterCount, 'width': storage.RasterXSize, 'height': storage.RasterYSize,
                    'dtype': str(storage_band.ReadAsArray().dtype), 'block': storage_band.GetBlockSize(),
                    'sample_bits': int(storage_band.GetMetadataItem('NBITS', 'IMAGE_STRUCTURE') or gdal.GetDataTypeSize(storage_band.DataType)),
                    'compression': storage.GetMetadataItem('COMPRESSION', 'IMAGE_STRUCTURE') or 'NONE',
                    'interleave': storage.GetMetadataItem('INTERLEAVE', 'IMAGE_STRUCTURE') or 'BAND',
                    'predictor': storage.GetMetadataItem('PREDICTOR', 'IMAGE_STRUCTURE') or '1'},
    }


def generate(out):
    if gdal.VersionInfo('RELEASE_NAME') != '3.8.4':
        raise RuntimeError('GDAL 3.8.4 is required')
    gdal.UseExceptions()
    gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')
    out.mkdir(parents=True, exist_ok=True)
    rows, cols = np.indices((19, 33), dtype=np.uint32)
    pixels = np.stack([((rows*13 + cols*7 + band*43) % 251 + 1).astype('uint16') for band in range(3)])
    pixels[0, 0, 0] = pixels[1, 0, 1] = pixels[2, 1, 0] = 0
    masks = np.stack([np.where((rows*3 + cols*5 + band*7) % 11 < 6, 255, 0).astype('uint8') for band in range(3)])
    masks[:, 0, 0] = [128, 0, 255]
    masks[:, 0, 2] = 0
    facts = {}
    valid = np.stack([np.arange(16, dtype='uint16').reshape(4, 4)*37 + band*113 for band in range(3)])
    path = out/'all_valid.tif'
    image = create(path, valid, 'NONE', False)
    for band, color in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand), 1):
        image.GetRasterBand(band).SetColorInterpretation(color)
    image = None
    facts['all_valid'] = {**observe(path), 'source_family': 'all_valid', 'storage_codec': 'NONE', 'storage_tiled': False}
    path = out/'replacement_c3.tif'
    image = create(path, pixels + np.uint16(4096), 'NONE', False)
    for band, color in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand), 1):
        image.GetRasterBand(band).SetColorInterpretation(color)
    image = None
    facts['replacement_c3'] = {**observe(path), 'source_family': 'all_valid', 'storage_codec': 'NONE', 'storage_tiled': False}
    for name, samples in [('binding_c1_deflate', pixels[:1]),
                          ('replacement_c1_deflate', pixels[:1] + np.uint16(4096))]:
        path = out/(name+'.tif')
        image = create(path, samples, 'DEFLATE', True)
        image = None
        facts[name] = {**observe(path), 'source_family': 'all_valid', 'storage_codec': 'DEFLATE', 'storage_tiled': True}
    path = out/'internal_uncompressed_c3.tif'
    create_internal(path, pixels, masks[0])
    facts['internal_uncompressed_c3'] = {**observe(path), 'source_family': 'internal', 'storage_codec': 'NONE', 'storage_tiled': False}
    large_rows, large_cols = np.indices((129, 385), dtype=np.uint32)
    large_pixels = np.stack([((large_rows*13+large_cols*7+band*43) % 251).astype('uint16') for band in range(3)])
    large_mask = np.where((large_rows*3+large_cols*5) % 11 < 6, 255, 0).astype('uint8')
    path = out/'internal_uncompressed_lsb_single_strip.tif'
    create_internal(path, large_pixels, large_mask, fill_order=2, rows_per_strip=3, mask_rows_per_strip=large_rows.shape[0])
    facts['internal_uncompressed_lsb_single_strip'] = {**observe(path), 'source_family': 'internal', 'storage_codec': 'NONE', 'storage_tiled': False}
    path = out/'internal_deflate_c3.tif'
    image = create(path, pixels, 'NONE', False)
    for band in range(1, 4):
        image.GetRasterBand(band).SetNoDataValue(0)
    gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', 'YES')
    try:
        image.CreateMaskBand(gdal.GMF_PER_DATASET)
        image.GetRasterBand(1).GetMaskBand().WriteArray((masks[0] != 0).astype('uint8')*255)
        image = None
    finally:
        gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', None)
    facts['internal_deflate_c3'] = {**observe(path), 'source_family': 'internal', 'storage_codec': 'DEFLATE', 'storage_tiled': False}
    for tiled in (False, True):
        for codec in ('NONE', 'LZW', 'DEFLATE'):
            for shared in (False, True):
                name = '_'.join(('external', 'shared' if shared else 'per_band', 'tile' if tiled else 'strip', codec.lower()))
                path = out / (name+'.tif')
                image = create(path, pixels, 'NONE', False)
                for band in range(1, 4):
                    image.GetRasterBand(band).SetNoDataValue(0)
                image = None
                side = create(Path(str(path)+'.msk'), masks[:1] if shared else masks, codec, tiled)
                side.SetMetadata({f'INTERNAL_MASK_FLAGS_{band}': '2' if shared else '0' for band in range(1, 4)})
                side = None
                facts[name] = {**observe(path), 'source_family': 'external', 'storage_codec': codec, 'storage_tiled': tiled, 'shared': shared}
        name = 'external_per_band_planar_'+('tile' if tiled else 'strip')+'_none'
        path = out/(name+'.tif')
        image = create(path, pixels, 'NONE', False)
        for band in range(1, 4):
            image.GetRasterBand(band).SetNoDataValue(0)
        image = None
        side = create(Path(str(path)+'.msk'), masks, 'NONE', tiled, interleave='BAND')
        side.SetMetadata({f'INTERNAL_MASK_FLAGS_{band}': '0' for band in range(1, 4)})
        side = None
        facts[name] = {**observe(path), 'source_family': 'external', 'storage_codec': 'NONE', 'storage_tiled': tiled, 'shared': False}
    name = 'external_replacement_shared_strip_none'
    path = out/(name+'.tif')
    image = create(path, pixels + np.uint16(4096), 'NONE', False)
    for band in range(1, 4):
        image.GetRasterBand(band).SetNoDataValue(0)
    image = None
    side = create(Path(str(path)+'.msk'), np.uint8(255)-masks[:1], 'NONE', False)
    side.SetMetadata({f'INTERNAL_MASK_FLAGS_{band}': '2' for band in range(1, 4)})
    side = None
    facts[name] = {**observe(path), 'source_family': 'external', 'storage_codec': 'NONE', 'storage_tiled': False, 'shared': True}
    for associated in (False, True):
        name = 'external_overview_' + ('associated' if associated else 'base_fallback') + '_none'
        path = out/(name+'.tif')
        image = create(path, pixels, 'NONE', False)
        for band in range(1, 4):
            image.GetRasterBand(band).SetNoDataValue(0)
        image.BuildOverviews('NEAREST', [2])
        image = None
        side = create(Path(str(path)+'.msk'), masks[:1], 'NONE', False)
        side.SetMetadata({f'INTERNAL_MASK_FLAGS_{band}': '2' for band in range(1, 4)})
        if associated:
            side.BuildOverviews('NEAREST', [2])
        side = None
        facts[name] = {**observe(path), 'source_family': 'external', 'storage_codec': 'NONE',
            'storage_tiled': False, 'shared': True}
    for dtype in ('uint8', 'uint16'):
        maximum = np.iinfo(dtype).max
        values = np.asarray([0, 1, 128, 255] if dtype == 'uint8' else [0, 1, 128, 256, 32768, 65535], dtype=dtype)
        alpha = values[(rows+cols) % len(values)]
        for bands in (2, 4):
            source = np.stack([((rows*13+cols*7+band*43) % 251).astype(dtype) for band in range(bands)])
            source[-1] = alpha
            source[0, 0, 1] = maximum
            for codec in ('NONE', 'LZW', 'DEFLATE'):
                name = '_'.join(('grayalpha' if bands == 2 else 'rgba', dtype, codec.lower()))
                path = out/(name+'.tif')
                image = create(path, source, codec, codec != 'NONE', alpha=True)
                image = None
                facts[name] = {**observe(path), 'source_family': 'alpha', 'storage_codec': codec, 'storage_tiled': codec != 'NONE'}
    (out/'oracles.json').write_text(json.dumps({'producer': 'GDAL 3.8.4', 'dataset_mask_model': 'shared band, otherwise RGBA band4, otherwise logical OR after native source observations', 'cases': facts}, indent=2, allow_nan=False)+'\n')
    manifest(out, facts)


def manifest(out, facts):
    def file(path, media='application/octet-stream'):
        actual = (out/path).resolve()
        return {'path': path, 'sha256': digest(actual), 'media_type': media}
    script = file('../../../scripts/'+SCRIPT.name, 'text/x-python')
    oracle = file('oracles.json', 'application/json')
    license_file = file('../../../LICENSE', 'text/plain')
    records = []
    for name, row in facts.items():
        bands, height, width = row['shape']
        sidecar = out/(name+'.tif.msk')
        inputs = [script, oracle]
        if sidecar.exists():
            inputs.append(file(sidecar.name, 'image/tiff'))
        compression = row['compression'].lower()
        organization = 'tile' if row['block'][0] != width else 'strip'
        records.append({
            'id': 'tiff-cuda-mask.'+name, 'artifact': file(name+'.tif', 'image/tiff'),
            'source': {'id': 'synthetic-'+name, 'file': script,
                'provenance': {'kind': 'first-party', 'origin': 'cugeo-raster/scripts/'+SCRIPT.name, 'revision': 'tiff-cuda-mask-generator-1.6.0', 'retrieved_on': '2026-11-14', 'description': 'Deterministic original samples, independent byte-mask storage codecs, uncompressed internal bits, intermediate alpha and equal-layout replacement samples.'},
                'license': {'name': 'Apache-2.0', 'url': 'https://www.apache.org/licenses/LICENSE-2.0', 'record': license_file, 'redistribution': 'allowed', 'required_notice': None}},
            'recipe': {'kind': 'generation', 'id': 'tiff-cuda-mask-gdal', 'version': '1.6.0', 'seed': 0, 'tool': {'name': 'GDAL GTiff', 'version': '3.8.4'}, 'command': ['python', 'scripts/'+SCRIPT.name], 'options': {'case': name, 'mask_codec': row['storage_codec'], 'mask_tiled': row['storage_tiled']}, 'inputs': inputs},
            'structure': {'format_family': 'tiff', 'container': 'classic-tiff', 'width': width, 'height': height, 'components': bands, 'dtype': row['dtype'], 'sample_bits': 8 if row['dtype'] == 'uint8' else 16, 'byte_order': 'little', 'interleave': 'bip', 'organization': organization, 'block': {'kind': organization, 'width': row['block'][0], 'height': row['block'][1]}, 'compression': compression, 'predictor': 'none' if compression == 'none' else 'horizontal', 'levels': 1 + len(row['overviews']), 'source_window': None, 'metadata': {'source_family': row['source_family'], 'nodata': row['nodata'], 'color_interpretations': row['color_interpretations'], 'sidecar': sidecar.name if sidecar.exists() else None, 'mask_storage': row['storage'], 'mask_tiled': row['storage_tiled']}},
            'oracle': {'producer': {'name': 'GDAL GTiff', 'version': '3.8.4'}, 'driver': {'required': 'GTiff', 'observed': 'GTiff'}, 'options': {'source_pixels_and_band_masks': 'GDAL 3.8.4', 'dataset_mask': 'independent combination model', 'pixel_byte_order': 'little'}, 'pixels': oracle, 'status': None, 'expected_error': None},
            'expectation': {'support_classification': 'required', 'outcome': 'success', 'failure_phase': None, 'destination_mutation': 'expected-output'}})
    (out/'SOURCE_MANIFEST.json').write_text(json.dumps({'$schema': 'https://curaster.local/schemas/fixture-oracle-manifest-v1.json', 'manifest_type': 'curaster-fixture-oracle-manifest', 'schema_version': 1, 'fixtures': records}, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root/'tests/data/tiff_cuda_masks'
            (root/'scripts').mkdir()
            shutil.copyfile(SCRIPT, root/'scripts'/SCRIPT.name)
            shutil.copyfile(ROOT/'LICENSE', root/'LICENSE')
            generate(candidate)
            expected = {p.name: p.read_bytes() for p in DEST.iterdir() if p.is_file() and p.name != 'README.md'}
            actual = {p.name: p.read_bytes() for p in candidate.iterdir() if p.is_file()}
            if expected != actual:
                changed = set(expected)^set(actual) | {name for name in expected.keys() & actual.keys() if expected[name] != actual[name]}
                raise ValueError('fixture/provenance regeneration differs: '+str(sorted(changed)))
        print('TIFF CUDA mask fixtures verified')
    else:
        generate(DEST)
        print('TIFF CUDA mask fixtures generated')


if __name__ == '__main__':
    main()
