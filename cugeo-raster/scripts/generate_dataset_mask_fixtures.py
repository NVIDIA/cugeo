#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate source validity fixtures with GDAL 3.8.4 and Rasterio 1.3.10.

Run from cugeo-raster with a GDAL 3.8.4 Python and a separate Rasterio
1.3.10/GDAL 3.8.4 Python: python scripts/generate_dataset_mask_fixtures.py
--rasterio-python /path/to/python [--check]. The wrapper process imports no
osgeo modules; neither reference is a runtime dependency.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'tests/data/dataset_masks'
SCRIPT = Path(__file__).resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrapper(paths):
    import rasterio
    if (rasterio.__version__, rasterio.__gdal_version__) != ('1.3.10', '3.8.4'):
        raise ValueError('Rasterio 1.3.10 linked to GDAL 3.8.4 required')
    result = {}
    for path in paths:
        with rasterio.open(path) as ds:
            result[Path(path).stem] = ds.dataset_mask().tolist()
    print(json.dumps(result, allow_nan=False))



def write_packed_mask(path, pixels, mask, *, compression=1, fill_order=1):
    width, height = 4, 4
    image_entries, mask_entries = 10, 11 + int(fill_order != 1)
    image_ifd = 8
    mask_ifd = image_ifd + 2 + image_entries * 12 + 4
    image_offset = mask_ifd + 2 + mask_entries * 12 + 4
    mask_offset = image_offset + width * height

    def entry(tag, kind, value):
        return struct.pack('<HHI', tag, kind, 1) + (struct.pack('<H', value) + b'\0\0' if kind == 3 else struct.pack('<I', value))

    def directory(entries, next_ifd):
        return struct.pack('<H', len(entries)) + b''.join(entry(*item) for item in entries) + struct.pack('<I', next_ifd)

    common = [(256, 4, width), (257, 4, height), (259, 3, 1),
              (277, 3, 1), (278, 4, height), (284, 3, 1)]
    image = sorted(common + [(258, 3, 8), (262, 3, 1), (273, 4, image_offset), (279, 4, width*height)])
    bits = bytes(sum((int(mask[y, x] != 0) << (7-x if fill_order == 1 else x)) for x in range(width)) for y in range(height))
    if compression != 1:
        from osgeo import gdal
        virtual = '/vsimem/dataset-mask-encoder.tif'
        ds = gdal.GetDriverByName('GTiff').Create(virtual, width, height, 1, gdal.GDT_Byte,
                                                 ['NBITS=1', 'COMPRESS='+{5: 'LZW', 8: 'DEFLATE'}[compression]])
        ds.GetRasterBand(1).WriteArray(mask != 0)
        ds = None
        ds = gdal.Open(virtual)
        offset = int(ds.GetRasterBand(1).GetMetadataItem('BLOCK_OFFSET_0_0', 'TIFF'))
        length = int(ds.GetRasterBand(1).GetMetadataItem('BLOCK_SIZE_0_0', 'TIFF'))
        handle = gdal.VSIFOpenL(virtual, 'rb')
        gdal.VSIFSeekL(handle, offset, 0)
        bits = bytes(gdal.VSIFReadL(1, length, handle))
        gdal.VSIFCloseL(handle)
        ds = None
        gdal.Unlink(virtual)
        if fill_order == 2:
            bits = bytes(int(f'{byte:08b}'[::-1], 2) for byte in bits)
    mask_common = [(tag, kind, compression if tag == 259 else value) for tag, kind, value in common]
    validity = sorted(mask_common + [(254, 4, 4), (258, 3, 1), (262, 3, 4), (273, 4, mask_offset), (279, 4, len(bits))]
                      + ([(266, 3, fill_order)] if fill_order != 1 else []))
    path.write_bytes(b'II' + struct.pack('<HI', 42, image_ifd) + directory(image, mask_ifd) + directory(validity, 0) + pixels.tobytes() + bits)


def directory_facts(gdal, path, roles, mask_fill_order=1):
    result = []
    for index, role, associated in roles:
        ds = gdal.Open(f'GTIFF_DIR:{index}:{path}')
        band = ds.GetRasterBand(1)
        block = band.GetBlockSize()
        bits = int(band.GetMetadataItem('NBITS', 'IMAGE_STRUCTURE') or gdal.GetDataTypeSize(band.DataType))
        result.append({'directory': index, 'role': role, 'associated_image': associated,
                       'width': ds.RasterXSize, 'height': ds.RasterYSize,
                       'bands': ds.RasterCount, 'sample_bits': bits,
                       'fill_order': mask_fill_order if role in ('mask', 'mask_overview') else 1,
                       'interleave': (ds.GetMetadataItem('INTERLEAVE', 'IMAGE_STRUCTURE') or 'BAND').lower(),
                       'compression': (ds.GetMetadataItem('COMPRESSION', 'IMAGE_STRUCTURE') or 'NONE').lower(),
                       'organization': 'tile' if block[0] != ds.RasterXSize else 'strip',
                       'block': block})
        ds = None
    return result


def write_multiblock_mask(gdal, path, pixels, mask, organization, compression):
    height, width = pixels.shape
    options = ['NBITS=1', 'COMPRESS='+compression]
    options += ['TILED=YES', 'BLOCKXSIZE=16', 'BLOCKYSIZE=16'] if organization == 'tile' else ['BLOCKYSIZE=5']
    source = gdal.GetDriverByName('GTiff').Create(str(path), width, height, 1, gdal.GDT_Byte, options)
    source.GetRasterBand(1).WriteArray(mask != 0)
    source = None
    content = bytearray(path.read_bytes())
    root = struct.unpack_from('<I', content, 4)[0]
    count = struct.unpack_from('<H', content, root)[0]
    entries = [bytes(content[root+2+i*12:root+2+(i+1)*12]) for i in range(count)]
    entries = [entry for entry in entries if struct.unpack_from('<H', entry)[0] not in (254, 262)]
    entries += [struct.pack('<HHII', 254, 4, 1, 4), struct.pack('<HHII', 262, 3, 1, 4)]
    entries.sort(key=lambda entry: struct.unpack_from('<H', entry)[0])
    mask_ifd = len(content)
    content.extend(struct.pack('<H', len(entries))+b''.join(entries)+struct.pack('<I', 0))
    image_offset = len(content)
    content.extend(pixels.tobytes())
    image_ifd = len(content)
    image_entries = sorted([(256, 4, width), (257, 4, height), (258, 3, 8),
                            (259, 3, 1), (262, 3, 1), (273, 4, image_offset),
                            (277, 3, 1), (278, 4, height), (279, 4, width*height), (284, 3, 1)])
    content.extend(struct.pack('<H', len(image_entries)))
    for tag, kind, value in image_entries:
        content.extend(struct.pack('<HHII', tag, kind, 1, value))
    content.extend(struct.pack('<I', mask_ifd))
    struct.pack_into('<I', content, 4, image_ifd)
    path.write_bytes(content)

def generate(out, rasterio_python=None, dataset_masks=None):
    import numpy as np
    from osgeo import gdal
    if gdal.VersionInfo('RELEASE_NAME') != '3.8.4':
        raise ValueError('GDAL 3.8.4 required')
    gdal.UseExceptions()
    gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')
    driver = gdal.GetDriverByName('GTiff')
    out.mkdir(parents=True, exist_ok=True)
    base = np.array([[[0, 1, 0, 7], [7, 7, 3, 4], [2, 5, 0, 9], [0, 6, 8, 1]],
                     [[2, 0, 0, 7], [7, 4, 3, 0], [2, 0, 5, 9], [0, 6, 1, 2]]], dtype='uint8')
    alpha8 = np.array([[[0, 1, 7, 2]], [[3, 0, 7, 3]], [[4, 5, 7, 4]], [[0, 1, 128, 255]]], dtype='uint8')
    alpha16 = np.full((4, 1, 6), 1000, dtype='uint16')
    alpha16[3, 0] = [0, 1, 128, 256, 32768, 65535]
    nan = np.array([[[np.nan, 0, 3, 4]], [[1, np.nan, 3, 0]]], dtype='float32')
    mask = np.array([[255, 0, 255, 0], [0, 255, 255, 0], [255, 255, 0, 255], [0, 255, 0, 255]], dtype='uint8')
    other = 255-mask
    byte_mask = mask.copy()
    byte_mask[0, 0] = 128
    specs = [
        ('all_valid', base, None, None), ('nodata', base, 0, None),
        ('nan_nodata', nan, float('nan'), None), ('undeclared_nan', nan, None, None),
        ('internal', base, 0, 'internal'), ('internal_uncompressed', base[:1], None, 'uncompressed'), ('shared_sidecar', base, 0, 'shared'),
        ('per_band_sidecar', base, 0, 'per_band'), ('internal_external_conflict', base, 0, 'conflict'),
        ('alpha_u8', alpha8, None, None), ('alpha_u16', alpha16, None, None),
        ('alpha_nodata', alpha8, 0, None),
        ('internal_lzw', base[:1], None, 'lzw'), ('internal_lsb', base[:1], None, 'lsb'),
        ('internal_lzw_lsb', base[:1], None, 'lzw_lsb'), ('internal_deflate_lsb', base[:1], None, 'deflate_lsb'), ('internal_overview', base, 0, 'overview'),
        ('unrelated_directory', base, 0, 'unrelated'),
    ]
    rows, cols = np.indices((23, 37))
    multiblock_pixels = ((rows*13 + cols*7) % 256).astype('uint8')[None]
    multiblock_mask = np.where((rows*3 + cols*5) % 11 < 6, 255, 0).astype('uint8')
    specs += [(f'multiblock_{organization}_{compression.lower()}', multiblock_pixels, None,
               f'blocks:{organization}:{compression}')
              for organization in ('tile', 'strip') for compression in ('NONE', 'LZW', 'DEFLATE')]
    paths = []
    facts = {}
    for name, data, nodata, mode in specs:
        path = out / (name + '.tif')
        bands, height, width = data.shape
        mask_fill_order = 2 if mode in ('lsb', 'lzw_lsb', 'deflate_lsb') else 1
        dtype = {'uint8': gdal.GDT_Byte, 'uint16': gdal.GDT_UInt16, 'float32': gdal.GDT_Float32}[str(data.dtype)]
        if mode and mode.startswith('blocks:'):
            _, organization, compression = mode.split(':')
            write_multiblock_mask(gdal, path, data[0], multiblock_mask, organization, compression)
            ds = None
        elif mode in ('uncompressed', 'lzw', 'lsb', 'lzw_lsb', 'deflate_lsb'):
            write_packed_mask(path, data[0], mask, compression=5 if mode in ('lzw', 'lzw_lsb') else 8 if mode == 'deflate_lsb' else 1, fill_order=mask_fill_order)
            ds = None
        else:
            ds = driver.Create(str(path), width, height, bands, dtype, options=['COMPRESS=NONE'])
            for i in range(bands):
                b = ds.GetRasterBand(i+1)
                b.WriteArray(data[i])
                if nodata is not None:
                    b.SetNoDataValue(nodata)
                if bands == 4:
                    b.SetColorInterpretation([gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand][i])
            if mode in ('internal', 'conflict', 'overview'):
                gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', 'YES')
                ds.CreateMaskBand(gdal.GMF_PER_DATASET)
                ds.GetRasterBand(1).GetMaskBand().WriteArray(mask)
        if mode == 'overview':
            ds.BuildOverviews('NEAREST', [2])
        ds = None
        gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', None)
        if mode == 'unrelated':
            page = driver.Create(str(path), width, height, 1, gdal.GDT_Byte, options=['APPEND_SUBDATASET=YES'])
            page.GetRasterBand(1).WriteArray(np.array([[0, 9, 0, 9]] * height, dtype='uint8'))
            page = None
        if mode in ('shared', 'per_band', 'conflict'):
            count = bands if mode == 'per_band' else 1
            side = driver.Create(str(path)+'.msk', width, height, count, gdal.GDT_Byte, options=['COMPRESS=NONE'])
            for i in range(count):
                side.GetRasterBand(i+1).WriteArray((byte_mask if i == 0 else other) if mode != 'conflict' else np.full_like(mask, 255))
            side.SetMetadata({f'INTERNAL_MASK_FLAGS_{i+1}': '0' if mode == 'per_band' else '2' for i in range(bands)})
            side = None
        ds = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=['GTiff'])
        record = {'shape': [bands, height, width], 'dtype': str(data.dtype),
                  'nodata': 'NaN' if isinstance(nodata, float) and np.isnan(nodata) else nodata,
                  'color_interpretations': [gdal.GetColorInterpretationName(ds.GetRasterBand(i+1).GetColorInterpretation()) for i in range(bands)],
                  'pixels_hex': [ds.GetRasterBand(i+1).ReadRaster().hex() for i in range(bands)],
                  'band_masks': [ds.GetRasterBand(i+1).GetMaskBand().ReadAsArray().tolist() for i in range(bands)],
                  'mask_flags': [ds.GetRasterBand(i+1).GetMaskFlags() for i in range(bands)],
                  'overviews': []}
        for i in range(ds.GetRasterBand(1).GetOverviewCount()):
            ov = ds.GetRasterBand(1).GetOverview(i)
            record['overviews'].append({'shape': [ov.YSize, ov.XSize], 'pixels_hex': [ds.GetRasterBand(b+1).GetOverview(i).ReadRaster().hex() for b in range(bands)],
                                       'band_masks': [ds.GetRasterBand(b+1).GetOverview(i).GetMaskBand().ReadAsArray().tolist() for b in range(bands)],
                                       'mask_flags': [ds.GetRasterBand(b+1).GetOverview(i).GetMaskFlags() for b in range(bands)]})
        ds = None
        if mode == 'unrelated':
            page = gdal.Open(f'GTIFF_DIR:2:{path}')
            band = page.GetRasterBand(1)
            record['unrelated_directory'] = {'directory': 2, 'shape': [page.RasterYSize, page.RasterXSize], 'pixels_hex': band.ReadRaster().hex(), 'band_mask': band.GetMaskBand().ReadAsArray().tolist(), 'mask_flags': band.GetMaskFlags()}
            page = None
        roles = [(1, 'image', None)]
        if mode in ('internal', 'conflict', 'uncompressed', 'lzw', 'lsb', 'lzw_lsb', 'deflate_lsb') or (mode and mode.startswith('blocks:')):
            roles.append((2, 'mask', 1))
        elif mode == 'overview':
            roles.extend([(2, 'mask', 1), (3, 'overview', 1), (4, 'mask_overview', 3)])
        elif mode == 'unrelated':
            roles.append((2, 'unrelated_image', None))
        record['directories'] = directory_facts(gdal, path, roles, mask_fill_order)
        if mode in ('shared', 'per_band', 'conflict'):
            record['sidecar_directories'] = directory_facts(gdal, str(path)+'.msk', [(1, 'external_mask', 1)])
        facts[name] = record
        paths.append(path)
    if rasterio_python:
        command = [rasterio_python, str(SCRIPT), '--wrapper', *map(str, paths)]
        dataset_masks = json.loads(subprocess.check_output(command, text=True, env={**os.environ, 'GDAL_PAM_ENABLED': 'NO'}))
    if dataset_masks is None or set(dataset_masks) != set(facts):
        raise ValueError('dataset-mask expectations do not match generated cases')
    for name, values in dataset_masks.items():
        facts[name]['dataset_mask'] = values
    (out/'oracles.json').write_text(json.dumps(facts, indent=2, allow_nan=False)+'\n')
    native_oracles(out, facts)
    manifest(out, facts)


def native_oracles(out, facts):
    notice = '// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n// SPDX-License-Identifier: Apache-2.0\n'
    header = [notice, '#pragma once\n#include <stdint.h>\n#include <stddef.h>\n',
              'struct dataset_mask_case { const char *path; size_t bands, height, width; const uint8_t *masks, *dataset; const uint32_t *flags; };\n']
    rust = [notice, "struct MaskCase { path: &'static str, bands: usize, height: usize, width: usize, masks: &'static [u8], dataset: &'static [u8], flags: &'static [u32] }\nconst MASK_CASES: &[MaskCase] = &[\n"]
    rows = []
    def flatten(value):
        return [number for row in value for number in row]
    for name, case in facts.items():
        masks = flatten([flatten(band) for band in case['band_masks']])
        dataset = flatten(case['dataset_mask'])
        flags = case['mask_flags']
        path = 'tests/data/dataset_masks/'+name+'.tif'
        bands, height, width = case['shape']
        for field, values, dtype in [('masks', masks, 'uint8_t'), ('dataset', dataset, 'uint8_t'), ('flags', flags, 'uint32_t')]:
            header.append('static const '+dtype+' '+name+'_'+field+'[] = {'+','.join(map(str, values))+'};\n')
        rows.append('  {"'+path+'", '+f'{bands}, {height}, {width}, '+name+'_masks, '+name+'_dataset, '+name+'_flags},\n')
        rust.append('    MaskCase { path: "'+path+'", '+f'bands: {bands}, height: {height}, width: {width}, '+', '.join(field+': &['+','.join(map(str, values))+']' for field, values in [('masks', masks), ('dataset', dataset), ('flags', flags)])+' },\n')
    header.extend(['static const struct dataset_mask_case dataset_mask_cases[] = {\n', *rows, '};\n'])
    rust.append('];\n')
    (out/'native.h').write_text(''.join(header))
    (out/'native.rs').write_text(''.join(rust))


def manifest(out, facts):
    def file(path, media='application/octet-stream'):
        return {'path': path, 'sha256': digest((out/path).resolve()), 'media_type': media}
    script = file('../../../scripts/generate_dataset_mask_fixtures.py', 'text/x-python')
    license_file = file('../../../LICENSE', 'text/plain')
    oracle = file('oracles.json', 'application/json')
    rows = []
    for name, record in facts.items():
        bands, height, width = record['shape']
        dtype = record['dtype']
        sidecar = out/(name+'.tif.msk')
        inputs = [script, oracle, file('native.h', 'text/x-c'), file('native.rs', 'text/x-rust')] + ([file(sidecar.name, 'image/tiff')] if sidecar.exists() else [])
        image = record['directories'][0]
        rows.append({'id': 'dataset-mask.'+name, 'artifact': file(name+'.tif', 'image/tiff'),
            'source': {'id': 'synthetic-'+name, 'file': script,
                'provenance': {'kind': 'first-party', 'origin': 'cugeo-raster/scripts/generate_dataset_mask_fixtures.py', 'revision': 'dataset-mask-generator-1.0.0', 'retrieved_on': '2026-11-13', 'description': 'Deterministic synthetic raster and mask samples.'},
                'license': {'name': 'Apache-2.0', 'url': 'https://www.apache.org/licenses/LICENSE-2.0', 'record': license_file, 'redistribution': 'allowed', 'required_notice': None}},
            'recipe': {'kind': 'generation', 'id': 'dataset-mask-gdal', 'version': '1.0.0', 'seed': 0, 'tool': {'name': 'GDAL GTiff', 'version': '3.8.4'}, 'command': ['python', 'scripts/generate_dataset_mask_fixtures.py', '--rasterio-python', '/path/to/rasterio-python'], 'options': {'case': name, 'compression': 'NONE'}, 'inputs': inputs},
            'structure': {'format_family': 'tiff', 'container': 'classic-tiff', 'width': width, 'height': height, 'components': bands, 'dtype': dtype, 'sample_bits': {'uint8': 8, 'uint16': 16, 'float32': 32}[dtype], 'byte_order': 'little', 'interleave': image['interleave'], 'organization': image['organization'], 'block': {'kind': image['organization'], 'width': image['block'][0], 'height': image['block'][1]}, 'compression': image['compression'], 'predictor': 'none', 'levels': 1+len(record['overviews']), 'source_window': None, 'metadata': {'nodata': record['nodata'], 'color_interpretations': record['color_interpretations'], 'sidecar': sidecar.name if sidecar.exists() else None, 'directories': record['directories'], 'sidecar_directories': record.get('sidecar_directories', [])}},
            'oracle': {'producer': {'name': 'GDAL GTiff', 'version': '3.8.4'}, 'driver': {'required': 'GTiff', 'observed': 'GTiff'}, 'options': {'source_pixels_and_masks': 'GDAL 3.8.4', 'dataset_mask_wrapper': 'Rasterio 1.3.10', 'dataset_mask_linked_gdal': '3.8.4', 'pixel_byte_order': 'little'}, 'pixels': oracle, 'status': None, 'expected_error': None},
            'expectation': {'support_classification': 'required', 'outcome': 'success', 'failure_phase': None, 'destination_mutation': 'expected-output'}})
    (out/'SOURCE_MANIFEST.json').write_text(json.dumps({'$schema':'https://curaster.local/schemas/fixture-oracle-manifest-v1.json', 'manifest_type':'curaster-fixture-oracle-manifest', 'schema_version':1, 'fixtures': rows}, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wrapper', nargs='+')
    parser.add_argument('--rasterio-python')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.wrapper:
        wrapper(args.wrapper)
        return
    if not args.rasterio_python:
        parser.error('--rasterio-python is required')
    if args.check:
        with tempfile.TemporaryDirectory() as temp:
            candidate = Path(temp)/'tests/data/dataset_masks'
            # Manifest inputs refer to repository files, so stage its relative parents.
            (Path(temp)/'scripts').mkdir()
            (Path(temp)/'scripts'/SCRIPT.name).write_bytes(SCRIPT.read_bytes())
            (Path(temp)/'LICENSE').write_bytes((ROOT/'LICENSE').read_bytes())
            generate(candidate, args.rasterio_python)
            expected = {p.name: p.read_bytes() for p in DEST.iterdir() if p.is_file() and p.name != 'README.md'}
            actual = {p.name: p.read_bytes() for p in candidate.iterdir() if p.is_file()}
            if expected != actual:
                raise ValueError('fixture or provenance differs from regeneration: '+str(sorted(set(expected) ^ set(actual) | {n for n in expected.keys() & actual.keys() if expected[n] != actual[n]})))
    else:
        generate(DEST, args.rasterio_python)
    print('dataset-mask corpus: verified' if args.check else 'dataset-mask corpus: generated')


if __name__ == '__main__':
    main()
