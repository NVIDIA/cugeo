# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand fail-closed controls for the independent image acceptance runner."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from osgeo import gdal, osr

spec = importlib.util.spec_from_file_location('qualify_cuda', Path(__file__).resolve().parents[1] / 'qualify_cuda.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def focused_controls(root, controls):
    root.mkdir()
    source = np.array([[10., 20.], [30., 0.]], np.float32)
    np.save(root / 'source.npy', source)
    geometry = root / 'grid.npz'
    np.savez(geometry, values=np.array([[[0., 1.], [0., 1.]], [[0., 0.], [1., 1.]]]))
    q.save(root / 'packet.json', dict(geometry=str(geometry), pixel_center=False,
        registration_original=[0., 0., 1., 1.], destination=dict(source_shape=[2, 2])))
    points = np.array([[[.75, .75], [1.25, .75]], [[.75, 1.25], [1.25, 1.25]]])
    np.save(root / 'focused-query.npy', np.column_stack((np.arange(4), points.reshape(-1, 2))))
    np.save(root / 'bilinear-error.npy', np.zeros((2, 2, 2, 2)))
    crs = osr.SpatialReference(); crs.ImportFromEPSG(4326)
    src = gdal.GetDriverByName('MEM').Create('', 2, 2, 1, gdal.GDT_Float32)
    src.SetGeoTransform((0., 1., 0., 0., 0., 1.)); src.SetProjection(crs.ExportToWkt())
    src.GetRasterBand(1).WriteArray(source); src.GetRasterBand(1).SetNoDataValue(0.)
    expected = {}
    for mode, algorithm in (('nearest', gdal.GRA_NearestNeighbour), ('bilinear', gdal.GRA_Bilinear)):
        dst = gdal.GetDriverByName('MEM').Create('', 2, 2, 1, gdal.GDT_Float32)
        dst.SetGeoTransform((.5, .5, 0., .5, 0., .5)); dst.SetProjection(crs.ExportToWkt())
        dst.GetRasterBand(1).SetNoDataValue(0.); dst.GetRasterBand(1).Fill(0.)
        gdal.ReprojectImage(src, dst, None, None, algorithm)
        expected[mode] = dst.ReadAsArray()
        np.save(root / (mode + '.npy'), expected[mode])
        np.save(root / (mode + '-status.npy'), np.where(expected[mode] == 0., 2, 0).astype(np.uint8))
        np.save(root / (mode + '-map.npy'), points)
    spec = importlib.util.spec_from_file_location('focus_full', Path(q.__file__).with_name('focus_full.py'))
    cpu = importlib.util.module_from_spec(spec); spec.loader.exec_module(cpu)
    def check():
        q.require(q.focused(root, root / 'cuda-focused.json')['passed'], 'CUDA focused oracle rejected GDAL holes')
        q.require(cpu.qualify(root)['passed'], 'CPU focused oracle rejected GDAL holes')
    check()
    controls.append('focused_hole_pixels_from_GDAL_accepted')
    for label, field, value in (('normalization', 'bilinear.npy', 15.),
                                ('mapped_pixel_gate', 'bilinear-status.npy', 2)):
        path = root / field
        saved = np.load(path); changed = saved.copy(); changed[0, 0] = value
        np.save(path, changed)
        q.require(not q.focused(root, root / 'cuda-focused.json')['passed'], label + ' CUDA mutation escaped')
        try:
            cpu.qualify(root)
        except AssertionError:
            pass
        else:
            raise AssertionError(label + ' CPU mutation escaped')
        np.save(path, saved)
        controls.append('focused_' + label + '_rejected_by_both')
    check()


def run(output):
    controls = []
    with tempfile.TemporaryDirectory(prefix='acceptance-controls-', dir=output.parent) as directory:
        root = Path(directory)
        focused_controls(root / 'focused', controls)
        shape = (3, 5)
        d = {'width': 5, 'height': 3, 'geotransform': [500000, 10, 0, 4900000, 0, -10],
             'crs': 'EPSG:32615', 'source_sha256': 'synthetic-input-fixture'}
        pixels = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 0]], np.float32)
        status = np.where(pixels != 0, 0, 2).astype(np.uint8)
        geometry = root / 'grid.npz'
        np.savez(geometry, values=np.array([[[0., 1.], [0., 1.]], [[0., 0.], [1., 1.]]]))
        q.save(root / 'packet.json', {'destination': d, 'geometry': str(geometry),
                                      'source_sha256': d['source_sha256']})
        qualified = {'ready': True, 'geometry_qualified': True, 'grid_npz_sha256': q.sha(geometry),
                     'outputs': {'reference': {}, 'sen2vm': {}}}
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(32615)
        def write(path, array):
            ds = gdal.GetDriverByName('GTiff').Create(str(path), 5, 3, 1, gdal.GDT_Float32)
            ds.SetGeoTransform(d['geotransform'])
            ds.SetProjection(crs.ExportToWkt())
            ds.GetRasterBand(1).SetNoDataValue(0)
            ds.GetRasterBand(1).WriteArray(array)
            ds.FlushCache()
        for mode, filt in [('nearest', 'near'), ('bilinear', 'bilinear')]:
            np.save(root / (mode + '.npy'), pixels)
            np.save(root / (mode + '-status.npy'), status)
            write(root / (mode + '.tif'), pixels)
            for engine in qualified['outputs']:
                path = root / (engine + '-' + filt + '.tif')
                write(path, pixels)
                qualified['outputs'][engine][filt] = {'path': str(path), 'sha256': q.sha(path)}
        q.require(q.compare_band(root, d, qualified)['passed'], 'unmodified fixture rejected')
        controls.append('unmodified_complete_pixels_accepted')
        for name, value, status_value in [('nearest_row', 99., 0), ('mask', 0., 2),
                                           ('NaN', float('nan'), 0), ('unresolved', 0., 3),
                                           ('unknown_status', 6., 5)]:
            changed = pixels.copy()
            changed_status = status.copy()
            changed[1, 1] = value
            changed_status[1, 1] = status_value
            np.save(root / 'nearest.npy', changed)
            np.save(root / 'nearest-status.npy', changed_status)
            write(root / 'nearest.tif', changed)
            q.require(not q.compare_band(root, d, qualified)['passed'], name + ' mutation escaped')
            controls.append(name + '_rejected')
        np.save(root / 'nearest.npy', pixels)
        np.save(root / 'nearest-status.npy', status)
        write(root / 'nearest.tif', pixels)
        for value, accepted in [(6.005, True), (6.02, False)]:
            changed = pixels.copy()
            changed[1, 1] = value
            np.save(root / 'bilinear.npy', changed)
            write(root / 'bilinear.tif', changed)
            q.require(q.compare_band(root, d, qualified)['passed'] == accepted, 'bilinear tolerance failure')
            controls.append('bilinear_' + str(value) + ('_accepted' if accepted else '_rejected'))
        (root / 'nearest-status.npy').unlink()
        try:
            q.compare_band(root, d, qualified)
        except FileNotFoundError:
            controls.append('missing_status_rejected')
        else:
            raise AssertionError('missing output accepted')
        np.save(root / 'nearest-status.npy', status)
        np.save(root / 'bilinear.npy', pixels)
        write(root / 'bilinear.tif', pixels)
        raw = np.zeros(shape, np.uint8)
        raw[pixels == 0] = 1
        np.save(root / 'inverse-status.npy', raw)
        source_map = np.ones((*shape, 2), np.float64)
        source_map[raw != 0] = np.nan
        for mode in ('nearest', 'bilinear'):
            np.save(root / (mode + '-map.npy'), source_map)
        q.save(root / 'native-run.json', {'complete': True, 'inverse_route': 'cuda-local',
                                         'pixels': pixels.size, 'diagnostics': True,
                                         'inverse_status_counts': np.bincount(raw.ravel(), minlength=7).tolist()})
        fixture_artifact = Path(q.__file__)
        q.save(root / 'command.json', {'argv': [str(fixture_artifact)],
                                      'binary_sha256': q.sha(fixture_artifact),
                                      'environment': {'CUGEO_FULL_INVERSE_LIBRARY': str(fixture_artifact),
                                                      'CUGEO_FULL_CAST_LIBRARY': str(fixture_artifact)}})
        source_status = status.copy()
        source_status[pixels == 0] = 1
        for mode in ('nearest', 'bilinear'):
            np.save(root / (mode + '-status.npy'), source_status)
        q.require(q.compare_band(root, d, qualified, True)['passed'], 'valid CUDA audit control rejected')
        controls.append('complete_cuda_populations_accepted')
        changed_map = source_map.copy()
        changed_map[0, 0] = 0.
        np.save(root / 'nearest-map.npy', changed_map)
        try:
            q.compare_band(root, d, qualified, True)
        except AssertionError:
            controls.append('failed_inverse_without_nan_map_rejected')
        else:
            raise AssertionError('failed inverse non-NaN map accepted')
        np.save(root / 'nearest-map.npy', source_map)
        source_status[0, 0] = 2
        np.save(root / 'nearest-status.npy', source_status)
        q.require(not q.compare_band(root, d, qualified, True)['passed'], 'inverse/sampler mismatch accepted')
        controls.append('inverse_sampler_mismatch_rejected')
    base = next(r for r in q.descriptor_records() if r['id'] == 'search_nonlinear/f64')
    q.require(q.check_answer(base, np.array([.25, .25]), 0) == 'matched', 'exact analytic answer rejected')
    controls.append('exact_analytic_root_accepted')
    ambiguous = next(r for r in q.descriptor_records() if r['id'] == 'search_adjacent_near/f64')
    for name, record, coordinates, status in [
        ('wrong_nearest_boundary', base, [1., .25], 0),
        ('unique_as_absent', base, [float('nan')] * 2, 1),
        ('distinct_roots_merged', ambiguous, [1., .5], 0),
        ('failure_without_nan_fill', base, [.25, .25], 5),
    ]:
        try:
            q.check_answer(record, np.array(coordinates), status)
        except AssertionError:
            controls.append(name + '_rejected')
        else:
            raise AssertionError(name + ' analytic mutation escaped')
    result = {'passed': True, 'checks': len(controls), 'controls': controls, **q.identity()}
    q.save(output, result)
    return result


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
