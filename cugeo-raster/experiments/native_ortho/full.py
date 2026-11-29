# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-granule local runner with explicitly selected CUDA or CPU inverse.

GDAL only decodes the fixture and writes/compares TIFF files. Geometry is the
qualified case's retained reference grid. The CUDA experiment exposes no public inverse API.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def prepare(case, band, destination, output, verify_source=True):
    output.mkdir(parents=True,exist_ok=True)
    gridpath=case/'reference'/f'{band}-grid.npz'
    grid=np.load(gridpath)
    values=grid['values'];assert values.shape[0]==3 and np.isfinite(values).all()
    for index,name in enumerate(('longitude','latitude')):
        np.save(output/(name+'.npy'),values[index].astype('<f8'),allow_pickle=False)
    start=time.perf_counter()
    source=gdal.Open(destination['source_image'])
    assert source.RasterCount==1
    assert source.GetRasterBand(1).DataType==gdal.GDT_UInt16
    assert [source.RasterYSize,source.RasterXSize]==destination['source_shape']
    if verify_source:
        pixels=source.ReadAsArray().astype('<f4')
        np.save(output/'source.npy',pixels,allow_pickle=False)
    else:
        assert os.environ.get('CUGEO_FULL_NATIVE_DECODE')=='1','source verification may be skipped only for native decode'
    decode=time.perf_counter()-start
    registration=[float(grid['pixel_offset'])+(.5*float(grid['pixel_step']) if bool(grid['pixel_center']) else 0),
                  float(grid['line_offset'])+(.5*float(grid['line_step']) if bool(grid['pixel_center']) else 0),
                  float(grid['pixel_step']),float(grid['line_step'])]
    packet={'destination':destination,'geometry':str(gridpath),'geometry_sha256':sha(gridpath),
            'registration_pixel_corner':registration,'grid_shape':list(values.shape[1:]),
            'registration_original':[float(grid[k]) for k in ('pixel_offset','line_offset','pixel_step','line_step')],
            'pixel_center':bool(grid['pixel_center']),
            'external_gdal_decode_convert_npy_seconds':decode,'source_pixels':source.RasterXSize*source.RasterYSize,
            'source_dtype':'float32','source_sha256':sha(Path(destination['source_image'])),
            'source_verification':verify_source,
            'runtime_pixels':('native cuGeo JP2 GPU decode and exact CUDA cast' if os.environ.get('CUGEO_FULL_NATIVE_DECODE')=='1' else 'explicit external GDAL Float32 fixture upload'),
            'inverse_route':os.environ['CUGEO_FULL_INVERSE'],
            'output_residency':os.environ.get('CUGEO_FULL_OUTPUT_RESIDENCY','host'),
            'runtime_inverse':('native local CUDA experiment' if os.environ['CUGEO_FULL_INVERSE']=='cuda' else 'explicit native CPU certificate baseline'),
            'runtime_sampler':'native cuGeo CUDA'}
    assert packet['source_sha256']==destination['source_sha256']
    save(output/'packet.json',packet)
    return packet

def execute(packet,output,threads,rows,binary):
    d=packet['destination'];h,w=d['source_shape'];gh,gw=packet['grid_shape']
    env=os.environ.copy();env['CUGEO_FULL_PACKET']=str(output)
    env['CUGEO_FULL_SHAPE']=','.join(map(str,[w,h,gw,gh,d['width'],d['height'],rows,threads]))
    env['CUGEO_FULL_GT']=','.join(map(str,d['geotransform']))
    env['CUGEO_FULL_REG']=','.join(map(str,packet['registration_original']))
    env['CUGEO_FULL_CENTER']='1' if packet['pixel_center'] else '0'
    env['CUGEO_FULL_EPSG']=d['crs'].split(':')[1]
    if os.environ.get('CUGEO_FULL_NATIVE_DECODE')=='1':env['CUGEO_FULL_JP2']=d['source_image']
    env['CUGEO_FULL_VERIFY_SOURCE']='1' if packet.get('source_verification',True) else '0'
    env['CUGEO_FULL_INVERSE']=packet['inverse_route']
    env['CUGEO_FULL_OUTPUT_RESIDENCY']=packet.get('output_residency','host')
    env['CUGEO_FULL_LABEL']=output.parent.name+'/'+output.name
    command=[str(binary),'native_ortho_full_band','--ignored','--nocapture','--test-threads=1']
    record={'argv':command,'environment':{k:v for k,v in env.items() if k.startswith('CUGEO_FULL_')},'binary_sha256':sha(binary)}
    t=time.perf_counter()
    with open(output/'native.log','w') as log:
        with subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT) as process:
            record['pid']=process.pid;save(output/'command.json',record)
            assert process.wait()==0,'native process failed; inspect native.log'
    return time.perf_counter()-t

def write(output,d):
    t=time.perf_counter();crs=osr.SpatialReference();crs.ImportFromEPSG(int(d['crs'].split(':')[1]))
    for mode in ('nearest','bilinear'):
        pixels=np.load(output/(mode+'.npy'),mmap_mode='r');statuses=np.load(output/(mode+'-status.npy'),mmap_mode='r')
        assert pixels.shape==statuses.shape==(d['height'],d['width'])
        ds=gdal.GetDriverByName('GTiff').Create(str(output/(mode+'.tif')),d['width'],d['height'],1,gdal.GDT_Float32,
            options=['TILED=YES','COMPRESS=DEFLATE','PREDICTOR=2','BIGTIFF=IF_SAFER'])
        ds.SetGeoTransform(d['geotransform']);ds.SetProjection(crs.ExportToWkt());b=ds.GetRasterBand(1);b.SetNoDataValue(0)
        for y in range(0,d['height'],256):b.WriteArray(pixels[y:y+256],0,y)
        ds.FlushCache();ds=None
    return time.perf_counter()-t

def compare(case,band,output,d):
    records=[]
    resident=json.loads((output/'native-run.json').read_text()).get('output_residency')=='device'
    if json.loads((output/'packet.json').read_text()).get('output_residency')=='device':
        assert resident,'requested device-resident route was not executed'
    for mode,filt in [('nearest','near'),('bilinear','bilinear')]:
        native=np.load(output/(mode+'.npy'),mmap_mode='r');status=np.load(output/(mode+'-status.npy'),mmap_mode='r')
        assert native.shape==status.shape==(d['height'],d['width'])
        if resident:
            bits=np.load(output/(mode+'-validity.npy'))
            assert bits.dtype==np.uint8 and bits.shape==((native.size+7)//8,)
            expanded=np.unpackbits(bits,bitorder='little')[:native.size].reshape(native.shape)
            assert np.array_equal(expanded,status==0),'exported full-band validity/status mismatch'
        written=gdal.Open(str(output/(mode+'.tif')))
        assert written.RasterCount==1 and written.GetRasterBand(1).DataType==gdal.GDT_Float32
        assert (written.RasterYSize,written.RasterXSize)==native.shape
        assert list(written.GetGeoTransform())==d['geotransform'] and written.GetRasterBand(1).GetNoDataValue()==0
        crs=osr.SpatialReference(wkt=written.GetProjection());assert int(crs.GetAuthorityCode(None))==int(d['crs'].split(':')[1])
        assert written.GetRasterBand(1).GetOverviewCount()==0
        for engine in ('reference','sen2vm'):
            ref=gdal.Open(str(case/engine/f'{band}-{filt}.tif'))
            assert ref and (ref.RasterYSize,ref.RasterXSize)==native.shape
            assert list(ref.GetGeoTransform())==d['geotransform']
            assert ref.GetRasterBand(1).GetNoDataValue()==0
            counts={'pixels':0,'native_valid':0,'reference_valid':0,'mask_mismatch':0,'over_tolerance':0,'nonfinite':0,'exact':0}
            codes=np.zeros(4,dtype=np.int64);mx=0.;ss=0.;examples=[];tolerance=0. if mode=='nearest' else .01
            for y in range(0,d['height'],256):
                a=native[y:y+256];s=status[y:y+256];b=ref.ReadAsArray(0,y,d['width'],a.shape[0])
                assert np.array_equal(written.ReadAsArray(0,y,d['width'],a.shape[0]),a),'native TIFF roundtrip'
                assert np.all(s<4)
                assert np.all((a!=0)==(s==0)), 'native validity/status/fill mismatch'
                diff=np.abs(a.astype(float)-b.astype(float));bad=diff>tolerance
                counts['pixels']+=a.size;counts['native_valid']+=int((s==0).sum());counts['reference_valid']+=int((b!=0).sum())
                counts['mask_mismatch']+=int(((a!=0)!=(b!=0)).sum());counts['over_tolerance']+=int(bad.sum())
                counts['nonfinite']+=int((~np.isfinite(a)|~np.isfinite(b)).sum());counts['exact']+=int((a==b).sum())
                codes+=np.bincount(s.ravel(),minlength=4);mx=max(mx,float(diff.max(initial=0)));ss+=float(np.square(diff).sum())
                if bad.any() and len(examples)<8:
                    iy,ix=np.argwhere(bad)[0];examples.append({'x':int(ix),'y':int(y+iy),'native':float(a[iy,ix]),'reference':float(b[iy,ix]),'status':int(s[iy,ix])})
            expected=d['height']*d['width']
            passed=counts['pixels']==expected and counts['native_valid']>0 and counts['mask_mismatch']==counts['over_tolerance']==counts['nonfinite']==0 and codes[3]==0
            records.append({'band':band,'filter':mode,'reference':engine,**counts,'status_counts':codes.tolist(),'expected_pixels':expected,'maximum_difference_dn':mx,
                            'rms_dn':(ss/expected)**.5,'tolerance_dn':tolerance,'passed':bool(passed),'examples':examples})
    report={'complete':len(records)==4,'passed':all(r['passed'] for r in records),'records':records}
    save(output/'comparison.json',report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preparation-manifest',type=Path)
    p.add_argument('--inverse',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--output-residency',choices=['host','device'],default='host')
    p.add_argument('--case');p.add_argument('--bands',nargs='+');p.add_argument('--threads',type=int,default=16);p.add_argument('--tile-rows',type=int,default=16)
    p.add_argument('--binary',type=Path);p.add_argument('--compare-only',action='store_true');a=p.parse_args()
    destinations=json.loads((a.root/'DESTINATIONS.json').read_text())['cases']
    os.environ['CUGEO_FULL_INVERSE']=a.inverse
    os.environ['CUGEO_FULL_OUTPUT_RESIDENCY']=a.output_residency
    assert a.inverse=='cuda' or a.output_residency=='host'
    prepared=None
    if a.preparation_manifest:
        prepared=json.loads(a.preparation_manifest.read_text());assert prepared['ready'] and prepared['total_descriptors']==130
        prepared={c['id']:Path(c['case']) for c in prepared['cases']}
    if a.case:assert a.case in destinations,'unknown requested granule'
    if a.bands:assert all(set(a.bands)<=set(c['bands']) for identifier,c in destinations.items() if not a.case or a.case==identifier),'unknown requested band'
    planned=sum(sum(not a.bands or band in a.bands for band in bundle['bands']) for identifier,bundle in destinations.items() if not a.case or a.case==identifier)
    assert planned>0,'empty requested workload'
    if not a.compare_only:
        subprocess.run([sys.executable,os.environ['CUGEO_GPU_RUN'],'--held'],check=True)
        if a.binary is None:
            candidates=list((Path(os.environ['CARGO_TARGET_DIR'])/'release/deps').glob('cugeo_raster-*'))
            candidates=[c for c in candidates if c.is_file() and os.access(c,os.X_OK) and not c.suffix]
            assert len(candidates)==1,candidates;a.binary=candidates[0]
    reports=[]
    for identifier,bundle in destinations.items():
        if a.case and a.case!=identifier:continue
        case=prepared[identifier] if prepared else a.root/'reference-outputs'/identifier
        for band,d in bundle['bands'].items():
            if a.bands and band not in a.bands:continue
            out=a.output/identifier/band
            if not a.compare_only:
                assert not out.exists(),'use a fresh output directory; retained results are immutable'
                packet=prepare(case,band,d,out);elapsed=execute(packet,out,a.threads,a.tile_rows,a.binary)
                write_time=write(out,d);save(out/'workflow.json',{'native_process_seconds':elapsed,'tiff_write_seconds':write_time,'packet':packet})
            report=compare(case,band,out,d);reports.append({'case':identifier,'band':band,**report})
            print(json.dumps({'case':identifier,'band':band,'passed':report['passed'],'comparison':str(out/'comparison.json')}),flush=True)
            save(a.output/'correctness-progress.json',{'bands':reports,'complete':len(reports)==130,'passed':all(r['passed'] for r in reports)})
    assert len(reports)==planned and all(r['passed'] for r in reports),'full native comparison failed; inspect all retained mismatch populations'
if __name__=='__main__':main()
