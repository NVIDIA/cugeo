# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate on-demand native host controls from an immutable Python source tree.

The source tree is the independently retained control, never the candidate.
Only CPU geometry is evaluated. Generated Rust literals are test inputs and
expectations; they are not a runtime serialization format.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.control))
    import numpy as np
    from physical.bands import BANDS, TDI_BANDS
    from physical.calibration import load_gipps
    from physical.metadata.sentinel2_l1b import read_datastrip, read_granule_geometry, RefinedCorrections, Polynomial
    from physical.sensor import ViewingGeometry
    from physical.linescan.trajectory import OutOfTimeRangeError
    from physical.model import _directions, _footprint
    from physical.earth.time import parse_dates, Dates, TimeScale, TimeFrame
    from physical.earth.orientation import orekit_rotation_angle, PoleTable, EarthOrientation, itrf_to_eme2000
    from physical.kinematics.angular import _interpolate_rows
    from physical.kinematics import rotation as rot
    from physical.kinematics.hermite import derivatives_at_zero

    assert Path(sys.modules['physical.sensor'].__file__).is_relative_to(a.control), 'candidate source imported'
    a.output.mkdir(parents=True, exist_ok=False)
    def text(v):
        return json.dumps(str(v), ensure_ascii=False)+'.into()'
    def f(v):
        v = float(v)
        return 'f64::NAN' if np.isnan(v) else ('f64::INFINITY' if v == np.inf else ('f64::NEG_INFINITY' if v == -np.inf else repr(v)))
    def array(v):
        return '['+','.join(array(x) if isinstance(x, (list, tuple, np.ndarray)) else f(x) for x in v)+']'
    def vec(v):
        if len(v)>32 and not isinstance(v[0], (list, tuple, np.ndarray)):
            return 'numbers('+json.dumps(' '.join(repr(float(x)) for x in v))+')'
        return 'vec!'+array(v)
    def optional(v, convert):
        return 'None' if v is None else 'Some('+convert(v)+')'
    def polynomial(v):
        return optional(v, lambda x: vec(x.coefficients))
    def ds_input(ds):
        return ('Datastrip{sensing_start:'+text(ds.sensing_start)+',sensing_stop:'+text(ds.sensing_stop)+',line_period_ms:'+f(ds.line_period_ms)+
                ',band_time_stamps:['+','.join('('+str(b)+',vec!['+','.join('TimeStamp{detector:'+text(s.detector)+',reference_line:'+str(s.reference_line)+',gps_time:'+text(s.gps_time)+'}' for s in stamps)+'])' for b,stamps in ds.band_time_stamps.items())+'].into(),'+
                'tdi_configuration:['+','.join('('+str(k)+','+text(v)+')' for k,v in ds.tdi_configuration.items())+'].into(),'+
                'image_refining_flag:'+optional(ds.image_refining_flag,text)+',refined_corrections:vec!['+','.join('RefinedCorrection{spacecraft_position:['+','.join(polynomial(v) for v in r.spacecraft_position)+'],msi_rotation:['+','.join(polynomial(v) for v in r.msi_rotation)+'],msi_homothety_z:'+polynomial(r.msi_homothety_z)+',focal_plane_corrections:vec!['+','.join(map(text,r.focal_plane_corrections))+']}' for r in ds.refined_corrections)+'],'+
                'orbit:vec!['+','.join('OrbitSample{gps_time:'+text(t)+',position_mm:['+','.join(str(int(v)) for v in xyz)+']}' for t,xyz in zip(ds.gps_times,ds.gps_positions_mm,strict=True))+'],'+
                'attitudes:vec!['+','.join('AttitudeSample{gps_time:'+optional(t,text)+',quaternion:'+array(q)+'}' for t,q in zip(ds.attitude_times,ds.attitude_quaternions,strict=True))+'],'+
                'iers:Iers{'+','.join(k+':'+f(getattr(ds.iers,k)) for k in ('ut1_minus_utc','gps_minus_utc','gps_minus_tai','pole_u_arcsec','pole_v_arcsec'))+'}}')
    def transform(t):
        return 'FrameTransformation{'+','.join(k+':AxisRotation{axis:Axis::'+getattr(t,k).axis+',value_mrad:'+f(getattr(t,k).value_mrad)+'}' for k in ('r1','r2','r3'))+',scale_factor:'+f(t.scale_factor)+',combination_order:CombinationOrder::'+{'NO_SCALE':'NoScale','SCALE_THEN_ROTATION':'ScaleThenRotation','ROTATION_THEN_SCALE':'RotationThenScale'}[t.combination_order]+'}'
    def gipp_input(g):
        model = g.spacecraft_model
        return ('Gipp{viewing:['+','.join('('+text(b)+',vec!['+','.join('ViewingList{tdi_config:'+text(l.tdi_config)+',detectors:['+','.join('('+text(d)+',('+vec(v.tan_psi_x)+','+vec(v.tan_psi_y)+'))' for d,v in l.detectors.items() if d in used_detectors)+'].into()}' for l in view.lists)+'])' for b,view in g.viewing_directions.items())+'].into(),'+
                'piloting_to_msi:'+optional(model.piloting_to_msi,transform)+',msi_to_focal_plane:['+','.join('('+text(k)+','+transform(t)+')' for k,t in model.msi_to_focal_plane.items())+'].into(),'+
                'focal_plane_to_detector:['+','.join('('+text(k)+',['+','.join('('+text(d)+','+transform(t)+')' for d,t in m.items() if d in used_detectors)+'].into())' for k,m in model.focal_plane_to_detector.items())+'].into()}')
    cases = json.loads(a.workload.read_text())['cases']
    selected = []
    for spacecraft in ('S2B', 'S2C'):
        selected.append(next(c for c in cases if c['id'].startswith(spacecraft)))
    used_detectors={read_granule_geometry(next(Path(c['granule']).glob('*MTD*.xml'))).detector.removeprefix('D') for c in selected}
    lines = ['use math::*;']
    receipts=[]
    for ci, case in enumerate(selected):
        ds=read_datastrip(Path(case['datastrip']))
        granule=read_granule_geometry(next(Path(case['granule']).glob('*MTD*.xml')))
        detector=granule.detector.removeprefix('D')
        gipp=load_gipps(Path(case['gipp']),ds,BANDS,auto_selection=True)
        lines += [f'fn input_{ci}()->(Datastrip,Gipp){{({ds_input(ds)},{gipp_input(gipp)})}}']
        variants=[('base',ds,True),('unrefined',ds,False)]
        custom=RefinedCorrections((None,)*3,tuple(Polynomial((v,1e-8,-2e-12)) for v in (1e-5,-2e-5,3e-5)),Polynomial((2e-5,2e-8)),('VNIR',))
        variants.append(('refined',replace(ds,image_refining_flag='REFINED',refined_corrections=(custom,)),True))
        partial=replace(custom,msi_rotation=(custom.msi_rotation[0],None,custom.msi_rotation[2]))
        variants.append(('incomplete',replace(ds,image_refining_flag='REFINED',refined_corrections=(partial,)),True))
        for vi,(name,ds_case,use_refine) in enumerate(variants):
            geometry=ViewingGeometry.build(ds_case,refining=use_refine)
            test=[f'#[test] fn authentic_{ci}_{name}(){{let (mut ds,g)=input_{ci}();']
            if name in ('refined','incomplete'):
                middle='Some(vec![-2e-5,1e-8,-2e-12])' if name=='refined' else 'None'
                test+=['ds.image_refining_flag=Some("REFINED".into());ds.refined_corrections=vec![RefinedCorrection{spacecraft_position:[None,None,None],msi_rotation:[Some(vec![1e-5,1e-8,-2e-12]),'+middle+',Some(vec![3e-5,1e-8,-2e-12])],msi_homothety_z:Some(vec![2e-5,2e-8]),focal_plane_corrections:vec!["VNIR".into()]}];']
            test += [f'let model=HostModel::build(ds,{str(use_refine).lower()}).unwrap();']
            for band in BANDS:
                start=granule.position*10.0/band.resolution
                count=granule.sizes[band.resolution][0]
                query=np.array([start-128.0+1.0,start+1.0,start+count/2.0+0.125,start+count+128.0+1.0])
                sensor=geometry.sensor(gipp,band,detector)
                position,matrix=geometry.row_geometry(sensor,query)
                packed=np.column_stack((position,matrix.reshape(-1,9)))
                indices=sorted(set([0,1,sensor.line_of_sight.pixel_count//2,sensor.line_of_sight.pixel_count-1]))
                pixels=np.array([-0.25,0.0,0.125,sensor.line_of_sight.pixel_count/2+0.333,sensor.line_of_sight.pixel_count-1.,sensor.line_of_sight.pixel_count+0.25])
                expected_dirs=_directions(sensor.line_of_sight.raw,pixels,matrix)
                region,tangent=_footprint(sensor.line_of_sight.raw,pixels,position,matrix)
                b='Band{name:'+text(band.name)+',index:'+str(band.index)+',number:'+text(band.number)+',resolution:'+f(band.resolution)+',focal_plane:'+text(band.focal_plane)+',tdi:'+str(band.name in TDI_BANDS).lower()+'}'
                test += ['{let b='+b+';let sensor=model.sensor(&g,&b,'+text(detector).removesuffix('.into()')+').unwrap();',
                         'let rows=model.rows(&sensor,&'+array(query)+').unwrap();check_rows(&rows,&'+array(packed)+');',
                         'let indices='+str(indices).replace(' ','')+';let expected='+array(sensor.line_of_sight.raw[indices])+';for (i,e) in indices.into_iter().zip(expected){close(&sensor.raw()[i],&e,5e-16,"raw directions");}',
                         'let dirs=math::directions(sensor.raw(),&'+array(pixels)+',&rows).unwrap();close_flat(&dirs,&'+array(expected_dirs.reshape(-1,3))+',3e-13,"directions");',
                         'let fp=math::footprint(sensor.raw(),&'+array(pixels)+',&rows).unwrap();close(&[fp.region.west,fp.region.south,fp.region.east,fp.region.north,fp.tan_max],&'+array([*region,tangent])+',3e-9,"footprint");}']
                if name=='base' and band.name=='B02':
                    boundary=[f'#[test] fn cache_and_overshoot_{ci}(){{let (ds,g)=input_{ci}();let model=HostModel::build(ds,true).unwrap();let b='+b+';let sensor=model.sensor(&g,&b,'+json.dumps(detector)+').unwrap();']
                    targets=[geometry.trajectory.min_date.shifted_by(-10.),geometry.trajectory.min_date,geometry.trajectory.node_dates[1].shifted_by(0.05),geometry.trajectory.max_date,geometry.trajectory.max_date.shifted_by(10.)]
                    for target in targets:
                        centre=float(target.duration_from(sensor.datation.reference_date)[0]*sensor.datation.rate+sensor.datation.reference_line)
                        for query in (np.nextafter(centre,-np.inf),centre,np.nextafter(centre,np.inf)):
                            try:
                                pos,mat=geometry.row_geometry(sensor,np.array([query]))
                            except OutOfTimeRangeError:
                                boundary+=['assert_eq!(model.rows(&sensor,&['+f(query)+']).unwrap_err().kind,ErrorKind::OutOfTimeRange);']
                            else:
                                packed_boundary=np.column_stack((pos,mat.reshape(-1,9)))
                                boundary+=['check_boundary_rows(&model.rows(&sensor,&['+f(query)+']).unwrap(),&'+array(packed_boundary)+');']
                    boundary+=['}'];lines+=boundary
            test += ['}'];lines+=test
        receipts.append(dict(case=case['id'],datastrip=case['datastrip'],datastrip_sha256=hashlib.sha256(Path(case['datastrip']).read_bytes()).hexdigest(),bands=[b.name for b in BANDS],variants=[v[0] for v in variants]))
    # Split-date and frame controls include a leap date, non-binary fractions and
    # enough repeated shifts to expose a cache-node/window boundary change.
    time_tests=[]
    for scale in (TimeScale.GPS,TimeScale.UTC):
        for text0 in ('2000-01-01T12:00:00Z','2016-12-31T23:59:59.999999Z','2017-01-01T00:00:00Z','2026-09-22T17:11:24.123456Z','2026-01-01T12:99:99Z'):
            dates=parse_dates([text0],scale); date=dates[0]
            shifts=[-123.456,-0.1,0.0,0.1,0.9999999999999999,123.456]
            time_tests+=['{let date=math::time::parse_date('+json.dumps(text0)+',TimeScale::'+('Gps' if scale==TimeScale.GPS else 'Utc')+').unwrap();assert_eq!(date.epoch,'+str(int(date.epoch[0]))+');assert_eq!(date.offset.to_bits(),'+str(int(date.offset.view(np.uint64)[0]))+');']
            for shift in shifts:
                expected=date.shifted_by(shift)
                time_tests+=['let shifted=date.shifted_by('+f(shift)+');assert_eq!(shifted.epoch,'+str(int(expected.epoch[0]))+');assert_eq!(shifted.offset.to_bits(),'+str(int(expected.offset.view(np.uint64)[0]))+');']
            seq=Dates.sequence(date,0.1,1201)
            time_tests+=['let mut seq=date;for _ in 0..1200{seq=seq.shifted_by(0.1);}assert_eq!(seq.epoch,'+str(int(seq.epoch[-1]))+');assert_eq!(seq.offset.to_bits(),'+str(int(seq.offset.view(np.uint64)[-1]))+');}']
    lines+=['#[test] fn split_dates(){',*time_tests,'}']
    t=parse_dates(['2026-09-22T17:11:24.123456Z'],TimeScale.UTC);tf=TimeFrame(int(t.epoch[0]));seconds=np.array([-100.,0.,0.1,120.25]);dates=tf.dates(seconds)
    pole=PoleTable.covering(tf.tt_jd(np.array([-120.,140.])))
    xyz=pole.interpolate(tf.tt_jd(seconds));orientation=EarthOrientation(-0.071,0.12e-6,-0.23e-6)
    angles=orekit_rotation_angle(dates,-37.071)
    matrices=itrf_to_eme2000(tf.tt_jd(seconds),tf.ut1_jd(seconds,ut1_minus_utc=-0.071,tai_minus_utc=37.),orientation,pole=pole,earth_angle=angles)
    lines+=['#[test] fn earth_frames(){let epoch='+str(tf.epoch)+';let pole=math::orientation::PoleTable::covering(epoch,-120.0,140.0);let orient=math::orientation::EarthOrientation{ut1_minus_utc:-0.071,x_pole:0.12e-6,y_pole:-0.23e-6};']
    for i,s in enumerate(seconds):
        lines+=['{let tt=math::time::tt_jd(epoch,'+f(s)+');close(&pole.interpolate(tt).unwrap(),&'+array([v[i] for v in xyz])+',5e-19,"pole table");let date=Date{epoch,offset:0.0}.shifted_by('+f(s)+');let angle=math::orientation::rotation_angle(date,-37.071);close(&[angle],&['+f(angles[i])+'],1e-12,"Earth rotation angle");let matrix=math::orientation::itrf_to_eme2000(tt,orient,&pole,angle).unwrap();close_flat(&matrix,&'+array(matrices[i])+',3e-15,"ITRF to EME2000");}']
    lines+=['}']
    rng=np.random.default_rng(497)
    lines+=['#[test] fn angular_and_position_controls(){']
    for n in (2,6,8):
        dt=np.linspace(-0.31,0.38,n)[None,:]
        values=rng.normal(size=(1,n,3));expected=derivatives_at_zero(dt,values)
        rotations=rot.from_axis_angle(rng.normal(size=(1,n,3)),np.linspace(-3.14,3.14,n)[None,:]);rotations[:,::2]*=-1
        att=_interpolate_rows(rotations,dt)
        lines+=['{let dt='+array(dt[0])+';let values='+array(values[0])+';close_flat(&math::interpolation::derivatives(&dt,&values),&'+array(expected[0])+',3e-10,"position derivatives");let q='+array(rotations[0])+';let a=math::interpolation::attitude(&q,&dt).unwrap();close(&a.rotation,&'+array(att.rotation[0])+',1e-12,"attitude quaternion");close(&a.rate,&'+array(att.rate[0])+',1e-10,"attitude rate");close(&a.acceleration,&'+array(att.acceleration[0])+',1e-8,"attitude acceleration");}']
    lines+=['}']
    (a.output/'goldens.rs').write_text('\n'.join(lines)+'\n')
    (a.output/'CONTROL.json').write_text(json.dumps(dict(tier='on-demand CPU host model controls',control=str(a.control),control_sources={str(f.relative_to(a.control)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.control/'physical').rglob('*.py')},cases=receipts,erfa=__import__('erfa').__version__),indent=2)+'\n')
    print(a.output/'goldens.rs')


if __name__=='__main__':
    main()
