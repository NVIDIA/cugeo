# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate independent analytic RPC derivatives and exact covariance expectations.

Requires the pinned offline reference RPC model and GDAL/Rasterio reference environment.
No cugeo module is imported. Runtime tests consume the generated artifact only.
"""
import argparse
import ctypes as ct
from fractions import Fraction as F
import hashlib
import importlib.util
from itertools import combinations
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import rasterio
from osgeo import gdal

from generate_rpc_corrections import model, POWERS, image as rational_image
from rpc_uncertainty_equations import covariance, circular_radius, covariance_envelope

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'tests/data/rpc_uncertainty.json'


class Coordinate(ct.Structure):
    _fields_=[('v',ct.c_double*4)]


_PROJ=ct.CDLL('libproj.so.25')
_PROJ.proj_create.argtypes=[ct.c_void_p,ct.c_char_p];_PROJ.proj_create.restype=ct.c_void_p
_PROJ.proj_trans.argtypes=[ct.c_void_p,ct.c_int,Coordinate];_PROJ.proj_trans.restype=Coordinate
_PROJ.proj_errno.argtypes=[ct.c_void_p];_PROJ.proj_errno.restype=ct.c_int
_CART=_PROJ.proj_create(None,b'+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=cart +ellps=WGS84')
if not _CART:raise RuntimeError('independent PROJ WGS84 operation unavailable')


def geodetic(ecef):
    result=_PROJ.proj_trans(_CART,-1,Coordinate((ct.c_double*4)(*ecef,0.)))
    if _PROJ.proj_errno(_CART) or not all(map(math.isfinite,result.v[:3])):raise ArithmeticError('independent PROJ inverse failed')
    return result.v[:3]


def longitude_delta(longitude,offset):
    difference=F(longitude)-F(offset)
    return difference+360 if difference < -270 else difference-360 if difference > 270 else difference


def image(v,point,correction):
    return rational_image(v,(v[5]+longitude_delta(point[0],v[5]),point[1],point[2]),correction)


def difference(v,ecef,correction,anchor,step,central=True):
    gradients=[]
    for axis in range(3):
        high=list(ecef);low=list(ecef)
        high[axis]+=step
        if central:low[axis]-=step
        hp=image(list(map(F,v)),list(map(F,geodetic(high))),tuple(map(F,correction)))
        lp=image(list(map(F,v)),list(map(F,geodetic(low))),tuple(map(F,correction)))
        gradients.append([float((a-b)/F(high[axis]-low[axis])) for a,b in zip(hp,lp)])
    xyz=np.array(gradients).T
    return xyz,xyz@frame(anchor).T


def determinant(a):
    if not a: return F(1)
    return sum(((-1)**j*a[0][j]*determinant([r[:j]+r[j+1:] for r in a[1:]]) for j in range(len(a)) if a[0][j]),F(0))


def psd(a):
    a=[[F(x) for x in row] for row in a]
    if any(a[i][j]!=a[j][i] for i in range(len(a)) for j in range(len(a))): return False
    return all(determinant([[a[i][j] for j in indexes] for i in indexes])>=0
               for n in range(1,len(a)+1) for indexes in combinations(range(len(a)),n))


def frame(llh):
    lon,lat,_=llh;lon,lat=map(math.radians,(lon,lat))
    sl,cl,sp,cp=math.sin(lon),math.cos(lon),math.sin(lat),math.cos(lat)
    return np.array([[-sl,cl,0.],[-sp*cl,-sp*sl,cp],[cp*cl,cp*sl,sp]])


def analytic(v,point,correction,anchor):
    v=list(map(F,v));point=list(map(F,point));correction=list(map(F,correction))
    normalized=(longitude_delta(point[0],v[5])/v[10],(point[1]-v[4])/v[9],(point[2]-v[6])/v[11])
    def polynomial(start,axis=None):
        total=F(0)
        for coefficient,powers in zip(v[start:start+20],POWERS):
            powers=list(powers);factor=1
            if axis is not None:
                factor=powers[axis]
                if not factor: continue
                powers[axis]-=1
            total+=coefficient*factor*math.prod(x**p for x,p in zip(normalized,powers))
        return total
    raw=[];jac=[]
    for numerator,denominator,offset,scale in ((52,72,3,8),(12,32,2,7)):
        n,d=polynomial(numerator),polynomial(denominator)
        raw.append(v[offset]+v[scale]*n/d)
        jac.append([v[scale]*(polynomial(numerator,k)*d-n*polynomial(denominator,k))/(d*d)/v[s]
                    for k,s in enumerate((10,9,11))])
    a0,a1,a2,b0,b1,b2=correction
    pixels=[b0+b1*raw[1]+b2*raw[0]+F(1,2),a0+a1*raw[1]+a2*raw[0]+F(1,2)]
    jac=np.array([[float(b1*x+b2*y) for x,y in zip(jac[1],jac[0])],
                  [float(a1*x+a2*y) for x,y in zip(jac[1],jac[0])]])
    lon,lat,h=map(float,point);phi=math.radians(lat);lam=math.radians(lon)
    f=1/298.257223563;e2=f*(2-f);n=6378137/math.sqrt(1-e2*math.sin(phi)**2)
    m=6378137*(1-e2)/(1-e2*math.sin(phi)**2)**1.5
    ecef=[(n+h)*math.cos(phi)*math.cos(lam),(n+h)*math.cos(phi)*math.sin(lam),(n*(1-e2)+h)*math.sin(phi)]
    local=jac/np.array([(n+h)*math.cos(phi)*math.pi/180,(m+h)*math.pi/180,1.])
    xyz=local@frame((lon,lat,h));enu=xyz@frame(anchor).T
    parameters=[0.,0.,0.,1.,float(raw[1]),float(raw[0]),1.,float(raw[1]),float(raw[0]),0.,0.,0.]
    return ecef,list(map(float,pixels))+xyz.ravel().tolist()+enu.ravel().tolist()+parameters






def payload(reference_root):
    if rasterio.__version__!='1.4.4' or rasterio.__gdal_version__!='3.8.4' or gdal.VersionInfo()!='3080400':
        raise SystemExit('requires Rasterio1.4.4 linked GDAL3.8.4 and matching GDAL Python bindings')
    source=reference_root/'rpc_model.py'
    spec=importlib.util.spec_from_file_location('independent_reference_rpc',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    v=list(map(float,model()));anchor=[10.,20.,100.]
    correction=[.25,1.25,.125,-.5,-.25,.75]
    cases=[]
    q=np.zeros(41);q[:36]=np.diag([.25,1e-5,2e-5,.5,3e-5,4e-5]).ravel();q[36:40]=[4.,1.,1.,9.];q[40]=25.
    noises=[('positive',q.copy(),7),('zero',np.zeros(41),7)]
    rank=np.zeros(41);rank[:36]=np.outer([1.,7.,25.,0.,0.,0.],[1.,7.,25.,0.,0.,0.]).ravel()
    noises.append(('rank_one',rank.copy(),7))
    for i in range(3,6):rank[i*6+i]=1.
    rank[40]=4.;noises.append(('rank_deficient',rank.copy(),7))
    negative=rank.copy();negative[0]=math.nextafter(1.,0.);noises.append(('negative_boundary',negative,7))
    positive=rank.copy();positive[0]=math.nextafter(1.,math.inf);noises.append(('positive_boundary',positive,7))
    height_only=np.zeros(41);height_only[40]=9.;noises.append(('height_only',height_only,7))
    image_only=q.copy();image_only[40]=0.;noises.append(('perfect_height',image_only,7))
    noises.append(('unknown',q.copy(),6))
    malformed=q.copy();malformed[1]=.5;noises.append(('asymmetric',malformed,7))
    extreme=np.zeros(41);extreme[0]=math.ulp(0.);extreme[7]=1e300;noises.append(('overflow_covariance',extreme,7))
    for point in ((10.,20.,100.),(10.0625,19.875,140.),(9.75,20.1875,80.)):
        for label,noise,known in noises:
            ecef,expected=analytic(v,point,correction,anchor)
            true_partials=expected[2:14]
            xyz,enu=difference(v,ecef,correction,anchor,.125)
            expected[2:14]=xyz.ravel().tolist()+enu.ravel().tolist()
            cp=noise[:36].reshape(6,6);cm=noise[36:40].reshape(2,2)
            if not psd(cp) or not psd(cm) or noise[40]<0:status,cause=2,6
            elif known!=7:status,cause=1,8
            else:status,cause=0,0
            if status==0:
                try: propagated=covariance(expected,noise)
                except OverflowError:status,cause=4,1
                else:expected+=propagated
            cases.append(dict(name=label,point=list(point),ecef=ecef,noise=noise.tolist(),known=known,correction=correction,expected=expected,analytic_partials=true_partials,statuses=[0,status,cause]))
    for label,corr,status in [('singular',[3.,1.,2.,5.,2.,4.],3),('ill_conditioned',[0.,1.,0.,0.,0.,1e-12],0)]:
        point=(10.,20.,100.);ecef,expected=analytic(v,point,corr,anchor)
        true_partials=expected[2:14]
        xyz,enu=difference(v,ecef,corr,anchor,.125)
        expected[2:14]=xyz.ravel().tolist()+enu.ravel().tolist()
        if status==0:expected+=covariance(expected,q)
        cases.append(dict(name=label,point=list(point),ecef=ecef,noise=q.tolist(),known=7,correction=corr,expected=expected,analytic_partials=true_partials,statuses=[0,status,7 if status else 0]))
    # Construct without the reference RPC model's heuristic/default uncertainty initializer.
    reference=module.RPCSensorModel.__new__(module.RPCSensorModel)
    reference.offsets=np.array([v[i] for i in (2,3,4,5,6)])
    reference.scales=np.array([v[i] for i in (7,8,9,10,11)])
    reference.line_num=np.array(v[12:32]);reference.line_den=np.array(v[32:52]);reference.samp_num=np.array(v[52:72]);reference.samp_den=np.array(v[72:92])
    reference.adjust=np.array(correction);reference.pixel_offset=.5
    reference.a=6378137.;reference.f=1/298.257223563;reference.b=reference.a*(1-reference.f)
    reference.e=math.sqrt(1-reference.b**2/reference.a**2);reference.e_prime=math.sqrt(reference.a**2/reference.b**2-1)
    reference.deg2rad=math.pi/180;reference.rad2deg=180/math.pi
    reference.perturbations=np.array([1e-3,1e-5,1e-5,1e-3,1e-5,1e-5]);reference.variances=q[:36].reshape(6,6).diagonal().copy()
    reference.err_bias=reference.err_rand=1.;reference.ENURotationMatrices()
    controls=[]
    for case in cases:
        if case['name']!='positive':continue
        xyz=case['ecef'];partials=reference.ComputeGroundPartialsECEF(*xyz)[[1,0],:]
        parameters=np.array([reference.ComputeSensorPartialsECEF(*xyz,i) for i in range(6)]).T[[1,0],:]
        analytic_values=np.array(case['expected'])
        independent_fd,_=difference(v,xyz,correction,anchor,.01,central=False)
        np.testing.assert_allclose(partials,independent_fd,rtol=5e-7,atol=2e-8)
        np.testing.assert_allclose(parameters,analytic_values[14:26].reshape(2,6),rtol=2e-7,atol=2e-8)
        controls.append(dict(ecef=xyz,ground_partials_ecef=partials.ravel().tolist(),sensor_partials=parameters.ravel().tolist()))
    centre=cases[0]
    line,sample=reference.GroundToImage(np.float64(20.),np.float64(10.),np.float64(100.))
    le90,ce90,reference_covariance=module.EstimateGeolocationError(reference,line,sample,np.float64(100.),height_sigma=3.)
    xyz=reference.ImageToGroundECEF(line,sample,np.float64(100.))
    ground=reference.ComputeGroundPartialsECEF(*xyz)[[1,0],:]
    parameters=np.array([reference.ComputeSensorPartialsECEF(*xyz,i) for i in range(6)]).T[[1,0],:]
    observed_values=list(centre['expected'][:26]);observed_values[8:14]=(ground@frame(anchor).T).ravel().tolist();observed_values[14:26]=parameters.ravel().tolist()
    explicit_noise=q.copy();explicit_noise[36:40]=[1.,0.,0.,1.];explicit_noise[40]=9.
    independently_propagated=covariance(observed_values,explicit_noise)
    np.testing.assert_allclose(reference_covariance,np.array(independently_propagated[:9]).reshape(3,3),rtol=5e-6,atol=1e-6)
    np.testing.assert_allclose(le90,independently_propagated[9],rtol=3e-6,atol=1e-6)
    covariance_control=dict(parameter_variances=[reference.ParameterCovariance(i) for i in range(6)],height_variance=9.,mensuration_covariance=[1.,0.,0.,1.],covariance_enu=reference_covariance.ravel().tolist(),le90=float(le90),ce90_table_observation=float(ce90),independent_circular_ce90=independently_propagated[10])
    ratios=[]
    for ratio in (0.,1e-12,1e-8,1e-4,.01,.1,.5,.9,1.):
        ratios.append(dict(variance_ratio=ratio,ce90=circular_radius(F(1),F(0),F(ratio))))
        linear=[0.]*92;linear[:2]=[-1.,-1.];linear[7:12]=[1.]*5
        linear[14]=linear[32]=linear[53]=linear[72]=1.
        identity=[0.,1.,0.,0.,0.,1.]
        origin=[0.,0.,0.]
        ecef,expected=analytic(linear,origin,identity,origin)
        true_partials=expected[2:14]
        xyz,enu=difference(linear,ecef,identity,origin,.125)
        expected[2:14]=xyz.ravel().tolist()+enu.ravel().tolist()
        noise=np.zeros(41);noise[36]=enu[0,0]**2;noise[39]=ratio*enu[1,1]**2
        expected+=covariance(expected,noise)
        cases.append(dict(name='circular_'+str(ratio),values=linear,frame_anchor=origin,point=origin,ecef=ecef,noise=noise.tolist(),known=7,correction=identity,expected=expected,analytic_partials=true_partials,statuses=[0,0,0]))
    linear_case=cases[-1]
    large=dict(linear_case);large_noise=np.zeros(41);large_noise[36:40]=1e298
    large.update(name='large_rank_one',noise=large_noise.tolist(),expected=large['expected'][:26]+covariance(large['expected'],large_noise))
    cases.append(large)
    rng=np.random.default_rng(20261121)
    populations=[]
    for ratio in [i/32 for i in range(33)]+[.7875000000000001]+rng.uniform(0.,1.,32).tolist():
        noise=np.zeros(41)
        noise[36]=linear_case['expected'][8]**2
        noise[39]=ratio*linear_case['expected'][12]**2
        populations.append(('circular_population',linear_case,noise))
    for scale in rng.uniform(.1,10.,24):
        noise=np.zeros(41)
        noise[36]=scale*linear_case['expected'][8]**2
        noise[39]=scale*linear_case['expected'][12]**2
        populations.append(('isotropic_population',linear_case,noise))
    for _ in range(16):
        noise=np.zeros(41)
        factors=rng.integers(-16,17,(8,6))*np.array([2.**-5,2.**-18,2.**-18,2.**-5,2.**-18,2.**-18])
        noise[:36]=(factors.T@factors).ravel()
        factors=rng.integers(-16,17,(4,2))/16
        noise[36:40]=(factors.T@factors).ravel();noise[40]=float(rng.integers(0,257))/16
        assert psd(noise[:36].reshape(6,6)) and psd(noise[36:40].reshape(2,2))
        populations.append(('dense_population',cases[0],noise))
    for index,(name,base,noise) in enumerate(populations):
        case=dict(base)
        case.update(name=f'{name}_{index}',noise=noise.tolist(),expected=base['expected'][:26]+covariance(base['expected'],noise))
        cases.append(case)
    b=6378137.*(1.-1./298.257223563)
    stencil_points=[([.05,0.,b],True),([-.05,0.,b],True),([0.,.05,-b],True),
                    ([0.,-.05,b],True),([.125,0.,b],True),([0.,.125,b],True),
                    ([-10.,.05,b],True),([-10.,-.05,b],True),
                    ([.05,.05,b],False),([.05,-.05,-b],False),([.25,0.,b],False),
                    ([0.,.25,b],False),([-10.,1.,b],False)]
    def stencil_case(name,values,stencil_anchor,ecef,degenerate):
        point=geodetic(ecef)
        _,expected=analytic(values,point,identity,stencil_anchor)
        tangent=expected[2:14]
        if degenerate:expected=[]
        else:
            xyz,enu=difference(values,ecef,identity,stencil_anchor,.125)
            expected[2:14]=xyz.ravel().tolist()+enu.ravel().tolist()
            expected+=covariance(expected,np.zeros(41))
        cases.append(dict(name=name,values=values,frame_anchor=stencil_anchor,
                          point=point,ecef=ecef,noise=[0.]*41,known=7,correction=identity,
                          expected=expected,analytic_partials=tangent,
                          statuses=[3,3,7] if degenerate else [0,0,0]))
    for index,(ecef,degenerate) in enumerate(stencil_points):
        stencil_case(f'longitude_stencil_{index}',linear,[0.,89.9,0.],ecef,degenerate)
    for index,offset in enumerate((180.,-180.,179.875,-179.875)):
        values=list(linear);values[5]=offset
        for row,y in enumerate((0.,.05,-.1,.2,1.)):
            stencil_case(f'antimeridian_{index}_{row}',values,[math.copysign(180.,offset),0.,0.],[-6378137.,y,0.],False)
        cut=offset-math.copysign(270.,offset);angle=math.radians(cut)
        for row,(east,degenerate) in enumerate(((0.,True),(.05,True),(-.1,True),(.25,False))):
            ecef=[6378137.*math.cos(angle)-east*math.sin(angle),6378137.*math.sin(angle)+east*math.cos(angle),0.]
            stencil_case(f'sensor_chart_cut_{index}_{row}',values,[cut,0.,0.],ecef,degenerate)
    tolerance=dict(pixels_atol=1e-10,partials_atol=2e-9,partials_rtol=2e-6,covariance_atol=1e-6,covariance_rtol=5e-6,summary_atol=1e-6,summary_rtol=3e-6)
    for case in cases:
        if case['statuses'][1]==0:case['propagation_envelope']=covariance_envelope(case['expected'],case['noise'],case['correction'],tolerance)
        case['binary64_inputs']={key:[struct.pack('>d',x).hex() for x in values] for key,values in
            dict(values=case.get('values',v),frame_anchor=case.get('frame_anchor',anchor),ecef=case['ecef'],noise=case['noise'],correction=case['correction']).items()}
    return dict(values=v,frame_anchor=anchor,observation_epoch=2026.,step_metres=.125,cases=cases,
                reference_controls=controls,reference_covariance_control=covariance_control,ce90_controls=ratios,
                tolerance=tolerance,
                reference=dict(rasterio=rasterio.__version__,rasterio_gdal=rasterio.__gdal_version__,gdal=gdal.VersionInfo(),numpy=np.__version__))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true');parser.add_argument('--reference-root',type=Path,default=os.environ.get('CUGEO_REFERENCE_ROOT'))
    parser.add_argument('--reference-revision',default=os.environ.get('CUGEO_REFERENCE_REVISION'))
    parser.add_argument('--output',type=Path,default=OUTPUT);args=parser.parse_args()
    if args.reference_root is None:raise SystemExit('missing independent reference RPC model source: pass --reference-root')
    import subprocess
    if not args.reference_revision or len(args.reference_revision)!=40 or any(c not in '0123456789abcdef' for c in args.reference_revision):raise SystemExit('missing or invalid reference revision')
    if subprocess.check_output(['git','-C',str(args.reference_root),'rev-parse','HEAD'],text=True).strip()!=args.reference_revision:raise SystemExit('wrong reference source revision')
    if subprocess.check_output(['git','-C',str(args.reference_root),'show',args.reference_revision+':rpc_model.py'])!=(args.reference_root/'rpc_model.py').read_bytes():raise SystemExit('reference RPC model source differs from its pinned revision')
    data=payload(args.reference_root)
    raw=json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    text=json.dumps(dict(oracle='analytic rational RPC partials; independent WGS84 model; exact rational covariance; conditional Gaussian integration; reference RPC model observations',generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),equations_sha256=hashlib.sha256(Path(__file__).with_name('rpc_uncertainty_equations.py').read_bytes()).hexdigest(),payload_sha256=hashlib.sha256(raw).hexdigest(),payload=data),indent=2,sort_keys=True)+'\n'
    manifest_path=args.output.with_name('rpc_uncertainty_manifest.json')
    if args.check:
        if args.output.read_text()!=text:raise SystemExit('RPC uncertainty independent oracle differs')
        if json.loads(manifest_path.read_text())!=manifest(args.output,data):raise SystemExit('RPC uncertainty manifest differs')
        from fixture_manifest import verify_manifest
        verify_manifest(manifest_path,repository_root=ROOT)
    else:
        args.output.write_text(text)
        manifest_path.write_text(json.dumps(manifest(args.output,data),indent=2)+'\n')
    print(f'{len(data["cases"])} full derivative/status cases; {len(data["reference_controls"])} reference RPC model cases; {len(data["ce90_controls"])} circular Gaussian controls')


def manifest(path,data):
    def file(p):return dict(path=os.path.relpath(p,path.parent),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    source=file(Path(__file__).resolve());equations=file(Path(__file__).with_name('rpc_uncertainty_equations.py'));artifact=file(path)
    fixture=dict(id='rpc.uncertainty',artifact=artifact,
        source=dict(id='independent-rpc-uncertainty-equations',file=source,
            provenance=dict(kind='first-party',origin='scripts/generate_rpc_uncertainty.py',revision=source['sha256'],retrieved_on='2026-11-20',description='Rational RPC derivatives/covariance, independent geocentric stencils and conditional Gaussian circular probability with reference RPC model observations.'),
            license=dict(name='Apache-2.0',url='https://www.apache.org/licenses/LICENSE-2.0',record=file(ROOT/'LICENSE'),redistribution='allowed',required_notice=None)),
        recipe=dict(kind='generation',id='rpc-uncertainty',version='1.0.0',seed=20261121,
            tool=dict(name='Python Fraction and SciPy conditional Gaussian integration',version='3.11+'),command=['uv','run','python','scripts/generate_rpc_uncertainty.py','--reference-root','<reference-checkout>','--reference-revision','<reference-revision>'],options=dict(generator_sha256=source['sha256']),inputs=[source,equations]),
        structure=dict(format_family='rpc-geometry',container='json',width=len(data['cases']),height=1,components=37,dtype='float64',sample_bits=64,byte_order='json-numbers',interleave='case-vectors',organization='analytic-oracle',block=None,compression='uncompressed',predictor='none',levels=1,source_window=None,metadata=dict(scope='derivatives-covariance-confidence-status')),
        oracle=dict(producer=dict(name='Independent rational and conditional probability models',version='1'),driver=dict(required='independent-equations',observed='independent-equations'),options={},pixels=artifact,status=artifact,expected_error=None),
        expectation=dict(support_classification='qualified-candidate',outcome='success',failure_phase=None,destination_mutation='expected-output'))
    return {'$schema':'https://curaster.local/schemas/fixture-oracle-manifest-v1.json','manifest_type':'curaster-fixture-oracle-manifest','schema_version':1,'fixtures':[fixture]}


if __name__=='__main__':main()
