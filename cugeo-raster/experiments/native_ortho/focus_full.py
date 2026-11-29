# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact decoded-input checks at retained actual native queries of full images.

For finite footprints the coordinate DN bound is source_DN_range*error_sum.
With excluded nodata it is 2*source_DN_range*error_sum/(weight_at_map-error_sum).
The denominator bounds valid weight along the exact-to-map segment; both
endpoints retain the same contributor footprint. RN64 sampling arithmetic and
RN32 conversion errors are added independently. No bound is fitted to outputs.
"""
import argparse,hashlib,importlib.util,json,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np


def qualify(output):
    model_path=Path(__file__).resolve().parents[2]/'scripts/geolocation_exact.py'
    spec=importlib.util.spec_from_file_location('full_exact',model_path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    packet=json.loads((output/'packet.json').read_text());grid=np.load(packet['geometry']);x,y=grid['values'][:2]
    sw,sh=packet['destination']['source_shape'][::-1];ox,oy,sx,sy=map(F,packet['registration_original']);center=packet['pixel_center'];c=F(1,2) if center else F(0)
    image=np.load(output/'source.npy',mmap_mode='r');assert image.shape==(sh,sw) and np.isfinite(image).all()
    dn_range=F(float(image.max()))-F(float(image.min()))
    maps=[np.load(output/(mode+'-map.npy'),mmap_mode='r').reshape(-1,2) for mode in ('nearest','bilinear')]
    pixels=[np.load(output/(mode+'.npy'),mmap_mode='r').ravel() for mode in ('nearest','bilinear')]
    statuses=[np.load(output/(mode+'-status.npy'),mmap_mode='r').ravel() for mode in ('nearest','bilinear')]
    errors=np.load(output/'bilinear-error.npy',mmap_mode='r').reshape(-1,2,2)
    queries=np.load(output/'focused-query.npy');assert queries.size and queries.shape[1]==3
    cells=[]
    for j in range(x.shape[0]-1):
        for i in range(x.shape[1]-1):
            ur=m.clipped_axis(i,x.shape[1],center,ox,sx,sw,True);vr=m.clipped_axis(j,x.shape[0],center,oy,sy,sh,True)
            if ur[0]>ur[1] or vr[0]>vr[1]:continue
            nodes=[tuple(F(float(v)) for v in (x[jj,ii],y[jj,ii])) for ii,jj in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))]
            co=m.coefficients(nodes);corners=[m.evaluate(co,u,v) for u in ur for v in vr]
            box=[(min(p[k] for p in corners),max(p[k] for p in corners)) for k in (0,1)]
            cells.append((i,j,nodes,(*ur,*vr),box))
    assert cells
    def floor(value,extent):
        lo,hi=0,extent
        while hi-lo>1:
            mid=lo+(hi-lo)//2
            if value<mid:hi=mid
            else:lo=mid
        return lo
    def neighbors(value,extent):
        if value<=F(1,2):return (0,0)
        if value>=extent-F(1,2):return (extent-1,extent-1)
        n=floor(value-F(1,2),extent)
        return (n,n) if value==n+F(1,2) else (n,n+1)
    counts=dict(queries=0,candidate_cells=0,absent=0,ambiguous=0,outside=0,nearest=0,bilinear=0,nodata=0)
    maxima=dict(coordinate_dn=0.,arithmetic_dn=0.,conversion_dn=0.,total_dn=0.)
    for index,qx,qy in queries:
        index=int(index);q=(F(float(qx)),F(float(qy)));roots=[];continuum=False
        for i,j,nodes,domain,box in cells:
            if not all(lo<=q[k]<=hi for k,(lo,hi) in enumerate(box)):continue
            solved=m.solve_cell(nodes,q,domain);counts['candidate_cells']+=1;continuum|=bool(solved['continua'])
            roots.extend((ox+sx*(i+c+p[0]),oy+sy*(j+c+p[1])) for p in solved['points'])
        roots=m.unique(roots);counts['queries']+=1
        if continuum or len(roots)>1:
            assert all(s[index]==3 for s in statuses);counts['ambiguous']+=1;continue
        if not roots:
            assert all(s[index]==1 for s in statuses);counts['absent']+=1;continue
        root=roots[0]
        if not (0<=root[0]<sw and 0<=root[1]<sh):
            assert all(s[index]==1 for s in statuses);counts['outside']+=1;continue
        nx,ny=(floor(root[k],n) for k,n in enumerate((sw,sh)))
        expected=image[ny,nx];assert statuses[0][index]==(0 if expected!=0 else 2)
        assert pixels[0][index]==expected
        assert tuple(int(np.floor(v)) for v in maps[0][index])==(nx,ny)
        counts['nearest']+=1
        pairs=[neighbors(root[k],n) for k,n in enumerate((sw,sh))]
        coordinates=list(map(float,maps[1][index]));map_pairs=[neighbors(F(v),n) for v,n in zip(coordinates,(sw,sh))]
        assert tuple(int(np.floor(v)) for v in coordinates)==(nx,ny),(index,'bilinear mapped pixel')
        assert pairs==map_pairs,(index,'exact nonzero contributors',pairs,map_pairs)
        z=[int(image[yy,xx]) for yy in pairs[1] for xx in pairs[0]]
        if expected==0:
            assert statuses[1][index]==2 and pixels[1][index]==0;counts['nodata']+=1;continue
        assert statuses[1][index]==0
        e=[[F(float(v)) for v in a] for a in errors[index]]
        for k in (0,1):
            error=F(coordinates[k])-root[k]
            assert e[k][0]<=error<=e[k][1],(index,'source error',k)
            lo=F(float(np.nextafter(coordinates[k],-np.inf)));hi=F(float(np.nextafter(coordinates[k],np.inf)))
            assert lo<=root[k]<=hi,(index,'representation quantum',k)
        def weights(point):
            return [F(0) if lo==hi else point[k]-F(1,2)-lo for k,(lo,hi) in enumerate(pairs)]
        def ideal(point):
            u,v=weights(point)
            basis=[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v]
            valid=[(value,weight) for value,weight in zip(z,basis) if value!=0]
            denominator=sum(weight for _,weight in valid)
            assert denominator>0,(index,'empty exact bilinear weight')
            return sum(value*weight for value,weight in valid)/denominator
        wx,wy=(0. if lo==hi else float(coordinates[k]-.5-lo) for k,(lo,hi) in enumerate(pairs))
        basis=[(1.-wx)*(1.-wy),wx*(1.-wy),(1.-wx)*wy,wx*wy]
        excluded=any(value==0 and weight!=0 for value,weight in zip(z,basis))
        if excluded:
            numerator=denominator=0.
            for value,weight in zip(z,basis):
                if value!=0 and weight!=0:
                    numerator=float(numerator+float(value*weight))
                    denominator=float(denominator+weight)
            rn64=float(numerator/denominator)
        else:
            top=float(float(z[0]*(1.-wx))+float(z[1]*wx));bottom=float(float(z[2]*(1.-wx))+float(z[3]*wx))
            rn64=float(float(top*(1.-wy))+float(bottom*wy))
        rn32=np.float32(rn64)
        assert pixels[1][index].view(np.uint32)==rn32.view(np.uint32),(index,'fixed separable sampler')
        at_map=ideal(list(map(F,coordinates)))
        error_sum=sum(max(map(abs,axis)) for axis in e)
        coord=dn_range*error_sum
        if excluded:
            u,v=weights(list(map(F,coordinates)))
            exact_basis=[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v]
            minimum_weight=sum(weight for value,weight in zip(z,exact_basis) if value!=0)-error_sum
            assert minimum_weight>0,(index,'unproved positive normalized weight')
            # Valid weight has axis slope at most one; normalized DN at most 2*range/weight.
            coord=2*dn_range*error_sum/minimum_weight
        arithmetic=abs(F(rn64)-at_map);conversion=abs(F(float(rn32))-F(rn64));bound=coord+arithmetic+conversion
        difference=m.Q(F(float(pixels[1][index])))-ideal(root)
        assert -bound<=difference<=bound,(index,'independent decoded DN bound')
        for key,value in zip(maxima,(coord,arithmetic,conversion,bound)):maxima[key]=max(maxima[key],float(value))
        counts['bilinear']+=1
    assert counts['queries']>0 and counts['nearest']>0 and counts['bilinear']>0,'empty focused acceptance population'
    report={'passed':True,'counts':counts,'bound_formula':__doc__,'maxima_of_input_derived_bounds':maxima,'model':str(model_path),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest()}
    (output/'focused-exact.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();print(json.dumps(qualify(a.output),indent=2))
