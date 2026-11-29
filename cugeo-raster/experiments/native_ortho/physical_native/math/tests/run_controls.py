# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile/run compact CPU controls and optional mutations in isolated copies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--goldens',type=Path,required=True)
    p.add_argument('--erfa-prefix',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mutations',action='store_true')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    original=Path(__file__).resolve().parents[1]
    cases=[('baseline',None,None,None)]
    if a.mutations:
        cases += [
            ('date_two_sum','time.rs','let residual = (self.offset - a_prime) + (dt - (total - a_prime));','let residual = 0.0;'),
            ('cached_earth_shift','model.rs','7.292115146706979e-5 * date.duration_from(node)','0.0 * date.duration_from(node)'),
            ('neighbor_window','model.rs','(self.neighbors - 1) / 2','self.neighbors / 2'),
            ('quaternion_sign','interpolation.rs','sign = 1.0_f64.copysign(dot * sign);','sign = 1.0;'),
            ('refining_scale','model.rs','coefficients[0] += t.scale_factor;','coefficients[0] = t.scale_factor;'),
            ('missing_row','model.rs','        Ok(rows)','        rows.pop(); Ok(rows)'),
            ('wrong_expected_row',None,None,None),
        ]
    reports=[]
    for name,file,before,after in cases:
        folder=a.output/name
        shutil.copytree(original,folder/'math')
        goldens=a.goldens.resolve()
        if file:
            source=folder/'math'/file
            text=source.read_text()
            assert text.count(before)==1,(name,'mutation anchor missing or ambiguous')
            source.write_text(text.replace(before,after))
        if name=='wrong_expected_row':
            text=goldens.read_text()
            pattern=r'(check_rows\(&rows,&\[\[)([-+0-9.eE]+)'
            text,n=re.subn(pattern,lambda m:m[1]+repr(float(m[2])+1.0),text,count=1)
            assert n==1,'expected row mutation anchor missing'
            goldens=folder/'goldens.rs'
            goldens.write_text(text)
            goldens=goldens.resolve()
        binary=folder/'host-tests'
        env={**os.environ,'CUGEO_HOST_GOLDENS':str(goldens)}
        build=['rustc','+1.85.1','--edition=2021','-C','opt-level=0','--test',str(folder/'math/tests.rs'),'-L','native='+str(a.erfa_prefix.resolve()/'lib'),'-l','m','-o',str(binary)]
        result=subprocess.run(build,env=env,capture_output=True,text=True,timeout=180)
        (folder/'build.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,(name,'build failed',result.stderr)
        command=[str(binary.resolve()),'--nocapture']
        result=subprocess.run(command,capture_output=True,text=True,timeout=60)
        log=result.stdout+result.stderr
        (folder/'run.log').write_text(log)
        counts=re.findall(r'test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed;',log)
        assert len(counts)==1,(name,'unrecognized or empty result')
        passed,failed=map(int,counts[0])
        assert passed+failed>0
        if name=='baseline':
            assert result.returncode==0 and failed==0,log
        else:
            assert result.returncode!=0 and failed>0,(name,'mutation survived',log)
        row_metrics=re.findall(r'HOST_ROW_METRIC rows=(\d+) position_m=([0-9.eE+-]+) matrix=([0-9.eE+-]+)',log)
        metric=dict(rows_compared=sum(int(m[0]) for m in row_metrics),max_position_m=max((float(m[1]) for m in row_metrics),default=None),max_matrix=max((float(m[2]) for m in row_metrics),default=None))
        reports.append(dict(name=name,build_command=build,command=command,returncode=result.returncode,passed=passed,failed=failed,**metric))
        print(name,passed,'passed',failed,'failed',flush=True)
    baseline=a.output/'baseline/math'
    sources={str(f.relative_to(baseline)):hashlib.sha256(f.read_bytes()).hexdigest() for f in baseline.rglob('*') if f.is_file() and '__pycache__' not in str(f)}
    (a.output/'RESULT.json').write_text(json.dumps(dict(tier='on-demand isolated CPU experiment, compact controls',sources=sources,goldens=str(a.goldens.resolve()),goldens_sha256=hashlib.sha256(a.goldens.read_bytes()).hexdigest(),erfa_sha256=hashlib.sha256((a.erfa_prefix/'lib/liberfa.a').read_bytes()).hexdigest(),cases=reports),indent=2)+'\n')


if __name__=='__main__':
    main()
