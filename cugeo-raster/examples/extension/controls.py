# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deliberate link, comparator and installation-control failures."""

import json
import os
import shutil
import sys


def check(run, source, binaries, reports):
    from validate import validate_report, python_environment
    rejected = []
    bad = run.work/'withheld-core'
    bad.mkdir()
    library = bad/'libcugeo_raster.so'
    shutil.copy2(run.prefix/'lib/libcugeo_raster.so',library)
    strings = bad/'dynstr'
    run.run(['objcopy','--dump-section','.dynstr='+str(strings),library], 'withheld-dump')
    old = b'cugeo_raster_layout_copy_host_v1\0'
    new = b'cugeo_raster_layout_copy_host_x1\0'
    data = strings.read_bytes()
    if data.count(old) != 1 or len(old) != len(new):
        raise ValueError('withholding has no unique same-size dynamic symbol')
    strings.write_bytes(data.replace(old,new))
    run.run(['objcopy','--update-section','.dynstr='+str(strings),library], 'withheld-update')
    original_symbols = run.run(['nm','-D','--defined-only',run.prefix/'lib/libcugeo_raster.so'], 'withheld-original-exports').stdout
    symbols = run.run(['nm','-D','--defined-only',library], 'withheld-exports').stdout
    if old[:-1].decode()+'@' in symbols or new[:-1].decode()+'@' not in symbols:
        raise ValueError('required public symbol was not actually withheld')
    original_names = {line.split()[-1] for line in original_symbols.splitlines()}
    renamed_names = {name.replace(old[:-1].decode(),new[:-1].decode()) for name in original_names}
    if {line.split()[-1] for line in symbols.splitlines()} != renamed_names:
        raise ValueError('withholding changed another public export')
    env = dict(run.env,LD_LIBRARY_PATH=str(bad)+':'+str(run.prefix/'lib'))
    linked = run.run(['ldd',binaries['c']], 'withheld-resolved',env=env).stdout
    if str(library) not in linked:
        raise ValueError('negative did not select its isolated withheld core')
    result = run.run([binaries['c'],run.work/'withheld.json'], 'withheld-load',env=env,reject=True)
    if result.returncode != 127 or 'undefined symbol: cugeo_raster_layout_copy_host_v1' not in result.stderr:
        raise ValueError('withholding failed for an unrelated loader/build reason')
    if (run.work/'withheld.json').exists(): raise ValueError('withheld operation produced a result')
    rejected.append('actual-public-operation-withheld')
    wrong = run.work/'wrong-expected'
    run.compile(os.environ.get('CC','cc'),'c11',source/'consumers/native.c',wrong,'-DEXAMPLE_CORRUPT_EXPECTED=1')
    failure = run.run([wrong,run.work/'wrong-expected.json'], 'wrong-expected',reject=True)
    if failure.returncode != 1 or 'analytic mismatch: destination[1]' not in failure.stderr:
        raise ValueError('wrong expectation did not fail the actual comparator')
    rejected.append('wrong-expected-value')
    for label, packet in (('zero-comparisons',dict(reports['c'],comparisons=0)),
                          ('wrong-language',dict(reports['c'],language='foreign'))):
        path = run.work/(label+'.json')
        path.write_text(json.dumps(packet))
        try: validate_report(path,'c')
        except ValueError: rejected.append(label)
        else: raise ValueError('invalid consumer report accepted')
    try: validate_report(run.work/'missing-output.json','c')
    except FileNotFoundError: rejected.append('missing-output')
    else: raise ValueError('missing consumer output accepted')
    rejected += layout_populations(run)
    for order in ('core-first', 'example-first'):
        env = python_environment(run.prefix)
        env.pop('CUGEO_RASTER_LIBRARY')
        env.pop('CUGEO_PROJ_LIBRARY')
        failure = run.python_consumer('broken-loading-'+order, env=env, order=order, reject=True)
        if failure.returncode != 1 or 'assert mapped ==' not in failure.stderr:
            raise ValueError('broken public loading configuration failed before its mapping check')
        rejected.append('broken-loading-'+order)
    rejected += installed_inputs(run, source)
    # The real Python caller checks every loaded cuGeo/consumer module's origin.
    foreign = run.work/'foreign-python'
    foreign.mkdir()
    shutil.copy2(source/'cugeo_raster_example.py',foreign/'cugeo_raster_example.py')
    driver = run.work/'foreign-import.py'
    driver.write_text('import sys,runpy\nsys.path.insert(0,'+repr(str(foreign))+')\n'
                      'sys.argv='+repr([str(run.prefix/'share/cugeo-raster-example/native.py'),
                          str(run.work/'foreign.json'), run.selection,
                          str(run.work/'fixtures/product.SAFE'),str(run.work/'fixtures/generic.tif'),str(run.prefix),'core-first'])+'\n'
                      'runpy.run_path(sys.argv[0],run_name="__main__")\n')
    failure = run.run([run.prefix/'bin/python','-I',driver], 'foreign-module-origin',
                      env=python_environment(run.prefix), reject=True)
    if failure.returncode != 1 or 'example.__file__' not in failure.stderr or 'AssertionError' not in failure.stderr:
        raise ValueError('foreign-module control failed before its origin check')
    rejected.append('foreign-consumer-import')
    return rejected


def layout_populations(run):
    rejected = []
    consumer = run.consumer_script.read_text()
    for label, replacement, reason in (
        ('empty-records', 'layouts = {}', 'Python ABI records'),
        ('missing-record', 'layouts.pop("Error")', 'Python ABI records'),
        ('empty-fields', 'layouts["Raster"] = {}', 'Python ABI fields'),
        ('missing-field', 'layouts["Error"].pop("abi_size")', 'Python ABI fields'),
        ('extra-record', 'layouts["Other"] = {}', 'Python ABI records'),
        ('extra-field', 'layouts["Raster"]["other"] = 0', 'Python ABI fields'),
        ('wrong-offset', 'layouts["Raster"]["width"] += 1', 'Python/C layout mismatch'),
    ):
        script = run.work/(label+'.py')
        script.write_text(consumer.replace('    Path(report).write_text(',
                                          '    '+replacement+'\n    Path(report).write_text('))
        try:
            run.python_consumer('layout-'+label, script=script)
        except ValueError as failure:
            if reason not in str(failure):
                raise
            rejected.append('python-layout-'+label)
        else:
            raise ValueError('invalid Python layout population accepted: '+label)
    return rejected


def installed_inputs(run, source):
    rejected = []
    source_root = run.work/'control-source'
    clean_source = source_root/'examples/extension'
    shutil.copytree(source, clean_source, ignore=shutil.ignore_patterns('__pycache__', 'target'))
    (clean_source/'native/Cargo.toml').unlink()
    arguments = [sys.executable, clean_source/'validate.py', '--selection', run.selection,
                 '--sentinel-fixture', run.work/'fixtures/product.SAFE',
                 '--tiff-fixture', run.work/'fixtures/generic.tif']
    for module, library in (('raster', 'libcugeo_raster.so'), ('proj', 'libcugeo_proj.so')):
        prefix = run.work/('substituted-'+module)
        shutil.copytree(run.input_prefix, prefix, symlinks=True)
        path = prefix/run.site.relative_to(run.prefix)/'cugeo'/module/library
        if not path.parent.resolve().is_relative_to(prefix):
            raise ValueError('substitution must remain inside its private prefix')
        original = path.read_bytes()
        path.unlink()
        path.write_bytes(original+b'\ncuGeo example identity control\n')
        env = dict(run.env, CUGEO_RASTER_EXTENSION_CONSUMER_ROOT=str(run.work/('substituted-'+module+'-runs')))
        failure = run.run([*arguments, '--prefix', prefix], 'substituted-'+module, env=env, reject=True)
        if failure.returncode != 1 or 'substituted installed artifact:' not in failure.stderr or library not in failure.stderr:
            raise ValueError('installed wheel substitution failed for an unrelated reason')
        rejected.append('substituted-installed-'+module)
    link = run.work/'output-link'
    link.symlink_to(source_root, target_is_directory=True)
    for label, override in (
        ('source-output', {'CUGEO_RASTER_EXTENSION_CONSUMER_ROOT': str(source_root/'outputs')}),
        ('symlink-source-output', {'CUGEO_RASTER_EXTENSION_CONSUMER_ROOT': str(link/'outputs')}),
        ('temporary-source-output', {'TMPDIR': str(source_root)}),
    ):
        env = dict(run.env)
        env.pop('CUGEO_RASTER_EXTENSION_CONSUMER_ROOT', None)
        env.update(override)
        failure = run.run([*arguments, '--prefix', run.input_prefix], label, env=env, reject=True)
        if failure.returncode != 1 or 'consumer outputs must be outside source trees/checkouts' not in failure.stderr:
            raise ValueError('invalid output location failed for an unrelated reason')
        rejected.append(label)
    failure = run.run([*arguments, '--prefix', run.input_prefix, '--staged-work', source_root],
                      'staged-source-output', reject=True)
    if failure.returncode != 1 or 'consumer outputs must be outside source trees/checkouts' not in failure.stderr:
        raise ValueError('invalid staged output location failed for an unrelated reason')
    rejected.append('staged-source-output')
    missing = run.work/'absent.tif'
    failure = run.run([*arguments, '--prefix', run.input_prefix, '--tiff-fixture', missing],
                      'missing-tiff', reject=True)
    if failure.returncode != 2 or 'missing generic TIFF fixture' not in failure.stderr:
        raise ValueError('missing TIFF prerequisite failed for an unrelated reason')
    rejected.append('missing-tiff')
    return rejected
