"""Build a separate complete bundle; leave the older Pi demo untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from email.parser import BytesParser

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEST=ROOT/'deployment/pi3_offline_bundle'
FILES=[
    'app/brain_ct_app.py','.streamlit/config.toml',
    'deployment/combined_inference.py','deployment/edge_runtime.py','deployment/edge_inference.py',
    'deployment/reporting.py',
    'preprocessing/ct_preprocessor.py','preprocessing/edema_image.py',
    'deployment/edema_mobilenetv3_final_float32.tflite',
    'deployment/edge_models/stroke_mobilenetv2_float32.tflite',
    'deployment/edge_models/stroke_bleeding_segmentation_float32.tflite',
    'deployment/edge_models/stroke_ischemia_segmentation_float32.tflite',
    'pi/check_device.py',
    'docs/PI_DEPLOYMENT.md','docs/PROJECT_REPORT_UPDATES.md',
    'results/device_verification/raspberry_pi3_2026-10-25.json',
    'results/device_verification/ui_reports_2026-10-25.json',
]


def copy_file(source,relative):
    target=DEST/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix in ('.py','.toml','.sh','.md','.txt'):
        target.write_text(source.read_text(encoding='utf-8-sig'),encoding='utf-8',newline='\n')
    else:
        shutil.copyfile(source,target)


def main():
    global DEST
    parser=argparse.ArgumentParser()
    parser.add_argument('--python-version', choices=['3.11','3.13'], default='3.11')
    args=parser.parse_args()
    is313=args.python_version=='3.13'
    DEST=ROOT/('deployment/pi3_offline_bundle_cp313' if is313 else 'deployment/pi3_offline_bundle')
    wheel_dir=ROOT/('deployment/pi3_wheelhouse_cp313' if is313 else 'deployment/pi3_wheelhouse')
    DEST.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        copy_file(ROOT/name,name)
    for source,dest in [('pi/setup_offline.sh','setup_offline.sh'),('pi/run_offline.sh','run_offline.sh'),('pi/README_OFFLINE.md','README.md'),('deployment/edge_export_verification.json','VALIDATION.json'),('deployment/offline_runtime_verification.json','OFFLINE_TEST.json')]:
        copy_file(ROOT/source,dest)
    if is313:
        copy_file(ROOT/'pi/README_OFFLINE_PY313.md','README.md')
        copy_file(ROOT/'pi/setup_offline_py313.sh','setup_offline.sh')
        copy_file(ROOT/'pi/install_offline.py','pi/install_offline.py')
        copy_file(ROOT/'deployment/pi313_package_verification.json','PACKAGE_TEST.json')
        config=DEST/'.streamlit/config.toml'
        text=config.read_text(encoding='utf-8').replace('[server]','[server]\nmaxUploadSize = 10')
        config.write_text(text,encoding='utf-8',newline='\n')
    for source,dest in [('results/project_audit/REPORT.md','PROJECT_AUDIT.md'),('results/project_audit/summary.json','PROJECT_AUDIT.json')]:
        if (ROOT/source).is_file():
            copy_file(ROOT/source,dest)
    wheels=sorted(wheel_dir.glob('*.whl'))
    if len(wheels)<25:
        raise RuntimeError('Offline wheelhouse is incomplete; do not publish an online-only installer as offline.')
    locks=[]
    for wheel in wheels:
        if 'aarch64' not in wheel.name and '-any.whl' not in wheel.name:
            raise RuntimeError('Unexpected platform wheel: '+wheel.name)
        copy_file(wheel,'wheelhouse/'+wheel.name)
        with zipfile.ZipFile(wheel) as archive:
            metadata=BytesParser().parsebytes(archive.read(next(name for name in archive.namelist() if name.endswith('.dist-info/METADATA'))))
        locks.append(f'{metadata["Name"]}=={metadata["Version"]} --hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}')
    (DEST/'requirements-lock.txt').write_text('\n'.join(locks)+'\n',encoding='utf-8')
    from PIL import Image
    import numpy as np
    import pydicom
    ds=pydicom.dcmread(ROOT/'dataset/stroke_source/Brain_Stroke_CT_Dataset/Bleeding/DICOM/10049.dcm')
    hu=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0))
    Image.fromarray((np.clip((hu+20)/120,0,1)*255).astype(np.uint8)).save(DEST/'sample_ct.png')
    for package in ['app','deployment','preprocessing']:
        (DEST/package/'__init__.py').write_text('',encoding='utf-8')
    hashes={p.relative_to(DEST).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.rglob('*') if p.is_file() and p.name!='bundle-manifest.json' and '__pycache__' not in p.parts and '.venv' not in p.parts and 'demo_outputs' not in p.parts and p.name!='pi-self-test.json'}
    manifest={'target':f'Raspberry Pi 3 Model B, Linux aarch64, CPython {args.python_version}, glibc >=2.28','python_version':[int(x) for x in args.python_version.split('.')],'device_verified':False,'sha256':hashes}
    (DEST/'bundle-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    output=ROOT/('brain_ct_pi3_offline_py313.zip' if is313 else 'brain_ct_pi3_offline_unified.zip')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(DEST.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and '.venv' not in p.parts and 'demo_outputs' not in p.parts and p.name!='pi-self-test.json':
                info=zipfile.ZipInfo('brainct-pi3/'+p.relative_to(DEST).as_posix())
                info.external_attr=(0o755 if p.suffix=='.sh' else 0o644)<<16
                info.compress_type=zipfile.ZIP_DEFLATED
                archive.writestr(info,p.read_bytes())
    print('Built',output,'bytes',output.stat().st_size,'wheels',len(wheels))


if __name__=='__main__':
    main()
