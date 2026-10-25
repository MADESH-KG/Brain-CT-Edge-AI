"""Offline hardware/runtime preflight. Run on the Pi before claiming deployment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--platform-only',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    manifest_path=ROOT/'bundle-manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.is_file() else {'python_version':[3,11]}
    expected=tuple(manifest.get('python_version',[3,11]))
    machine=platform.machine().lower()
    libc,version=platform.libc_ver()
    if sys.platform!='linux' or machine not in ('aarch64','arm64') or sys.version_info[:2]!=expected:
        raise SystemExit(f'This bundle targets 64-bit Linux ARM64 and Python {expected[0]}.{expected[1]}. No dependency installation was attempted.')
    if libc!='glibc' or tuple(map(int,version.split('.')[:2])) < (2,28):
        raise SystemExit('Bundled wheels require glibc 2.28 or newer.')
    print('Platform:',machine,platform.python_version(),libc,version)
    meminfo=Path('/proc/meminfo')
    if meminfo.is_file():
        fields={line.split(':')[0]:int(line.split()[1]) for line in meminfo.read_text().splitlines() if len(line.split())>=2 and line.split()[1].isdigit()}
        available=fields.get('MemAvailable',0)/1024
        print(f'Available RAM: {available:.0f} MiB. Close unused apps and use a separate LAN browser to leave RAM for inference.')
    if args.platform_only:
        return
    manifest=json.loads((ROOT/'bundle-manifest.json').read_text())
    for relative,expected in manifest['sha256'].items():
        path=ROOT/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise SystemExit(f'Missing or modified bundle file: {relative}')
    print('Bundle checksums: OK')
    if not args.self_test:
        return
    os.environ['BRAINCT_REQUIRE_LITE_RUNTIME']='1'
    from deployment.combined_inference import analyze_scan
    def deny_network(*args,**kwargs):
        raise RuntimeError('Network attempted during offline self-test')
    socket.socket.connect=deny_network
    socket.create_connection=deny_network
    socket.getaddrinfo=deny_network
    start=time.perf_counter()
    report=analyze_scan(ROOT/'sample_ct.png',ROOT/'deployment/demo_outputs/pi_self_test')
    if report['summary']['status']!='complete':
        raise SystemExit('One or more model checks failed: '+json.dumps(report))
    if any(name=='tensorflow' or name.startswith('tensorflow.') for name in sys.modules):
        raise SystemExit('Unexpected TensorFlow import; offline edge runtime must use LiteRT.')
    import resource
    telemetry={
        'machine':machine,'python':platform.python_version(),'elapsed_seconds':time.perf_counter()-start,
        'peak_process_memory_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'network_blocked':True,'tensorflow_loaded':False,'summary':report['summary'],
    }
    (ROOT/'pi-self-test.json').write_text(json.dumps(telemetry,indent=2))
    print(json.dumps(telemetry,indent=2))
    print('PASS: all four local models ran with network calls blocked. Review pi-self-test.json for device timing/memory.')


if __name__=='__main__':
    main()
