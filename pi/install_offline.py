"""Create a private environment and seed pip from a bundled wheel, offline."""
from pathlib import Path
import os
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parents[1]


def bootstrap_command(python, wheel, lock, wheelhouse):
    code="import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
    return [str(python),'-c',code,str(wheel),'install','--disable-pip-version-check',
            '--no-index','--only-binary=:all:','--find-links',str(wheelhouse),
            '--require-hashes','-r',str(lock)]


def main():
    subprocess.run([sys.executable,str(ROOT/'pi/check_device.py'),'--platform-only'],check=True)
    wheels=list((ROOT/'wheelhouse').glob('pip-*.whl'))
    if len(wheels)!=1:
        raise SystemExit('Expected exactly one bundled pip wheel. No internet download will be attempted.')
    destination=ROOT/'.venv'
    venv.EnvBuilder(with_pip=False,symlinks=True).create(destination)
    python=destination/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    subprocess.run(bootstrap_command(python,wheels[0],ROOT/'requirements-lock.txt',ROOT/'wheelhouse'),check=True)
    print('Offline dependency installation complete.')


if __name__=='__main__': main()
