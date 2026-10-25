"""Checks for target-specific offline packaging and bounded image resources."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from deployment import edge_runtime as edge
from pi.install_offline import bootstrap_command

ROOT=Path(__file__).resolve().parents[1]


class OfflineTargetTests(unittest.TestCase):
    def load_preflight(self):
        spec=importlib.util.spec_from_file_location('device_check',ROOT/'pi/check_device.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def test_device_check_uses_manifest_python_abi(self):
        check=self.load_preflight()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'bundle-manifest.json').write_text(json.dumps({'python_version':[3,13]}))
            with patch.object(check,'ROOT',root),patch.object(check.sys,'platform','linux'),patch.object(check.sys,'version_info',(3,13,5)),patch.object(check.platform,'machine',return_value='aarch64'),patch.object(check.platform,'libc_ver',return_value=('glibc','2.41')),patch.object(check.sys,'argv',['check','--platform-only']),contextlib.redirect_stdout(io.StringIO()):
                check.main()

    def test_incompatible_python_is_rejected_before_installation(self):
        check=self.load_preflight()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'bundle-manifest.json').write_text(json.dumps({'python_version':[3,13]}))
            with patch.object(check,'ROOT',root),patch.object(check.sys,'platform','linux'),patch.object(check.sys,'version_info',(3,11,7)),patch.object(check.platform,'machine',return_value='aarch64'),patch.object(check.sys,'argv',['check','--platform-only']):
                with self.assertRaisesRegex(SystemExit,'Python 3.13'):check.main()
            self.assertFalse((root/'.venv').exists())

    def test_bootstrap_command_only_uses_local_hash_checked_wheels(self):
        command=bootstrap_command(Path('/app/.venv/bin/python'),Path('/app/wheelhouse/pip.whl'),Path('/app/lock.txt'),Path('/app/wheelhouse'))
        self.assertIn('--no-index',command)
        self.assertIn('--require-hashes',command)
        self.assertIn('--only-binary=:all:',command)
        self.assertNotIn('--upgrade',command)

    def test_pi_pixel_limit_is_explicit_and_optional_on_pc(self):
        with patch.dict('os.environ',{'BRAINCT_MAX_PIXELS':'1048576'}):
            edge.validate_dimensions(1024,1024)
            with self.assertRaisesRegex(ValueError,'at most'):edge.validate_dimensions(2048,2048)
        with patch.dict('os.environ',{'BRAINCT_MAX_PIXELS':'0'}):edge.validate_dimensions(2048,2048)


if __name__=='__main__':unittest.main()
