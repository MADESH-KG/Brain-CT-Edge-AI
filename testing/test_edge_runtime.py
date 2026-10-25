"""Numerical and integer-tensor checks for the lightweight edge runtime."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from deployment import edge_runtime as edge


class EdgeRuntimeTests(unittest.TestCase):
    def test_half_pixel_downsample_matches_known_bilinear_values(self):
        source=np.arange(16,dtype=np.float32).reshape(4,4)
        np.testing.assert_array_equal(edge.resize_bilinear(source,(2,2)),[[2.5,4.5],[10.5,12.5]])

    def test_upsampling_preserves_borders_and_channel_shape(self):
        source=np.array([[[0.0],[1.0]],[[2.0],[3.0]]],dtype=np.float32)
        result=edge.resize_bilinear(source,(4,4))
        self.assertEqual(result.shape,(4,4,1))
        self.assertEqual(result.dtype,np.float32)
        self.assertEqual(result[0,0,0],0)
        self.assertEqual(result[-1,-1,0],3)
        self.assertAlmostEqual(float(result[1,1,0]),0.75)

    def test_quantization_is_rounded_clipped_and_output_dequantized(self):
        class FakeInterpreter:
            active=0
            peak=0
            last_input=None
            def __init__(self,**kwargs):
                type(self).active+=1
                type(self).peak=max(type(self).peak,type(self).active)
            def __del__(self):
                type(self).active-=1
            def allocate_tensors(self): pass
            def get_input_details(self):
                return [{'index':0,'shape':np.array([1,2,2,1]),'dtype':np.uint8,'quantization':(1/255,0)}]
            def get_output_details(self):
                return [{'index':1,'dtype':np.uint8,'quantization':(1/255,0)}]
            def set_tensor(self,index,value): type(self).last_input=value.copy()
            def invoke(self): pass
            def get_tensor(self,index): return np.array([[0,128,127]],dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            model=Path(directory)/'model.tflite';model.write_bytes(b'test')
            image=np.array([[0,0.5],[1,2]],dtype=np.float32)[...,None]
            with patch.object(edge,'interpreter_class',return_value=FakeInterpreter):
                output=edge.run_interpreter(model,image)
                edge.run_interpreter(model,image)
        np.testing.assert_array_equal(FakeInterpreter.last_input[...,0],[[[0,127],[255,255]]])
        np.testing.assert_allclose(output,[[0,128/255,127/255]],rtol=1e-6)
        self.assertEqual(FakeInterpreter.active,0)
        self.assertEqual(FakeInterpreter.peak,1)

    def test_dicom_window_multivalue_selects_first_value(self):
        self.assertEqual(edge.first_float([40,80],0),40)
        self.assertEqual(edge.first_float(None,120),120)


if __name__=='__main__': unittest.main()
