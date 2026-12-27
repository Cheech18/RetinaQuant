import io
import unittest
import numpy as np
import pandas as pd
import tifffile
from analysis import (Settings, read_tiff, synthetic_demo, centerline_from_points, analyze_gcl,
                      outside_objects)
from viewer import image_rgb, export_png, cell_crops

class TestRetinaQuant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.points=synthetic_demo()
        cls.center=centerline_from_points(cls.points,cls.raw.shape[1:])
        cls.cells,cls.tiles,cls.qc=analyze_gcl(*cls.raw,cls.center)

    def test_demo_and_consistency(self):
        self.assertGreater(len(self.cells),0)
        self.assertTrue((self.cells.Double_Positive==(self.cells.EdU_Positive & self.cells.Rbpms_Positive)).all())
        self.assertTrue(self.cells.GCL_ID.is_unique)
        self.assertTrue((self.cells.Review_Status=="Unreviewed").all())
        self.assertTrue((self.qc.Unassigned_Foreground==0).all())
        self.assertEqual(len(self.tiles),5)

    def test_stable_rerun(self):
        other,_,_=analyze_gcl(*self.raw,self.center)
        pd.testing.assert_frame_equal(other,self.cells)
        higher,_,_=analyze_gcl(*self.raw,self.center,Settings(edu_threshold=100000))
        self.assertEqual(int(higher.EdU_Positive.sum()),0)
        self.assertEqual(len(higher),len(self.cells))

    def test_blank(self):
        a=np.zeros((3,32,64),np.uint16)
        d,_,q=analyze_gcl(*a,np.full(64,16.))
        self.assertTrue(d.empty)
        self.assertFalse(d.Double_Positive.any())
        self.assertEqual(int(q.Unassigned_Foreground.sum()),0)
        outside,_=outside_objects(a[2],np.full(64,16.),30)
        self.assertTrue(outside.empty)

    def test_tiff_roundtrip(self):
        f=io.BytesIO()
        tifffile.imwrite(f,self.raw,photometric="minisblack",metadata={"axes":"CYX"})
        a,axes=read_tiff(f.getvalue()); self.assertEqual(axes,"CYX")
        np.testing.assert_array_equal(a,self.raw)
        f=io.BytesIO()
        tifffile.imwrite(f,np.moveaxis(self.raw,0,-1),photometric="rgb",metadata={"axes":"YXS"})
        a,_=read_tiff(f.getvalue()); np.testing.assert_array_equal(a,self.raw)

    def test_rejection(self):
        f=io.BytesIO(); tifffile.imwrite(f,np.zeros((2,3,10,10),np.uint16),metadata={"axes":"ZCYX"})
        with self.assertRaises(ValueError): read_tiff(f.getvalue())
        with self.assertRaises(ValueError): centerline_from_points([(0,10),(0,20)],(30,40))
        with self.assertRaises(ValueError): centerline_from_points([(1,10),(39,20)],(30,40))

    def test_visuals(self):
        rgb=image_rgb(*self.raw)
        self.assertEqual(rgb.shape,self.raw.shape[1:]+(3,))
        self.assertTrue(export_png(rgb,self.cells).startswith(b'\x89PNG'))
        crops=cell_crops(*self.raw,self.cells.iloc[0],self.tiles)
        self.assertEqual([c.size for c in crops],[(240,240)]*3)

if __name__=="__main__": unittest.main()
