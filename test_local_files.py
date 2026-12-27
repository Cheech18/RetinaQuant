import tempfile, struct, unittest, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from local_files import (inspect_file, read_selected, validate_selection, enable_local, identity, selection_id)

def write_lif_fixture(path, shape, data=None):
    """Minimal self-contained synthetic Leica V2 container for decoder testing."""
    z,c,h,w=shape
    plane=h*w*2
    size=z*c*plane
    channels="".join(f'<ChannelDescription DataType="0" Resolution="16" ChannelTag="0" NameOfMeasuredQuantity="" Min="0" Max="65535" Unit="" LUTName="Gray" IsLUTInverted="0" BytesInc="{i*plane}" BitInc="0"/>' for i in range(c))
    dims="".join(f'<DimensionDescription DimID="{i}" NumberOfElements="{n}" Origin="0" Length="1" Unit="m" BytesInc="{b}" BitInc="0"/>' for i,n,b in [(1,w,2),(2,h,w*2),(3,z,c*plane)])
    xml=f'<LMSDataContainerHeader Version="2"><Element Name="Synthetic"><Children><Element Name="TestStack"><Data><Image><ImageDescription><Channels>{channels}</Channels><Dimensions>{dims}</Dimensions></ImageDescription></Image></Data><Memory MemoryBlockID="block" Size="{size}"/></Element></Children></Element></LMSDataContainerHeader>'
    with path.open("wb") as f:
        f.write(struct.pack("<IIBI",0x70,2*len(xml)+5,0x2A,len(xml)))
        f.write(xml.encode("utf-16-le"))
        f.write(struct.pack("<IIBQBI",0x70,0,0x2A,size,0x2A,5))
        f.write("block".encode("utf-16-le"))
        offset=f.tell()
        if data is None:
            f.truncate(offset+size)
        else:
            f.write(data.astype("<u2").tobytes())
    return offset

class TestLocalFiles(unittest.TestCase):
    def test_local_flag(self):
        self.assertFalse(enable_local("127.0.0.1",{}))
        self.assertFalse(enable_local("0.0.0.0",{"RETINAQUANT_ENABLE_LOCAL_FILES":"1"}))
        self.assertTrue(enable_local("127.0.0.1",{"RETINAQUANT_ENABLE_LOCAL_FILES":"1"}))

    def test_tiff_planes(self):
        a=np.arange(2*4*20*24,dtype=np.uint16).reshape(2,4,20,24)
        with tempfile.TemporaryDirectory() as d:
            for compression in [None,"deflate"]:
                p=Path(d)/f"{compression}.tif"
                tifffile.imwrite(p,a,photometric="minisblack",metadata={"axes":"ZCYX"},compression=compression)
                meta=inspect_file(p)[0]
                self.assertEqual(meta.selectors,{"Z":2})
                np.testing.assert_array_equal(read_selected(p,0,{"Z":1},[2,0,3]),a[1,[2,0,3]])
                with self.assertRaises(ValueError): validate_selection(meta,{"Z":2},[0,1,2])
                self.assertNotEqual(selection_id(identity(p),0,{"Z":0},[0,1,2]),selection_id(identity(p),0,{"Z":1},[0,1,2]))

    def test_actual_lif_frames(self):
        a=np.arange(2*3*12*16,dtype=np.uint16).reshape(2,3,12,16)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.lif"; write_lif_fixture(p,a.shape,a)
            meta=inspect_file(p)[0]
            self.assertEqual(meta.axes,("Z","C","Y","X"))
            from liffile import LifImage
            with patch.object(LifImage,"asarray",side_effect=AssertionError("Must never load entire LIF series")):
                np.testing.assert_array_equal(read_selected(p,0,{"Z":1},[2,0,1]),a[1,[2,0,1]])

    def test_mislabeled_xml(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.lif"; p.write_text("<XML>not a LIF file</XML>")
            with self.assertRaises(ValueError): inspect_file(p)

if __name__=="__main__": unittest.main()
