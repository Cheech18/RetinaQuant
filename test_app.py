import unittest
import tempfile, os
from unittest.mock import patch
import numpy as np
from analysis import synthetic_demo
from test_local_files import write_lif_fixture
from pathlib import Path
from streamlit.testing.v1 import AppTest

class TestApp(unittest.TestCase):
    def test_run_review_and_invalidate(self):
        app=Path(__file__).resolve().parents[1]/"app.py"
        at=AppTest.from_file(str(app),default_timeout=60).run()
        self.assertEqual(len(at.exception),0)
        at.button[0].click().run()
        self.assertEqual(len(at.exception),0)
        self.assertTrue(int(at.metric[0].value)>0)
        for control in at.selectbox:
            if control.label=="Double-positive review": control.select("Likely positive")
            if control.label=="Manual EdU": control.select("Positive")
            if control.label=="Manual Rbpms": control.select("Positive")
        next(b for b in at.button if b.label=="Save cell review").click().run()
        self.assertEqual(len(at.exception),0)
        cells=at.session_state["result"]["cells"]
        self.assertEqual(int((cells.Review_Status=="Likely positive").sum()),1)
        self.assertEqual(int((cells.Manual_EdU=="Positive").sum()),1)
        next(s for s in at.number_input if s.label=="EdU intensity").set_value(1000.).run()
        self.assertEqual(len(at.exception),0)
        self.assertTrue(any("Parameters changed" in w.value for w in at.warning))
    def test_local_lif_ui(self):
        app=Path(__file__).resolve().parents[1]/"app.py"
        a,_=synthetic_demo()
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,{"RETINAQUANT_ENABLE_LOCAL_FILES":"1"}):
            p=Path(temp)/"test.lif"
            data=np.stack([a,a])
            write_lif_fixture(p,data.shape,data)
            at=AppTest.from_file(str(app),default_timeout=60).run()
            source=next(x for x in at.radio if x.label=="Image source")
            source.set_value("Open large local LIF / TIFF").run()
            next(x for x in at.text_input if x.label=="Local microscopy file path").set_value(str(p)).run()
            next(x for x in at.number_input if x.label.startswith("Z-slice")).set_value(2).run()
            next(b for b in at.button if b.label=="Load selected image plane").click().run()
            self.assertEqual(len(at.exception),0)
            np.testing.assert_array_equal(at.session_state["local_plane"]["raw"],a)
            next(c for c in at.checkbox if c.label.startswith("I have checked")).check().run()
            next(b for b in at.button if b.label=="Run cell analysis").click().run()
            self.assertEqual(len(at.exception),0)
            meta=at.session_state["result"]["params"]["source_metadata"]
            self.assertEqual(meta["selected_indices_zero_based"],{"Z":1})
            self.assertEqual(meta["selected_channels_zero_based"],[0,1,2])

if __name__=="__main__": unittest.main()
