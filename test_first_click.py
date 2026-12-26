"""Synthetic tests. No remote transport, real coordinates or release data required."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

import first_click as app


class SyntheticMesh:
    name = app.W00

    @staticmethod
    def sample(v0, u0, height, width):
        pos = np.full((height,width,3),3.5)
        pos[:,:,2] += np.arange(width)*8/(width-1)
        mask = np.ones((height,width),bool)
        mask[0,:] = False
        pos[~mask] = np.nan
        return pos,mask


class FakeReader:
    def __init__(self, _):
        self.files = records()

    @staticmethod
    def gather(vertices):
        np.testing.assert_array_equal(vertices, [[0,0,0],[0,0,1]])
        q = np.zeros((2,480),np.int8)
        q[0,0] = q[1,1] = 127
        return q,np.array([1/128,1/512],np.float16)


def records():
    names = list(app.store.META)+list(app.store._paths((0,0,0)))
    return {k:dict(sha256=hashlib.sha256(k.encode()).hexdigest(),bytes=1) for k in names}


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=".")))
        self.args = dict(mesh=self.root/"mesh",cache=self.root/"cache",out=self.root/"out",center=(32,32))
        self.enterContext(patch.object(app,"load_mesh",return_value=SyntheticMesh()))
        self.enterContext(patch.object(app.store,"LocalStore",FakeReader))
        self.source = self.enterContext(patch.object(app.store,"_load",return_value=records()))
        self.enterContext(patch.object(app.store,"fetch",side_effect=AssertionError("unexpected HTTP")))
        self.enterContext(patch("socket.socket.connect",side_effect=AssertionError("socket")))
        self.enterContext(patch("socket.getaddrinfo",side_effect=AssertionError("DNS")))

    def test_geometry_only(self):
        p = app.run(**self.args,plan=True)
        self.assertEqual((p["keys"],p["cold_bound"]["max_gets"]),([(0,0,0)],12))
        self.source.assert_not_called()
        self.assertFalse(self.args["out"].exists())

    def test_project_and_read_back(self):
        meta = app.run(**self.args,click=(0,1),expect=app.records_digest(records()))
        out = self.args["out"]
        a = tifffile.imread(out/"cosine.tif")
        m = tifffile.imread(out/"valid.tif")
        self.assertEqual(a.dtype,np.float32)
        self.assertEqual(m.dtype,np.uint8)
        self.assertTrue(np.isnan(a[0]).all())
        np.testing.assert_array_equal(np.isfinite(a),m==255)
        t = np.arange(64)/63
        np.testing.assert_allclose(a[1],(1-t)/np.hypot(1-t,t/4),rtol=0,atol=2e-5)
        self.assertEqual(meta["transfer"]["gets"],0)
        self.assertEqual(json.loads((out/"query.json").read_text())["click_uv"],[0,1])
        self.assertIn(base64.b64encode((out/"preview.png").read_bytes()),(out/"index.html").read_bytes())
        with self.assertRaises(ValueError):
            app.run(**self.args)

    def test_ineligible_click(self):
        for uv in [(-1,2),(0,0),(64,1),(1,64)]:
            with self.assertRaises(ValueError):
                app.run(**self.args,click=uv,fetch=True)
        self.source.assert_not_called()

    def test_cold_cache_offline(self):
        self.source.return_value = {}
        with self.assertRaisesRegex(ValueError,"Offline"):
            app.run(**self.args)
        with patch.object(app.store,"STORE_ACCOUNTING_VERSION",1,create=True):
            with self.assertRaisesRegex(RuntimeError,"accounting"):
                app.run(**self.args,fetch=True)

    def test_refuse_unresolved_marker(self):
        self.args["cache"].mkdir()
        (self.args["cache"]/".inflight").touch()
        with self.assertRaisesRegex(RuntimeError,"unresolved"):
            app.run(**self.args,fetch=True)
        self.source.assert_not_called()

    def test_refuse_untrusted_record_before_decode(self):
        with patch.object(FakeReader,"gather",side_effect=AssertionError("unexpected decode")):
            with self.assertRaisesRegex(ValueError,"differ"):
                app.run(**self.args,expect="0"*64)

    def test_refuse_excess_pairs(self):
        with patch.object(app.store,"chunk_keys",return_value=[(0,0,i) for i in range(25)]):
            with self.assertRaisesRegex(ValueError,"plan size"):
                app.run(**self.args,fetch=True)
        self.source.assert_not_called()

    def test_partial_cache_with_known_pin_drift_stops_before_fetch(self):
        pins = self.root/"pins.json"
        pins.write_text(json.dumps(dict(files=records(), source=app.store.BASE)))
        cached = records()
        token, scale = app.store._paths((0,0,0))
        del cached[scale]
        cached[token]["sha256"] = "0"*64
        self.source.return_value = cached
        with patch.object(app, "PILOT_SHA256", hashlib.sha256(pins.read_bytes()).hexdigest()):
            with self.assertRaisesRegex(ValueError, "cached records differ"):
                app.run(**self.args, fetch=True, pins=pins)
        app.store.fetch.assert_not_called()
        self.assertFalse(self.args["out"].exists())

    def test_pilot_pin_read_locally_before_fetch(self):
        pins = self.root/"pins.json"
        data = dict(files=records(),source=app.store.BASE)
        pins.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"unexpected pilot"):
            app.run(**self.args, fetch=True, pins=pins)
        expected = hashlib.sha256(pins.read_bytes()).hexdigest()
        with patch.object(app, "PILOT_SHA256", expected):
            info = app.run(**self.args, plan=True, pins=pins)
            self.assertEqual(info["expected_subset_sha256"],app.records_digest(records()))
        data["files"].pop(next(iter(data["files"])))
        pins.write_text(json.dumps(data))
        with patch.object(app, "PILOT_SHA256", hashlib.sha256(pins.read_bytes()).hexdigest()):
            with self.assertRaisesRegex(ValueError,"outside"):
                app.run(**self.args,fetch=True,pins=pins)
        self.source.assert_not_called()


if __name__ == "__main__":
    unittest.main()

