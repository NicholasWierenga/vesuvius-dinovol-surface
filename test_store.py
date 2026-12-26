"""Offline only. Synthetic files and mock HTTP transport. Real digests checked by store verify."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import store as st


class Reply:
    def __init__(self, code, payload, **headers):
        self.status = code
        self.data = payload
        self.headers = {"Content-Length": str(len(payload)), **headers}

    def read(self, length, **kwargs):
        return self.data[:length]

    def close(self):
        pass

    def release_conn(self):
        pass


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=".")))
        self.keys = [(0, 0, 0), (0, 0, 1)]
        files = self.files = {name: b"{}" for name in st.META}
        digests = {name: (len(b), st._sha(b)) for name, b in files.items()}
        self.enterContext(patch.object(st, "META", digests))
        self.enterContext(patch("time.sleep"))
        self.http = self.enterContext(patch("urllib3.PoolManager.request", side_effect=self.transport))
        for key in self.keys:
            q = np.zeros(st.CHUNK + (480,), np.int8)
            q[..., key[-1]] = 127
            s = np.full(st.CHUNK, 1 / 127, np.float16)
            q[0, 0, 0] = 0
            s[0, 0, 0] = 0
            for name, a in zip(st._paths(key), (q, s)):
                files[name] = st.zstd.ZstdCompressor().compress(a)
        size = st.plan(self.keys)
        self.caps = {"max_gets": size["max_gets"], "max_bytes": size["max_bytes"]}

    def transport(self, method, url, **kwargs):
        self.assertEqual(method, "GET")
        self.assertFalse(kwargs["retries"])
        self.assertFalse(kwargs["redirect"])
        self.assertEqual(set(kwargs["headers"]), {"Accept-Encoding", "User-Agent"})
        cdn = "https://us.aws.cdn.hf.co/"
        if url.startswith(st.BASE):
            name = url[len(st.BASE):]
            return Reply(302, b"redir", Location=cdn + name,
                         **{"X-Linked-Size": str(len(self.files[name])), "X-Xet-Hash": "a"*64})
        self.assertTrue(url.startswith(cdn))
        return Reply(200, self.files[url[len(cdn):]], ETag='"' + "a"*64 + '"')

    def fill(self):
        return st.fetch(self.root, self.keys, **self.caps)

    def test_cold_warm_and_gather(self):
        self.assertEqual(self.fill()["gets"], 16)
        self.assertEqual(self.fill()["gets"], 0)
        self.assertEqual(self.http.call_count, 16)
        self.assertEqual(st.verify(self.root, self.keys)["decoded_bytes"], 2 * st.PAIR_BYTES)
        rows = np.array([[3, 1, 18], [2, 0, 1], [3, 1, 18], [0, 0, 0]])
        self.assertEqual(st.chunk_keys(rows), self.keys)
        store = st.LocalStore(self.root, cache_chunks=2)
        for _ in range(2):
            q, s = store.gather(rows)
            np.testing.assert_array_equal(q[:, :2], [[0, 127], [127, 0], [0, 127], [0, 0]])
            np.testing.assert_array_equal(s > 0, [True] * 3 + [False])
        self.assertEqual(store.stats["hits"], 2)
        self.assertEqual(store.stats["decoded_pairs"], 2)

    def test_strict_bounds(self):
        for name in self.caps:
            caps = {**self.caps, name: self.caps[name] - 1}
            with self.assertRaises(ValueError):
                st.fetch(self.root, self.keys, **caps)
        self.assertEqual(self.http.call_count, 0)
        self.fill()
        root = st.LocalStore(self.root, max_rows=1)
        with self.assertRaises(MemoryError):
            root.gather(np.zeros((2, 3), dtype=int))
        for idx in [[-1, 0, 0], [2425, 0, 0], [0, 963, 0], [0, 0, 963]]:
            with self.assertRaises(IndexError):
                root.gather([idx])
        self.assertEqual(root.stats["requests"], 0)

    def test_unverified_files(self):
        self.fill()
        q, s = (self.root / p for p in st._paths(self.keys[0]))
        s.unlink()
        with self.assertRaises(FileNotFoundError):
            st.verify(self.root, self.keys)
        q.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            st.verify(self.root, self.keys)
        with self.assertRaises(FileNotFoundError):
            st.LocalStore(self.root).read_chunk((0, 1, 0))

    def test_pair_mismatch(self):
        _, name = st._paths(self.keys[0])
        self.files[name] = st.zstd.ZstdCompressor().compress(np.zeros(st.CHUNK, np.float16))
        self.fill()
        with self.assertRaisesRegex(ValueError, "zero scale"):
            st.verify(self.root, self.keys)

    def test_invalid_redirect_and_error_charge(self):
        self.http.side_effect = lambda *a, **kw: Reply(
            302, b"x", Location="https://wrong.invalid/",
            **{"X-Linked-Size": "2", "X-Xet-Hash": "0" * 64})
        with self.assertRaisesRegex(ValueError, "redirect"):
            self.fill()
        self.assertEqual(st._spending(self.root), (1, 1))
        self.http.side_effect = lambda *a, **kw: Reply(429, b"")
        self.caps["max_gets"] += 2
        self.caps["max_bytes"] += 2
        with self.assertRaisesRegex(ValueError, "HTTP 429"):
            self.fill()
        self.assertEqual(st._spending(self.root), (2, 1 + st.REDIRECT_LIMIT))
        self.assertEqual(self.http.call_count, 2)

    def test_reject_bad_input(self):
        self.assertEqual(st.plan([])["max_gets"], 0)
        self.assertEqual(st.chunk_keys(np.empty((0, 3), int)), [])
        self.assertEqual(st.chunk_keys([[2424, 962, 962]]), [(101, 80, 80)])
        for k in [[0, 0, True], [0, 0, 0, True], [-1, 2, 3], [102, 0, 0]]:
            with self.assertRaises(ValueError):
                st.plan([k])

    def test_metadata_drift(self):
        self.files[".zattrs"] = b"[]"
        with self.assertRaisesRegex(ValueError, "metadata drift"):
            self.fill()
        self.assertEqual(self.http.call_count, 2)

    def test_zstd_size_or_extra_frame(self):
        q, _ = st._paths(self.keys[0])
        with self.assertRaises(ValueError):
            st._decode(q, st.zstd.ZstdCompressor().compress(b"tiny"))
        with self.assertRaises(st.zstd.ZstdError):
            st._decode(q, self.files[q] + self.files[q])


if __name__ == "__main__":
    unittest.main()
