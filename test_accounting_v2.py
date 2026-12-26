"""Offline accounting regressions. Put beside corrected store.py and test_store.py."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import urllib3

import store as st
import test_store as base


class AccountingV2(unittest.TestCase):
    """Reuse the source reader fixtures, without duplicating its test cases."""
    setUpFixture = base.StoreTests.setUp
    transport = base.StoreTests.transport
    fill = base.StoreTests.fill

    def setUp(self):
        self.setUpFixture()
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("no DNS")))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("no sockets")))
        self.assertEqual(st.STORE_ACCOUNTING_VERSION, 2)
        self.lock = self.root / ".inflight"

    def assert_stopped(self):
        self.assertTrue(self.lock.is_file())
        self.assertEqual(self.http.call_count, 12)
        with self.assertRaises(FileExistsError):
            self.fill()
        self.assertEqual(self.http.call_count, 12)

    def fault_at_scale(self, where, error):
        def transport(*args, **kw):
            reply = self.transport(*args, **kw)
            if self.http.call_count == 12:
                def fail(*args, **kw):
                    raise error
                setattr(reply, where, fail)
            return reply
        self.http.side_effect = transport

    def test_close_exception_bills_and_preserves_marker(self):
        self.fault_at_scale("close", OSError("close failed"))
        with self.assertRaisesRegex(OSError, "close failed"):
            self.fill()
        self.assertEqual(st._spending(self.root)[0], 12)
        self.assert_stopped()

    def test_interrupt_during_release_preserves_marker(self):
        self.fault_at_scale("release_conn", KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.fill()
        self.assertEqual(st._spending(self.root)[0], 12)
        self.assert_stopped()

    def fail_ledger_at_scale(self, fault):
        real_open = Path.open

        @contextmanager
        def broken(file):
            with file:
                def write(line):
                    if fault == "short":
                        return file.write(line[:-3])
                    return file.write(line)

                def flush():
                    raise OSError("flush")

                yield SimpleNamespace(write=write, flush=flush, fileno=file.fileno)

        def open_file(path, mode="r", *args, **kwargs):
            if (path == self.root / st.LEDGER and mode == "a"
                    and self.http.call_count == 12):
                if fault == "open":
                    raise OSError("append denied")
                return broken(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", open_file):
            with self.assertRaises(OSError):
                self.fill()
        self.assert_stopped()

    def test_failed_ledger_open(self):
        self.fail_ledger_at_scale("open")
        self.assertEqual(st._spending(self.root)[0], 11)

    def test_short_ledger_write(self):
        self.fail_ledger_at_scale("short")

    def test_failed_ledger_flush(self):
        self.fail_ledger_at_scale("flush")

    def test_failed_ledger_sync(self):
        sync = st.os.fsync
        def fail(fd):
            if self.http.call_count == 12:
                raise OSError("sync")
            sync(fd)
        with patch.object(st.os, "fsync", fail):
            with self.assertRaisesRegex(OSError, "sync"):
                self.fill()
        self.assert_stopped()

    def test_ordinary_timeout_is_charged_and_resumable(self):
        self.fault_at_scale("read", urllib3.exceptions.ReadTimeoutError(None, None, "timeout"))
        with self.assertRaisesRegex(RuntimeError, "network failure"):
            self.fill()
        self.assertFalse(self.lock.exists())
        count, cost = st._spending(self.root)
        self.assertEqual(count, 12)
        self.assertGreaterEqual(cost, st.S_LIMIT)
        with self.assertRaisesRegex(ValueError, "before transfer"):
            self.fill()
        self.assertEqual(self.http.call_count, 12)
        q, s = st._paths(self.keys[0])
        self.assertIn(q, st._load(self.root))
        self.assertNotIn(s, st._load(self.root))
        self.caps["max_gets"] += 2
        self.caps["max_bytes"] += st.S_LIMIT + st.REDIRECT_LIMIT
        resumed = self.fill()
        self.assertEqual((resumed["gets"], resumed["new_payloads"]), (6, 3))
        self.assertEqual(self.http.call_args_list[12].args[1], st.BASE + s)
        self.assertEqual(self.fill()["gets"], 0)
        self.assertEqual(self.http.call_count, 18)
        self.assertEqual(st._spending(self.root)[0], 18)
        self.assertEqual(st.verify(self.root, self.keys)["decoded_pairs"], 2)

    def test_interrupt_charged_and_either_limit_blocks_resumption(self):
        self.fault_at_scale("read", KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.fill()
        calls, charged = st._spending(self.root)
        self.assertEqual(calls, 12)
        self.assertFalse(self.lock.exists())
        last = json.loads((self.root/st.LEDGER).read_bytes().splitlines()[-1])
        self.assertEqual(last["charged"], st.S_LIMIT)
        # Missing one scale partner and a second complete pair. Budget exactly
        # the three remaining payloads and their possible redirects.
        pending = [st._paths(self.keys[0])[1], *st._paths(self.keys[1])]
        cost = sum(st._limit(k) + st.REDIRECT_LIMIT for k in pending)
        for dg, db in ((-1,0),(0,-1)):
            self.caps = dict(max_gets=calls+6+dg,max_bytes=charged+cost+db)
            with self.assertRaisesRegex(ValueError, "before transfer"):
                self.fill()
            self.assertEqual(self.http.call_count,calls)
            self.assertEqual(st._spending(self.root),(calls,charged))
        self.caps = dict(max_gets=calls+6,max_bytes=charged+cost)
        resumed = self.fill()
        self.assertEqual(resumed["cumulative_gets"],self.http.call_count)
        self.assertEqual(resumed["gets"],6)
        self.assertLessEqual(resumed["cumulative_bytes_charged"],charged+cost)

    def test_interrupted_manifest_commit_refuses_orphan(self):
        original = st._atomic
        scale = st._paths(self.keys[0])[1]
        def stop_at_scale(path, data):
            if path.name == st.MANIFEST and scale in json.loads(data)["files"]:
                raise KeyboardInterrupt()
            original(path, data)
        with patch.object(st,"_atomic",stop_at_scale):
            with self.assertRaises(KeyboardInterrupt):
                self.fill()
        self.assertEqual(st._spending(self.root)[0],12)
        self.assertTrue((self.root/scale).exists())
        with self.assertRaisesRegex(ValueError, "untracked data"):
            self.fill()
        self.assertEqual(self.http.call_count,12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
