"""Bounded, anonymous fetch and offline reader for one SharpMeow DINOVOL release.

See research/store.md for axes, data attribution, costs and integrity policy.
Only 'fetch' uses the network. Locations and metadata digests are fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import os
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import zstandard as zstd

BASE = ("https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/resolve/"
        "PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr/")
META = {
    ".zattrs": (3729, "392aeda7b1cd21a9ad67311fb1d871efa5f81feba3e4e808e84671e14f1e177a"),
    ".zgroup": (18, "6aee85109b7809df90ffc6ac6675996b8d1f4bfae89a422149374cc5362838ec"),
    "tokens_unit/.zarray": (274, "2e1989a5915c5588438cfd89a5d68cf00c777d86816edb1b19cf93467d254778"),
    "tokens_unit_scale/.zarray": (260, "ca87bce3339284cf7ceb765086aba60c303026ac9a0b54eaf8dad6c596967d8a"),
}
CHUNK = (24, 12, 12)
VOLUME = (19400, 7703, 7703)
SHAPE = tuple((n + 7) // 8 for n in VOLUME)  # physical extent, excluding padded z
GRID = tuple((n + c - 1) // c for n, c in zip(SHAPE, CHUNK))
CHANNELS = 480
PAIR_BYTES = math.prod(CHUNK) * (CHANNELS + 2)
Q_LIMIT, S_LIMIT, REDIRECT_LIMIT = 1_671_168, 8192, 8192
MAX_BYTES = 512 * 2**20 - 1
MAX_GETS = 1300
MAX_PAIRS = 316
STORE_ACCOUNTING_VERSION = 2
LEDGER = ".requests.jsonl"
MANIFEST = ".store.json"


def _key(key):
    key = tuple(key)
    if any(isinstance(i, (bool, np.bool_)) for i in key):
        raise ValueError("boolean chunk key")
    k = tuple(operator.index(i) for i in key)
    if len(k) != 3 or not all(0 <= i < n for i, n in zip(k, GRID)):
        raise ValueError("invalid z,y,x chunk key")
    return k


def _keys(keys):
    return sorted({_key(k) for k in keys})


def _rows(zyx):
    a = np.asarray(zyx)
    if a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind not in "iu":
        raise ValueError("expected integer grid addresses [N,3] in ZYX order")
    if a.size and (a.min() < 0 or np.any(a.max(axis=0) >= SHAPE)):
        raise IndexError("grid address outside physical token volume")
    return a.astype(np.int32, copy=False)


def chunk_keys(zyx):
    """Return lexicographic, de-duplicated chunk triples for token indices."""
    out = set()
    for i in range(0, len(zyx), 65536):
        a = _rows(zyx[i:i + 65536])
        flat = np.ravel_multi_index((a // CHUNK).T, GRID)
        out.update(np.unique(flat).tolist())
    return [tuple(map(int, np.unravel_index(k, GRID))) for k in sorted(out)]


def _paths(key):
    z, y, x = key
    return f"tokens_unit/{z}/{y}/{x}/0", f"tokens_unit_scale/{z}/{y}/{x}"


def _limit(name):
    if name in META:
        return META[name][0]
    return Q_LIMIT if name.startswith("tokens_unit/") else S_LIMIT


def plan(keys):
    """No I/O. Cold bounds include all four metadata objects and redirects."""
    n = len(_keys(keys))
    if not n:
        return dict(pairs=0, payloads=0, max_gets=0, max_bytes=0, decoded_bytes=0)
    payloads = len(META) + 2 * n
    size = sum(v[0] for v in META.values()) + n * (Q_LIMIT + S_LIMIT)
    return dict(pairs=n, payloads=payloads, max_gets=2 * payloads,
                max_bytes=size + REDIRECT_LIMIT * payloads, decoded_bytes=n * PAIR_BYTES)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path, limit):
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"oversize local file {path.name}")
    return data


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _check(name, data, record):
    if (len(data), _sha(data)) != (record["bytes"], record["sha256"]):
        raise ValueError(f"integrity check failed: {name}")
    if name in META and (len(data), record["sha256"]) != META[name]:
        raise ValueError(f"metadata drift: {name}")


def _local(root, files, name):
    if name not in files:
        raise FileNotFoundError(f"not recorded in snapshot: {name}")
    data = _read(root / name, _limit(name))
    _check(name, data, files[name])
    return data


def _decode(name, data):
    shape, dtype = ((CHUNK + (CHANNELS,), "i1") if name.startswith("tokens_unit/")
                    else (CHUNK, "<f2"))
    size = math.prod(shape) * np.dtype(dtype).itemsize
    frame = zstd.get_frame_parameters(data)
    if frame.content_size not in (size, zstd.CONTENTSIZE_UNKNOWN) or frame.window_size > 2**22:
        raise ValueError(f"unexpected zstd frame: {name}")
    raw = zstd.ZstdDecompressor().decompress(data, max_output_size=size, allow_extra_data=False)
    if len(raw) != size:
        raise ValueError(f"wrong decoded length: {name}")
    a = np.frombuffer(raw, dtype=dtype).reshape(shape)
    if dtype == "<f2" and (not np.isfinite(a).all() or a.min() < 0):
        raise ValueError(f"invalid scale: {name}")
    if dtype == "i1" and a.min() == -128:
        raise ValueError(f"invalid quantizer range: {name}")
    return a


def _load(root, new=False):
    path = root / MANIFEST
    if new and not path.exists():
        return {}
    snap = json.loads(_read(path, 2**20))
    if snap.get("source") != BASE:
        raise ValueError("wrong snapshot source")
    return snap["files"]


def _spending(root):
    path = root / LEDGER
    count = total = 0
    if path.exists():
        for line in _read(path, 2**20).splitlines():
            item = json.loads(line)
            if item["get"] != count + 1 or item["charged"] < 0:
                raise ValueError("inconsistent ledger")
            count += 1
            total += item["charged"]
    return count, total


class _Network:
    """Single connection pool with explicit redirects and conservative billing."""
    def __init__(self, root, used, max_gets, max_bytes):
        import requests
        import urllib3
        self.pool = urllib3.PoolManager(cert_reqs="CERT_REQUIRED", ca_certs=requests.certs.where())
        self.timeout = urllib3.Timeout(connect=10.0, read=30.0)
        self.root = root
        self.n, self.total = used
        self.max_gets, self.max_bytes = max_gets, max_bytes
        self.after = 0.0
        self.accounting_pending = False

    def get(self, name, url, hop):
        from urllib3.exceptions import HTTPError
        host = urlsplit(url)
        if (host.scheme != "https" or host.port not in (None, 443) or host.username is not None
                or not (host.hostname == "huggingface.co" or
                        (host.hostname or "").endswith(".cdn.hf.co"))):
            raise ValueError("unapproved CDN redirect")
        limit = _limit(name)
        reserve = limit if hop else max(limit, REDIRECT_LIMIT)
        if self.n + 1 > self.max_gets or self.total + reserve > self.max_bytes:
            raise ValueError("request budget exceeded")
        time.sleep(max(0.0, self.after - time.monotonic()))
        self.n += 1
        start = time.monotonic()
        self.after = start + 0.13
        obj = dict(get=self.n, name=name, hop=hop, host=host.hostname, charged=reserve,
                   utc=datetime.now(timezone.utc).isoformat(), status=None, bytes=None)
        response = None
        # From here until the ledger and cleanup both succeed, retain the
        # writer marker on any exit whose spend could require reconciliation.
        self.accounting_pending = True
        try:
            try:
                response = self.pool.request("GET", url, redirect=False, retries=False,
                                             timeout=self.timeout, preload_content=False,
                                             headers={"Accept-Encoding": "identity",
                                                      "User-Agent": "PHerc841-surface-pilot/1"})
                status = obj["status"] = response.status
                headers = response.headers
                if status not in (200, 302, 307) or (hop and status != 200):
                    raise ValueError(f"unexpected HTTP {status}: {name}")
                if "Transfer-Encoding" in headers or headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("unexpected HTTP encoding")
                length = int(headers.get("Content-Length", "-1"))
                if not 0 < length <= (limit if status == 200 else REDIRECT_LIMIT):
                    raise ValueError(f"unexpected Content-Length {length}: {name}")
                data = response.read(length, decode_content=False)
                if len(data) != length:
                    raise ValueError(f"truncated response: {name}")
                obj.update(bytes=length, charged=length, sha256=_sha(data))
                return status, headers, data
            except (HTTPError, OSError):
                raise RuntimeError(f"network failure: {name}") from None
        finally:
            try:
                if response is not None:
                    response.close()
                    response.release_conn()
            finally:
                # Attempt to bill even when closing the response failed.
                obj["ms"] = round(1000 * (time.monotonic() - start), 2)
                self.total += obj["charged"]
                line = json.dumps(obj, separators=(",", ":")) + "\n"
                with (self.root / LEDGER).open("a", encoding="utf-8") as f:
                    if f.write(line) != len(line):
                        raise OSError("incomplete request ledger write")
                    f.flush()
                    os.fsync(f.fileno())
            self.accounting_pending = False

    def read(self, name):
        status, headers, data = self.get(name, BASE + name, 0)
        if status != 200:
            size = int(headers["X-Linked-Size"])
            xet = headers["X-Xet-Hash"]
            if not 0 < size <= _limit(name) or len(xet) != 64:
                raise ValueError(f"linked metadata mismatch: {name}")
            _, headers, data = self.get(name, headers["Location"], 1)
            if len(data) != size or headers.get("ETag", "").strip('"') != xet:
                raise ValueError(f"linked payload mismatch: {name}")
        record = dict(bytes=len(data), sha256=_sha(data))
        _check(name, data, record)
        if name not in META:
            _decode(name, data)
        return data, record


def fetch(root, keys, *, max_gets, max_bytes):
    """Plan remaining cold bounds, then fetch with cumulative root limits."""
    root = Path(root)
    keys = _keys(keys)
    if not keys:
        return dict(pairs=0, new_payloads=0, gets=0, bytes_charged=0)
    if len(keys) > MAX_PAIRS:
        raise ValueError("too many pairs for pilot")
    if not (0 < max_gets <= MAX_GETS and 0 < max_bytes <= MAX_BYTES):
        raise ValueError(f"caps must be positive and at most {MAX_GETS} GETs, {MAX_BYTES} bytes")
    names = list(META) + [p for key in keys for p in _paths(key)]
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".inflight"
    # An interrupted transfer leaves this marker. Do not silently reset spend.
    with lock.open("x", encoding="utf-8") as f:
        f.write("Single writer. Check for unbilled interrupted GET before resuming.")
    net = None
    try:
        files = _load(root, new=True)
        used = _spending(root)
        if files and not used[0]:
            raise ValueError("snapshot exists without request ledger")
        todo = []
        for name in names:
            if name in files:
                _local(root, files, name)
            elif (root / name).exists():
                raise ValueError(f"untracked data: {name}")
            else:
                todo.append(name)
        worst = sum(_limit(name) + REDIRECT_LIMIT for name in todo)
        if used[0] + 2 * len(todo) > max_gets or used[1] + worst > max_bytes:
            raise ValueError(f"before transfer need caps >= {used[0]+2*len(todo)} GETs "
                             f"and {used[1]+worst} charged bytes")
        net = _Network(root, used, max_gets, max_bytes)
        try:
            for name in todo:
                data, record = net.read(name)
                _atomic(root / name, data)
                files[name] = record
                _atomic(root / MANIFEST, json.dumps(
                    {"source": BASE, "files": files}, indent=1, sort_keys=True).encode())
        finally:
            net.pool.clear()
        return dict(pairs=len(keys), new_payloads=len(todo), gets=net.n - used[0],
                    bytes_charged=net.total - used[1], cumulative_gets=net.n,
                    cumulative_bytes_charged=net.total)
    finally:
        if net is None or not net.accounting_pending:
            lock.unlink()


class LocalStore:
    """Strict offline cache with bounded decoded LRU. No implicit fill on failure."""
    def __init__(self, root, cache_chunks=0, max_rows=262144):
        self.root = Path(root)
        self.files = _load(self.root)
        for name in META:
            _local(self.root, self.files, name)
        self.cache_chunks = operator.index(cache_chunks)
        self.max_rows = operator.index(max_rows)
        if not 0 <= self.cache_chunks <= MAX_PAIRS or not 0 < self.max_rows <= 1048576:
            raise ValueError("invalid memory bounds")
        self._cache = OrderedDict()
        self.stats = dict(requests=0, hits=0, decoded_pairs=0, compressed_bytes=0,
                          decoded_bytes=0, rows=0)

    def read_chunk(self, key):
        key = _key(key)
        self.stats["requests"] += 1
        if key in self._cache:
            self.stats["hits"] += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        if self.cache_chunks and len(self._cache) >= self.cache_chunks:
            self._cache.popitem(last=False)
        parts = []
        for path in _paths(key):
            data = _local(self.root, self.files, path)
            self.stats["compressed_bytes"] += len(data)
            parts.append(_decode(path, data))
        q, s = parts
        if np.any(q.any(axis=-1) != (s > 0)):
            raise ValueError(f"inconsistent zero scale mask in chunk {key}")
        self.stats["decoded_pairs"] += 1
        self.stats["decoded_bytes"] += PAIR_BYTES
        if self.cache_chunks:
            self._cache[key] = (q, s)
        return q, s

    def gather(self, zyx):
        """Gather at most max_rows token vectors. Duplicates and order are preserved."""
        if len(zyx) > self.max_rows:
            raise MemoryError("gather exceeds max_rows; tile requests or gather unique vertices")
        a = _rows(zyx)
        q = np.empty((len(a), CHANNELS), dtype=np.int8)
        s = np.empty(len(a), dtype="<f2")
        if len(a):
            flat = np.ravel_multi_index((a // CHUNK).T, GRID)
            order = flat.argsort(kind="stable")
            cuts = np.flatnonzero(np.diff(flat[order])) + 1
            for ids in np.split(order, cuts):
                key = np.unravel_index(flat[ids[0]], GRID)
                q0, s0 = self.read_chunk(key)
                pos = tuple((a[ids] % CHUNK).T)
                q[ids] = q0[pos]
                s[ids] = s0[pos]
            self.stats["rows"] += len(a)
        return q, s


def verify(root, keys):
    store = LocalStore(root)
    for key in _keys(keys):
        store.read_chunk(key)
    return store.stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "fetch", "verify"])
    p.add_argument("--keys", type=Path, required=True, help="JSON array of [z,y,x] chunk triples")
    p.add_argument("--root", type=Path, default=Path("cache"))
    p.add_argument("--max-gets", type=int)
    p.add_argument("--max-bytes", type=int)
    args = p.parse_args()
    keys = _keys(json.loads(_read(args.keys, 2**20)))
    if args.action == "fetch":
        if args.max_gets is None or args.max_bytes is None:
            p.error("fetch requires --max-gets and --max-bytes")
        out = fetch(args.root, keys, max_gets=args.max_gets, max_bytes=args.max_bytes)
    elif args.action == "verify":
        out = verify(args.root, keys)
    else:
        out = plan(keys)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
