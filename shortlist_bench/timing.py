"""Wall time, process CPU and process RSS for a synchronous CPU call.

No third-party dependencies. Memory probes are outside the timed interval.
The peak is the process lifetime high-water mark, including earlier work.
Use a fresh process per method to compare peaks. A zero peak change need
not mean that a call allocated no memory.
"""

from __future__ import annotations

import sys
import time


if sys.platform == "win32":
    import ctypes as ct
    from ctypes import wintypes as wt

    class _Counters(ct.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ct.c_size_t),
            ("WorkingSetSize", ct.c_size_t),
            ("QuotaPeakPagedPoolUsage", ct.c_size_t),
            ("QuotaPagedPoolUsage", ct.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ct.c_size_t),
            ("QuotaNonPagedPoolUsage", ct.c_size_t),
            ("PagefileUsage", ct.c_size_t),
            ("PeakPagefileUsage", ct.c_size_t),
        ]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _kernel.GetCurrentProcess.argtypes = []
    _kernel.GetCurrentProcess.restype = wt.HANDLE
    _process = _kernel.GetCurrentProcess()
    _info = _kernel.K32GetProcessMemoryInfo
    _info.argtypes = [wt.HANDLE, ct.POINTER(_Counters), wt.DWORD]
    _info.restype = wt.BOOL

    def memory():
        """Current and peak working set, in bytes."""
        counts = _Counters()
        counts.cb = ct.sizeof(counts)
        if not _info(_process, ct.byref(counts), counts.cb):
            raise ct.WinError(ct.get_last_error())
        return counts.WorkingSetSize, counts.PeakWorkingSetSize

elif sys.platform.startswith("linux"):
    import os
    import resource

    _page = os.sysconf("SC_PAGE_SIZE")

    def memory():
        """Approximate current RSS and process lifetime peak, in bytes."""
        try:
            with open("/proc/self/statm", "rb") as f:
                rss = int(f.read(1024).split()[1]) * _page
        except OSError:
            rss = None
        return rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

else:

    def memory():
        """Leave unsupported measurements unavailable."""
        return None, None


def measure(function, /, *args, **kwargs):
    """Return (function result, JSON-ready timing dictionary).

    The caller owns warmup, repetition, validation, thread limits and reporting.
    Exceptions from the wrapped operation propagate unchanged. The result is
    still live during the second memory probe.
    """
    before, high = memory()
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    result = function(*args, **kwargs)
    wall_ns = time.perf_counter_ns() - start
    cpu_ns = time.process_time_ns() - cpu
    after, peak = memory()
    return result, dict(
        wall_ns=wall_ns,
        cpu_ns=cpu_ns,
        rss_before_bytes=before,
        rss_after_bytes=after,
        peak_before_bytes=high,
        peak_rss_bytes=peak,
        peak_growth_bytes=peak - high if peak is not None else None,
    )
