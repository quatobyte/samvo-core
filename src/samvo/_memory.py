"""Пиковый резидентный объём дочернего процесса в байтах, включая интерпретатор."""

import sys
from multiprocessing.process import BaseProcess
from pathlib import Path

if sys.platform == "win32":
    import ctypes as ct
    from ctypes import wintypes

    class _Counters(ct.Structure):
        # PROCESS_MEMORY_COUNTERS: два DWORD и восемь SIZE_T.
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ct.c_size_t),
            ("remaining", ct.c_size_t * 7),
        ]

    _query = ct.WinDLL("kernel32", use_last_error=True).K32GetProcessMemoryInfo
    _query.argtypes = (wintypes.HANDLE, ct.POINTER(_Counters), wintypes.DWORD)
    _query.restype = wintypes.BOOL

    def peak_bytes(process: BaseProcess) -> int:
        counters = _Counters()
        counters.cb = ct.sizeof(counters)
        if not _query(process.sentinel, ct.byref(counters), counters.cb):
            raise ct.WinError(ct.get_last_error())
        return counters.PeakWorkingSetSize

else:

    def peak_bytes(process: BaseProcess) -> int:
        with Path(f"/proc/{process.pid}/status").open("rb") as status:
            for line in status:
                if line.startswith(b"VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise OSError("Нет VmHWM для контроля памяти процесса")
