"""Keep Windows awake while one of our runs executes, without changing any power setting.

Idle timeouts put the laptop into Modern Standby in the middle of runs, which froze them. ES_SYSTEM_REQUIRED resets
the idle timer for as long as the request lasts, the way a video player does. Closing the lid or pressing the power
button still puts the machine to sleep. Windows drops the request when the thread that made it ends, so a crashed run
can't keep the machine awake. Elsewhere than on Windows, both functions do nothing.

pytest calls them in tests/conftest.py. A long script starts with:

    sys.path.insert(0, "<repo>/tests")
    import awake
    awake.start()
"""

import ctypes
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set(flags: int) -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(flags))


def start() -> None:
    """Keep the machine awake until stop(), or until this thread ends. Call both from the same thread."""
    _set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def stop() -> None:
    _set(ES_CONTINUOUS)
