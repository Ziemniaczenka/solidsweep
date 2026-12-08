"""One time limit for a whole sweep.

Booleans and checks run in a helper process with limits of their own (engine/boolean.py): they get at most the time that
is left. Everything else runs in our own process, where only Python can stop it, so the long loops call check():
tracing curves, cutting faces where they touch, the point test, and building the boundary on curved paths.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

SCALE = 1.0  # tests under pytest -n make every limit this many times as long, see tests/conftest.py

_end: float | None = None  # perf_counter() at which the time is up
_seconds: float | None = None  # the limit as it was asked for


class TimeUp(Exception):
    """The time limit of the sweep is up. Not a SweepError: no other way of building the solid may be tried."""

    def __init__(self, seconds: float):
        super().__init__(f"stopped after {seconds:g} s")
        self.seconds = seconds
        self.rejected: list[str] = []  # what was wrong with the solids found before, see first_correct()

    def advice(self, stage: str = "") -> str:
        during = f", while {stage}" if stage else ""
        rejected = "".join(f"\n  {r}" for r in self.rejected)
        return (
            f"the sweep was stopped after {self.seconds:g} s{during}. To give it more time, pass a larger time_limit "
            "(seconds), or time_limit=None for no limit" + (f". Rejected before that:{rejected}" if rejected else "")
        )


@contextmanager
def limited(seconds: float | None) -> Iterator[None]:
    """Within this, check() raises TimeUp after `seconds`. None: no limit. Inside another limit, the earlier end counts."""
    global _end, _seconds
    outer = _end, _seconds
    if seconds is not None:
        if not seconds > 0:
            raise ValueError("time_limit must be larger than 0, or None")
        end = perf_counter() + seconds * SCALE
        if _end is None or end < _end:
            _end, _seconds = end, seconds
    try:
        yield
    finally:
        _end, _seconds = outer


def check() -> None:
    """Raise TimeUp if the time is up."""
    if _end is not None and perf_counter() > _end:
        raise TimeUp(_seconds)


def left(limit: float) -> float:
    """At most `limit` seconds, and no more than the sweep has left. Raises TimeUp if nothing is left."""
    check()
    return limit if _end is None else min(limit, _end - perf_counter())
