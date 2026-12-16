"""pytest runs the quick tests. pytest --slow runs all of them, and compares more points.

Results may have no gaps (max_gap=0), not even the small ones swept_volume() allows by default.

With pytest -n (pytest-xdist), the engine's time limits are 3 times as long: tests share the cores then, and a test
that fails there should fail for the same reason as alone, not because it ran slower. Only the limit of a whole sweep is
1.8 times as long, so that it ends before pytest-timeout stops the test.
"""

import faulthandler
import os

import pytest

import awake
import fixtures
from solidsweep import deadline
from solidsweep.engine import assemble, boolean, trimmer

SLOWER_IN_PARALLEL = 3
HARD_LIMIT = 660  # s: pytest-timeout stops a test after 600 s, but its thread can't run while a call into OCCT keeps the GIL


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", help="also run the slow tests, and compare 20,000 instead of 1,000 points per result")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes long, or repeats what a quick test shows on one more body. Runs only with --slow")
    assemble.MAX_GAP = 0  # strict: every result the tests see is closed within the margin
    if config.getoption("--slow"):
        fixtures.POINTS, fixtures.ON_SURFACE = 20_000, 2000
    if os.environ.get("PYTEST_XDIST_WORKER"):  # one of the processes of pytest -n
        boolean.TIME_LIMIT *= SLOWER_IN_PARALLEL
        boolean.TIME_FOR_VOLUME *= SLOWER_IN_PARALLEL
        trimmer.TIME_LIMIT *= SLOWER_IN_PARALLEL
        # a whole sweep (300 s by default) has to stop before pytest-timeout does, or the process dies without a SweepError
        deadline.SCALE = min(SLOWER_IN_PARALLEL, 0.9 * float(config.getini("timeout")) / 300)
    else:  # the main process: it lives as long as the whole run
        awake.start()


def pytest_unconfigure(config):
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        awake.stop()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """faulthandler's watchdog is a thread outside Python: it prints the stacks and ends the process even then."""
    faulthandler.dump_traceback_later(HARD_LIMIT, exit=True)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow"):
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="slow: needs --slow"))
