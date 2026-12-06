"""pytest runs the quick tests. pytest --slow runs all of them, and compares more points.

Results may have no gaps (max_gap=0), not even the small ones swept_volume() allows by default.

With pytest -n (pytest-xdist), the engine's time limits are 3 times as long: tests share the cores then, and a test
that fails there should fail for the same reason as alone, not because it ran slower.
"""

import os

import fixtures
import pytest
from solidsweep.engine import assemble, boolean, trimmer

SLOWER_IN_PARALLEL = 3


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


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow"):
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="slow: needs --slow"))
