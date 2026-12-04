"""pytest runs the quick tests. pytest --slow runs all of them, and compares more points."""

import fixtures
import pytest


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", help="also run the slow tests, and compare 20,000 instead of 1,000 points per result")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes long, or repeats what a quick test shows on one more body. Runs only with --slow")
    if config.getoption("--slow"):
        fixtures.POINTS, fixtures.ON_SURFACE = 20_000, 2000


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow"):
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="slow: needs --slow"))
