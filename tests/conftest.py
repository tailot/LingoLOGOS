"""Shared pytest setup for the test suite of this repository.

The workbench shell tests build real windows and drive real worker threads, so a handful
of them take seconds while the rest of the suite takes milliseconds. The ``slow`` marker
below lets those tests be listed on their own, with ``pytest -m slow``, without changing
what a plain ``pytest`` run collects: the default run still executes every test, and this
file registers the marker so the run does not warn about an unknown one.
"""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers this suite uses, so selecting them is not a warning."""
    config.addinivalue_line(
        "markers",
        "slow: takes more than a second, usually because it waits for a worker thread",
    )
