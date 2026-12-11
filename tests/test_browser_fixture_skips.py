"""The deploy's test run on the droplet rolled back #96-#100 (11 Dec 2026): the browser fixture errored when the
Playwright driver could not start, instead of skipping like a missing Chromium."""

import pytest

import test_topic_filter_browser as browser_tests


class BrokenDriver:
    def __enter__(self):
        raise Exception("Connection closed while reading from the driver")

    def __exit__(self, *exc):
        return False


def test_a_missing_playwright_driver_skips_the_browser_tests(monkeypatch):
    monkeypatch.setattr(browser_tests.playwright_api, "sync_playwright", lambda: BrokenDriver())
    gen = browser_tests.browser.__wrapped__()
    with pytest.raises(pytest.skip.Exception, match="playwright driver unavailable"):
        next(gen)
