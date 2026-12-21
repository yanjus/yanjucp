"""pytest configuration for the yanju Python bindings (spec: Feature 11)."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-running test (seconds); deselect with -m 'not slow'"
    )
