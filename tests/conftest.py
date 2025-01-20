"""
conftest.py

Project: COM-NATWORK-PR-01531-DetAction

Maintainer Jorge Pose Eiroa (jpose@gradiant.org)
Created @ 20/01/25 15:51:45.506384

Copyright (c) 2025 Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT)
All Rights Reserved
"""

from pytest import mark


def pytest_addoption(parser):
    parser.addoption(
        "--run-external",
        action="store_true",
        default=False,
        help="Run tests that depend on third party sw (external)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-external"):
        # --run-external given in cli: do not skip tests depending on external dependencies
        return
    skip_slow = mark.skip(reason="need --run-external option to run")
    for item in items:
        if "external" in item.keywords:
            item.add_marker(skip_slow)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "external: mark test to run only on flag --run-external"
    )
