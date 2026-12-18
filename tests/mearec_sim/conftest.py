"""Fixtures for the MEArec simulation tests."""

import importlib
import os

import pytest


@pytest.fixture(scope="session")
def require_module():
    """Import a generation-env module, skipping when absent unless MEAREC_GEN_ENV=1, then failing."""

    def require(name: str):
        if os.environ.get("MEAREC_GEN_ENV") == "1":
            return importlib.import_module(name)
        return pytest.importorskip(name)

    return require
