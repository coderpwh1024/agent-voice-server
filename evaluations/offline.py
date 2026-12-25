"""Block socket connections while running the curated contract suite."""

import os
import socket
from typing import NoReturn

import pytest

_PATCHES = pytest.StashKey[pytest.MonkeyPatch]()


def _block_network(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("Network access is disabled in Agent contract evaluations")


def pytest_configure(config: pytest.Config) -> None:
    patches = pytest.MonkeyPatch()
    for target in ("connect", "connect_ex"):
        patches.setattr(socket.socket, target, _block_network)
    patches.setattr(socket, "getaddrinfo", _block_network)
    patches.setenv("LANGFUSE_TRACING", "false")
    patches.setenv("LANGFUSE_TRACING_ENABLED", "false")
    for name in os.environ:
        if name.startswith("LANG") and name.endswith(("_TRACING", "_TRACING_V2")):
            patches.setenv(name, "false")
    patches.setenv("OTEL_SDK_DISABLED", "true")
    config.stash[_PATCHES] = patches


def pytest_unconfigure(config: pytest.Config) -> None:
    if _PATCHES in config.stash:
        config.stash[_PATCHES].undo()
