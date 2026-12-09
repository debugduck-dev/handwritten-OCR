"""Shared pytest setup.

Fast tests need only the code and the checkpoints committed in ``checkpoints/``. Tests marked
``slow`` also need the MNIST and HASYv2 datasets under ``data/`` (MNIST is downloaded by
``python -m ml.dataset``; HASYv2 is a manual download, see the README's Retraining section).
They are skipped automatically when those are missing, e.g. in CI.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent.parent
DATA_AVAILABLE = (ROOT / "data" / "mnist").is_dir() and (ROOT / "data" / "hasyv2").is_dir()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if DATA_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="needs data/mnist and data/hasyv2 (see Retraining in the README)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    """FastAPI test client with default (local studio) settings and a fresh rate limiter.

    Any INKMATH_* variables in the developer's environment are ignored, so results don't depend
    on how the shell running the tests is configured.
    """
    from fastapi.testclient import TestClient

    from app import security
    from app.server import app

    saved = security.Settings(**vars(security.settings))
    for name in list(os.environ):
        if name.startswith("INKMATH_"):
            monkeypatch.delenv(name)
    for key, value in vars(security.Settings.from_env()).items():
        setattr(security.settings, key, value)
    security.rate_limiter.reset()
    with TestClient(app) as c:
        yield c
    for key, value in vars(saved).items():
        setattr(security.settings, key, value)
    security.rate_limiter.reset()
