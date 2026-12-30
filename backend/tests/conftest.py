import dataclasses

import pytest

from understory.config import load_settings
from understory.service import Service


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    s = load_settings()
    return dataclasses.replace(s, db_path=str(tmp_path / "t.sqlite3"), mode="fixture", api_key=None)


@pytest.fixture()
def service(settings):
    svc = Service(settings)
    svc.seed_demo()
    return svc


@pytest.fixture(scope="session")
def seeded(tmp_path_factory):
    s = dataclasses.replace(load_settings(), db_path=str(tmp_path_factory.mktemp("db") / "s.sqlite3"),
                            mode="fixture", api_key=None)
    svc = Service(s)
    svc.seed_demo()
    return svc
