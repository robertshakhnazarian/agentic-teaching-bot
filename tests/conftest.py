import pytest

from tests.fakes import FAKE_RESULTS
from tools import web_search


@pytest.fixture
def fake_search(monkeypatch):
    monkeypatch.setattr(web_search, "search", lambda q, n=5, errors=None: list(FAKE_RESULTS))
    monkeypatch.setattr(web_search, "is_reachable", lambda url: True)
    monkeypatch.setattr(web_search, "_arxiv", lambda q, n: [])
