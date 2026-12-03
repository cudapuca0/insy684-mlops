import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulator"))
from simulate import wait_for_api  # noqa: E402


class FakeResponse:
    def __init__(self, ok):
        self.ok = ok


def test_returns_true_once_api_is_healthy(monkeypatch):
    answers = iter([requests.ConnectionError(), FakeResponse(False), FakeResponse(True)])

    def fake_get(url, timeout):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(requests, "get", fake_get)
    assert wait_for_api("http://api:8000", timeout=5, interval=0)


def test_gives_up_when_api_never_answers(monkeypatch):
    def always_down(url, timeout):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "get", always_down)
    assert not wait_for_api("http://api:8000", timeout=0.05, interval=0.01)
