"""Startup warm-up and the lock that keeps concurrent callers from loading a model twice."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from taxlens import main, warmup
from taxlens.once import load_once


def test_load_once_runs_the_loader_once_for_concurrent_callers() -> None:
    calls: list[int] = []

    @load_once
    def model() -> object:
        calls.append(1)
        time.sleep(0.05)  # long enough for the other threads to arrive
        return object()

    got: list[object] = []
    threads = [threading.Thread(target=lambda: got.append(model())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(got) == 8 and len(set(map(id, got))) == 1


def test_load_once_retries_after_a_failure() -> None:
    results = iter([RuntimeError("disk"), "model"])

    @load_once
    def model() -> str:
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return str(result)

    with pytest.raises(RuntimeError):
        model()
    assert model() == "model"


def test_a_failing_step_does_not_stop_the_others(caplog: pytest.LogCaptureFixture) -> None:
    done: list[str] = []

    def broken() -> None:
        raise RuntimeError("no such model")

    warmup.warm_up({"a": broken, "b": lambda: done.append("b")})
    assert done == ["b"] and "a failed: RuntimeError" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_the_api_warms_up_in_the_background_when_told_to(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    started, release = threading.Event(), threading.Event()

    def slow() -> None:
        started.set()
        release.wait(5)

    monkeypatch.setattr(main.settings, "warm_up", enabled)
    monkeypatch.setattr(warmup.warm_up, "__defaults__", ({"slow": slow},))
    with TestClient(main.create_app()) as client:
        assert started.wait(5 if enabled else 0.1) is enabled
        assert client.get("/health").status_code == 200  # still loading: not blocked
        release.set()


@pytest.mark.slow
def test_every_step_works(caplog: pytest.LogCaptureFixture) -> None:
    steps = {k: v for k, v in warmup.STEPS.items() if k != "LLM clients"}  # needs an API key
    with caplog.at_level("INFO"):
        warmup.warm_up(steps)
    assert "failed" not in caplog.text
    assert all(f"warm-up: {name} in" in caplog.text for name in steps)
