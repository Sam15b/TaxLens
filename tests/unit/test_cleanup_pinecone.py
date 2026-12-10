"""scripts/cleanup_pinecone.py against a fake index: no network."""

from types import SimpleNamespace
from typing import Any

import pytest

from scripts import cleanup_pinecone
from scripts.cleanup_pinecone import CleanupError, check_prefix, cleanup


class FakeIndex:
    def __init__(self, namespaces: dict[str, int], fail: set[str] | None = None) -> None:
        self.namespaces = dict(namespaces)
        self.fail = fail or set()
        self.deletes: list[dict[str, Any]] = []

    def describe_index_stats(self) -> SimpleNamespace:
        return SimpleNamespace(
            namespaces={n: SimpleNamespace(vector_count=c) for n, c in self.namespaces.items()}
        )

    def delete(self, **kwargs: Any) -> None:
        self.deletes.append(kwargs)
        if kwargs["namespace"] in self.fail:
            raise RuntimeError("Namespace not found")
        self.namespaces.pop(kwargs["namespace"])


NAMESPACES = {
    "public": 1600,
    "ws-abc": 12,
    "ci-111-public": 1600,
    "ci-111-ws-abc": 3,
    "ci-222-public": 1600,
    "test-1a2b3c4d-public": 5,
}


def test_deletes_only_the_namespaces_with_the_prefix() -> None:
    index = FakeIndex(NAMESPACES)
    deleted, failed = cleanup(index, "ci-111-")
    assert (deleted, failed) == (["ci-111-public", "ci-111-ws-abc"], [])
    assert all(d["delete_all"] is True for d in index.deletes)
    assert set(index.namespaces) == {"public", "ws-abc", "ci-222-public", "test-1a2b3c4d-public"}


def test_dry_run_lists_and_deletes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    index = FakeIndex(NAMESPACES)
    assert cleanup(index, "test-", dry_run=True) == ([], [])
    assert index.deletes == []
    assert "would delete test-1a2b3c4d-public (5 vectors)" in capsys.readouterr().out


def test_nothing_to_delete_is_not_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cleanup(FakeIndex(NAMESPACES), "ci-999-") == ([], [])
    assert "no namespaces" in capsys.readouterr().out


def test_one_failed_delete_does_not_stop_the_rest() -> None:
    index = FakeIndex(NAMESPACES, fail={"ci-111-public"})
    deleted, failed = cleanup(index, "ci-")
    assert failed == ["ci-111-public"]
    assert deleted == ["ci-111-ws-abc", "ci-222-public"]


@pytest.mark.parametrize(
    "prefix", ["", "   ", " ci-", "p", "pub", "public", "public-x", "w", "ws-", "ws-abc"]
)
def test_refuses_prefixes_that_could_match_real_namespaces(prefix: str) -> None:
    with pytest.raises(CleanupError):
        check_prefix(prefix)


@pytest.mark.parametrize("prefix", ["ci-", "ci-123-", "test-", "nightly-9-", "baseline-1-"])
def test_accepts_run_prefixes(prefix: str) -> None:
    assert check_prefix(prefix) == prefix


def test_main_refuses_an_empty_prefix_before_touching_pinecone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cleanup_pinecone.settings, "pinecone_api_key", None)
    assert cleanup_pinecone.main(["--prefix", ""]) == 2
    assert "empty" in capsys.readouterr().err


def test_main_needs_an_api_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cleanup_pinecone.settings, "pinecone_api_key", None)
    assert cleanup_pinecone.main(["--prefix", "ci-1-"]) == 2
    assert "PINECONE_API_KEY" in capsys.readouterr().err
