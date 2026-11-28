"""scripts/upload_golden_to_langsmith.py against a fake LangSmith client: no network."""

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from eval.run_eval import load_subset
from eval.schema import GOLDEN_VERSION
from scripts import upload_golden_to_langsmith as up


class FakeClient:
    def __init__(self) -> None:
        self.datasets: dict[str, SimpleNamespace] = {}
        self.examples: dict[str, list[dict[str, Any]]] = {}
        self.tags: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def has_dataset(self, *, dataset_name: str) -> bool:
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name: str) -> SimpleNamespace:
        ds = self.datasets[dataset_name]
        ds.example_count = len(self.examples[ds.id])
        return ds

    def delete_dataset(self, *, dataset_name: str) -> None:
        self.deleted.append(dataset_name)
        del self.examples[self.datasets.pop(dataset_name).id]

    def create_dataset(self, name: str, **kwargs: Any) -> SimpleNamespace:
        ds = SimpleNamespace(id=f"id-{name}-{len(self.deleted)}", name=name, **kwargs)
        self.datasets[name] = ds
        self.examples[ds.id] = []
        return ds

    def create_examples(self, *, dataset_id: str, examples: list[dict[str, Any]]) -> None:
        self.examples[dataset_id].extend(examples)

    def update_dataset_tag(self, *, dataset_id: str, as_of: datetime, tag: str) -> None:
        self.tags.append((dataset_id, tag))


@pytest.fixture(scope="module")
def ci_items() -> list[Any]:
    return load_subset("ci")


def test_example_carries_the_whole_row_as_reference(ci_items: list[Any]) -> None:
    ex = up.to_example(ci_items[0])
    assert ex["inputs"] == {"question": ci_items[0].question}
    assert ex["outputs"]["id"] == ci_items[0].id and "answerable" in ex["outputs"]
    assert ex["metadata"]["golden_version"] == GOLDEN_VERSION


def test_first_upload_creates_and_tags(ci_items: list[Any]) -> None:
    client = FakeClient()
    assert up.upload(client, "ci", ci_items) == "created"
    ds = client.datasets["taxlens-golden-ci"]
    assert ds.metadata["golden_version"] == GOLDEN_VERSION
    assert len(client.examples[ds.id]) == len(ci_items) == 41
    assert client.tags == [(ds.id, GOLDEN_VERSION)]


def test_second_upload_is_skipped(ci_items: list[Any]) -> None:
    client = FakeClient()
    up.upload(client, "ci", ci_items)
    assert up.upload(client, "ci", ci_items) == "skipped"
    assert len(client.datasets) == 1 and not client.deleted


@pytest.mark.parametrize("break_it", ["version", "incomplete"])
def test_stale_dataset_needs_replace(ci_items: list[Any], break_it: str) -> None:
    client = FakeClient()
    up.upload(client, "ci", ci_items)
    ds = client.datasets["taxlens-golden-ci"]
    if break_it == "version":
        ds.metadata["golden_version"] = "v0"
    else:
        client.examples[ds.id].pop()
    assert up.upload(client, "ci", ci_items) == "stale"
    assert not client.deleted  # nothing destroyed without --replace
    assert up.upload(client, "ci", ci_items, replace=True) == "replaced"
    assert client.deleted == ["taxlens-golden-ci"]
    new = client.datasets["taxlens-golden-ci"]
    assert new.metadata["golden_version"] == GOLDEN_VERSION
    assert len(client.examples[new.id]) == len(ci_items)


def test_main_exits_1_when_a_dataset_is_stale(
    ci_items: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    up.upload(client, "ci", ci_items)
    client.datasets["taxlens-golden-ci"].metadata["golden_version"] = "v0"
    monkeypatch.setattr(up, "get_client", lambda: client)
    assert up.main(["--subset", "ci"]) == 1
    assert up.main(["--subset", "ci", "--replace"]) == 0
    assert up.main([]) == 0  # ci skipped, all created
    assert len(client.examples[client.datasets["taxlens-golden-all"].id]) == 100


def test_dry_run_needs_no_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert up.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "taxlens-golden-all: 100 examples" in out and "taxlens-golden-ci: 41 examples" in out
