"""Upload the golden set to LangSmith as datasets ``taxlens-golden-all`` and ``taxlens-golden-ci``.

    uv run python -m scripts.upload_golden_to_langsmith               # both datasets
    uv run python -m scripts.upload_golden_to_langsmith --subset ci   # just one
    uv run python -m scripts.upload_golden_to_langsmith --dry-run     # counts only, no key needed
    uv run python -m scripts.upload_golden_to_langsmith --replace     # after bumping GOLDEN_VERSION

Each golden row becomes one example: ``inputs`` = ``{"question"}``, ``outputs`` = the whole row
(what the evaluators read as ``reference_outputs``), ``metadata`` = id, category, difficulty and
the golden version. The dataset's metadata stores ``golden_version``.

Idempotent: a dataset that already holds this ``GOLDEN_VERSION`` with every row is skipped. A
dataset with another version (or a half-finished upload) is left alone unless ``--replace`` is
given, which deletes and recreates it; that also deletes the experiments run against it, so
record their numbers first. Needs ``LANGSMITH_API_KEY`` (free Developer plan; uploading
examples does not count against the monthly trace limit).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from eval.run_eval import load_subset
from eval.schema import GOLDEN_VERSION, GoldenItem
from taxlens.config import settings

SUBSETS = ("all", "ci")
DESCRIPTION = "TaxLens golden set {version} ({subset}): Indian tax/legal QA with cited sources."


def dataset_name(subset: str) -> str:
    return f"taxlens-golden-{subset}"


def to_example(item: GoldenItem) -> dict[str, Any]:
    return {
        "inputs": {"question": item.question},
        "outputs": item.model_dump(mode="json"),
        "metadata": {
            "id": item.id,
            "category": item.category,
            "difficulty": item.difficulty,
            "golden_version": GOLDEN_VERSION,
        },
    }


def _is_current(dataset: Any, n: int) -> bool:
    version = (getattr(dataset, "metadata", None) or {}).get("golden_version")
    return version == GOLDEN_VERSION and getattr(dataset, "example_count", None) == n


def upload(client: Any, subset: str, items: Sequence[GoldenItem], *, replace: bool = False) -> str:
    """Create (or with ``replace``, recreate) one dataset. Returns what happened."""
    name = dataset_name(subset)
    outcome = "created"
    if client.has_dataset(dataset_name=name):
        if _is_current(client.read_dataset(dataset_name=name), len(items)):
            return "skipped"
        if not replace:
            return "stale"
        client.delete_dataset(dataset_name=name)
        outcome = "replaced"
    dataset = client.create_dataset(
        name,
        description=DESCRIPTION.format(version=GOLDEN_VERSION, subset=subset),
        metadata={"golden_version": GOLDEN_VERSION, "subset": subset, "n": len(items)},
    )
    client.create_examples(dataset_id=dataset.id, examples=[to_example(i) for i in items])
    # Tag this version so an experiment can pin it: evaluate(..., data=client.list_examples(
    #     dataset_name=name, as_of=GOLDEN_VERSION)).
    client.update_dataset_tag(dataset_id=dataset.id, as_of=datetime.now(UTC), tag=GOLDEN_VERSION)
    return outcome


def get_client() -> Any:
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    if not key:
        raise SystemExit("LANGSMITH_API_KEY is not set (add it to .env)")
    from langsmith import Client

    return Client(api_key=key)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--subset", choices=SUBSETS, action="append", help="default: all and ci")
    p.add_argument("--replace", action="store_true", help="recreate a dataset of another version")
    p.add_argument("--dry-run", action="store_true", help="print what would be uploaded")
    a = p.parse_args(argv)

    subsets = a.subset or list(SUBSETS)
    client = None if a.dry_run else get_client()
    stale = False
    for subset in subsets:
        items = load_subset(subset)
        name = dataset_name(subset)
        if client is None:
            print(f"{name}: {len(items)} examples ({GOLDEN_VERSION}), dry run")
            continue
        outcome = upload(client, subset, items, replace=a.replace)
        stale |= outcome == "stale"
        note = (
            " (another version or incomplete; rerun with --replace)" if outcome == "stale" else ""
        )
        print(f"{name}: {outcome}, {len(items)} examples ({GOLDEN_VERSION}){note}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
