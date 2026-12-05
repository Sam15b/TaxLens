"""scripts/create_user.py against a throwaway SQLite repository."""

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import create_user
from taxlens.security.auth import decode_token, verify_password
from taxlens.storage.models import PUBLIC_WORKSPACE_ID
from taxlens.storage.sqlite_repo import SqliteRepository

PASSWORD = "a long enough password"


def no_prompt() -> str:
    raise AssertionError("the password should not be asked for")


def run(repo: SqliteRepository, *argv: str, password: str = PASSWORD) -> int:
    return create_user.main(list(argv), repo=repo, ask_password=lambda: password)


def workspaces_of(repo: SqliteRepository, email: str) -> dict[str, str]:
    user = repo.get_user_by_email(email)
    assert user is not None
    return {m.workspace_id: m.role for m in repo.memberships_for(user.id)}


def test_admin_gets_every_scope_and_owns_public(api_repo: SqliteRepository) -> None:
    assert run(api_repo, "--email", "Admin@Example.com", "--admin") == 0
    user = api_repo.get_user_by_email("admin@example.com")
    assert user is not None
    assert sorted(user.scopes) == sorted(create_user.ADMIN_SCOPES)
    assert verify_password(PASSWORD, user.password_hash) and PASSWORD not in user.password_hash
    public = api_repo.get_workspace(PUBLIC_WORKSPACE_ID)
    assert public is not None and public.is_public
    assert workspaces_of(api_repo, "admin@example.com") == {PUBLIC_WORKSPACE_ID: "owner"}


def test_service_user_for_mcp(api_repo: SqliteRepository) -> None:
    assert run(api_repo, "--email", "mcp@example.com", "--service") == 0
    user = api_repo.get_user_by_email("mcp@example.com")
    assert user is not None and sorted(user.scopes) == ["ask", "redact", "review"]
    assert workspaces_of(api_repo, "mcp@example.com") == {}


def test_a_named_workspace_is_created_once_and_shared(api_repo: SqliteRepository) -> None:
    assert run(api_repo, "--email", "a@example.com", "--workspace", "Client A") == 0
    assert run(api_repo, "--email", "b@example.com", "--workspace", " client a ") == 0
    ws_id = create_user.workspace_id_for("Client A")
    workspace = api_repo.get_workspace(ws_id)
    assert workspace is not None and workspace.name == "Client A" and not workspace.is_public
    assert workspaces_of(api_repo, "a@example.com") == {ws_id: "member"}
    assert workspaces_of(api_repo, "b@example.com") == {ws_id: "member"}


def test_rerunning_for_an_existing_user_only_adds_workspaces(
    api_repo: SqliteRepository, capsys: pytest.CaptureFixture[str]
) -> None:
    run(api_repo, "--email", "a@example.com")
    before = api_repo.get_user_by_email("a@example.com")
    code = create_user.main(
        ["--email", "a@example.com", "--admin", "--workspace", "Client B"],
        repo=api_repo,
        ask_password=no_prompt,
    )
    assert code == 0
    after = api_repo.get_user_by_email("a@example.com")
    assert before is not None and after is not None
    assert after.password_hash == before.password_hash and after.scopes == before.scopes
    assert create_user.workspace_id_for("Client B") in workspaces_of(api_repo, "a@example.com")
    assert "scopes left unchanged" in capsys.readouterr().out


def test_admin_and_service_are_exclusive(api_repo: SqliteRepository) -> None:
    with pytest.raises(SystemExit):
        run(api_repo, "--email", "x@example.com", "--admin", "--service")


@pytest.mark.parametrize(
    ("email", "message"), [("not-an-email", "invalid email"), ("ok@example.com", "workspace")]
)
def test_bad_input_is_reported_without_creating_the_user(
    api_repo: SqliteRepository, capsys: pytest.CaptureFixture[str], email: str, message: str
) -> None:
    code = create_user.main(
        ["--email", email, "--workspace", "  "], repo=api_repo, ask_password=no_prompt
    )
    assert code == 1
    assert message in capsys.readouterr().err
    assert api_repo.get_user_by_email(email) is None
    assert api_repo.get_workspace(PUBLIC_WORKSPACE_ID) is None  # nothing was written


def test_the_password_prompt_checks_length_and_confirmation() -> None:
    answers = iter([PASSWORD, PASSWORD])
    assert create_user.prompt_password(lambda _: next(answers)) == PASSWORD
    with pytest.raises(create_user.BootstrapError, match="at least"):
        create_user.prompt_password(lambda _: "short")
    mismatch = iter([PASSWORD, PASSWORD + "!"])
    with pytest.raises(create_user.BootstrapError, match="do not match"):
        create_user.prompt_password(lambda _: next(mismatch))


def test_the_password_is_never_an_argument(api_repo: SqliteRepository) -> None:
    with pytest.raises(SystemExit):
        run(api_repo, "--email", "x@example.com", "--password", PASSWORD)


def test_password_stdin_for_scripts(
    api_repo: SqliteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows PowerShell 5.1 pipes "<BOM>text\r\n"
    piped = "\N{ZERO WIDTH NO-BREAK SPACE}" + PASSWORD + "\r\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(piped))
    code = create_user.main(
        ["--email", "smoke@example.com", "--password-stdin"], repo=api_repo, ask_password=no_prompt
    )
    assert code == 0
    user = api_repo.get_user_by_email("smoke@example.com")
    assert user is not None and verify_password(PASSWORD, user.password_hash)


def test_password_stdin_still_checks_length(
    api_repo: SqliteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    code = create_user.main(["--email", "s@example.com", "--password-stdin"], repo=api_repo)
    assert code == 1
    assert api_repo.get_user_by_email("s@example.com") is None


@pytest.fixture
def empty_db(tmp_path: Path) -> Iterator[SqliteRepository]:
    repo = SqliteRepository(tmp_path / "empty.db")  # not migrated
    yield repo
    repo.dispose()


def test_an_unmigrated_database_says_what_to_run(
    empty_db: SqliteRepository, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(empty_db, "--email", "a@example.com", "--admin") == 1
    assert "alembic upgrade head" in capsys.readouterr().err


def test_end_to_end_admin_logs_in_and_asks(
    api_repo: SqliteRepository, api_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The day's demo: create an admin, log in through the password flow, call /ask."""
    from taxlens.agent.prompts import NOT_FOUND
    from taxlens.api.routes import ask as ask_route

    monkeypatch.setattr(
        ask_route,
        "answer_question",
        lambda *_, **__: {"answer": NOT_FOUND, "route": "qa", "citations": []},
    )
    assert run(api_repo, "--email", "admin@example.com", "--admin") == 0
    client = TestClient(api_app)
    token = client.post(
        "/auth/token", data={"username": "admin@example.com", "password": PASSWORD}
    ).json()["access_token"]
    assert decode_token(token)["ws"] == [PUBLIC_WORKSPACE_ID]
    headers = {"Authorization": f"Bearer {token}"}
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers=headers)
    assert r.status_code == 200 and r.json()["found"] is False
