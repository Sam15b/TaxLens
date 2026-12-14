"""infra/deploy.sh against a fake `az` (tests/fixtures/fake_az.py): what it creates, and that a
second run creates nothing. The real Azure run is manual (it needs `az login` and a subscription).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from taxlens.storage.cosmos_repo import CONTAINERS

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "infra" / "deploy.sh"
FAKE_AZ = ROOT / "tests" / "fixtures" / "fake_az.py"
API_KEY_VARS = ("GOOGLE_API_KEY", "GROQ_API_KEY", "PINECONE_API_KEY", "LANGSMITH_API_KEY")
API_KEYS = {var: f"sk-{var.lower()}-0123456789abcdef" for var in API_KEY_VARS}
ROTATED = API_KEYS["GROQ_API_KEY"] + "-rotated"
MUTATING = {"create", "set", "register", "recover", "update", "delete", "upload"}


def find_bash() -> str | None:
    """Git Bash on Windows (System32 bash.exe is WSL and can't run this Python); else bash."""
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            for parent in Path(git).resolve().parents:
                candidate = parent / "bin" / "bash.exe"
                if candidate.exists():
                    return str(candidate)
        return None
    return shutil.which("bash")


def command(call: list[str]) -> list[str]:
    """The command words of an az call: `storage account create -n x` -> the first three."""
    words = []
    for word in call:
        if word.startswith("-"):
            break
        words.append(word)
    return words


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


@dataclass
class Run:
    code: int
    output: str
    calls: list[list[str]]

    def mutations(self) -> list[list[str]]:
        return [c for c in self.calls if command(c)[-1] in MUTATING]

    def created(self, *path: str) -> list[list[str]]:
        n = len(path)
        return [c for c in self.calls if c[:n] == list(path) and c[n] == "create"]


class Deploy:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        python = Path(sys.executable).as_posix()
        fake = bin_dir / "az"  # -I -S: stdlib only, and a faster start (it runs per az call)
        fake.write_text(
            f'#!/usr/bin/env bash\nexec "{python}" -I -S "{FAKE_AZ.as_posix()}" "$@"\n',
            newline="\n",
        )
        fake.chmod(0o755)
        # check-api's curl (CURL): logs its arguments, fails while FAKE_CURL_FAIL is set.
        curl = bin_dir / "curl"
        curl.write_text(
            '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >>"$FAKE_CURL_LOG"\n'
            "[[ -z ${FAKE_CURL_FAIL:-} ]]\n",
            newline="\n",
        )
        curl.chmod(0o755)
        self.curl_log = tmp / "curl.log"
        self.config = tmp / "config.env"
        self.config.write_text("SUFFIX=abc123\n", encoding="utf-8")
        self.state = tmp / "state.json"
        self.env = {
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "CONFIG": self.config.as_posix(),
            "RETRY_WAIT": "0",
            "FAKE_AZ_STATE": self.state.as_posix(),
            "FAKE_AZ_LOG": (tmp / "calls.jsonl").as_posix(),
            "FAKE_CURL_LOG": self.curl_log.as_posix(),
            # Git Bash puts its own bin directories before ours on PATH: name the fake directly.
            "CURL": curl.as_posix(),
            "PROBE_WAIT": "0",
            # Not from the developer's shell: each test says which keys it has.
            **dict.fromkeys(API_KEY_VARS, ""),
            "COSMOS_FREE_TIER": "",
            "IMAGE": "",
            "PINECONE_INDEX": "",
            "CONTAINERAPPS_LOGS": "",
        }

    def __call__(self, *steps: str, **env: str) -> Run:
        log = Path(self.env["FAKE_AZ_LOG"])
        log.unlink(missing_ok=True)
        proc = subprocess.run(  # noqa: S603 - our own script, fixed arguments
            [str(BASH), SCRIPT.as_posix(), *steps],
            env={**os.environ, **self.env, **env},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return Run(proc.returncode, proc.stdout + proc.stderr, [json.loads(line) for line in lines])


@pytest.fixture
def deploy(tmp_path: Path) -> Deploy:
    return Deploy(tmp_path)


@dataclass
class Provisioned:
    """A full run on an empty subscription, the secrets it stored, and a second full run."""

    first: Run
    secrets: dict[str, str]
    second: Run


def secrets(deploy: Deploy) -> dict[str, str]:
    state = json.loads(deploy.state.read_text(encoding="utf-8"))
    prefix = "keyvault secret|"
    return {v["name"]: v["value"] for k, v in state["resources"].items() if k.startswith(prefix)}


@pytest.fixture(scope="module")
def provisioned(tmp_path_factory: pytest.TempPathFactory) -> Provisioned:
    """Shared: every az call starts a process, which is slow on Windows."""
    deploy = Deploy(tmp_path_factory.mktemp("deploy"))
    first = deploy(**API_KEYS)
    assert first.code == 0, first.output
    stored = secrets(deploy)
    second = deploy(**API_KEYS)
    assert second.code == 0, second.output
    return Provisioned(first, stored, second)


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


def test_first_run_provisions_storage(provisioned: Provisioned) -> None:
    run = provisioned.first
    assert len(run.created("storage", "account")) == 1
    assert [c[c.index("-n") + 1] for c in run.created("storage", "container")] == ["documents"]
    assert [c[c.index("-n") + 1] for c in run.created("storage", "queue")] == [
        "ingest-jobs",
        "ingest-poison",
    ]
    roles = [c[c.index("--role") + 1] for c in run.created("role", "assignment")]
    assert "Storage Blob Data Contributor" in roles and "Storage Queue Data Contributor" in roles
    account = run.created("storage", "account")[0]
    assert account[account.index("--allow-blob-public-access") + 1] == "false"


def test_second_run_changes_nothing(provisioned: Provisioned) -> None:
    assert provisioned.second.mutations() == []


def test_only_the_named_steps_run(deploy: Deploy) -> None:
    run = deploy("providers")
    assert run.code == 0, run.output
    assert run.created("storage", "account") == []
    assert len(run.created("group")) == 1


def test_unknown_step_is_refused_before_any_call(deploy: Deploy) -> None:
    run = deploy("storage", "nonsense")
    assert run.code != 0 and "unknown step 'nonsense'" in run.output
    assert run.calls == []


@pytest.mark.parametrize("suffix", ["", "AB12", "x", "has-dash", "toolong123"])
def test_bad_suffix_is_refused(deploy: Deploy, suffix: str) -> None:
    deploy.config.write_text(f"SUFFIX={suffix}\n", encoding="utf-8")
    run = deploy()
    assert run.code != 0 and "SUFFIX" in run.output
    assert run.calls == []


def test_missing_config_is_refused(deploy: Deploy) -> None:
    deploy.config.unlink()
    run = deploy()
    assert run.code != 0 and "config.env.example" in run.output


def test_public_uploads_are_routed_to_the_ingest_queue(provisioned: Provisioned) -> None:
    [sub] = provisioned.first.created("eventgrid", "event-subscription")
    assert sub[sub.index("--endpoint") + 1].endswith("/queueservices/default/queues/ingest-jobs")
    assert sub[sub.index("--included-event-types") + 1] == "Microsoft.Storage.BlobCreated"
    subject = sub[sub.index("--subject-begins-with") + 1]
    assert subject == "/blobServices/default/containers/documents/blobs/public/"


def test_check_eventgrid_finds_and_cleans_up_its_probe(deploy: Deploy) -> None:
    assert deploy("providers", "storage", "eventgrid").code == 0
    run = deploy("check-eventgrid")
    assert run.code == 0, run.output
    assert "the event arrived" in run.output
    deleted = [command(c) for c in run.calls if command(c)[-1] == "delete"]
    assert deleted == [["storage", "message", "delete"], ["storage", "blob", "delete"]]


def test_check_eventgrid_fails_without_the_subscription(deploy: Deploy) -> None:
    assert deploy("providers", "storage").code == 0
    run = deploy("check-eventgrid", RETRY_WAIT="0", PROBE_WAIT="0")
    assert run.code != 0 and "no event for public/_probe-" in run.output
    assert [command(c) for c in run.calls if command(c)[-1] == "delete"] == [
        ["storage", "blob", "delete"]
    ]


def test_cosmos_containers_are_the_repository_layout(provisioned: Provisioned) -> None:
    created = provisioned.first.created("cosmosdb", "sql", "container")
    assert {flag(c, "-n"): flag(c, "--partition-key-path") for c in created} == CONTAINERS
    assert len(created) == len(CONTAINERS) == 6
    assert not any("--unique-key-policy" in c for c in created)


def test_cosmos_uses_the_free_tier_with_shared_throughput(deploy: Deploy) -> None:
    run = deploy("cosmos")
    assert run.code == 0, run.output
    [account] = run.created("cosmosdb")
    assert flag(account, "--enable-free-tier") == "true"
    [database] = run.created("cosmosdb", "sql", "database")
    assert flag(database, "--throughput") == "1000"


def test_cosmos_stops_when_the_free_tier_is_taken(deploy: Deploy) -> None:
    run = deploy("cosmos", FAKE_AZ_FREE_TIER_USED="someone-else")
    assert run.code != 0 and "already used by 'someone-else'" in run.output
    assert run.created("cosmosdb") == []


def test_cosmos_serverless_when_the_free_tier_is_off(deploy: Deploy) -> None:
    run = deploy("cosmos", COSMOS_FREE_TIER="false", FAKE_AZ_FREE_TIER_USED="someone-else")
    assert run.code == 0, run.output
    [account] = run.created("cosmosdb")
    assert flag(account, "--capabilities") == "EnableServerless"
    assert "--enable-free-tier" not in account
    [database] = run.created("cosmosdb", "sql", "database")
    assert "--throughput" not in database


def test_cosmos_refuses_a_changed_partition_key(deploy: Deploy) -> None:
    assert deploy("cosmos").code == 0
    state = json.loads(deploy.state.read_text(encoding="utf-8"))
    [key] = [
        k for k in state["resources"] if k.startswith("cosmosdb sql container|") and "=users" in k
    ]
    state["resources"][key]["pk"] = "/email"
    deploy.state.write_text(json.dumps(state), encoding="utf-8")
    run = deploy("cosmos")
    assert run.code != 0 and "partitioned by /email, not /id" in run.output


def test_key_vault_holds_every_secret_and_never_shows_one(provisioned: Provisioned) -> None:
    run = provisioned.first
    [vault] = run.created("keyvault")
    assert flag(vault, "--enable-rbac-authorization") == "true"
    stored = provisioned.secrets
    assert sorted(stored) == sorted(
        ["jwt-secret", "google-api-key", "groq-api-key", "pinecone-api-key"]
        + ["langsmith-api-key", "storage-conn"]
    )
    assert stored["groq-api-key"] == API_KEYS["GROQ_API_KEY"]
    assert len(stored["jwt-secret"].encode()) >= 32
    assert "AccountKey=" in stored["storage-conn"]
    for both in (provisioned.first, provisioned.second):
        argv = json.dumps(both.calls)
        for value in stored.values():
            assert value not in argv and value not in both.output


def test_jwt_secret_is_generated_once(provisioned: Provisioned) -> None:
    sets = [flag(c, "-n") for c in provisioned.second.mutations()]
    assert "jwt-secret" not in sets
    assert "jwt-secret kept" in provisioned.second.output


def test_a_changed_key_is_updated(deploy: Deploy) -> None:
    assert deploy("providers", "storage", "keyvault", **API_KEYS).code == 0
    run = deploy("keyvault", **{**API_KEYS, "GROQ_API_KEY": ROTATED})
    assert run.code == 0, run.output
    assert [flag(c, "-n") for c in run.mutations()] == ["groq-api-key"]
    assert "groq-api-key updated" in run.output
    assert secrets(deploy)["groq-api-key"] == ROTATED


def test_missing_keys_are_reported_and_kept_once_stored(deploy: Deploy) -> None:
    run = deploy("providers", "storage", "keyvault", GROQ_API_KEY=API_KEYS["GROQ_API_KEY"])
    assert run.code == 0, run.output
    assert "GOOGLE_API_KEY PINECONE_API_KEY LANGSMITH_API_KEY" in run.output
    assert "groq-api-key" in secrets(deploy) and "google-api-key" not in secrets(deploy)
    later = deploy("keyvault")  # GROQ_API_KEY no longer set: the stored key stays
    assert "groq-api-key kept" in later.output
    assert secrets(deploy)["groq-api-key"] == API_KEYS["GROQ_API_KEY"]


def test_identity_gets_data_roles_and_audit_log_stays_append_only(
    provisioned: Provisioned,
) -> None:
    run = provisioned.first
    assert len(run.created("identity")) == 1
    principal = "principal-id-taxlens"
    arm = [
        flag(c, "--role")
        for c in run.created("role", "assignment")
        if flag(c, "--assignee-object-id") == principal
    ]
    assert sorted(arm) == [
        "Key Vault Secrets User",
        "Storage Blob Data Contributor",
        "Storage Queue Data Contributor",
    ]
    assert all(
        flag(c, "--assignee-principal-type") == "ServicePrincipal"
        for c in run.created("role", "assignment")
        if flag(c, "--assignee-object-id") == principal
    )

    cosmos = {
        flag(c, "--scope"): flag(c, "--role-definition-id")
        for c in run.created("cosmosdb", "sql", "role", "assignment")
        if flag(c, "--principal-id") == principal
    }
    contributor = "00000000-0000-0000-0000-000000000002"
    for name in CONTAINERS:
        expected = "guid-TaxLensAuditAppender" if name == "audit_log" else contributor
        assert cosmos.pop(f"/dbs/taxlens/colls/{name}") == expected
    assert cosmos == {"/": "guid-TaxLensMetadataReader"}

    mine = [
        (flag(c, "--scope"), flag(c, "--role-definition-id"))
        for c in run.created("cosmosdb", "sql", "role", "assignment")
        if flag(c, "--principal-id") == "me-object-id"
    ]
    assert mine == [("/", contributor)]


def test_audit_role_can_only_append() -> None:
    role = json.loads((ROOT / "infra" / "audit-role.json").read_text(encoding="utf-8"))
    actions = {a.rsplit("/", 1)[-1] for a in role["Permissions"][0]["DataActions"]}
    assert "create" in actions and "read" in actions
    assert not actions & {"replace", "upsert", "delete", "*"}
    metadata = json.loads((ROOT / "infra" / "metadata-role.json").read_text(encoding="utf-8"))
    assert metadata["Permissions"][0]["DataActions"] == [
        "Microsoft.DocumentDB/databaseAccounts/readMetadata"
    ]


def test_summary_prints_what_day_20_needs(provisioned: Provisioned) -> None:
    out = provisioned.second.output
    assert "AZURE_CLIENT_ID=client-id-taxlens" in out
    assert "COSMOS_ENDPOINT=https://cosmos-taxlens-abc123.documents.azure.com:443/" in out
    assert "AZURE_STORAGE_QUEUE_URL=https://sttaxlensabc123.queue.core.windows.net" in out


# ── Container Apps ──────────────────────────────────────────────────
IMAGE = "ghcr.io/sam15b/taxlens:manual-1"
IDENTITY = "/subscriptions/sub/resourceGroups/rg/providers/fake/id-taxlens"
API_SECRETS = ["jwt-secret", "pinecone-api-key", "google-api-key", "groq-api-key"]
API_SECRETS += ["langsmith-api-key"]


def values(call: list[str], name: str) -> list[str]:
    """Every value after a multi-value flag such as --env-vars, up to the next flag."""
    out = []
    for word in call[call.index(name) + 1 :]:
        if word.startswith("-"):
            break
        out.append(word)
    return out


def env_vars(call: list[str]) -> dict[str, str]:
    return dict(v.split("=", 1) for v in values(call, "--env-vars"))


def test_environment_keeps_logs_in_log_analytics_by_default(provisioned: Provisioned) -> None:
    [env] = provisioned.first.created("containerapp", "env")
    assert flag(env, "-n") == "cae-taxlens"
    assert "--logs-destination" not in env  # az makes the Log Analytics workspace


def test_environment_without_logs(deploy: Deploy) -> None:
    run = deploy("providers", "environment", CONTAINERAPPS_LOGS="none")
    assert run.code == 0, run.output
    [env] = run.created("containerapp", "env")
    assert flag(env, "--logs-destination") == "none"


def test_api_app_scales_to_zero_on_the_free_grant(provisioned: Provisioned) -> None:
    [api] = provisioned.first.created("containerapp")
    assert flag(api, "-n") == "ca-taxlens-api"
    assert flag(api, "--image") == IMAGE
    assert flag(api, "--environment") == "cae-taxlens"
    assert flag(api, "--user-assigned") == IDENTITY
    assert (flag(api, "--ingress"), flag(api, "--target-port")) == ("external", "8000")
    assert (flag(api, "--cpu"), flag(api, "--memory")) == ("1", "2Gi")
    assert (flag(api, "--min-replicas"), flag(api, "--max-replicas")) == ("0", "1")
    assert "--registry-password" not in api  # the GHCR package is public


def test_api_reads_secrets_from_key_vault_with_the_identity(provisioned: Provisioned) -> None:
    [api] = provisioned.first.created("containerapp")
    refs = values(api, "--secrets")
    vault = "https://kv-taxlens-abc123.vault.azure.net/secrets"
    assert refs == [f"{s}=keyvaultref:{vault}/{s},identityref:{IDENTITY}" for s in API_SECRETS]
    env = env_vars(api)
    assert env["JWT_SECRET"] == "secretref:jwt-secret"
    assert env["GROQ_API_KEY"] == "secretref:groq-api-key"
    assert env["PINECONE_API_KEY"] == "secretref:pinecone-api-key"
    # The storage connection string is only for the KEDA scaler: the app uses the identity.
    assert not any("storage-conn" in v for v in refs + list(env.values()))
    assert "AZURE_STORAGE_CONNECTION_STRING" not in env and "COSMOS_KEY" not in env


def test_api_runs_against_cosmos_pinecone_prod_and_the_identity(provisioned: Provisioned) -> None:
    [api] = provisioned.first.created("containerapp")
    env = env_vars(api)
    assert env["APP_ENV"] == "prod" and env["DB_BACKEND"] == "cosmos"
    assert env["COSMOS_ENDPOINT"] == "https://cosmos-taxlens-abc123.documents.azure.com:443/"
    assert env["PINECONE_INDEX"] == "taxlens-prod"
    assert env["AZURE_CLIENT_ID"] == "client-id-taxlens"
    assert env["AZURE_STORAGE_ACCOUNT_URL"] == "https://sttaxlensabc123.blob.core.windows.net"
    assert env["AZURE_STORAGE_QUEUE_URL"] == "https://sttaxlensabc123.queue.core.windows.net"
    assert env["PHOENIX_COLLECTOR_ENDPOINT"] == ""
    # Behind the ingress every request has the proxy's address: without this, one client's failed
    # logins would lock everyone out.
    assert env["TRUSTED_PROXY_HOPS"] == "1"


def test_api_refuses_to_start_without_its_secrets(deploy: Deploy) -> None:
    steps = ("providers", "storage", "cosmos", "keyvault", "identity", "environment", "api")
    run = deploy(*steps, GROQ_API_KEY=API_KEYS["GROQ_API_KEY"])
    assert run.code != 0
    assert "has no pinecone-api-key google-api-key langsmith-api-key" in run.output
    assert run.created("containerapp") == []


def test_a_new_image_only_updates_the_api(deploy: Deploy) -> None:
    assert deploy(**API_KEYS).code == 0
    run = deploy("api", IMAGE="ghcr.io/sam15b/taxlens:manual-2")
    assert run.code == 0, run.output
    [update] = run.mutations()
    assert command(update) == ["containerapp", "update"]
    assert flag(update, "--image") == "ghcr.io/sam15b/taxlens:manual-2"
    assert f"image {IMAGE} -> ghcr.io/sam15b/taxlens:manual-2" in run.output
    assert deploy("api", IMAGE="ghcr.io/sam15b/taxlens:manual-2").mutations() == []


def test_check_api_waits_for_health(deploy: Deploy) -> None:
    assert deploy(**API_KEYS).code == 0
    run = deploy("check-api")
    assert run.code == 0, run.output
    url = "https://ca-taxlens-api.fake.centralindia.azurecontainerapps.io"
    assert f"{url}/health answered" in run.output
    assert deploy.curl_log.read_text(encoding="utf-8").split()[-1] == f"{url}/health"
    assert run.mutations() == []


def test_check_api_fails_when_health_never_answers(deploy: Deploy) -> None:
    assert deploy(**API_KEYS).code == 0
    run = deploy("check-api", FAKE_CURL_FAIL="1", CHECK_TRIES="3")
    assert run.code != 0 and "didn't answer" in run.output
    assert len(deploy.curl_log.read_text(encoding="utf-8").splitlines()) == 3


def test_summary_prints_the_api_url(provisioned: Provisioned) -> None:
    out = provisioned.second.output
    url = "https://ca-taxlens-api.fake.centralindia.azurecontainerapps.io/docs"
    assert f"API: {url} (image {IMAGE})" in out


def test_indexer_job_is_started_by_the_ingest_queue(provisioned: Provisioned) -> None:
    [job] = provisioned.first.created("containerapp", "job")
    assert flag(job, "-n") == "caj-taxlens-indexer"
    assert flag(job, "--environment") == "cae-taxlens"
    assert flag(job, "--trigger-type") == "Event"
    assert flag(job, "--scale-rule-type") == "azure-queue"
    assert values(job, "--scale-rule-metadata") == [
        "accountName=sttaxlensabc123",
        "queueName=ingest-jobs",
        "queueLength=1",
    ]
    assert flag(job, "--scale-rule-auth") == "connection=storage-conn"
    assert (flag(job, "--min-executions"), flag(job, "--max-executions")) == ("0", "2")
    assert flag(job, "--replica-timeout") == "14400"  # the 1961 Act takes over an hour
    assert flag(job, "--replica-retry-limit") == "0"  # the queue retries, not the job


def test_indexer_job_runs_the_worker_once_with_the_identity(provisioned: Provisioned) -> None:
    [job] = provisioned.first.created("containerapp", "job")
    assert flag(job, "--image") == IMAGE
    assert flag(job, "--mi-user-assigned") == IDENTITY
    assert (flag(job, "--cpu"), flag(job, "--memory")) == ("1", "2Gi")
    assert values(job, "--command") == ["taxlens-indexer"]
    assert "--args" not in job
    vault = "https://kv-taxlens-abc123.vault.azure.net/secrets"
    assert values(job, "--secrets") == [
        f"{s}=keyvaultref:{vault}/{s},identityref:{IDENTITY}"
        for s in ("jwt-secret", "pinecone-api-key", "storage-conn")
    ]
    env = env_vars(job)
    assert env["PINECONE_API_KEY"] == "secretref:pinecone-api-key"
    assert env["JWT_SECRET"] == "secretref:jwt-secret"
    assert env["EMBEDDING_THREADS"] == flag(job, "--cpu")  # ONNX would count the host's cores
    # No LLM keys, and no connection string for the worker: blob, queue and Cosmos use the identity.
    assert not {"GOOGLE_API_KEY", "GROQ_API_KEY", "LANGSMITH_API_KEY"} & env.keys()
    assert "secretref:storage-conn" not in env.values()
    assert env["DB_BACKEND"] == "cosmos" and env["PINECONE_INDEX"] == "taxlens-prod"
    assert env["AZURE_CLIENT_ID"] == "client-id-taxlens"
    assert env["AZURE_STORAGE_QUEUE_URL"] == "https://sttaxlensabc123.queue.core.windows.net"


def test_a_new_image_updates_api_and_indexer(deploy: Deploy) -> None:
    assert deploy(**API_KEYS).code == 0
    run = deploy("api", "indexer", IMAGE="ghcr.io/sam15b/taxlens:manual-2")
    assert run.code == 0, run.output
    assert [command(c) for c in run.mutations()] == [
        ["containerapp", "update"],
        ["containerapp", "job", "update"],
    ]
    assert {flag(c, "--image") for c in run.mutations()} == {"ghcr.io/sam15b/taxlens:manual-2"}


def test_the_image_has_the_indexer_launcher() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "/usr/local/bin/taxlens-indexer" in dockerfile
    assert "exec python -m taxlens.worker.indexer --once" in dockerfile
