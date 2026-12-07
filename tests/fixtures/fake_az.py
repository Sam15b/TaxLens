"""A stand-in for the Azure CLI, used by tests/unit/test_deploy_script.py.

It answers the lookups infra/deploy.sh makes (show, exists, list with --query) from a JSON state
file, records what the create/set/register calls make, and logs every call. The test can then run
the script twice and check that the second run changes nothing. Only the command shapes the script
uses are modelled.

Environment: FAKE_AZ_STATE (the JSON state file), FAKE_AZ_LOG (one JSON argv per line) and
FAKE_AZ_FREE_TIER_USED (the name of another free-tier Cosmos account, if any).
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

STATE = Path(os.environ["FAKE_AZ_STATE"])
LOG = Path(os.environ["FAKE_AZ_LOG"])

# Flags that name the resource a command is about, normalised to one key each.
NAME_FLAGS = {
    "-n": "name",
    "--name": "name",
    "--namespace": "name",
    "-a": "account",
    "--account-name": "account",
    "-d": "db",
    "--database-name": "db",
    "--vault-name": "vault",
    "-c": "container",
    "--container-name": "container",
    "-q": "queue",
    "--queue-name": "queue",
    "--source-resource-id": "source",
}
SUB = "/subscriptions/sub/resourceGroups/rg/providers"


def parse(argv: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Splits `az a b verb --flag value ...` into (["a", "b", "verb"], {"--flag": value})."""
    path: list[str] = []
    flags: dict[str, Any] = {}
    i = 0
    while i < len(argv) and not argv[i].startswith("-"):
        path.append(argv[i])
        i += 1
    while i < len(argv):
        flag, values = argv[i], []
        i += 1
        while i < len(argv) and not argv[i].startswith("-"):
            values.append(argv[i])
            i += 1
        flags[flag] = values[0] if len(values) == 1 else (values or True)
    return path, flags


def resource_key(path: list[str], flags: dict[str, Any]) -> str:
    names = sorted(f"{NAME_FLAGS[f]}={v}" for f, v in flags.items() if f in NAME_FLAGS)
    return " ".join(path[:-1]) + "|" + ",".join(names)


def answer(query: str | None, key: str, item: dict[str, Any]) -> str:
    """The value a `--query <query> -o tsv` lookup of an existing resource prints."""
    name = item.get("name", "x")
    values = {
        None: json.dumps(item),
        "id": f"{SUB}/fake/{name}",
        "principalId": f"principal-{name}",
        "clientId": f"client-{name}",
        "documentEndpoint": f"https://{name}.documents.azure.com:443/",
        "resource.partitionKey.paths[0]": item.get("pk", ""),
        "value": item.get("value", ""),
        "registrationState": "Registered",
        "exists": "true",
        "connectionString": f"AccountName={name};AccountKey=FAKE+KEY==",
        "properties.configuration.ingress.fqdn": f"{name}.fake.centralindia.azurecontainerapps.io",
        "properties.template.containers[0].image": item.get("image", ""),
    }
    return values.get(query, "fake")


def matches(conditions: str, item: dict[str, Any]) -> bool:
    """Evaluates the `a=='x' && ends_with(b, 'y')` filters the script uses."""
    for field, value in re.findall(r"(\w+)=='([^']*)'", conditions):
        if item.get(field) != value:
            return False
    for field, suffix in re.findall(r"ends_with\((\w+), '([^']*)'\)", conditions):
        if not str(item.get(field, "")).endswith(suffix):
            return False
    return True


def run(argv: list[str], state: dict[str, Any]) -> tuple[int, str]:
    path, flags = parse(argv)
    verb, group = path[-1], " ".join(path[:-1])
    query = flags.get("--query")
    key = resource_key(path, flags)
    resources: dict[str, Any] = state.setdefault("resources", {})

    # ── Account and identity of the caller ───────────────────────────
    if path == ["account", "show"]:
        return 0, "Fake subscription" if query == "name" else "sub"
    if path == ["ad", "signed-in-user", "show"]:
        return 0, "me-object-id"

    # ── Lookups that are lists ───────────────────────────────────────
    if path == ["cosmosdb", "list"]:
        return 0, os.environ.get("FAKE_AZ_FREE_TIER_USED", "")
    if path == ["keyvault", "list-deleted"] or path == ["resource", "list"]:
        return 0, ""
    if path == ["storage", "account", "check-name"]:
        return 0, "true"

    # ── Blobs and queue messages (Event Grid delivers public/ uploads Base64-encoded) ──
    if path == ["storage", "blob", "upload"]:
        state.setdefault("blobs", []).append(flags["-n"])
        return 0, ""
    if path == ["storage", "blob", "delete"]:
        state["blobs"].remove(flags["-n"])
        return 0, ""
    if path == ["storage", "message", "get"]:
        routed = any(k.startswith("eventgrid event-subscription|") for k in resources)
        rows = []
        for i, blob in enumerate(state.get("blobs", [])):
            if routed and blob.startswith("public/") and f"msg-{i}" not in state.get("deleted", []):
                event = {"subject": f"/blobServices/default/containers/documents/blobs/{blob}"}
                content = base64.b64encode(json.dumps(event).encode()).decode()
                rows.append(f"msg-{i}\treceipt-{i}\t{content}")
        return 0, "\n".join(rows)
    if path == ["storage", "message", "delete"]:
        state.setdefault("deleted", []).append(flags["--id"])
        return 0, ""
    if group in ("role assignment", "cosmosdb sql role assignment") and verb == "list":
        rows = [a for a in state.get(group, []) if matches(str(query), a)]
        if group == "role assignment":
            rows = [
                a for a in rows if a["role"] == flags["--role"] and a["scope"] == flags["--scope"]
            ]
        return 0, str(len(rows))
    if group == "cosmosdb sql role definition" and verb == "list":
        rows = [d for d in state.get(group, []) if matches(str(query), d)]
        return 0, rows[0]["name"] if rows else ""
    if path == ["keyvault", "secret", "list"]:
        prefix = "keyvault secret|"
        return 0, "\n".join(v["name"] for k, v in resources.items() if k.startswith(prefix))

    # ── Container Apps: a new image is all `update` changes here ─────
    if group.startswith("containerapp") and verb == "update":
        if key not in resources:
            return 3, "ERROR: (ResourceNotFound) not found"
        resources[key]["image"] = flags["--image"]
        return 0, ""

    # ── Creations ────────────────────────────────────────────────────
    if group == "role assignment" and verb == "create":
        state.setdefault(group, []).append(
            {
                "principalId": flags["--assignee-object-id"],
                "role": flags["--role"],
                "scope": flags["--scope"],
            }
        )
        return 0, ""
    if group == "cosmosdb sql role assignment" and verb == "create":
        scope = flags["--scope"]
        account = f"{SUB}/Microsoft.DocumentDB/databaseAccounts/{flags['-a']}"
        state.setdefault(group, []).append(
            {
                "principalId": flags["--principal-id"],
                "roleDefinitionId": f"{account}/sqlRoleDefinitions/{flags['--role-definition-id']}",
                "scope": account if scope == "/" else account + scope,
            }
        )
        return 0, ""
    if group == "cosmosdb sql role definition" and verb == "create":
        body = json.loads(Path(str(flags["-b"]).removeprefix("@")).read_text(encoding="utf-8"))
        definition = {"name": f"guid-{body['RoleName']}", "roleName": body["RoleName"]}
        state.setdefault(group, []).append(definition)
        return 0, definition["name"] if query == "name" else ""
    if verb in ("create", "set", "register", "recover"):
        item: dict[str, Any] = {
            "name": flags.get("-n") or flags.get("--name") or flags.get("--namespace")
        }
        if "--partition-key-path" in flags:
            item["pk"] = flags["--partition-key-path"]
        if "--file" in flags:
            item["value"] = Path(flags["--file"]).read_text(encoding="utf-8")
        if "--image" in flags:
            item["image"] = flags["--image"]
        resources[key] = item
        return 0, ""

    # ── Lookups of one resource ──────────────────────────────────────
    if verb in ("show", "exists", "show-connection-string"):
        show_key = resource_key([*path[:-1], "show"], flags)
        item = resources.get(show_key)
        if group == "provider" and item is None:
            return 0, "NotRegistered"
        if verb == "exists":
            return 0, "true" if item is not None else "false"
        if item is None and verb == "show-connection-string":
            item = resources.get(resource_key(["storage", "account", "show"], flags))
        if item is None:
            return 3, "ERROR: (ResourceNotFound) not found"
        return 0, answer(query, key, item)
    return 0, ""


def main() -> int:
    argv = sys.argv[1:]
    with LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\n")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    code, out = run(argv, state)
    STATE.write_text(json.dumps(state), encoding="utf-8")
    if out:
        (sys.stdout if code == 0 else sys.stderr).write(out + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
