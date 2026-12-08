"""The Entra ID credential shared by every Azure data-plane client: blob, queue and Cosmos DB.

Each client uses it only when no key or connection string is set (docs/08-deployment-cicd.md §
8.2): connection strings and the Cosmos emulator key are for local setups, Azure uses the
user-assigned managed identity of the Container Apps.

``DefaultAzureCredential`` tries, in order, environment variables, workload identity, managed
identity and the developer tools (``az login`` among them). In a Container App the managed
identity answers; on a laptop it is your ``az login``. ``AZURE_CLIENT_ID`` picks the user-assigned
identity: without it the credential would ask for a system-assigned one, which TaxLens doesn't
create.

One instance for the process, so blob, queue and Cosmos share its token cache instead of each
asking the identity endpoint for their own tokens.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from taxlens.config import settings

log = logging.getLogger(__name__)


@lru_cache
def azure_credential() -> Any:
    """A ``TokenCredential`` for the managed identity ``AZURE_CLIENT_ID`` (or ``az login``)."""
    from azure.identity import DefaultAzureCredential

    if settings.app_env == "prod" and not settings.azure_client_id:
        log.warning(
            "AZURE_CLIENT_ID is not set: Azure clients will look for a system-assigned identity, "
            "but TaxLens runs with the user-assigned one (infra/deploy.sh prints its client id)"
        )
    return DefaultAzureCredential(managed_identity_client_id=settings.azure_client_id)
