"""Authentication for the mem-ai API.

Clients exchange an API key for a short-lived access token at POST /auth/token,
then call the API with the token.
"""

from mem_ai.auth.clients import Client, ClientStore, get_client_store
from mem_ai.auth.dependencies import require_client, require_scope
from mem_ai.auth.routes import router as auth_router
from mem_ai.auth.signing_keys import get_keyring

__all__ = [
    "Client",
    "ClientStore",
    "auth_router",
    "get_client_store",
    "get_keyring",
    "require_client",
    "require_scope",
]
