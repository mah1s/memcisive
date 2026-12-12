"""Authentication for the mem-ai API."""

from mem_ai.auth.api_key import require_client, require_scope
from mem_ai.auth.clients import Client, ClientStore, get_client_store

__all__ = [
    "Client",
    "ClientStore",
    "get_client_store",
    "require_client",
    "require_scope",
]
