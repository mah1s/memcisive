"""AsyncMemcisive against the fake server. The behaviour lives in the shared core
(tested in test_client_core and through the sync client); these tests check the
async transport and that both clients offer the same calls."""

import asyncio
import inspect

import httpx2
import pytest
from fake_server import (  # noqa: F401 (fixtures)
    API_KEY,
    BASE_URL,
    Fail,
    anyio_backend,
    clock,
    make_async_client,
    server,
)

from memcisive_client import (
    APITimeoutError,
    AsyncMemcisive,
    AsyncMemories,
    AuthenticationError,
    Memcisive,
    Memories,
    NotFoundError,
    QuotaExceededError,
)

pytestmark = pytest.mark.anyio

MEMORIES = "/v1/memories"


def public_methods(cls):
    """Parameters of each public method (return types differ: awaitables, async iterators)."""
    return {name: list(inspect.signature(member).parameters.values())
            for name, member in vars(cls).items()
            if callable(member) and not name.startswith("_")}


def test_sync_and_async_offer_the_same_calls():
    assert public_methods(Memories) == public_methods(AsyncMemories)
    assert (inspect.signature(Memcisive.__init__).parameters.keys()
            == inspect.signature(AsyncMemcisive.__init__).parameters.keys())


async def test_add_get_search_context_delete(make_async_client, server):
    async with make_async_client() as mc:
        added = await mc.memories.add("The user likes tea.", metadata={"source": "chat"})
        assert added.created
        assert (await mc.memories.get(added.id)).content == "The user likes tea."
        assert (await mc.memories.search("tea")).data[0].memory.id == added.id
        assert (await mc.memories.context("tea?")).sources == (added.id,)
        await mc.memories.delete(added.id)
        with pytest.raises(NotFoundError):
            await mc.memories.get(added.id)
    assert server.tokens_issued == 1


async def test_list_pages_with_async_for(make_async_client, server):
    server.seed(5)
    async with make_async_client() as mc:
        contents = [m.content async for m in mc.memories.list(page_size=2)]
    assert contents == [f"memory {i}" for i in reversed(range(5))]
    assert len([r for r in server.requests_to(MEMORIES)]) == 3


async def test_concurrent_calls_share_one_new_token(make_async_client, server):
    async with make_async_client() as mc:
        await asyncio.gather(*[mc.memories.list_page() for _ in range(10)])
    assert server.tokens_issued == 1


async def test_refused_token_is_renewed(make_async_client, server):
    async with make_async_client() as mc:
        await mc.memories.list_page()
        server.revoke_tokens()
        await mc.memories.list_page()
        server.script(MEMORIES, Fail(401, "invalid_token"), Fail(401, "invalid_token"))
        with pytest.raises(AuthenticationError):
            await mc.memories.list_page()
    assert server.tokens_issued == 3


async def test_retries_and_lost_responses(make_async_client, server, clock):
    server.script(MEMORIES, Fail(503, headers={"Retry-After": "2"}))
    server.lose_responses(MEMORIES)
    async with make_async_client() as mc:
        added = await mc.memories.add("once")
    assert not added.created and len(server.memories) == 1
    keys = {r.headers["idempotency-key"] for r in server.requests_to(MEMORIES)}
    assert len(keys) == 1
    assert clock.sleeps == [2.0, 1.0]  # Retry-After, then backoff for the second retry


async def test_errors(make_async_client, server, clock):
    server.script(MEMORIES, Fail(429, "quota_exceeded"))
    server.script("/v1/memories/search", *[Fail(exc=httpx2.ReadTimeout)] * 4)
    async with make_async_client() as mc:
        with pytest.raises(QuotaExceededError):
            await mc.memories.add("x")
        with pytest.raises(APITimeoutError):
            await mc.memories.search("x")
    assert clock.sleeps == [0.5, 1.0, 2.0]


async def test_own_http_client_is_closed_and_a_given_one_is_not():
    async with AsyncMemcisive(API_KEY, base_url=BASE_URL) as owned:
        pass
    assert owned._http.is_closed
    given = httpx2.AsyncClient()
    async with AsyncMemcisive(API_KEY, base_url=BASE_URL, http_client=given):
        pass
    assert not given.is_closed
    await given.aclose()


async def test_unsendable_header_is_not_retried(make_async_client, clock):
    from memcisive_client import MemcisiveError

    async with make_async_client() as mc:
        with pytest.raises(MemcisiveError) as caught:
            await mc.memories.add("x", idempotency_key="bad\nkey")
    assert caught.value.__cause__ is None and "bad\nkey" not in str(caught.value)
    assert clock.sleeps == []
