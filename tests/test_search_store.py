"""MemoryStore.search: ranked by meaning; keywords for unembedded memories and as a fallback."""

import psycopg
import pytest

from fakes import ConceptEmbedder
from memcisive.memories.store import SEARCH_CANDIDATES, get_memory_store, to_halfvec
from memcisive.worker import Worker, get_embedding_jobs

MODEL = ConceptEmbedder.model


@pytest.fixture
def memories(store):
    store.create("alice")
    store.create("bob")
    return get_memory_store()


@pytest.fixture
def embedder():
    return ConceptEmbedder()


@pytest.fixture
def embed_all(embedder):
    """Run the worker until every queued memory is embedded."""
    worker = Worker(get_embedding_jobs(), embedder, concurrency=16)

    def run():
        while worker.run_once():
            pass

    return run


def search(memories, embedder, query, client="alice", limit=10, metadata=None, vector=True):
    query_vector = embedder.embed(query).vector if vector else None
    return memories.search(client, query, query_vector, embedder.model, limit, metadata)


def contents(results):
    return [hit.memory.content for hit in results.hits]


# ---- modes --------------------------------------------------------------------------


def test_meaning_is_found_without_shared_words(memories, embedder, embed_all):
    memories.create("alice", "She loves green tea in the morning.")
    memories.create("alice", "Plays football on Sundays.")
    embed_all()

    results = search(memories, embedder, "Which beverage does she like?")
    assert results.mode == "semantic"
    assert contents(results)[0] == "She loves green tea in the morning."


def test_keyword_mode_without_a_query_vector(memories, embedder, embed_all):
    memories.create("alice", "She loves green tea in the morning.")
    memories.create("alice", "Booked a flight to Stockholm.")
    embed_all()

    results = search(memories, embedder, "Stockholm flights", vector=False)
    assert results.mode == "keyword"
    assert contents(results) == ["Booked a flight to Stockholm."]  # stemming: flights ~ flight
    assert search(memories, embedder, "Which beverage?", vector=False).hits == []


def test_keywords_match_natural_questions(memories, embedder, embed_all):
    memories.create("alice", "The user is allergic to peanuts.")
    memories.create("alice", "Meeting moved to Monday.")
    embed_all()

    for query in ["peanut allergy", "Is the user allergic to anything?", "PEANUTS!"]:
        results = search(memories, embedder, query, vector=False)
        assert contents(results) == ["The user is allergic to peanuts."], query


def test_more_matching_words_rank_higher(memories, embedder, embed_all):
    memories.create("alice", "Green tea, daily.")
    memories.create("alice", "Green walls in the office.")
    embed_all()
    results = search(memories, embedder, "green tea", vector=False)
    assert contents(results) == ["Green tea, daily.", "Green walls in the office."]


def test_query_syntax_is_not_interpreted(memories, embedder, embed_all):
    memories.create("alice", "Tea and coffee.")
    embed_all()
    for query in ["tea & !coffee", "tea | (", "'tea':*", 'tea "coffee', "tea -coffee", "tea:A"]:
        assert contents(search(memories, embedder, query, vector=False)) == ["Tea and coffee."]


def test_shared_words_dont_outrank_meaning(memories, embedder, embed_all):
    """The measured problem: every memory says "the user", so keyword overlap
    must not reorder embedded memories; meaning alone ranks them."""
    memories.create("alice", "The user drinks tea.")  # the answer, by meaning
    memories.create("alice", "The user said the user interface confuses the user.")
    embed_all()

    results = search(memories, embedder, "What does the user like to drink?")
    assert results.mode == "semantic"
    assert contents(results)[0] == "The user drinks tea."
    # In keyword mode (no vectors), word overlap is all there is.
    keyword = search(memories, embedder, "What does the user like to drink?", vector=False)
    assert contents(keyword)[0] == "The user said the user interface confuses the user."


def test_unembedded_memories_interleave_vector_hits_win_ties(memories, embedder, embed_all):
    memories.create("alice", "Green tea every morning.")
    embed_all()
    memories.create("alice", "Green tea at night.")  # pending: keyword rank 1

    results = search(memories, embedder, "green tea")
    assert contents(results) == ["Green tea every morning.", "Green tea at night."]
    assert results.hits[0].score == results.hits[1].score  # both rank 1 in their list


def test_embedded_memories_are_not_keyword_candidates(memories, embedder, embed_all):
    memories.create("alice", "Booked a flight to Paris.")
    embed_all()
    # Only this memory exists, so it is the nearest vector whatever the query:
    [hit] = search(memories, embedder, "Paris").hits
    assert hit.score == pytest.approx(1 / 61)  # rank 1 once (vector), not twice


# ---- results ------------------------------------------------------------------------


def test_each_memory_once_with_its_best_chunk(memories, embedder, embed_all):
    long_text = "\n\n".join(
        ["Notes about football training and running. " * 20] * 2
        + ["She mentioned her favourite tea shop near the station. " * 20]
    )
    memory = memories.create("alice", long_text).memory
    assert len(memories.chunks("alice", memory.id)) > 1
    embed_all()

    [hit] = search(memories, embedder, "tea shop").hits
    assert hit.memory.id == memory.id
    assert "tea shop" in hit.match and "football" not in hit.match


def test_limit(memories, embedder, embed_all):
    for i in range(5):
        memories.create("alice", f"Tea note number {i}.")
    embed_all()
    assert len(search(memories, embedder, "tea", limit=3).hits) == 3


def test_queries_without_searchable_words_find_nothing(memories, embedder, embed_all):
    memories.create("alice", "Tea.")
    embed_all()
    for query in ["the and of", "!!!", "   "]:
        assert search(memories, embedder, query, vector=False).hits == []


def test_pending_memories_are_found_by_keyword(memories, embedder, embed_all):
    memories.create("alice", "Tea in the morning.")
    embed_all()
    memories.create("alice", "Tea at night, not embedded yet.")

    results = search(memories, embedder, "tea night")
    assert {(h.memory.content, h.memory.status) for h in results.hits} == {
        ("Tea in the morning.", "ready"),
        ("Tea at night, not embedded yet.", "pending"),
    }


def test_deleted_memories_are_not_found(memories, embedder, embed_all):
    memory = memories.create("alice", "Tea.").memory
    embed_all()
    memories.delete("alice", memory.id)
    assert search(memories, embedder, "tea").hits == []


def test_vectors_of_other_models_are_ignored(memories, embedder, embed_all, migrated_database):
    memories.create("alice", "She loves green tea.")
    embed_all()
    with psycopg.connect(migrated_database) as conn:
        conn.execute("SELECT set_config('memcisive.client_id', 'alice', true)")
        conn.execute("UPDATE memory_chunks SET embedding_model = 'old-model'")

    assert search(memories, embedder, "Which beverage?").hits == []  # no keyword match either
    assert contents(search(memories, embedder, "green tea")) == ["She loves green tea."]


# ---- metadata -----------------------------------------------------------------------


def test_metadata_filter(memories, embedder, embed_all):
    memories.create("alice", "Tea at work.", {"source": "chat"})
    memories.create("alice", "Tea at home.", {"source": "email"})
    embed_all()
    assert contents(search(memories, embedder, "tea", metadata={"source": "email"})) == [
        "Tea at home."
    ]


def test_narrow_filter_still_finds_weaker_matches(memories, embedder, embed_all):
    """More than SEARCH_CANDIDATES better matches outside the filter mustn't hide it."""
    for i in range(SEARCH_CANDIDATES + 10):
        memories.create("alice", f"Tea tea tea, green tea number {i}.", {"source": "chat"})
    memories.create("alice", "Some coffee once, and maybe tea.", {"source": "email"})
    embed_all()

    results = search(memories, embedder, "green tea", metadata={"source": "email"})
    assert contents(results) == ["Some coffee once, and maybe tea."]


# ---- isolation ----------------------------------------------------------------------


def test_only_the_clients_own_memories(memories, embedder, embed_all):
    memories.create("alice", "Alice drinks tea.")
    memories.create("bob", "Bob drinks tea, tea, tea.")
    embed_all()

    for client, expected in (("alice", "Alice drinks tea."), ("bob", "Bob drinks tea, tea, tea.")):
        results = search(memories, embedder, "tea drinks", client=client)
        assert contents(results) == [expected]
        assert {h.memory.client_id for h in results.hits} == {client}


def add_embedded_chunks(conn, client_id, vectors):
    """Bulk-insert one embedded single-chunk memory per vector for client_id (SQL only)."""
    with conn.transaction():
        conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
        conn.execute(
            """
            WITH v AS (
                SELECT g, vec FROM unnest(%s::text[]) WITH ORDINALITY AS t(vec, g)
            ), m AS (
                INSERT INTO memories (client_id, content, content_hash, status)
                SELECT %s, 'filler ' || g, sha256(('filler ' || g)::bytea), 'ready' FROM v
                RETURNING id, content
            )
            INSERT INTO memory_chunks (memory_id, chunk_index, client_id, content,
                                       embedding, embedding_model)
            SELECT m.id, 0, %s, m.content, v.vec::halfvec, %s
            FROM m JOIN v ON m.content = 'filler ' || v.g
            """,
            ([to_halfvec(v) for v in vectors], client_id, client_id, MODEL),
        )


def vectors_about(embedder, word, count):
    """`count` different vectors about one concept, like many distinct memories."""
    return [embedder.embed(f"{word} note {i}").vector for i in range(count)]


def test_many_closer_chunks_of_other_clients_dont_hide_the_clients_own(
    memories, embedder, embed_all, migrated_database
):
    memories.create("alice", "Green tea, every day.")
    embed_all()
    query_vector = embedder.embed("tea").vector
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        add_embedded_chunks(conn, "bob", vectors_about(embedder, "tea", 1000))  # all closer
        conn.execute("ANALYZE memory_chunks")

    results = memories.search("alice", "zzz", query_vector, MODEL, 10)
    assert contents(results) == ["Green tea, every day."]


def test_hnsw_iterative_scan_finds_a_clients_rows_among_many_others(
    memories, embedder, owner_database_url
):
    """The pgvector behaviour search relies on when PostgreSQL picks the HNSW index:
    with iterative scans (as search sets them), filtering to one client still returns
    its rows; without, the ef_search nearest rows are all another client's."""
    vector = embedder.embed("tea").vector
    # As the owner: dropping an index (rolled back below) needs it.
    with psycopg.connect(owner_database_url, autocommit=True) as conn:
        add_embedded_chunks(conn, "bob", vectors_about(embedder, "tea", 1000))
        add_embedded_chunks(conn, "alice", vectors_about(embedder, "football", 5))  # farther
        with conn.transaction(force_rollback=True):  # the DROP INDEX below is undone
            conn.execute("SELECT set_config('memcisive.client_id', 'alice', true)")
            conn.execute("DROP INDEX memory_chunks_client_model")  # leave only HNSW
            conn.execute("SET LOCAL enable_seqscan = off")
            conn.execute("SET LOCAL enable_bitmapscan = off")
            conn.execute("SET LOCAL hnsw.ef_search = 40")
            # Off was the default before pgvector 1.0 (1.0 defaults to strict_order).
            conn.execute("SET LOCAL hnsw.iterative_scan = off")
            query = (
                "SELECT memory_id FROM memory_chunks WHERE client_id = 'alice' "
                "ORDER BY embedding <=> %s::halfvec LIMIT 10"
            )
            plan = " ".join(r[0] for r in conn.execute("EXPLAIN " + query, (to_halfvec(vector),)))
            if "memory_chunks_embedding" not in plan:
                pytest.skip(f"planner did not choose HNSW: {plan}")
            without = conn.execute(query, (to_halfvec(vector),)).fetchall()
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            with_iterative = conn.execute(query, (to_halfvec(vector),)).fetchall()
    assert len(without) < 5  # the problem: ef_search candidates are all bob's
    assert len(with_iterative) == 5


# ---- review additions -------------------------------------------------------------


def test_row_level_security_backs_up_search(memories, embedder, embed_all, monkeypatch):
    """Even if search were asked for alice while acting as bob (a bug), it sees nothing:
    every condition says alice, but the database only shows bob's rows."""
    memories.create("alice", "Alice drinks tea.")
    embed_all()
    acting_as_bob = memories._as_client.__func__

    monkeypatch.setattr(type(memories), "_as_client",
                        lambda self, client_id: acting_as_bob(self, "bob"))
    assert search(memories, embedder, "tea drinks").hits == []


def test_failed_memories_are_still_found_by_keyword(memories, embedder, embed_all):
    from fakes import rejected

    embedder.fail_next(rejected())
    memory = memories.create("alice", "Tea that Bedrock rejected.").memory
    embed_all()
    assert memories.get("alice", memory.id).status == "failed"
    [hit] = search(memories, embedder, "tea").hits
    assert hit.memory.status == "failed"


def test_results_are_stable(memories, embedder, embed_all):
    for i in range(8):
        memories.create("alice", "Same tea note.")  # identical: ties everywhere
    embed_all()
    first = [h.memory.id for h in search(memories, embedder, "tea").hits]
    assert len(first) == 8
    for _ in range(3):
        assert [h.memory.id for h in search(memories, embedder, "tea").hits] == first


def test_a_memory_matching_in_several_chunks_appears_once(memories, embedder, embed_all):
    text = "\n\n".join([
        "Espresso is the user's favourite coffee. " * 25,  # meaning and keywords
        "Unrelated notes about the garden and coffee beans. " * 25,  # keywords only
    ])
    memory = memories.create("alice", text).memory
    assert len(memories.chunks("alice", memory.id)) >= 2
    embed_all()
    hits = search(memories, embedder, "coffee").hits
    assert [h.memory.id for h in hits] == [memory.id]


@pytest.mark.parametrize("query", ["日本語のメモ", "café crème", "🍵🍵", "naïve résumé", "a" * 1000])
def test_unusual_queries_do_not_fail(memories, embedder, embed_all, query):
    memories.create("alice", "Café crème every morning.")
    embed_all()
    search(memories, embedder, query)
    search(memories, embedder, query, vector=False)
