"""Semantic retrieval over the vector store, and neighbor expansion of the hits."""

from functools import lru_cache

import chromadb

from chattfinch import config, embedding, index

MIN_OVERLAP_CHARS = 15  # shorter repeats at a chunk boundary are coincidence, not overlap


@lru_cache(maxsize=1)
def _default_collection() -> chromadb.Collection:
    return index.open_collection()


def warm_up() -> None:
    """Load the embedding model (and the reranker, if config.RERANK is on) and open
    the index now, instead of on the first query. Raises what index.open_collection
    raises if the index is missing or was built with another model."""
    embedding.get_model()
    if config.RERANK:
        from chattfinch import rerank  # loads only when it's used
        rerank.get_model()
    _default_collection()


def retrieve(query: str, k: int = 5, species_filter: str | list[str] | None = None,
             collection: chromadb.Collection | None = None) -> list[dict]:
    """The `k` chunks most similar to `query`, best first.

    `species_filter` is a species code or list of codes: only those species'
    chunks are searched (day 4 uses this once a name in the query is resolved).
    Each hit is {"id", "text", "score", "metadata"}; `score` is cosine similarity
    (1.0 = identical direction), `metadata` has species_code, common_name,
    scientific_name, source, section, url, chunk_index and n_tokens.
    """
    if not query.strip():
        raise ValueError("Empty query")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    where = None
    if species_filter is not None:
        codes = [species_filter] if isinstance(species_filter, str) else list(species_filter)
        if not codes:
            return []
        where = {"species_code": {"$in": codes}}
    collection = collection or _default_collection()
    result = collection.query(query_embeddings=embedding.embed([query]).tolist(), n_results=k,
                              where=where, include=["documents", "metadatas", "distances"])
    return [{"id": id_, "text": text, "score": 1.0 - distance, "metadata": metadata}
            for id_, text, metadata, distance in zip(result["ids"][0], result["documents"][0],
                                                     result["metadatas"][0], result["distances"][0])]


def merge_bodies(first: str, second: str) -> str:
    """Two consecutive chunk bodies of one section as one text. The chunker repeats
    a short boundary sentence at the start of the next chunk (chunking.pack); that
    repeat is dropped so the merged text reads once through."""
    longest = min(len(first), len(second))
    for size in range(longest, MIN_OVERLAP_CHARS - 1, -1):
        if (first.endswith(second[:size])
                and (size == len(second) or second[size] == " ")
                and (size == len(first) or first[-size - 1] == " ")):
            return first + second[size:]
    return f"{first} {second}"


def _section_chunks(collection: chromadb.Collection, species_code: str,
                    section: str) -> dict[int, dict]:
    """Every chunk of one section, by chunk_index, as {"id", "text", "metadata"}."""
    found = collection.get(where={"$and": [{"species_code": {"$eq": species_code}},
                                           {"section": {"$eq": section}}]},
                           include=["documents", "metadatas"])
    return {meta["chunk_index"]: {"id": id_, "text": text, "metadata": meta}
            for id_, text, meta in zip(found["ids"], found["documents"], found["metadatas"])}


def with_neighbors(hits: list[dict], max_chunks: int = config.CONTEXT_MAX_CHUNKS,
                   collection: chromadb.Collection | None = None) -> list[dict]:
    """The hits, each with its neighboring chunks from the same section, merged
    into passages that don't start or end mid-thought.

    A chunk can open with "the dangerous cables" while the sentence saying what
    made them dangerous ends the previous chunk; shown alone, it invites the model
    to fill the gap. So for each hit, best first, the chunk before it and then the
    chunk after it are added, until `max_chunks` chunks are in use. Consecutive
    chunks of a section are merged into one passage (one header, the boundary
    repeat dropped), ranked by its best hit: the hits are taken to be best first,
    which they are by similarity, or by the reranker's score when reranking is on.
    Each passage is a hit dict; its metadata is that of its first chunk, and its
    score is its best similarity score (what the bot shows).
    """
    if not hits:
        return []
    collection = collection or _default_collection()
    sections: dict[tuple[str, str], dict[int, dict]] = {}
    chosen: dict[tuple[str, str], dict[int, float | None]] = {}  # index -> score (None: neighbor)
    for hit in hits:
        meta = hit["metadata"]
        key = (meta["species_code"], meta["section"])
        chosen.setdefault(key, {})[meta["chunk_index"]] = hit["score"]
    used = len(hits)
    for hit in hits:
        meta = hit["metadata"]
        key = (meta["species_code"], meta["section"])
        if key not in sections:
            sections[key] = _section_chunks(collection, *key)
        for neighbor in (meta["chunk_index"] - 1, meta["chunk_index"] + 1):
            if used >= max_chunks:
                break
            if neighbor in sections[key] and neighbor not in chosen[key]:
                chosen[key][neighbor] = None
                used += 1

    hit_at = {(hit["metadata"]["species_code"], hit["metadata"]["section"],
               hit["metadata"]["chunk_index"]): hit for hit in hits}
    rank_of = {}  # (species, section, chunk_index) -> position among the hits
    for rank, hit in enumerate(hits):
        meta = hit["metadata"]
        rank_of.setdefault((meta["species_code"], meta["section"], meta["chunk_index"]), rank)
    passages = []
    for key, scores in chosen.items():
        indices = sorted(scores)
        runs, run = [], [indices[0]]
        for index_ in indices[1:]:
            if index_ == run[-1] + 1:
                run.append(index_)
            else:
                runs.append(run)
                run = [index_]
        runs.append(run)
        for run in runs:
            chunks = [sections[key].get(i) or hit_at[(*key, i)] for i in run]
            header, body = chunks[0]["text"].split("\n", 1)
            for chunk in chunks[1:]:
                body = merge_bodies(body, chunk["text"].split("\n", 1)[1])
            score = max(scores[i] for i in run if scores[i] is not None)
            best_rank = min(rank_of[(*key, i)] for i in run if scores[i] is not None)
            passages.append((best_rank, {
                "id": "+".join(chunk["id"] for chunk in chunks),
                "text": f"{header}\n{body}", "score": score,
                "metadata": dict(chunks[0]["metadata"])}))
    passages.sort(key=lambda item: item[0])
    return [passage for _, passage in passages]
