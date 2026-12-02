"""Cross-encoder reranking (day 6): re-score a wider set of retrieved chunks by
reading the question and each chunk together, and keep the best.

The bi-encoder behind retrieval.retrieve embeds the question and each chunk
separately, which is fast enough to search the whole index but can miss how well
a chunk actually answers the question. A cross-encoder reads each (question,
chunk) pair jointly: too slow to run over the index, cheap over a few dozen
candidates. Off by default (config.RERANK); rag.search applies it.
"""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from chattfinch import config


@lru_cache(maxsize=1)
def get_model() -> CrossEncoder:
    return CrossEncoder(config.RERANK_MODEL)


def scores(query: str, texts: list[str]) -> list[float]:
    """The cross-encoder's relevance score for each text (higher is better; the
    scale is the model's own, not a probability or a cosine similarity)."""
    if not texts:
        return []
    return [float(s) for s in get_model().predict([(query, text) for text in texts],
                                                  show_progress_bar=False)]


def rerank(query: str, hits: list[dict], k: int) -> list[dict]:
    """The `k` hits the cross-encoder rates best for `query`, best first. Each is
    the hit with a "rerank_score" added; its "score" (cosine similarity, which the
    bot shows) is unchanged. The chunk text includes its header (bird and section),
    so the model sees which bird a chunk is about."""
    rated = [{**hit, "rerank_score": score}
             for hit, score in zip(hits, scores(query, [hit["text"] for hit in hits]))]
    return sorted(rated, key=lambda hit: hit["rerank_score"], reverse=True)[:k]
