"""The cross-encoder reranker, with a fake model: no download needed."""

from chattfinch import rerank
from test_prompts import hit


class FakeCrossEncoder:
    """Scores a (query, text) pair by how many of the query's words the text holds."""

    def __init__(self):
        self.pairs = []

    def predict(self, pairs, show_progress_bar=False):
        self.pairs.extend(pairs)
        return [sum(word in text.lower() for word in query.lower().split())
                for query, text in pairs]


def test_rerank_orders_by_the_cross_encoder_keeps_k_and_keeps_the_similarity(monkeypatch):
    model = FakeCrossEncoder()
    monkeypatch.setattr(rerank, "get_model", lambda: model)
    hits = [hit(body="It nests on the ground.", code="a", score=0.9),
            hit(body="It eats seeds and insects.", code="b", score=0.5),
            hit(body="It eats seeds.", code="c", score=0.7)]
    best = rerank.rerank("eats seeds insects", hits, k=2)
    assert [h["metadata"]["species_code"] for h in best] == ["b", "c"]
    assert [h["rerank_score"] for h in best] == [3.0, 2.0]
    assert [h["score"] for h in best] == [0.5, 0.7]  # cosine similarity untouched
    # The model reads each chunk whole, header (bird and section) included.
    assert model.pairs[0] == ("eats seeds insects", hits[0]["text"])
    assert "rerank_score" not in hits[0]  # the input hits aren't modified


def test_rerank_of_nothing_loads_no_model(monkeypatch):
    def no_model():
        raise AssertionError("model loaded")
    monkeypatch.setattr(rerank, "get_model", no_model)
    assert rerank.rerank("q", [], k=6) == []
