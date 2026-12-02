import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import evaluate_retrieval


class FakeModel:
    """Maps each text to a fixed unit vector so ranks are known in advance."""

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts, **kwargs):
        return np.array([self.vectors[t] for t in texts], dtype="float32")


def unit(*v):
    v = np.array(v, dtype="float32")
    return v / np.linalg.norm(v)


CORPUS = [
    {"chunk_id": "a", "text": "chunk a"},
    {"chunk_id": "b", "text": "chunk b"},
    {"chunk_id": "c", "text": "chunk c"},
]
VECTORS = {
    "chunk a": unit(1, 0, 0),
    "chunk b": unit(0, 1, 0),
    "chunk c": unit(0, 0, 1),
    "q1": unit(1, 0.1, 0),     # closest to a          -> gold a at rank 1
    "q2": unit(0.9, 0.5, 0),   # a first, b second     -> gold b at rank 2
    "q3": unit(1, 0.5, 0.2),   # a, b, c               -> gold c at rank 3
}


def test_recall_and_mrr():
    m = evaluate_retrieval(FakeModel(VECTORS), ["q1", "q2", "q3"], ["a", "b", "c"], CORPUS, k_values=(1, 2, 3))
    assert m["Recall@1"] == pytest.approx(1 / 3)
    assert m["Recall@2"] == pytest.approx(2 / 3)
    assert m["Recall@3"] == pytest.approx(1.0)
    assert m["MRR"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert m["corpus_size"] == 3


def test_missing_gold_chunk_raises():
    with pytest.raises(ValueError):
        evaluate_retrieval(FakeModel(VECTORS), ["q1"], ["not-in-corpus"], CORPUS)


def test_paired_bootstrap_detects_clear_improvement():
    from src.evaluate import paired_bootstrap
    worse = [5] * 50
    better = [1] * 50
    comp = paired_bootstrap(worse, better, n_resamples=500)
    assert comp["MRR"]["delta"] == pytest.approx(1 - 1 / 5)
    assert comp["MRR"]["ci95"][0] > 0
    assert comp["questions_improved"] == 50 and comp["questions_worse"] == 0


def test_paired_bootstrap_identical_models():
    from src.evaluate import paired_bootstrap
    ranks = [1, 2, 3, 4, 5] * 10
    comp = paired_bootstrap(ranks, ranks, n_resamples=500)
    assert comp["MRR"]["delta"] == 0
    assert comp["MRR"]["ci95"] == [0.0, 0.0]
