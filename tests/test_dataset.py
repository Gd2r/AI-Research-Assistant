import json
import os
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.build_dataset import clean_paper_text, is_prose, split_and_save


def make_pairs(n):
    return [{"question": f"q{i}", "answer": f"a{i}", "chunk_id": f"p#{i}", "paper_id": "p"} for i in range(n)]


def run_split(tmp_path, n=100, seed=42, test_fraction=0.2):
    split_and_save(make_pairs(n), random.Random(seed), test_fraction, str(tmp_path))
    train = json.load(open(tmp_path / "qa_train.json"))
    test = json.load(open(tmp_path / "qa_test.json"))
    return train, test


def test_split_sizes_and_disjoint(tmp_path):
    train, test = run_split(tmp_path)
    assert len(train) == 80 and len(test) == 20
    train_ids = {p["chunk_id"] for p in train}
    test_ids = {p["chunk_id"] for p in test}
    assert not train_ids & test_ids, "a test chunk leaked into the training set"
    assert len(train_ids | test_ids) == 100


def test_split_is_reproducible(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert run_split(tmp_path / "a") == run_split(tmp_path / "b")


def test_split_changes_with_seed(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, test_a = run_split(tmp_path / "a", seed=1)
    _, test_b = run_split(tmp_path / "b", seed=2)
    assert [p["chunk_id"] for p in test_a] != [p["chunk_id"] for p in test_b]


def test_clean_paper_text_drops_references_and_hyphenation():
    body = "We propose a new detec-\ntion method. " * 50
    text = body + "\nReferences\n[1] Some cited paper. 2020."
    cleaned = clean_paper_text(text)
    assert "detection" in cleaned and "detec- tion" not in cleaned
    assert "Some cited paper" not in cleaned


def test_is_prose_rejects_tables():
    prose = " ".join(["the model learns robust visual features from images"] * 20)
    table = " ".join(["0.81 0.79 76.3 12.4 | 55.1"] * 30)
    assert is_prose(prose, min_words=100)
    assert not is_prose(table, min_words=100)
    assert not is_prose("too short", min_words=100)


def test_reference_lists_are_not_prose():
    refs = " ".join(
        f"[{i}] A. Author, B. Author, et al. A paper title. In Proceedings of CVPR, pages 1-9, 20{10 + i % 10}."
        for i in range(12)
    )
    assert not is_prose(refs, min_words=50)
