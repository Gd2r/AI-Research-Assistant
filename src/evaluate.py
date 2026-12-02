"""
Evaluate retrieval quality on the held-out test set.

Each test question was generated from exactly one corpus chunk (its "gold"
chunk). The whole chunk corpus -- every chunk of every paper, not just the
answers -- is embedded and indexed, and for every question we look up the rank
of the gold chunk.

Metrics:
    Recall@k  share of questions whose gold chunk is in the top k results
    MRR       mean reciprocal rank of the gold chunk (over the full ranking)

Usage:
    python src/evaluate.py                       # base vs. fine-tuned model
    python src/evaluate.py --models all-MiniLM-L6-v2 models/fine_tuned_model
"""
import argparse
import json
import os
import sys

# Fix OpenMP conflict on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_NAME, DATA_DIR, FINE_TUNED_MODEL_DIR, RESULTS_DIR

K_VALUES = (1, 5, 10)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def evaluate_retrieval(model, questions, gold_ids, corpus, k_values=K_VALUES, batch_size=64):
    """Return Recall@k and MRR for `questions` retrieved against the full `corpus`."""
    chunk_ids = [c["chunk_id"] for c in corpus]
    position = {cid: i for i, cid in enumerate(chunk_ids)}
    missing = [g for g in gold_ids if g not in position]
    if missing:
        raise ValueError(f"{len(missing)} gold chunks are not in the corpus, e.g. {missing[0]}")

    doc_emb = model.encode([c["text"] for c in corpus], batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=False)
    q_emb = model.encode(questions, batch_size=batch_size,
                         normalize_embeddings=True, show_progress_bar=False)

    # Cosine similarity via inner product on normalized vectors; rank the whole corpus.
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(np.asarray(doc_emb, dtype="float32"))
    _, ranked = index.search(np.asarray(q_emb, dtype="float32"), len(corpus))

    gold_pos = np.array([position[g] for g in gold_ids])
    ranks = np.argmax(ranked == gold_pos[:, None], axis=1) + 1  # 1-based rank of the gold chunk

    metrics = {f"Recall@{k}": float(np.mean(ranks <= k)) for k in k_values}
    metrics["MRR"] = float(np.mean(1.0 / ranks))
    metrics["n_questions"] = len(questions)
    metrics["corpus_size"] = len(corpus)
    return metrics


def format_table(rows, k_values=K_VALUES):
    header = "| Model | " + " | ".join(f"Recall@{k}" for k in k_values) + " | MRR |"
    sep = "|---" * (len(k_values) + 2) + "|"
    lines = [header, sep]
    for name, m in rows:
        vals = " | ".join(f"{m[f'Recall@{k}']:.3f}" for k in k_values)
        lines.append(f"| {name} | {vals} | {m['MRR']:.3f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None,
                        help="model names or local paths (default: base model + fine-tuned model if present)")
    parser.add_argument("--test-file", default=os.path.join(DATA_DIR, "qa_test.json"))
    parser.add_argument("--corpus-file", default=os.path.join(DATA_DIR, "corpus.json"))
    parser.add_argument("--output", default=os.path.join(RESULTS_DIR, "results.json"))
    args = parser.parse_args()

    models = args.models or [MODEL_NAME] + ([FINE_TUNED_MODEL_DIR] if os.path.isdir(FINE_TUNED_MODEL_DIR) else [])
    test = load_json(args.test_file)
    corpus = load_json(args.corpus_file)
    questions = [p["question"] for p in test]
    gold_ids = [p["chunk_id"] for p in test]
    print(f"Test questions: {len(test)} | retrieval pool: {len(corpus)} chunks")

    rows = []
    for name in models:
        print(f"Evaluating {name} ...")
        metrics = evaluate_retrieval(SentenceTransformer(name), questions, gold_ids, corpus)
        rows.append((os.path.basename(os.path.normpath(name)), metrics))

    table = format_table(rows)
    print("\n" + table)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"test_file": os.path.relpath(args.test_file, os.path.dirname(DATA_DIR)),
                   "corpus_file": os.path.relpath(args.corpus_file, os.path.dirname(DATA_DIR)),
                   "results": {n: m for n, m in rows}}, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
