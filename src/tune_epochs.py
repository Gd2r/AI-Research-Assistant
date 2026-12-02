"""
Choose the number of fine-tuning epochs WITHOUT touching the test set.

The train split is divided again (90/10, fixed seed) into a sub-train and a
validation set. A fresh model is fine-tuned on the sub-train set for each
candidate epoch count and scored on the validation questions against the full
corpus. Use the best epoch count for the final run of finetune.py.

Usage:
    python src/tune_epochs.py --epochs 1 2 4 8
"""
import argparse
import json
import os
import random
import shutil
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, MODEL_NAME, RESULTS_DIR, SEED
from evaluate import evaluate_retrieval, format_table, load_json
from finetune import finetune_model
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--data-dir", default=DATA_DIR, help="folder with qa_train.json and corpus.json")
    parser.add_argument("--base-model", default=MODEL_NAME)
    parser.add_argument("--output", default=os.path.join(RESULTS_DIR, "epoch_selection.json"))
    args = parser.parse_args()

    train = load_json(os.path.join(args.data_dir, "qa_train.json"))
    corpus = load_json(os.path.join(args.data_dir, "corpus.json"))
    rng = random.Random(SEED)
    train = train[:]
    rng.shuffle(train)
    n_val = round(len(train) * args.val_fraction)
    val, sub_train = train[:n_val], train[n_val:]
    questions, gold = [p["question"] for p in val], [p["chunk_id"] for p in val]
    print(f"sub-train {len(sub_train)} pairs, validation {len(val)} pairs, corpus {len(corpus)} chunks")

    rows = [("base (0 epochs)", evaluate_retrieval(SentenceTransformer(args.base_model), questions, gold, corpus))]
    tmp = tempfile.mkdtemp()
    try:
        for n in args.epochs:
            model = finetune_model(sub_train, output_path=os.path.join(tmp, f"ep{n}"), base_model=args.base_model, epochs=n)
            rows.append((f"{n} epochs", evaluate_retrieval(model, questions, gold, corpus)))
            print(format_table(rows))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    best = max(rows[1:], key=lambda r: r[1]["MRR"])
    print(f"\nBest on validation (by MRR): {best[0]}")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"base_model": args.base_model, "validation_pairs": len(val),
                   "results": {n: m for n, m in rows},
                   "best": best[0]}, f, indent=2)


if __name__ == "__main__":
    main()
