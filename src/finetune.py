"""
Fine-tune the embedding model on the TRAIN split only (data/qa_train.json).

Loss: MultipleNegativesRankingLoss -- each (question, gold chunk) pair is a
positive and the other chunks in the batch act as negatives.

Usage:
    python src/finetune.py --epochs 4
"""
import argparse
import json
import os
import sys

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.training_args import BatchSamplers

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_NAME, DATA_DIR, FINE_TUNED_MODEL_DIR, SEED


def finetune_model(train_pairs, output_path=FINE_TUNED_MODEL_DIR, base_model=MODEL_NAME,
                   epochs=4, batch_size=32, learning_rate=2e-5, seed=SEED):
    """Train `base_model` on (question, answer) pairs and save it to `output_path`."""
    train_dataset = Dataset.from_dict({
        "anchor": [p["question"] for p in train_pairs],
        "positive": [p["answer"] for p in train_pairs],
    })
    model = SentenceTransformer(base_model)
    loss = losses.MultipleNegativesRankingLoss(model)

    args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(os.path.dirname(output_path), "_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # avoid duplicate texts acting as false negatives
        seed=seed,
        save_strategy="no",
        logging_steps=10,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_dataset, loss=loss)
    print(f"Fine-tuning {base_model} on {len(train_pairs)} pairs for {epochs} epochs ...")
    trainer.train()
    model.save(output_path)
    print(f"Model saved to {output_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-file", default=os.path.join(DATA_DIR, "qa_train.json"))
    parser.add_argument("--output", default=FINE_TUNED_MODEL_DIR)
    parser.add_argument("--base-model", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    with open(args.train_file) as f:
        train_pairs = json.load(f)
    finetune_model(train_pairs, args.output, args.base_model, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
