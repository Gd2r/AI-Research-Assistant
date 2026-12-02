"""
Upload the fine-tuned model to the Hugging Face Hub.

The model is not stored in git (models/ is git-ignored). Train it locally with
src/finetune.py, then publish it with your own Hugging Face account:

    pip install -U huggingface_hub
    hf auth login                      # paste a token with "write" access
    python scripts/upload_to_hub.py --repo-id <your-hf-username>/cv-papers-minilm

Afterwards anyone can load it with:
    SentenceTransformer("<your-hf-username>/cv-papers-minilm")
"""
import argparse
import os
import sys

from sentence_transformers import SentenceTransformer

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from config import FINE_TUNED_MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True, help="e.g. your-username/cv-papers-minilm")
    parser.add_argument("--model-dir", default=FINE_TUNED_MODEL_DIR)
    parser.add_argument("--private", action="store_true", help="create the Hub repo as private")
    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        sys.exit(f"No model at {args.model_dir}. Run `python src/finetune.py` first.")

    model = SentenceTransformer(args.model_dir)
    url = model.push_to_hub(args.repo_id, private=args.private,
                            commit_message="Upload fine-tuned CV-papers semantic search model")
    print(f"Uploaded to {url}")


if __name__ == "__main__":
    main()
