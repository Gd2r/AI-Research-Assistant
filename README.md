# AI Research Assistant – Semantic Search for Computer Vision Papers

![Build Status](https://github.com/Gd2r/AI-Research-Assistant/actions/workflows/test.yml/badge.svg)

Ask a question in plain language and get the most relevant passages from a collection of computer vision papers. It uses Sentence Transformer embeddings and FAISS search, includes a fine-tuning pipeline, and is evaluated on a held-out benchmark.

## Results

Benchmark: **600 question–passage pairs** from **40 open-access arXiv computer vision papers**, split 80/20 with a fixed seed (480 train / 120 test). Each test question is searched against the **full corpus of 1,468 chunks**, not just the answer passages, and scored by where its source passage ranks.

| Model | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (base) | 0.458 | 0.767 | 0.850 | 0.604 |
| Fine-tuned (8 epochs) | 0.525 | 0.858 | 0.908 | 0.669 |

**Fine-tuning helps on the held-out test set.** MRR +0.064 (95% CI [+0.012, +0.116]); Recall@5 +0.092 (95% CI [+0.033, +0.158]). Not significant at this test size: Recall@1 +0.067 (95% CI [-0.017, +0.150]); Recall@10 +0.058 (95% CI [+0.000, +0.117]). Paired bootstrap over the 120 test questions: the source chunk ranks higher after fine-tuning for 40 questions and lower for 29. The fine-tuned model was trained for 8 epochs, chosen on a validation slice of the train split.

### Arabic (multilingual model)

The same procedure on **400 Arabic question–passage pairs** from **60 Arabic Wikipedia articles** on AI, machine learning and computer vision (80 test questions, 795-chunk corpus). Arabic queries were generated with [doc2query/msmarco-arabic-mt5-base-v1](https://huggingface.co/doc2query/msmarco-arabic-mt5-base-v1). Chunks are 80 words. The multilingual model reads only the first 128 word-pieces, and a typical chunk is 148, so most chunks lose their last ~15% for every model alike.

| Model | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (English-only, reference) | 0.000 | 0.000 | 0.000 | 0.008 |
| paraphrase-multilingual-MiniLM-L12-v2 (base) | 0.250 | 0.487 | 0.625 | 0.361 |
| Multilingual, fine-tuned on Arabic train split (4 epochs) | 0.325 | 0.588 | 0.688 | 0.456 |

**Fine-tuning helps on Arabic (vs. the multilingual base model).** MRR +0.094 (95% CI [+0.035, +0.159]); Recall@5 +0.100 (95% CI [+0.025, +0.188]). Not significant at this test size: Recall@1 +0.075 (95% CI [+0.000, +0.163]); Recall@10 +0.062 (95% CI [-0.025, +0.163]). Paired bootstrap over the 80 test questions: the source chunk ranks higher after fine-tuning for 43 questions and lower for 14. The fine-tuned model was trained for 4 epochs, chosen on a validation slice of the train split.

Raw numbers: [`results/`](results/). The number of epochs was chosen on a validation slice of the training data, never on the test set ([`src/tune_epochs.py`](src/tune_epochs.py)).

### How the benchmark is built

1. **Papers:** [`src/download_papers.py`](src/download_papers.py) takes cs.CV papers submitted to arXiv in March 2024 and keeps only those under CC BY / CC BY-SA / CC0, so their text can be redistributed. The list is in [`data/papers.json`](data/papers.json).
2. **Corpus:** text is extracted with PyMuPDF, the reference list is dropped, and the rest is split into 150-word chunks: [`data/corpus.json`](data/corpus.json).
3. **Questions:** for a seeded sample of prose chunks, one search query is generated with the [doc2query](https://huggingface.co/doc2query/all-t5-base-v1) T5 model. Tables, reference lists and each paper's title/author block are excluded, and no paper contributes more than 25 chunks. **The answer is the original, unmodified chunk from the paper.** Every chunk, including the excluded ones, stays in the retrieval pool as a distractor.
4. **Split:** seeded 80/20 into [`data/qa_train.json`](data/qa_train.json) and [`data/qa_test.json`](data/qa_test.json). Fine-tuning only ever sees the train file.

**Limitations.** The queries are machine-generated and read like search queries (e.g. "Unit matching based on weights or activation values") rather than full questions. Some are generic, or are answered just as well by a neighbouring chunk. Every question has exactly one "correct" chunk, so the scores likely understate how useful the results are in practice. Both models are scored on the same questions, so the comparison between them is fair.

## Architecture

```mermaid
flowchart LR
    A[PDF papers] -->|PyMuPDF| B[Text]
    B -->|clean + 150-word chunks| C[Chunks]
    C -->|all-MiniLM-L6-v2<br/>or fine-tuned model| D[384-d embeddings]
    D --> E[(FAISS index)]
    Q[User question] -->|same model| QE[Query embedding]
    QE --> E
    E -->|top-k nearest chunks| R[Ranked passages<br/>in Streamlit]

    subgraph eval [Training and evaluation]
        P[QA pairs]
        T[Train]
        H[Held-out test]
        F[Fine-tuned model]
        M[Recall@k, MRR]
    end
    C -->|doc2query| P
    P -->|seed 42, 80%| T
    P -->|20%| H
    T -->|MultipleNegativesRankingLoss| F
    H -->|search full corpus| M
```

Details of each step are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Screenshot

![Streamlit app answering a question about computer vision papers](docs/screenshot.png)

## Setup & Usage

```bash
pip install -r requirements.txt
```

**Run the app** on the PDFs in `data/`:

```bash
python src/download_papers.py      # downloads the 40 benchmark papers (or add your own PDFs to data/)
streamlit run src/app.py
```

**Reproduce the results:**

```bash
python src/build_dataset.py        # corpus + QA pairs + 80/20 split (data/*.json are already committed)
python src/tune_epochs.py          # pick the epoch count on a validation slice of train
python src/finetune.py --epochs 8
python src/evaluate.py             # base vs. fine-tuned on the held-out test set -> results/results.json
```

**Arabic evaluation:**

```bash
hf download wikimedia/wikipedia --repo-type dataset --include "20231101.ar/*" --local-dir arwiki
python src/build_arabic_dataset.py --wiki-dir arwiki/20231101.ar
python src/tune_epochs.py --data-dir data/arabic --base-model paraphrase-multilingual-MiniLM-L12-v2 \
    --output results/epoch_selection_arabic.json
python src/finetune.py --base-model paraphrase-multilingual-MiniLM-L12-v2 \
    --train-file data/arabic/qa_train.json --output models/fine_tuned_model_ar --epochs 4
python src/evaluate.py --models all-MiniLM-L6-v2 paraphrase-multilingual-MiniLM-L12-v2 models/fine_tuned_model_ar \
    --test-file data/arabic/qa_test.json --corpus-file data/arabic/corpus.json --output results/results_arabic.json
```

The published numbers come from a CPU run. Training on other hardware or library versions can shift them slightly.

**Tests:** `pytest tests/` (also run by GitHub Actions on every push).

## Fine-tuned Model on Hugging Face

Model weights are not stored in git. After training, publish them with your own Hugging Face account:

```bash
hf auth login
python scripts/upload_to_hub.py --repo-id <your-username>/cv-papers-minilm
```

## Project Structure

```text
src/
  app.py                  Streamlit app
  extract_text.py         PDF -> text (PyMuPDF)
  chunk_text.py           text -> 150-word chunks
  embed_text.py           chunks -> embeddings
  store_embeddings.py     embeddings -> FAISS index
  search.py               query -> top-k chunks
  download_papers.py      fetch the CC-licensed arXiv papers
  build_dataset.py        corpus, QA pairs, train/test split
  build_arabic_dataset.py Arabic Wikipedia version of the benchmark
  finetune.py             fine-tune on the train split
  tune_epochs.py          choose epochs on a validation slice
  evaluate.py             Recall@k / MRR on the held-out test split
scripts/upload_to_hub.py  publish the model to the Hugging Face Hub
data/                     papers.json, corpus.json, qa_*.json (+ arabic/)
results/                  evaluation output (JSON)
tests/                    pytest suite
```

## Technologies

Python · PyTorch · Sentence Transformers · FAISS · Hugging Face Transformers · PyMuPDF · Streamlit · Pytest · GitHub Actions

## Data Licenses

The papers are CC BY 4.0 / CC BY-SA 4.0 licensed; titles and links are in `data/papers.json`. The Arabic passages come from Arabic Wikipedia (CC BY-SA 4.0); article links are in `data/arabic/articles.json`.
