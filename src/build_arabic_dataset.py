"""
Build an Arabic retrieval evaluation set from Arabic Wikipedia.

Source: the official Wikipedia dump published on the Hugging Face Hub
(wikimedia/wikipedia, config 20231101.ar, CC BY-SA 4.0). Download the parquet
shards once, for example:

    hf download wikimedia/wikipedia --repo-type dataset \
        --include "20231101.ar/*" --local-dir /path/to/arwiki

Articles about computer vision / machine learning are selected by counting
Arabic domain terms. Their text is chunked, one Arabic question per sampled
chunk is generated with doc2query/msmarco-arabic-mt5-base-v1, and the pairs are
split 80/20 with a fixed seed -- the same procedure as the English set.

Usage:
    python src/build_arabic_dataset.py --wiki-dir /path/to/arwiki/20231101.ar

Outputs (data/arabic/): articles.json, corpus.json, qa_pairs.json,
qa_train.json, qa_test.json
"""
import argparse
import glob
import os
import random
import re
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, SEED
from chunk_text import chunk_text
from build_dataset import generate_questions, save_json, split_and_save

ARABIC_DIR = os.path.join(DATA_DIR, "arabic")
QGEN_MODEL = "doc2query/msmarco-arabic-mt5-base-v1"
# paraphrase-multilingual-MiniLM-L12-v2 truncates at 128 word-pieces. Measured: an
# 80-word Arabic chunk is 148 word-pieces at the median, so most chunks lose their
# last ~15% for every model alike (a smaller chunk size is a possible improvement).
CHUNK_SIZE = 80
DOMAIN_TERMS = [
    "رؤية حاسوبية", "الرؤية الحاسوبية", "رؤية الحاسوب", "معالجة الصور", "معالجة الصورة",
    "تعلم عميق", "التعلم العميق", "تعلم آلي", "التعلم الآلي", "تعلم الآلة",
    "شبكة عصبونية", "الشبكات العصبونية", "شبكة عصبية", "الشبكات العصبية",
    "التعرف على الوجه", "التعرف على الوجوه", "التعرف على الأنماط", "التعرف الضوئي",
    "كشف الأجسام", "اكتشاف الأجسام", "تجزئة الصور", "تصنيف الصور",
    "الصورة الرقمية", "الصور الرقمية", "ذكاء اصطناعي", "الذكاء الاصطناعي",
]
ARABIC_WORD = re.compile(r"^[؀-ۿ]+[.,،؛:]?$")


def domain_score(text):
    return sum(text.count(t) for t in DOMAIN_TERMS)


def is_arabic_prose(chunk, min_words):
    words = chunk.split()
    if len(words) < min_words:
        return False
    return sum(1 for w in words if ARABIC_WORD.match(w)) / len(words) >= 0.75


def select_articles(wiki_dir, n_articles, min_words, min_score):
    import pandas as pd

    rows = []
    for path in sorted(glob.glob(os.path.join(wiki_dir, "*.parquet"))):
        df = pd.read_parquet(path, columns=["id", "url", "title", "text"])
        for r in df.itertuples(index=False):
            if len(r.text.split()) < min_words:
                continue
            score = domain_score(r.text)
            if score >= min_score:
                rows.append({"id": r.id, "title": r.title, "url": r.url, "score": score, "text": r.text})
        print(f"  scanned {os.path.basename(path)}: {len(rows)} matching articles so far", flush=True)
    # Rank by term density so long general articles (e.g. countries) don't win on length alone.
    rows.sort(key=lambda r: r["score"] / len(r["text"].split()) * 1000, reverse=True)
    return rows[:n_articles]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wiki-dir", required=True, help="folder with the 20231101.ar parquet shards")
    parser.add_argument("--n-articles", type=int, default=60)
    parser.add_argument("--min-article-words", type=int, default=400)
    parser.add_argument("--min-score", type=int, default=8, help="minimum number of domain-term hits")
    parser.add_argument("--n-pairs", type=int, default=400)
    parser.add_argument("--max-per-article", type=int, default=15)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    articles = select_articles(args.wiki_dir, args.n_articles, args.min_article_words, args.min_score)
    print(f"Selected {len(articles)} articles")
    save_json([{k: a[k] for k in ("id", "title", "url", "score")} | {"license": "CC BY-SA 4.0"}
               for a in articles], "articles.json", ARABIC_DIR)

    corpus = []
    for a in articles:
        for i, chunk in enumerate(chunk_text(" ".join(a["text"].split()), chunk_size=CHUNK_SIZE)):
            corpus.append({"chunk_id": f"arwiki-{a['id']}#{i}", "paper_id": f"arwiki-{a['id']}", "text": chunk})
    save_json(corpus, "corpus.json", ARABIC_DIR)

    rng = random.Random(args.seed)
    per_article = {}
    for c in corpus:
        if is_arabic_prose(c["text"], min_words=60):
            per_article.setdefault(c["paper_id"], []).append(c)
    capped = [c for chunks in per_article.values()
              for c in rng.sample(chunks, min(args.max_per_article, len(chunks)))]
    sample = rng.sample(capped, min(args.n_pairs, len(capped)))
    print(f"{len(corpus)} chunks in corpus, {len(capped)} eligible after cap, sampling {len(sample)}")

    questions = generate_questions([c["text"] for c in sample], seed=args.seed,
                                   qgen_model=QGEN_MODEL, min_words=3)
    pairs = [{"question": q, "answer": c["text"], "chunk_id": c["chunk_id"], "paper_id": c["paper_id"]}
             for q, c in zip(questions, sample) if q]
    save_json(pairs, "qa_pairs.json", ARABIC_DIR)
    split_and_save(pairs, rng, args.test_fraction, ARABIC_DIR)


if __name__ == "__main__":
    main()
