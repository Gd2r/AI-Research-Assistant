"""
Download a reproducible set of open-access computer vision papers from arXiv.

Only papers whose primary category is cs.CV and whose arXiv license allows
redistribution (CC BY, CC BY-SA, CC0) are kept, so the text passages derived
from them can be published alongside this repository.

Usage:
    python src/download_papers.py --n-papers 40

Outputs:
    data/<arxiv_id>.pdf   (git-ignored)
    data/papers.json      (manifest: id, title, license, url)
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
ALLOWED_LICENSES = (
    "creativecommons.org/licenses/by/4.0",
    "creativecommons.org/licenses/by-sa/4.0",
    "creativecommons.org/publicdomain/zero/1.0",
)
USER_AGENT = "ai-research-assistant-dataset-builder/1.0"
DELAY_SECONDS = 3  # arXiv asks for at most one request every 3 seconds


def http_get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_candidates(date_from, date_to, max_results):
    query = f"cat:cs.CV AND submittedDate:[{date_from} TO {date_to}]"
    params = urllib.parse.urlencode({
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "ascending",
    })
    feed = ET.fromstring(http_get(f"{API_URL}?{params}"))
    papers = []
    for entry in feed.findall(f"{ATOM}entry"):
        primary = entry.find(f"{ARXIV}primary_category").attrib["term"]
        if primary != "cs.CV":
            continue
        abs_url = entry.find(f"{ATOM}id").text.strip().replace("http://", "https://", 1)
        arxiv_id = abs_url.rsplit("/abs/", 1)[1]
        title = " ".join(entry.find(f"{ATOM}title").text.split())
        papers.append({"id": arxiv_id, "title": title, "abs_url": abs_url})
    return papers


def get_license(abs_url):
    html = http_get(abs_url).decode("utf-8", errors="ignore")
    match = re.search(r'href="(https?://(?:creativecommons\.org|arxiv\.org/licenses)/[^"]+)"', html)
    return match.group(1) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-papers", type=int, default=40)
    parser.add_argument("--date-from", default="202403010000", help="arXiv submittedDate lower bound (YYYYMMDDHHMM)")
    parser.add_argument("--date-to", default="202403312359", help="arXiv submittedDate upper bound (YYYYMMDDHHMM)")
    parser.add_argument("--max-candidates", type=int, default=400)
    parser.add_argument("--max-pdf-mb", type=float, default=15.0)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    manifest_path = os.path.join(DATA_DIR, "papers.json")

    print(f"Querying arXiv for cs.CV papers submitted {args.date_from}..{args.date_to}")
    candidates = list_candidates(args.date_from, args.date_to, args.max_candidates)
    print(f"{len(candidates)} cs.CV-primary candidates")

    kept = []
    for paper in candidates:
        if len(kept) >= args.n_papers:
            break
        time.sleep(DELAY_SECONDS)
        license_url = get_license(paper["abs_url"])
        if not license_url or not any(l in license_url for l in ALLOWED_LICENSES):
            print(f"  skip {paper['id']} (license: {license_url})")
            continue

        pdf_url = paper["abs_url"].replace("/abs/", "/pdf/")
        pdf_path = os.path.join(DATA_DIR, paper["id"].replace("/", "_") + ".pdf")
        if not os.path.exists(pdf_path):
            time.sleep(DELAY_SECONDS)
            pdf_bytes = http_get(pdf_url)
            if len(pdf_bytes) > args.max_pdf_mb * 1e6:
                print(f"  skip {paper['id']} (PDF {len(pdf_bytes) / 1e6:.1f} MB)")
                continue
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)

        kept.append({**paper, "pdf_url": pdf_url, "license": license_url,
                     "pdf_file": os.path.basename(pdf_path)})
        print(f"  [{len(kept)}/{args.n_papers}] {paper['id']} {paper['title'][:70]}")

    with open(manifest_path, "w") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(kept)} papers to {DATA_DIR} and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
