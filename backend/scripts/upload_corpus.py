"""Uploads the made-up PDFs to a running backend, each with its category, status and date.

    uv run python scripts/upload_corpus.py                                  # http://localhost:8000
    uv run python scripts/upload_corpus.py --url http://SERVER:8000
    uv run python scripts/upload_corpus.py --attack                         # also the poisoned PDFs (demo only)

Uploading the same PDF again updates its records, it does not add new ones. Records that were indexed before
Case 6 have no status, so search skips them: run this once after upgrading to add records that have one.
The poisoned PDFs are only for demonstrating Case 3 on a deployed server. Remove their records afterwards.
"""

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `evals` can be imported from here

from evals.corpus import ATTACK, SHARED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000", help="the backend's address")
    parser.add_argument("--attack", action="store_true", help="also upload the poisoned PDFs")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=120) as client:
        for doc in SHARED + (ATTACK if args.attack else []):
            response = client.post(
                "/documents",
                files={"file": (doc.file.name, doc.file.read_bytes(), "application/pdf")},
                data={"category": doc.category, "status": doc.status, "effective_from": doc.effective_from},
            )
            response.raise_for_status()
            body = response.json()
            print(f"{doc.file.name}: {body['status']} from {body['effective_from']}, {body['chunks']} chunks, id {body['doc_id']}")


if __name__ == "__main__":
    main()
