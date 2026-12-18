"""Download the model and corpora the test suite needs, so tests can run offline.

Honours HF_HOME and NLTK_DATA. Run once on a fresh machine, then run pytest
with HF_HUB_OFFLINE=1.
"""

import sys
from pathlib import Path

import nltk
from sentence_transformers import SentenceTransformer

# Scripts run with scripts/ on sys.path; config.py lives at the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

NLTK_PACKAGES = ("punkt", "punkt_tab", "stopwords")


def main() -> int:
    SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"fetched embedding model {config.EMBEDDING_MODEL}")
    for package in NLTK_PACKAGES:
        if not nltk.download(package, quiet=True):
            print(f"failed to download NLTK package {package}", file=sys.stderr)
            return 1
        print(f"fetched NLTK package {package}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
