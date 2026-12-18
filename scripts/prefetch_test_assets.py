"""Download the model and corpora the test suite needs, so tests can run offline.

Honours HF_HOME and NLTK_DATA. Run once on a fresh machine, then run pytest
with HF_HUB_OFFLINE=1.
"""

import os
import sys
from pathlib import Path

import nltk
from sentence_transformers import SentenceTransformer

# Scripts run with scripts/ on sys.path; config.py lives at the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

NLTK_PACKAGES = ("punkt", "punkt_tab", "stopwords")


def nltk_download_dir() -> str | None:
    """First NLTK_DATA entry (created if absent), else None for NLTK's default.

    nltk.download() without download_dir silently falls back to ~/nltk_data when
    the NLTK_DATA directory does not exist yet.
    """
    raw = os.environ.get("NLTK_DATA", "")
    first = raw.split(os.pathsep)[0] if raw else ""
    if not first:
        return None
    Path(first).mkdir(parents=True, exist_ok=True)
    return first


def main() -> int:
    download_dir = nltk_download_dir()
    SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"fetched embedding model {config.EMBEDDING_MODEL}")
    for package in NLTK_PACKAGES:
        if not nltk.download(package, download_dir=download_dir, quiet=True):
            print(f"failed to download NLTK package {package}", file=sys.stderr)
            return 1
        print(f"fetched NLTK package {package}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
