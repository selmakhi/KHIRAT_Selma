import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import load_corpus, preprocess_corpus  # noqa: E402

DOCS = preprocess_corpus(load_corpus())
