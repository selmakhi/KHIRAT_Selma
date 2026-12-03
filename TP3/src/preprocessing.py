"""Prétraitement unique, partagé par TOUS les modèles (documents ET requêtes).

Règle de tokenisation documentée :
    1. mise en minuscules ;
    2. un token = une suite maximale de caractères [a-z0-9] ;
    3. aucun stemming, aucune lemmatisation, aucun retrait de stop-words.
"""
import csv
import re
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus.csv"


def preprocess(text):
    """Retourne la liste ordonnée des tokens (répétitions conservées).

    Gère les entrées vides / None : retourne [].
    """
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.lower())


def load_corpus(path=DEFAULT_CORPUS):
    """Charge le CSV (doc_id,text) -> dict {doc_id: texte brut}, ordre conservé."""
    with open(path, encoding="utf-8", newline="") as f:
        return {row["doc_id"]: row["text"] for row in csv.DictReader(f)}


def preprocess_corpus(corpus):
    """dict {doc_id: texte} -> dict {doc_id: [tokens]} (mêmes IDs)."""
    return {doc_id: preprocess(text) for doc_id, text in corpus.items()}
