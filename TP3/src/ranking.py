"""Classement déterministe : score décroissant, puis doc_id croissant."""
import csv
from pathlib import Path


def _id_key(doc_id):
    return (len(doc_id), doc_id)  # D2 < D10


def rank_documents(scores, top_k=None, ndigits=10):
    """[(doc_id, score)] triés. Les scores sont arrondis (ndigits) avant
    comparaison pour que des égalités théoriques ne soient pas cassées par
    le bruit flottant ; ex æquo -> doc_id croissant."""
    items = [(d, round(s, ndigits)) for d, s in scores.items()]
    items.sort(key=lambda x: (-x[1], _id_key(x[0])))
    return items[:top_k] if top_k else items


def write_csv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
