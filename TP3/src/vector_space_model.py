"""Modèle vectoriel : TF-IDF FROM SCRATCH + classement par cosinus.

Conventions (énoncé du TP) :
    TF(t,d)     = fréquence brute
    IDF(t)      = ln(N / df(t))            (logarithme népérien)
    TF-IDF(t,d) = TF(t,d) * IDF(t)
Les termes de la requête absents du vocabulaire sont ignorés (poids 0).
"""
import math

from .similarity import cosine_similarity


def build_vocabulary(docs_tokens):
    """Vocabulaire à ordre stable : tri alphabétique."""
    return sorted({t for toks in docs_tokens.values() for t in toks})


def document_frequencies(vocab, docs_tokens):
    """df(t) = nombre de documents contenant t."""
    sets = [set(toks) for toks in docs_tokens.values()]
    return {t: sum(1 for s in sets if t in s) for t in vocab}


def compute_idf(df, n_docs):
    """IDF(t) = ln(N / df(t)). df(t) > 0 garanti pour les termes du vocabulaire."""
    return {t: math.log(n_docs / d) for t, d in df.items() if d > 0}


def tf_vector(tokens, vocab):
    """Fréquences brutes alignées sur le vocabulaire ; hors-vocabulaire ignoré."""
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return [counts.get(t, 0) for t in vocab]


def tfidf_vector(tokens, vocab, idf):
    """Vecteur TF-IDF (même fonction pour documents et requête)."""
    return [tf * idf[t] for tf, t in zip(tf_vector(tokens, vocab), vocab)]


def build_tfidf_matrix(docs_tokens, vocab, idf):
    """{doc_id: vecteur TF-IDF}."""
    return {d: tfidf_vector(toks, vocab, idf) for d, toks in docs_tokens.items()}


def score_query(query_tokens, docs_tokens):
    """Pipeline complet : retourne (vocab, df, idf, matrix, q_vec, scores)."""
    vocab = build_vocabulary(docs_tokens)
    df = document_frequencies(vocab, docs_tokens)
    idf = compute_idf(df, len(docs_tokens))
    matrix = build_tfidf_matrix(docs_tokens, vocab, idf)
    q_vec = tfidf_vector(query_tokens, vocab, idf)
    scores = {d: cosine_similarity(q_vec, v) for d, v in matrix.items()}
    return vocab, df, idf, matrix, q_vec, scores
