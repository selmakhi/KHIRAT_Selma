"""BM25 FROM SCRATCH.

BM25(d,q) = Σ_{t∈q} IDF(t) · f(t,d)(k1+1) / ( f(t,d) + k1(1 - b + b·|d|/avgdl) )
IDF(t)    = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )      (ln, toujours > 0)

Convention requête : un terme répété dans la requête est compté autant de fois
qu'il apparaît (somme sur les tokens de la requête, pas sur l'ensemble).
Un terme absent du corpus a f(t,d)=0 pour tout d : contribution nulle.
"""
import math


def corpus_statistics(docs_tokens):
    """N, longueurs, avgdl et df de chaque terme du corpus."""
    n = len(docs_tokens)
    lengths = {d: len(toks) for d, toks in docs_tokens.items()}
    avgdl = sum(lengths.values()) / n if n else 0.0
    df = {}
    for toks in docs_tokens.values():
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    return {"N": n, "doc_lengths": lengths, "avgdl": avgdl, "df": df}


def bm25_idf(term, stats):
    n, df = stats["N"], stats["df"].get(term, 0)
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def bm25_score(query_tokens, document_tokens, corpus_stats, k1=1.5, b=0.75):
    """Score BM25 d'un document pour une requête (listes de tokens)."""
    dl = len(document_tokens)
    avgdl = corpus_stats["avgdl"]
    if dl == 0 or avgdl == 0:
        return 0.0  # document vide : aucun terme, score nul
    freqs = {}
    for t in document_tokens:
        freqs[t] = freqs.get(t, 0) + 1
    norm = k1 * (1 - b + b * dl / avgdl)
    score = 0.0
    for t in query_tokens:  # répétitions comptées
        f = freqs.get(t, 0)
        if f == 0:
            continue
        score += bm25_idf(t, corpus_stats) * f * (k1 + 1) / (f + norm)
    return score


def bm25_rank_scores(query_tokens, docs_tokens, corpus_stats, k1=1.5, b=0.75):
    """{doc_id: score} pour tout le corpus."""
    return {d: bm25_score(query_tokens, toks, corpus_stats, k1, b)
            for d, toks in docs_tokens.items()}
