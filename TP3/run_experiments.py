"""Exécute toutes les expériences du TP3 et écrit les CSV dans report/results/.

Usage : python run_experiments.py
"""
import math
from pathlib import Path

from src.bm25 import bm25_rank_scores, bm25_score, corpus_statistics
from src.boolean_model import build_inverted_index, evaluate_query, sort_ids
from src.preprocessing import load_corpus, preprocess, preprocess_corpus
from src.ranking import rank_documents, write_csv
from src.similarity import (cosine_similarity, dice_similarity, dot_product,
                            jaccard_similarity, vector_norm)
from src.vector_space_model import score_query

RES = Path(__file__).resolve().parent / "report" / "results"
CORPUS = load_corpus()
DOCS = preprocess_corpus(CORPUS)
IDS = list(DOCS)
INDEX = build_inverted_index(DOCS)
SETS = {d: set(t) for d, t in DOCS.items()}
STATS = corpus_statistics(DOCS)


def fmt(ids):
    return "{" + ", ".join(sort_ids(ids)) + "}" if ids else "∅"


def title(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


# ------------------------------------------------------------------ Partie 1
def part1():
    title("PARTIE 1 — Modèle booléen")
    print("Index inversé :")
    for t in sorted(INDEX):
        print(f"  {t:<12} -> {fmt(INDEX[t])}")
    queries = ["machine AND learning", "retrieval AND systems", "machine OR retrieval",
               "search AND NOT learning", "(machine OR information) AND retrieval"]
    out = {}
    for q in queries:
        res, trace = evaluate_query(q, INDEX, IDS, return_trace=True)
        out[q] = (res, trace)
        print(f"\n  Q: {q:<42} -> {fmt(res)}")
        if q == queries[-1]:
            for i, (op, s) in enumerate(trace, 1):
                print(f"     étape {i}: {op:<18} = {fmt(s)}")
    print("\n  Terme absent : 'blockchain' ->", fmt(evaluate_query("blockchain", INDEX, IDS)),
          "| 'machine AND blockchain' ->", fmt(evaluate_query("machine AND blockchain", INDEX, IDS)))
    return out


# ------------------------------------------------------------------ Partie 2
def part2():
    title("PARTIE 2 — Similarités")
    A, B = {"machine", "learning", "data"}, {"machine", "retrieval", "data"}
    print(f"  Test A,B : Jaccard={jaccard_similarity(A, B):.4f} (attendu 2/4=0.5)"
          f" | Dice={dice_similarity(A, B):.4f} (attendu 4/6=0.6667)")
    X, Y = [1, 1, 0], [1, 0, 1]
    print(f"  Test cosinus X={X}, Y={Y} : X·Y={dot_product(X, Y)}, ||X||={vector_norm(X):.4f},"
          f" ||Y||={vector_norm(Y):.4f} -> cos={cosine_similarity(X, Y):.4f} (attendu 1/2)")
    q = {"machine", "learning", "retrieval"}
    rows, ranks = [], {}
    for name, fn in (("jaccard", jaccard_similarity), ("dice", dice_similarity)):
        scores = {d: fn(q, s) for d, s in SETS.items()}
        r = rank_documents(scores)
        ranks[name] = r
        print(f"\n  {name.capitalize()} (requête {sorted(q)}) — classement complet :")
        for i, (d, s) in enumerate(r, 1):
            print(f"    {i}. {d}  {s:.4f}" + ("   <- top 3" if i <= 3 else ""))
        rows += [(name, d, f"{s:.6f}", i) for i, (d, s) in enumerate(r, 1)]
    rows.append(("cosine_test", "X=[1,1,0];Y=[1,0,1]", f"{cosine_similarity(X, Y):.6f}", ""))
    write_csv(RES / "similarity_results.csv", ["measure", "doc_id", "score", "rank"], rows)
    return ranks


# ------------------------------------------------------------------ Partie 3
def sklearn_variants(query):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos
    texts = [CORPUS[d] for d in IDS]
    base = dict(lowercase=True, token_pattern=r"[a-z0-9]+", use_idf=True,
                smooth_idf=False, sublinear_tf=False, norm=None)
    v1 = TfidfVectorizer(**base)               # idf = ln(N/df) + 1
    m1 = v1.fit_transform(texts)
    s1 = [float(x) for x in sk_cos(v1.transform([query]), m1)[0]]
    v2 = TfidfVectorizer(**base)               # idf écrasé -> ln(N/df) exact
    v2.fit(texts)
    my_idf = [math.log(len(IDS) / sum(1 for s in SETS.values() if t in s))
              for t in v2.get_feature_names_out()]
    import numpy as np
    v2.idf_ = np.array(my_idf)
    m2 = v2.transform(texts)
    s2 = [float(x) for x in sk_cos(v2.transform([query]), m2)[0]]
    return v1, m1, dict(zip(IDS, s1)), v2, m2, dict(zip(IDS, s2))


def part3():
    title("PARTIE 3 — Modèle vectoriel TF-IDF")
    qtok = preprocess("machine learning retrieval")
    vocab, df, idf, matrix, qv, scores = score_query(qtok, DOCS)
    print(f"  Vocabulaire ({len(vocab)}) : {vocab}")
    print("\n  term           df   IDF=ln(N/df)")
    for t in vocab:
        print(f"  {t:<14} {df[t]:>2}   {idf[t]:.4f}")
    print("\n  Matrice TF-IDF (lignes=docs, colonnes=vocabulaire, 3 décimales) :")
    for d in IDS:
        print(f"  {d}: " + " ".join(f"{x:.3f}" for x in matrix[d]))
    print("\n  Vecteur requête :", {t: round(w, 4) for t, w in zip(vocab, qv) if w})
    r = rank_documents(scores)
    print("\n  Scores cosinus (from scratch) :")
    for i, (d, s) in enumerate(r, 1):
        print(f"    {i}. {d}  {s:.4f}" + ("   <- top 3" if i <= 3 else ""))

    v1, m1, s1, v2, m2, s2 = sklearn_variants("machine learning retrieval")
    r1, r2 = rank_documents(s1), rank_documents(s2)
    print("\n  sklearn (smooth_idf=False, norm=None) : idf = ln(N/df)+1")
    print("    vocab identique :", list(v1.get_feature_names_out()) == vocab)
    print("    idf sklearn['machine'] =", round(v1.idf_[list(v1.get_feature_names_out()).index('machine')], 4),
          "vs ln(8/3) =", round(idf['machine'], 4))
    print("    classement :", [(d, round(s, 4)) for d, s in r1])
    print("  sklearn + idf_ forcé à ln(N/df) :")
    print("    classement :", [(d, round(s, 4)) for d, s in r2])
    maxdiff = max(abs(a - b) for a, b in zip(
        [score for _, score in rank_documents(scores, ndigits=12)],
        [score for _, score in rank_documents(s2, ndigits=12)]))
    print("    écart max vs from-scratch :", f"{maxdiff:.2e}")

    rows = []
    rk = {d: i for i, (d, _) in enumerate(r, 1)}
    rk1 = {d: i for i, (d, _) in enumerate(r1, 1)}
    rk2 = {d: i for i, (d, _) in enumerate(r2, 1)}
    for d in IDS:
        rows.append((d, f"{scores[d]:.6f}", rk[d], f"{s1[d]:.6f}", rk1[d], f"{s2[d]:.6f}", rk2[d]))
    write_csv(RES / "tfidf_results.csv",
              ["doc_id", "cosine_scratch", "rank_scratch", "cosine_sklearn_idf+1",
               "rank_sklearn_idf+1", "cosine_sklearn_idf_forced", "rank_sklearn_idf_forced"], rows)
    write_csv(RES / "idf_table.csv", ["term", "df", "idf"], [(t, df[t], f"{idf[t]:.6f}") for t in vocab])
    write_csv(RES / "tfidf_matrix.csv", ["doc_id"] + vocab,
              [[d] + [f"{x:.4f}" for x in matrix[d]] for d in IDS])
    return dict(vocab=vocab, df=df, idf=idf, matrix=matrix, qv=qv, ranking=r, sk1=r1, sk2=r2, maxdiff=maxdiff)


# ------------------------------------------------------------------ Partie 4
def part4():
    title("PARTIE 4 — BM25")
    print(f"  N={STATS['N']}  avgdl={STATS['avgdl']:.4f}")
    print("  Longueurs :", STATS["doc_lengths"])
    print("  df        :", {t: STATS['df'][t] for t in ("machine", "learning", "retrieval")}, "(termes de la requête)")
    qtok = preprocess("machine learning retrieval")
    settings = [("référence", 1.5, 0.75), ("b=0", 1.5, 0.0), ("b=1", 1.5, 1.0),
                ("k1=0.5", 0.5, 0.75), ("k1=2.0", 2.0, 0.75)]
    rows, out = [], {}
    for name, k1, b in settings:
        sc = bm25_rank_scores(qtok, DOCS, STATS, k1, b)
        r = rank_documents(sc)
        out[(name, k1, b)] = r
        print(f"\n  k1={k1}, b={b} ({name})")
        print("    " + "  ".join(f"{d}:{s:.4f}" for d, s in r))
        rows += [(k1, b, d, f"{s:.6f}", i) for i, (d, s) in enumerate(r, 1)]
    write_csv(RES / "bm25_parameter_comparison.csv", ["k1", "b", "doc_id", "score", "rank"], rows)

    # Démo de la saturation de k1 : contribution TF normalisée f(k1+1)/(f+k1) (b=0)
    print("\n  Saturation TF (b=0) : f(k1+1)/(f+k1), asymptote = k1+1")
    sat_rows = []
    for k1 in (0.5, 1.5, 2.0):
        vals = [f * (k1 + 1) / (f + k1) for f in (1, 2, 3, 5, 10, 20)]
        sat_rows.append((k1, *[f"{v:.4f}" for v in vals], k1 + 1))
        print(f"    k1={k1}: " + "  ".join(f"f={f}:{v:.3f}" for f, v in zip((1, 2, 3, 5, 10, 20), vals)) + f"  (asymptote {k1 + 1})")
    write_csv(RES / "bm25_saturation_demo.csv", ["k1", "f=1", "f=2", "f=3", "f=5", "f=10", "f=20", "asymptote"], sat_rows)

    try:
        from rank_bm25 import BM25Okapi
        bm = BM25Okapi([DOCS[d] for d in IDS], k1=1.5, b=0.75)
        sc = dict(zip(IDS, bm.get_scores(qtok)))
        print("\n  rank_bm25 BM25Okapi(k1=1.5,b=0.75,epsilon=0.25), idf=ln((N-n+0.5)/(n+0.5)) :")
        print("    " + "  ".join(f"{d}:{s:.4f}" for d, s in rank_documents(sc)))
        out["rank_bm25"] = rank_documents(sc)
    except ImportError:
        print("\n  (rank_bm25 non installé — validation optionnelle ignorée)")
    return out


# ------------------------------------------------------------------ Partie 5
def part5():
    title("PARTIE 5 — Évaluation comparative")
    queries = ["machine learning", "information retrieval", "search algorithms", "data analysis"]
    rows, summary = [], {}
    for q in queries:
        qt = preprocess(q)
        qset = set(qt)
        boolean = evaluate_query(" AND ".join(qt), INDEX, IDS)
        *_, tf_scores = score_query(qt, DOCS)
        bm = bm25_rank_scores(qt, DOCS, STATS, 1.5, 0.75)
        jac = {d: jaccard_similarity(qset, s) for d, s in SETS.items()}
        dic = {d: dice_similarity(qset, s) for d, s in SETS.items()}
        print(f"\n  Requête « {q} »   Boolean (AND) = {fmt(boolean)}")
        models = {"TF-IDF/cos": tf_scores, "BM25": bm, "Jaccard": jac, "Dice": dic}
        summary[q] = {"Boolean": boolean}
        rows.append((q, "Boolean(AND)") + tuple("IN" if d in boolean else "—" for d in IDS))
        for m, sc in models.items():
            r = rank_documents(sc)
            summary[q][m] = r
            rows.append((q, m) + tuple("0" if sc[d] == 0 else f"{sc[d]:.4f}" for d in IDS))
            shown = r if m in ("TF-IDF/cos", "BM25") else r[:3]
            label = "classement" if m in ("TF-IDF/cos", "BM25") else "top 3"
            print(f"    {m:<11} {label}: " + "  ".join(f"{d}:{s:.4f}" for d, s in shown if s > 0 or label == "top 3"))
    write_csv(RES / "comparison_table.csv", ["query", "model"] + IDS, rows)
    return summary


if __name__ == "__main__":
    part1(); part2(); part3(); part4(); part5()
