"""Mesures de similarité implémentées FROM SCRATCH (math uniquement)."""
import math


# ------------------------------------------------------- mesures ensemblistes
def jaccard_similarity(set_a, set_b):
    """|A ∩ B| / |A ∪ B|.  Convention : deux ensembles vides -> 1.0."""
    a, b = set(set_a), set(set_b)
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def dice_similarity(set_a, set_b):
    """2|A ∩ B| / (|A| + |B|).  Convention : deux ensembles vides -> 1.0."""
    a, b = set(set_a), set(set_b)
    if not a and not b:
        return 1.0
    return 2 * len(a & b) / (len(a) + len(b))


# ------------------------------------------------------------- mesures vectorielles
def dot_product(x, y):
    if len(x) != len(y):
        raise ValueError("Les vecteurs doivent avoir la même dimension")
    return sum(xi * yi for xi, yi in zip(x, y))


def vector_norm(x):
    return math.sqrt(sum(xi * xi for xi in x))


def cosine_similarity(x, y):
    """(X·Y) / (||X||·||Y||).

    Conventions : un seul vecteur nul -> 0.0 ; DEUX vecteurs nuls -> 0.0
    (aucune information commune : on évite qu'un document vide soit classé
    comme parfaitement similaire à une requête vide).
    """
    nx, ny = vector_norm(x), vector_norm(y)
    if nx == 0 or ny == 0:
        return 0.0
    return dot_product(x, y) / (nx * ny)
