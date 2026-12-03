"""Modèle booléen : index inversé, opérateurs ensemblistes, parseur de requêtes.

Grammaire (précédence NOT > AND > OR, parenthèses supportées) :
    expr   := and_expr ( OR and_expr )*
    and_ex := factor ( AND factor )*
    factor := NOT factor | '(' expr ')' | TERME
Aucune évaluation par remplacement de chaînes : parseur récursif descendant.
"""
import re

from .preprocessing import preprocess

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
OPERATORS = {"AND", "OR", "NOT"}


# ---------------------------------------------------------------- index
def build_inverted_index(docs_tokens):
    """{doc_id: [tokens]} -> {terme: set(doc_ids)}."""
    index = {}
    for doc_id, tokens in docs_tokens.items():
        for tok in set(tokens):
            index.setdefault(tok, set()).add(doc_id)
    return index


# ------------------------------------------------- opérateurs ensemblistes
def bool_and(a, b):
    return set(a) & set(b)


def bool_or(a, b):
    return set(a) | set(b)


def bool_not(a, universe):
    """NOT relatif à l'ensemble COMPLET des documents de la collection."""
    return set(universe) - set(a)


# ---------------------------------------------------------------- parseur
def tokenize_query(query):
    """Découpe une requête en parenthèses, opérateurs (AND/OR/NOT) et termes."""
    return _TOKEN_RE.findall(query)


class _Parser:
    def __init__(self, tokens, index, universe, trace):
        self.tokens, self.pos = tokens, 0
        self.index, self.universe, self.trace = index, universe, trace

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self):
        tok = self._peek()
        self.pos += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise ValueError("Requête vide")
        result = self._or()
        if self._peek() is not None:
            raise ValueError(f"Token inattendu : {self._peek()!r}")
        return result

    def _or(self):
        left = self._and()
        while (self._peek() or "").upper() == "OR":
            self._next()
            right = self._and()
            res = bool_or(left, right)
            self.trace.append(("OR", res))
            left = res
        return left

    def _and(self):
        left = self._factor()
        while (self._peek() or "").upper() == "AND":
            self._next()
            right = self._factor()
            res = bool_and(left, right)
            self.trace.append(("AND", res))
            left = res
        return left

    def _factor(self):
        tok = self._next()
        if tok is None:
            raise ValueError("Fin de requête inattendue")
        if tok.upper() == "NOT":
            res = bool_not(self._factor(), self.universe)
            self.trace.append(("NOT", res))
            return res
        if tok == "(":
            res = self._or()
            if self._next() != ")":
                raise ValueError("Parenthèse fermante manquante")
            return res
        if tok == ")" or tok.upper() in OPERATORS:
            raise ValueError(f"Terme attendu, trouvé {tok!r}")
        # Terme : même prétraitement que les documents.
        words = preprocess(tok)
        res = set(self.universe) if words else set()
        for w in words:
            res = res & self.index.get(w, set())  # terme absent -> ensemble vide
        self.trace.append((f"terme '{tok.lower()}'", res))
        return res


def evaluate_query(query, index, universe, return_trace=False):
    """Évalue une requête booléenne. Retourne l'ensemble de doc_ids
    (et optionnellement la trace des ensembles intermédiaires)."""
    trace = []
    result = _Parser(tokenize_query(query), index, set(universe), trace).parse()
    return (result, trace) if return_trace else result


def sort_ids(ids):
    """Ordre déterministe pour l'affichage (D1, D2, ..., D10)."""
    return sorted(ids, key=lambda d: (len(d), d))
