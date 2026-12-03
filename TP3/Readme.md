# TP3 — Recherche d'Information : modèles et similarités

Modèles implémentés **from scratch** : booléen, Jaccard, Dice, cosinus, TF-IDF, BM25.
scikit-learn (`TfidfVectorizer`, `cosine_similarity`) et `rank_bm25` servent uniquement à la **validation**.

## Groupe
- KHIRAT Selma
- _[ajouter les autres membres du groupe]_

## Environnement
- Python ≥ 3.10 (testé avec 3.12)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Exécution
```bash
python run_experiments.py                               # Parties 1 à 5 + écriture des CSV dans report/results/
python -m unittest discover -s tests -p "test_*.py"     # 35 tests unitaires (pytest fonctionne aussi)
jupyter notebook notebooks/TP3_experiments.ipynb        # expériences (importe src/, aucune réimplémentation)
```

## Choix d'implémentation
| Sujet | Choix |
|---|---|
| Tokenisation | minuscules + `[a-z0-9]+`, **sans** stemming / lemmatisation / stop-words ; fonction unique `preprocess` |
| Booléen | index inversé `terme → set(doc_id)` ; NOT relatif à l'univers complet ; parseur récursif (NOT > AND > OR, parenthèses) ; terme absent → ensemble vide |
| Jaccard / Dice | deux ensembles vides → `1.0` |
| Cosinus | un vecteur nul → `0.0` ; deux vecteurs nuls → `0.0` |
| TF-IDF | TF brut, `IDF = ln(N/df)`, même IDF pour requête et documents, termes inconnus ignorés |
| BM25 | `IDF = ln(1 + (N-df+0.5)/(df+0.5))`, termes répétés de la requête comptés à chaque occurrence, document vide → score 0 |
| Départage | score décroissant puis `doc_id` croissant (scores arrondis à 10 décimales) |
| Validation sklearn | `use_idf=True, smooth_idf=False, sublinear_tf=False, norm=None` ⇒ IDF = ln(N/df)+1 (≠ TP) ; en forçant `idf_ = ln(N/df)` les scores sont identiques |
| Validation rank_bm25 | `BM25Okapi(k1=1.5, b=0.75, epsilon=0.25)`, IDF = `ln((N-n+0.5)/(n+0.5))` (sans le « 1+ ») : scores plus faibles, même classement |

## Modules
| Fichier | Rôle |
|---|---|
| `src/preprocessing.py` | chargement du corpus, `preprocess` (unique) |
| `src/boolean_model.py` | index inversé, AND/OR/NOT, parseur, trace des ensembles intermédiaires |
| `src/similarity.py` | `jaccard_similarity`, `dice_similarity`, `dot_product`, `vector_norm`, `cosine_similarity` |
| `src/vector_space_model.py` | vocabulaire, df, IDF, matrice TF-IDF, vecteur requête, scores cosinus |
| `src/bm25.py` | statistiques du corpus, `bm25_idf`, `bm25_score`, classement |
| `src/ranking.py` | classement déterministe, export CSV |
| `run_experiments.py` | exécute toutes les parties et génère les CSV |
| `tests/` | tests unitaires (opérations ensemblistes, entrées vides, vecteurs nuls, termes inconnus/répétés, paramètres BM25) |

## Résultats (extrait)
Requête « machine learning retrieval » : TF-IDF/cosinus → D3 (0.5943), D1 (0.3962), D6 (0.2844) ;
BM25 (k1=1.5, b=0.75) → D3 (2.8648), D1 (1.9099), D6 (1.7542). Détails dans `report/TP3_report.pdf`.
