"""
similarity.py - Compatibility scores between people.

Math connection (Ch 4.1):
  dot product        u . v = sum(u_i v_i)         trait-by-trait agreement
  cosine similarity  u . v / (||u|| ||v||)        direction only, -1 to +1
  weighted version   u^T W v with W = diag(w)     top-3 interests count more
  matrix-vector      X u                          score the whole group at once

Why cosine and not just the dot product? The dot product grows when someone
answers more extremely. Cosine divides by the lengths, so only the direction
of the interests matters (cosine(A, 2B) == cosine(A, B)).
"""

import math

from linalg_tools import dot, mat_vec


def weighted_dot(u, v, w):
    """u^T W v with W = diag(w): each trait's contribution is scaled by w_i."""
    total = 0.0
    for ui, vi, wi in zip(u, v, w):
        total += wi * ui * vi
    return total


def cosine(u, v):
    """Cosine of the angle between u and v. Returns 0.0 if either is the zero vector."""
    nu = math.sqrt(dot(u, u))
    nv = math.sqrt(dot(v, v))
    if nu == 0 or nv == 0:
        return 0.0
    return dot(u, v) / (nu * nv)


def weighted_cosine(u, v, w):
    """
    Weighted cosine: u^T W v / ( sqrt(u^T W u) * sqrt(v^T W v) ).
    With positive weights this is still between -1 and 1 (Cauchy-Schwarz).
    """
    nu = math.sqrt(weighted_dot(u, u, w))
    nv = math.sqrt(weighted_dot(v, v, w))
    if nu == 0 or nv == 0:
        return 0.0
    return weighted_dot(u, v, w) / (nu * nv)


def score_all(X, u, w=None):
    """
    Score the user u against EVERY row of X with one matrix-vector product.
    Numerator for all people = X (W u). Each person's length uses W too.
    """
    if w is None:
        w = [1.0] * len(u)
    Wu = [wi * ui for wi, ui in zip(w, u)]          # W u
    numerators = mat_vec(X, Wu)                      # X (W u): all dot products at once
    nu = math.sqrt(weighted_dot(u, u, w))
    scores = []
    for row, num in zip(X, numerators):
        nv = math.sqrt(weighted_dot(row, row, w))
        scores.append(0.0 if nu == 0 or nv == 0 else num / (nu * nv))
    return scores


def rank_matches(codes, X, u, w=None, exclude=None, top_k=5):
    """
    Rank everyone by weighted cosine similarity to u (best first).
    exclude: set of row indexes to leave out (for example the user themselves).
    Returns a list of dicts: index, code, score (weighted), plain (unweighted).
    """
    exclude = set(exclude or [])
    scores = score_all(X, u, w)
    results = []
    for i, s in enumerate(scores):
        if i in exclude:
            continue
        results.append({"index": i, "code": codes[i], "score": s, "plain": cosine(u, X[i])})
    results.sort(key=lambda m: (-m["score"], m["index"]))
    return results[:top_k]


def explain_match(u, v, labels, top_n=3, w=None):
    """
    "Why you matched": each interest contributes u_i * v_i to the dot product.
      shared       interests BOTH people like (both positive), biggest weighted product
                   first; ties go to the interest that comes first in the survey
      differences  interests where one likes it and the other dislikes it
                   (negative product), biggest disagreement first
      difference_details  the same differences as (interest, True if the USER
                   is the one who likes it)
    """
    # w (optional): the user's weights. Sorting by w_i * u_i * v_i puts the user's
    # priority interests first when several interests tie, matching the score.
    if w is None:
        w = [1] * len(u)
    products = [(u[i] * v[i], i) for i in range(len(u))]
    shared = sorted([(w[i] * p, -i) for p, i in products if u[i] > 0 and v[i] > 0], reverse=True)
    shared = [(p, -neg_i) for p, neg_i in shared]
    differences = sorted([p for p in products if p[0] < 0])[:top_n]
    return {
        "shared": [labels[i] for _, i in shared[:top_n]],
        "differences": [labels[i] for _, i in differences],
        "difference_details": [(labels[i], u[i] > 0) for _, i in differences],
    }


def compare_profiles(u, v, user_priorities, other_priorities, labels):
    """
    Side-by-side comparison of two people, for the match report.
      common_priorities  interests in BOTH people's top 3
      both_5             interests both rated 5 (centered +2)
      both_3             interests both rated 3 (centered 0, both neutral)
      both_1             interests both rated 1 (centered -2, both dislike)
    The common priorities are left out of the three "both rated" lists, so each
    interest appears only once.
    u, v are centered vectors (rating - 3), so 5 -> 2, 3 -> 0, 1 -> -2.
    """
    common = [i for i in user_priorities if i in other_priorities]
    n = len(u)
    return {
        "common_priorities": [labels[i] for i in common],
        "both_5": [labels[i] for i in range(n) if u[i] == 2 and v[i] == 2 and i not in common],
        "both_3": [labels[i] for i in range(n) if u[i] == 0 and v[i] == 0 and i not in common],
        "both_1": [labels[i] for i in range(n) if u[i] == -2 and v[i] == -2 and i not in common],
    }


def mutual_score(X, i, j, weights_i, weights_j):
    """
    Optional extra: a match is mutual only if it is good for BOTH people, each
    using their own priorities. We take the smaller of the two scores.
    """
    a = weighted_cosine(X[i], X[j], weights_i)
    b = weighted_cosine(X[j], X[i], weights_j)
    return min(a, b)
