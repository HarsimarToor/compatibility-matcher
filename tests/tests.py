"""
tests.py - Proves our code is mathematically correct.

Run all tests (plain Python, no extra tools):   python tests/tests.py
Or with pytest:                                  python -m pytest tests/tests.py

Every expected value below was worked out by hand (see the Study Guide) and
by computer. Test 13 compares each from-scratch function with NumPy.
"""

import math
import os
import sys
import tempfile
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from checks import survey_rank_report            # noqa: E402
from data import (LABELS, load_responses, parse_priorities,       # noqa: E402
                  user_vector_from_ratings, weights_from_priorities, center)
from linalg_tools import (cramer, det, det_cofactor, dot, gauss_jordan, inverse,   # noqa: E402
                          mat_vec, norm, null_space, rank, solve_system)
from personality import (archetype_matrix, archetypes_independent,                  # noqa: E402
                         personality_coordinates)
from similarity import (compare_profiles, cosine, explain_match, mutual_score, rank_matches,          # noqa: E402
                        score_all, weighted_cosine, weighted_dot)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# The running example from the instructor's slide (traits: Adventurous, Introvert, Athletic)
A = [3, -1, 4]
B = [2, 0, 4]
C = [-3, 1, -4]
D = [1, 1, 3]
M = [[2, 1, 0], [0, 1, 1], [1, 0, 2]]                 # columns = type profiles
M_DEPENDENT = [[2, 1, 3], [0, 1, 1], [1, 0, 1]]       # third column = first + second
P = [[3, -1, 4, 2], [2, 0, 4, 2], [-3, 1, -4, -2], [1, 1, 3, 2], [0, 2, 1, 2]]


def close(a, b, tol=1e-4):
    return abs(a - b) < tol


# 1 ---------------------------------------------------------------------------
def test_01_dot_products():
    assert dot(A, B) == 22
    assert dot(A, C) == -26
    assert dot(A, D) == 14


# 2 ---------------------------------------------------------------------------
def test_02_norm():
    assert close(norm(A), math.sqrt(26))
    assert close(norm(A), 5.0990)


# 3 ---------------------------------------------------------------------------
def test_03_cosine():
    assert close(cosine(A, B), 0.9648)
    assert close(cosine(A, C), -1.0)
    assert close(cosine(A, D), 0.8278)


# 4 ---------------------------------------------------------------------------
def test_04_scale_invariance():
    B2 = [2 * x for x in B]
    assert dot(A, B2) == 44                       # the dot product doubles
    assert close(cosine(A, B2), cosine(A, B))     # the cosine does not change


# 5 ---------------------------------------------------------------------------
def test_05_matrix_vector_product():
    assert mat_vec([B, C, D], A) == [22, -26, 14]
    expected = [cosine(A, B), cosine(A, C), cosine(A, D)]
    assert all(close(x, y) for x, y in zip(score_all([B, C, D], A), expected))


# 6 ---------------------------------------------------------------------------
def test_06_gauss_jordan_solution():
    result = solve_system(M, A)
    assert result["status"] == "unique"
    assert result["solution"] == [F(12, 5), F(-9, 5), F(4, 5)]


# 7 ---------------------------------------------------------------------------
def test_07_personality_example():
    person = [1, -1, 2] + [0] * 15                 # ratings (4, 2, 5) minus 3
    out = personality_coordinates(person)
    assert out["coordinates"] == [F(6, 5), F(-7, 5), F(2, 5)]
    assert out["dominant"] == "Outgoing Explorer"
    assert out["agree"]


# 8 ---------------------------------------------------------------------------
def test_08_determinant():
    assert det(M) == 5
    assert det_cofactor(M) == 5
    assert det(M_DEPENDENT) == 0
    assert det_cofactor(M_DEPENDENT) == 0
    independent, d = archetypes_independent()
    assert independent and d == 5


# 9 ---------------------------------------------------------------------------
def test_09_cramers_rule():
    assert cramer(M, A) == solve_system(M, A)["solution"] == [F(12, 5), F(-9, 5), F(4, 5)]


# 10 --------------------------------------------------------------------------
def test_10_inverse():
    inv = inverse(M)
    assert inv == [[F(2, 5), F(-2, 5), F(1, 5)],
                   [F(1, 5), F(4, 5), F(-2, 5)],
                   [F(-1, 5), F(1, 5), F(2, 5)]]
    product = [[sum(M[i][k] * inv[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    assert product == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert inverse(M_DEPENDENT) is None


# 11 --------------------------------------------------------------------------
def test_11_no_solution_case():
    result = solve_system(M_DEPENDENT, A)
    assert result["status"] == "none"
    assert result["solution"] is None


# 12 --------------------------------------------------------------------------
def test_12_rank_and_null_space():
    assert rank(P) == 3
    basis = null_space(P)
    assert len(basis) == 1                          # rank + nullity = 4
    v = basis[0]
    assert v == [1, 1, 0, -1] or v == [-1, -1, 0, 1]   # the relation: trait1 + trait2 - trait4 = 0
    assert all(sum(P[i][j] * v[j] for j in range(4)) == 0 for i in range(5))   # P v = 0


# 13 --------------------------------------------------------------------------
def test_13_matches_numpy():
    rng = np.random.default_rng(7)
    u = rng.integers(-2, 3, size=6)
    v = rng.integers(-2, 3, size=6)
    assert dot(u, v) == np.dot(u, v)
    assert close(norm(u), np.linalg.norm(u))
    X = rng.integers(-3, 4, size=(4, 4))
    while abs(np.linalg.det(X)) < 0.5:
        X = rng.integers(-3, 4, size=(4, 4))
    b = rng.integers(-3, 4, size=4)
    mine = [float(x) for x in solve_system(X.tolist(), b.tolist())["solution"]]
    assert np.allclose(mine, np.linalg.solve(X, b))
    assert np.allclose([[float(x) for x in row] for row in inverse(X.tolist())], np.linalg.inv(X))
    assert close(float(det(X.tolist())), np.linalg.det(X))
    assert int(det_cofactor(X.tolist())) == round(np.linalg.det(X))
    assert np.allclose([float(x) for x in cramer(X.tolist(), b.tolist())], np.linalg.solve(X, b))
    assert rank(X.tolist()) == np.linalg.matrix_rank(X)
    Y = rng.integers(-2, 3, size=(5, 7))
    assert rank(Y.tolist()) == np.linalg.matrix_rank(Y)
    assert [int(x) for x in mat_vec(X.tolist(), b.tolist())] == (X @ b).tolist()


# Extra tests for the matching features -----------------------------------------
def test_14_weighted_scores():
    w = [3, 1, 2]                                   # W = diag(3, 1, 2)
    assert weighted_dot(A, B, w) == 50
    assert weighted_dot(A, C, w) == -60
    assert weighted_dot(A, D, w) == 32
    for other in (B, C, D):
        assert -1.0000001 <= weighted_cosine(A, other, w) <= 1.0000001
    assert close(weighted_cosine(A, B, [1, 1, 1]), cosine(A, B))


def test_15_priorities_and_weights():
    idx = parse_priorities("pets, Music and concerts, 10, pets")
    assert idx == [11, 4, 9]
    w = weights_from_priorities(idx)
    assert w[11] == 2 and w[4] == 2 and w[9] == 2 and sum(w) == 18 + 3
    assert user_vector_from_ratings([3] * 18) == [0] * 18
    assert center([[1, 5, 3]]).tolist() == [[-2, 2, 0]]


def test_16_ranking_and_explanation():
    X = [B, C, D]
    ranked = rank_matches(["B", "C", "D"], X, A, top_k=3)
    assert [m["code"] for m in ranked] == ["B", "D", "C"]
    labels = ["Adventurous", "Introvert/homebody", "Athletic/fitness"]
    why = explain_match(A, B, labels)
    assert why["shared"] == ["Athletic/fitness", "Adventurous"]
    assert explain_match(A, C, labels)["shared"] == []
    # A and C are opposite: A likes Adventurous and Athletic, C likes Introvert
    details = explain_match(A, C, labels)["difference_details"]
    assert ("Athletic/fitness", True) in details and ("Introvert/homebody", False) in details
    # side-by-side comparison: ratings 5, 3, 1 are centered +2, 0, -2
    u = [2, 2, 0, -2, 1]
    v = [2, 2, 0, -2, 2]
    info = compare_profiles(u, v, [0, 4], [0, 3], ["a", "b", "c", "d", "e"])
    assert info == {"common_priorities": ["a"], "both_5": ["b"], "both_3": ["c"], "both_1": ["d"]}
    # common priorities are never repeated in the "both rated" lists
    info = compare_profiles(u, v, [2, 3], [2, 3], ["a", "b", "c", "d", "e"])
    assert info == {"common_priorities": ["c", "d"], "both_5": ["a", "b"], "both_3": [], "both_1": []}
    # mutual score is the smaller of the two directions
    X2 = [A, B]
    assert close(mutual_score(X2, 0, 1, [1, 1, 1], [1, 1, 1]), cosine(A, B))


def test_17_survey_rank_report():
    report = survey_rank_report([[a - 3 for a in row] for row in
                                 [[3, 2, 4, 5]] * 1], ["a", "b", "c", "d"])
    assert report["rank"] == 1 and "limited" in report["note"]
    rows = [[1, 0, 1], [0, 1, 1], [1, 1, 2], [2, 1, 3]]   # third column = first + second
    report = survey_rank_report(rows, ["x", "y", "z"])
    assert report["rank"] == 2 and report["relations"]


def test_18_loader_reads_survey_and_google_style_csv():
    real = load_responses(os.path.join(ROOT, "data", "responses.csv"))   # our real survey
    assert real.raw.shape == (25, 18) and real.raw.min() >= 1 and real.raw.max() <= 5
    assert real.centered.min() >= -2 and real.centered.max() <= 2
    assert all(len(p) == 3 for p in real.priorities) and not real.warnings

    # Google Forms style: question text as headers, ONE comma-separated priorities column.
    header = ["Timestamp", "Participant code"] + LABELS + \
        ["Pick up to 3 interests that matter most to you in a partner"]
    row = ["2026/11/20 10:00:00", "Z01"] + ["4"] * 18 + ["Pets, Gaming, Foodie"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "google.csv")
        import csv
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header, row, ["", "bad"] + ["9"] * 18 + [""]])
        survey = load_responses(path)
    assert survey.codes == ["Z01"] and survey.centered[0].tolist() == [1] * 18
    assert survey.priorities[0] == [11, 6, 9] and len(survey.warnings) == 1

    # Our real Google Form: "Name — description" questions, short names in the priority answers.
    header = ["Timestamp"] + ["%s — a description of the interest." % n for n in
              ["Adventurous", "Introvert", "Athletic", "Outdoors", "Music and concerts", "Movies and series",
               "Gaming", "Reading", "Art", "Foodie", "Coffee", "Pets", "Party", "Fashion and style", "Tech",
               "Humor", "Family", "Career-driven"]] + ["Which 3 interests matter most to you in a partner?"]
    row = ["11/18/2026 10:27:24"] + ["5"] + ["3"] * 17 + ["Gaming, Coffee, Career-driven"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "form.csv")
        import csv
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header, row])
        survey = load_responses(path)
    assert survey.codes == ["R01"] and survey.centered[0].tolist() == [2] + [0] * 17
    assert survey.priorities[0] == [6, 10, 17]


def run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS  %s" % name)
        except AssertionError as err:
            failed += 1
            print("FAIL  %s  %s" % (name, err))
    print("\n%d of %d tests passed" % (len(tests) - failed, len(tests)))
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
