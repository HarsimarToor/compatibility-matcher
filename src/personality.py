"""
personality.py - Describe a person as a MIX of three personality types.

Math connection:
  Ch 4.4-4.8  linear combination, span, basis, coordinates
  Ch 2.2      solving A x = b with Gauss-Jordan
  Ch 3        det(M) != 0 shows the three types are independent (a basis);
              Cramer's rule gives a second, independent way to get the answer

Idea: put the three type profiles in the COLUMNS of a 3x3 matrix M. For a
person b = (adventurous, introvert, athletic) on the centered scale, solve

        M c = b        i.e.   c1*type1 + c2*type2 + c3*type3 = b

The solution c is the person's COORDINATES in the basis of types. The type
with the largest coefficient is the person's dominant type; a negative
coefficient means the person leans AWAY from that type.

Only the first three interests are used: an exact solution of 3 unknowns needs
3 equations. (Using all 18 interests would need least squares, which is
beyond our chapters.)

The three type profiles below are examples. Change them in ARCHETYPES after
looking at the real data, but keep them linearly independent (det != 0).
Trait order: (Adventurous, Introvert/homebody, Athletic/fitness).
"""

from collections import Counter

from linalg_tools import cramer, det, solve_system

TRAIT_INDEXES = (0, 1, 2)  # adventurous, introvert, athletic

ARCHETYPES = [
    ("Outgoing Explorer", (2, 0, 1)),   # adventurous and somewhat athletic
    ("Quiet Adventurer", (1, 1, 0)),    # adventurous and introverted
    ("Solo Athlete", (0, 1, 2)),        # introverted and very athletic
]


def archetype_matrix(archetypes=ARCHETYPES):
    """3x3 matrix M whose COLUMNS are the type profiles."""
    return [[archetypes[j][1][i] for j in range(3)] for i in range(3)]


def archetypes_independent(archetypes=ARCHETYPES):
    """The types form a basis of R^3 exactly when det(M) != 0. Returns (bool, det)."""
    d = det(archetype_matrix(archetypes))
    return d != 0, d


def personality_coordinates(centered_person, archetypes=ARCHETYPES, verbose=False):
    """
    Solve M c = b for one person (b = their first three centered scores).
    Returns a dict with the coordinates, the dominant type, and whether
    Cramer's rule gives exactly the same answer.
    """
    b = [int(round(float(centered_person[i]))) for i in TRAIT_INDEXES]
    M = archetype_matrix(archetypes)
    result = solve_system(M, b, verbose=verbose)
    if result["status"] != "unique":
        raise ValueError("The archetypes are not independent; edit ARCHETYPES so det(M) != 0.")
    coords = result["solution"]
    by_cramer = cramer(M, b)
    best = max(range(len(coords)), key=lambda i: coords[i])
    return {
        "b": b,
        "coordinates": coords,
        "dominant": archetypes[best][0],
        "cramer": by_cramer,
        "agree": all(a == c for a, c in zip(coords, by_cramer)),
    }


def type_counts(centered_matrix, archetypes=ARCHETYPES):
    """How many respondents have each dominant type."""
    counts = Counter()
    for row in centered_matrix:
        counts[personality_coordinates(row, archetypes)["dominant"]] += 1
    return counts
