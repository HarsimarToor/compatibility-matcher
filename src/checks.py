"""
checks.py - Is the survey redundant? (rank and null space, Ch 4.7 and 4.9)

The rank of the response matrix X (people x interests) counts how many
INDEPENDENT interests the survey really measures. If rank < number of
interests, some interest is a combination of others. The null space vectors
(solutions of X x = 0) spell out those relations.

Important: rank can never exceed the number of respondents. With fewer
respondents than interests, a low rank only means "not enough data yet".
"""

from linalg_tools import fmt, null_space, rank


def survey_rank_report(centered, labels):
    """Return a dict: respondents, attributes, rank, relations (text), note."""
    X = [[int(v) for v in row] for row in centered]
    n_people, n_attrs = len(X), len(X[0])
    r = rank(X)
    report = {"respondents": n_people, "attributes": n_attrs, "rank": r,
              "relations": [], "note": ""}
    if n_people < n_attrs:
        report["note"] = ("Only %d respondents for %d interests, so the rank is limited by the "
                          "amount of data (collect at least %d responses to test redundancy)."
                          % (n_people, n_attrs, n_attrs))
    elif r == n_attrs:
        report["note"] = "Full rank: every interest adds independent information."
    else:
        report["note"] = "Rank is below the number of interests: some interests are combinations of others."
        for vec in null_space(X):
            terms = ["%s*%s" % (fmt(c), labels[i]) for i, c in enumerate(vec) if c != 0]
            report["relations"].append(" + ".join(terms) + " = 0")
    return report
