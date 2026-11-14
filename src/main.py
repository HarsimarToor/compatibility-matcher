"""
main.py - Run the Compatibility Matcher from the terminal.

Examples
--------
  python src/main.py                              interactive menu
  python src/main.py --code P07                   matches for respondent P07
  python src/main.py --code P07 --top 8 --plots   also save charts to report/figures/
  python src/main.py --steps                      also print every Gauss-Jordan row operation
  python src/main.py --ratings 4,2,5,4,3,5,2,3,4,5,4,5,3,2,3,5,4,3 --priorities "pets, music, foodie"

The program uses data/responses.csv (real Google Form data) if it exists,
otherwise data/demo_responses.csv (FAKE demo data).
"""

import argparse
import os
import sys

# Windows consoles sometimes cannot print accented letters; ask for UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from checks import survey_rank_report
from data import (LABELS, N_ATTRS, find_index, load_responses, parse_priorities,
                  user_vector_from_ratings, weights_from_priorities)
from linalg_tools import fmt
from personality import (ARCHETYPES, archetypes_independent, personality_coordinates,
                         type_counts)
from similarity import explain_match, rank_matches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DATA = os.path.join(ROOT, "data", "responses.csv")
DEMO_DATA = os.path.join(ROOT, "data", "demo_responses.csv")
FIGURES = os.path.join(ROOT, "report", "figures")


def ask_ratings():
    """Ask the user for their 18 ratings, one interest at a time."""
    print("\nRate each interest from 1 (not at all) to 5 (love it).")
    values = []
    for label in LABELS:
        while True:
            text = input("  %-28s [1-5]: " % label).strip()
            if text in ("1", "2", "3", "4", "5"):
                values.append(int(text))
                break
            print("    Please type a whole number from 1 to 5.")
    return values


def ask_priorities():
    """Ask for up to 3 interests that matter most in a partner."""
    print("\nOptional: pick up to 3 interests that matter most to you in a partner.")
    for i, label in enumerate(LABELS, start=1):
        print("  %2d. %s" % (i, label))
    text = input("Type up to 3 numbers separated by commas (Enter to skip): ")
    return parse_priorities(text)


def show_results(survey, user_vec, user_label, priorities, exclude, top_k, steps, plots):
    w = weights_from_priorities(priorities)
    matches = rank_matches(survey.codes, survey.centered, user_vec, w, exclude, top_k)

    print("\nUser: %s" % user_label)
    if priorities:
        print("Priorities (weight 2): %s" % ", ".join(LABELS[i] for i in priorities))
    else:
        print("Priorities: none (all interests weighted equally)")

    print("\nTop %d matches" % len(matches))
    print("%-5s %-8s %-12s %-14s %s" % ("Rank", "Code", "Similarity", "(plain cosine)", "Shared interests"))
    for rank_no, m in enumerate(matches, start=1):
        why = explain_match(user_vec, survey.centered[m["index"]], LABELS)
        shared = ", ".join(why["shared"]) if why["shared"] else "-"
        print("%-5d %-8s %-12.3f %-14.3f %s" % (rank_no, m["code"], m["score"], m["plain"], shared))
    print("\nWhere they differ most:")
    for m in matches:
        why = explain_match(user_vec, survey.centered[m["index"]], LABELS, top_n=2)
        diff = ", ".join(why["differences"]) if why["differences"] else "-"
        print("  %-8s %s" % (m["code"], diff))

    # Personality type (Ch 2, 3, 4)
    print("\nPersonality type (first three interests, Ax = b)")
    independent, d = archetypes_independent()
    print("  Type profiles independent? det(M) = %s -> %s" % (fmt(d), "yes, they form a basis" if independent else "NO"))
    person = personality_coordinates(user_vec, verbose=steps)
    names = [n for n, _ in ARCHETYPES]
    for name, c in zip(names, person["coordinates"]):
        print("  %-18s %s" % (name, fmt(c)))
    print("  Dominant type: %s" % person["dominant"])
    print("  Cramer's rule gives the same coordinates: %s" % ("yes" if person["agree"] else "NO"))

    # Survey rank check (Ch 4.9)
    report = survey_rank_report(survey.centered, LABELS)
    print("\nSurvey check: rank %d of %d interests with %d respondents" %
          (report["rank"], report["attributes"], report["respondents"]))
    print("  " + report["note"])
    for relation in report["relations"]:
        print("  Relation: " + relation)

    if plots:
        import plots as plot_module
        os.makedirs(FIGURES, exist_ok=True)
        safe = "".join(ch if ch.isalnum() else "_" for ch in user_label)
        plot_module.plot_top_matches(matches, user_label, os.path.join(FIGURES, "top_matches_%s.png" % safe))
        plot_module.plot_personality(person["coordinates"], names, user_label,
                                     os.path.join(FIGURES, "personality_%s.png" % safe))
        plot_module.plot_type_counts(type_counts(survey.centered), os.path.join(FIGURES, "type_counts.png"))
        print("\nCharts saved in %s" % FIGURES)


def main():
    parser = argparse.ArgumentParser(description="Compatibility Matcher (Linear Algebra project)")
    parser.add_argument("--data", help="path to the survey CSV")
    parser.add_argument("--code", help="participant code of an existing respondent, e.g. P07")
    parser.add_argument("--ratings", help="18 ratings (1-5) separated by commas")
    parser.add_argument("--priorities", help="up to 3 interests that matter most (names or numbers 1-18)")
    parser.add_argument("--top", type=int, default=5, help="how many matches to show")
    parser.add_argument("--plots", action="store_true", help="save charts to report/figures/")
    parser.add_argument("--steps", action="store_true", help="print every Gauss-Jordan row operation")
    args = parser.parse_args()

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")  # no window needed, just save files

    path = args.data or (REAL_DATA if os.path.exists(REAL_DATA) else DEMO_DATA)
    survey = load_responses(path)
    print("=== Compatibility Matcher ===")
    print("Data: %s (%d respondents, %d interests)" % (os.path.relpath(path, ROOT), len(survey.codes), N_ATTRS))
    if os.path.abspath(path) == os.path.abspath(DEMO_DATA):
        print("NOTE: this is FAKE demo data. Put the real Google Form export in data/responses.csv.")
    for warning in survey.warnings:
        print("Warning:", warning)

    exclude = set()
    if args.code:
        i = find_index(survey, args.code)
        user_vec = list(survey.centered[i])
        priorities = survey.priorities[i]
        exclude = {i}
        label = survey.codes[i]
    elif args.ratings:
        user_vec = user_vector_from_ratings([int(x) for x in args.ratings.split(",")])
        priorities = parse_priorities(args.priorities or "")
        label = "custom user"
    else:
        print("\nCodes available: %s" % ", ".join(survey.codes))
        try:
            text = input("Enter a respondent code to use, or press Enter to type your own ratings: ").strip()
            if text:
                i = find_index(survey, text)
                user_vec = list(survey.centered[i])
                priorities = survey.priorities[i]
                exclude = {i}
                label = survey.codes[i]
            else:
                user_vec = user_vector_from_ratings(ask_ratings())
                priorities = ask_priorities()
                label = "custom user"
        except (EOFError, KeyboardInterrupt, KeyError) as err:
            print("\nStopped:", err)
            return

    show_results(survey, user_vec, label, priorities, exclude, args.top, args.steps, args.plots)


if __name__ == "__main__":
    main()
