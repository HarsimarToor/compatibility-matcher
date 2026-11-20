"""
main.py - Run the Compatibility Matcher from the terminal.

Examples
--------
  python src/main.py                              interactive menu
  python src/main.py --code P01                   matches for respondent P01
  python src/main.py --code P01 --top 8 --plots   also save charts to report/figures/
  python src/main.py --steps                      also print every Gauss-Jordan row operation
  python src/main.py --ratings 4,2,5,4,3,5,2,3,4,5,4,5,3,2,3,5,4,3 --priorities "pets, music, foodie"

The program reads data/responses.csv: the real Google Form answers (25 respondents).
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
from data import (LABELS, NAMES, N_ATTRS, find_index, load_responses, parse_priorities,
                  user_vector_from_ratings, weights_from_priorities)
from linalg_tools import fmt
from personality import (ARCHETYPES, archetypes_independent, personality_coordinates,
                         type_counts)
from similarity import compare_profiles, explain_match, rank_matches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DATA = os.path.join(ROOT, "data", "responses.csv")
FIGURES = os.path.join(ROOT, "report", "figures")


def ask_ratings():
    """Ask the user for their 18 ratings, one interest at a time."""
    print("\nRate each interest from 1 (not at all) to 5 (love it).")
    values = []
    for name in NAMES:
        while True:
            text = input("  %-12s [1-5]: " % name).strip()
            if text in ("1", "2", "3", "4", "5"):
                values.append(int(text))
                break
            print("    Please type a whole number from 1 to 5.")
    return values


def ask_priorities():
    """Ask for up to 3 interests that matter most in a partner."""
    print("\nOptional: pick up to 3 interests that matter most to you in a partner.")
    for i, name in enumerate(NAMES, start=1):
        print("  %2d. %s" % (i, name))
    text = input("Type up to 3 numbers separated by commas (Enter to skip): ")
    return parse_priorities(text)


def describe_differences(why, user_label, other_label):
    """Turn the differences into plain sentences."""
    parts = []
    for name, user_likes in why["difference_details"]:
        if user_likes:
            parts.append("%s likes %s, %s doesn't" % (user_label, name, other_label))
        else:
            parts.append("%s likes %s, %s doesn't" % (other_label, name, user_label))
    return "; ".join(parts) if parts else "no real differences"


def show_results(survey, user_vec, user_label, priorities, exclude, top_k, steps, plots):
    w = weights_from_priorities(priorities)
    matches = rank_matches(survey.codes, survey.centered, user_vec, w, exclude, top_k)

    print("\nUser: %s" % user_label)
    if priorities:
        print("Top-3 priorities (count double): %s" % ", ".join(NAMES[i] for i in priorities))
    else:
        print("Top-3 priorities: none (all interests count the same)")

    show = lambda items: ", ".join(items) if items else "-"
    header = ["Rank", "Code", "Score", "Without priorities", "Common priorities",
              "Both rated 5", "Both rated 3", "Both rated 1"]
    rows = []
    for rank_no, m in enumerate(matches, start=1):
        info = compare_profiles(user_vec, survey.centered[m["index"]], priorities,
                                survey.priorities[m["index"]], NAMES)
        rows.append([str(rank_no), m["code"], "%.3f" % m["score"], "%.3f" % m["plain"],
                     show(info["common_priorities"]), show(info["both_5"]),
                     show(info["both_3"]), show(info["both_1"])])
    widths = [max(len(r[c]) for r in [header] + rows) for c in range(len(header))]
    line = lambda r: "  ".join(cell.ljust(wd) for cell, wd in zip(r, widths)).rstrip()

    print("\nTop %d matches" % len(matches))
    print(line(header))
    for r in rows:
        print(line(r))
    print("Score: -1 = opposite interests, 0 = unrelated, +1 = identical interests.")
    print("'Without priorities' = the same score with all 18 interests counted equally.")
    print("Interests in 'Common priorities' are not repeated in the 'Both rated' columns.")

    print("\nWhere they differ:")
    for m in matches:
        why = explain_match(user_vec, survey.centered[m["index"]], NAMES, top_n=2)
        print("  %-5s %s" % (m["code"], describe_differences(why, user_label, m["code"])))

    # Personality type (Ch 2, 3, 4)
    names = [n for n, _ in ARCHETYPES]
    person = personality_coordinates(user_vec, verbose=steps)
    coords = [float(c) for c in person["coordinates"]]
    least = names[min(range(3), key=lambda k: coords[k])]
    print("\nPersonality type (based on Adventurous, Introvert, Athletic)")
    print("  %s is closest to: %s (and least like: %s)" % (user_label, person["dominant"], least))
    print("  Mix of the 3 types (positive = like this type, negative = unlike it):")
    for name, c, exact in zip(names, coords, person["coordinates"]):
        print("    %-18s %+.2f   (= %s)" % (name, c, fmt(exact)))
    independent, d = archetypes_independent()
    print("  Math check: the 3 types are %s (det = %s), and Cramer's rule %s Gauss-Jordan."
          % ("independent" if independent else "NOT independent", fmt(d),
             "agrees with" if person["agree"] else "DISAGREES with"))

    # Survey rank check (Ch 4.9)
    report = survey_rank_report(survey.centered, NAMES)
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
    parser.add_argument("--code", help="participant code of an existing respondent, e.g. P01")
    parser.add_argument("--ratings", help="18 ratings (1-5) separated by commas")
    parser.add_argument("--priorities", help="up to 3 interests that matter most (names or numbers 1-18)")
    parser.add_argument("--top", type=int, default=5, help="how many matches to show")
    parser.add_argument("--plots", action="store_true", help="save charts to report/figures/")
    parser.add_argument("--steps", action="store_true", help="print every Gauss-Jordan row operation")
    args = parser.parse_args()

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")  # no window needed, just save files

    path = args.data or REAL_DATA
    if not os.path.exists(path):
        raise SystemExit("Data file not found: %s" % path)
    survey = load_responses(path)
    print("=== Compatibility Matcher ===")
    print("Data: %s (%d respondents, %d interests)" % (os.path.relpath(path, ROOT), len(survey.codes), N_ATTRS))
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
