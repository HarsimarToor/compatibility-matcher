"""
make_demo_data.py - Creates data/demo_responses.csv with FAKE respondents.

This is only for testing the code before the real Google Form answers arrive.
The real data goes in data/responses.csv (the program prefers that file).
Run:  python src/make_demo_data.py
"""

import csv
import os
import random

from data import KEYS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Order: adventurous, introvert, athletic, outdoors, music, movies, gaming, reading,
#        art, foodie, coffee, pets, party, fashion, tech, humor, family, career
GROUPS = {
    "active":  [5, 1, 5, 5, 3, 3, 2, 2, 2, 4, 3, 4, 3, 3, 2, 4, 3, 4],
    "homebody": [2, 5, 2, 2, 4, 5, 4, 5, 5, 3, 5, 4, 1, 3, 3, 4, 4, 3],
    "social":  [4, 2, 3, 3, 5, 4, 2, 2, 3, 5, 4, 3, 5, 5, 3, 5, 3, 4],
    "techie":  [2, 4, 2, 2, 3, 4, 5, 4, 3, 3, 3, 2, 2, 2, 5, 3, 2, 5],
}


def make_rows(n=25, seed=2026):
    rng = random.Random(seed)
    names = list(GROUPS)
    rows = []
    for k in range(n):
        base = GROUPS[names[k % len(names)]]
        ratings = [min(5, max(1, b + rng.choice([-1, 0, 0, 1]))) for b in base]
        liked = [i for i, r in enumerate(ratings) if r >= 4]
        picks = rng.sample(liked, 3)
        rows.append(["P%02d" % (k + 1)] + ratings + [KEYS[i] for i in picks])
    return rows


if __name__ == "__main__":
    out = os.path.join(ROOT, "data", "demo_responses.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["code"] + KEYS + ["priority1", "priority2", "priority3"])
        writer.writerows(make_rows())
    print("Wrote", out)
