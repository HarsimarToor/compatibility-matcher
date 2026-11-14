"""
plots.py - Simple charts for the report. Each function returns the figure and
saves it when a path is given.
"""

import os

import matplotlib.pyplot as plt

COLOR = "#1f4e79"
NEGATIVE = "#b5523b"


def _finish(fig, path):
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def plot_top_matches(matches, user_label, path=None):
    """Horizontal bar chart of the weighted similarity of the top matches."""
    codes = [m["code"] for m in matches][::-1]
    scores = [m["score"] for m in matches][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(matches) + 1.6))
    bars = ax.barh(codes, scores, color=[COLOR if s >= 0 else NEGATIVE for s in scores])
    for bar, s in zip(bars, scores):
        ax.text(s + (0.01 if s >= 0 else -0.01), bar.get_y() + bar.get_height() / 2,
                "%.2f" % s, va="center", ha="left" if s >= 0 else "right", fontsize=9)
    ax.set_xlim(-1, 1.12)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("Weighted cosine similarity (-1 = opposite, +1 = same direction)")
    ax.set_title("Top matches for %s" % user_label)
    return _finish(fig, path)


def plot_personality(coordinates, type_names, person_label, path=None):
    """Bar chart of a person's coordinates in the basis of personality types."""
    values = [float(c) for c in coordinates]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(type_names, values, color=[COLOR if v >= 0 else NEGATIVE for v in values])
    for i, v in enumerate(values):
        ax.text(i, v + (0.04 if v >= 0 else -0.04), "%.2f" % v, ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_ylim(min(0, min(values)) - 0.35, max(0, max(values)) + 0.35)   # room for value labels
    ax.set_ylabel("Coefficient")
    ax.set_title("Personality mix for %s (negative = leans away)" % person_label)
    return _finish(fig, path)


def plot_type_counts(counts, path=None):
    """Bar chart: how many respondents have each dominant personality type."""
    names = list(counts.keys())
    values = [counts[n] for n in names]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(names, values, color=COLOR)
    for i, v in enumerate(values):
        ax.text(i, v + 0.05, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(values) + 1)                                        # room for value labels
    ax.set_ylabel("Respondents")
    ax.set_title("Dominant personality type across the group")
    return _finish(fig, path)
