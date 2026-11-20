"""
data.py - Loading and preparing the survey data.

Math connection (Ch 4.1): each respondent becomes a VECTOR in R^18 (one number
per interest). The whole group is a MATRIX X with one row per person.

Centering: the Google Form uses a 1-5 scale. We subtract 3 so scores run from
-2 (strongly not me) to +2 (strongly me). Without this, every number is
positive and everybody looks similar to everybody.
"""

import csv
import re
from collections import namedtuple

import numpy as np

# (key used in the CSV, label shown to people). Keep labels free of commas.
ATTRIBUTES = [
    ("adventurous", "Adventurous"),
    ("introvert", "Introvert/homebody"),
    ("athletic", "Athletic/fitness"),
    ("outdoors", "Outdoors and travel"),
    ("music", "Music and concerts"),
    ("movies", "Movies and series"),
    ("gaming", "Gaming"),
    ("reading", "Reading and learning"),
    ("art", "Art and creativity"),
    ("foodie", "Foodie"),
    ("coffee", "Coffee and café hopping"),
    ("pets", "Pets"),
    ("party", "Party and nightlife"),
    ("fashion", "Fashion and style"),
    ("tech", "Tech and gadgets"),
    ("humor", "Humor (memes and jokes)"),
    ("family", "Family-oriented"),
    ("career", "Career-driven"),
]
KEYS = [k for k, _ in ATTRIBUTES]
LABELS = [label for _, label in ATTRIBUTES]
# Short names used in the program's output (the long labels above are only used
# to recognise the columns of the Google Form export).
NAMES = ["Adventurous", "Introvert", "Athletic", "Outdoors", "Music", "Movies",
         "Gaming", "Reading", "Art", "Foodie", "Coffee", "Pets", "Party",
         "Fashion", "Tech", "Humor", "Family", "Career"]
N_ATTRS = len(ATTRIBUTES)

SCALE_MIDPOINT = 3      # the middle of the 1-5 scale
PRIORITY_WEIGHT = 2.0   # a top-3 interest counts twice as much

# raw: 1-5 ratings, centered: ratings - 3, priorities: list of index lists
Survey = namedtuple("Survey", ["codes", "raw", "centered", "priorities", "warnings"])


def _norm(text):
    """Lower-case, trimmed, single-spaced text for forgiving comparisons."""
    return " ".join(str(text).strip().lower().split())


_EXACT = {}
for _i, (_key, _label) in enumerate(ATTRIBUTES):
    _EXACT[_norm(_key)] = _i
    _EXACT[_norm(_label)] = _i
for _i, _name in enumerate(NAMES):
    _EXACT[_norm(_name)] = _i
_LABELS_LONGEST_FIRST = sorted(
    ((_norm(label), i) for i, (_, label) in enumerate(ATTRIBUTES)),
    key=lambda pair: -len(pair[0]),
)


def attribute_index(name):
    """
    Find which attribute a name refers to. Accepts the key ("pets"), the short
    name ("Pets"), the long label ("Music and concerts"), or a Google Form
    question such as "Humor - Making people laugh..." (the part before the
    dash is used). Returns None if no attribute matches.
    """
    n = _norm(name)
    if n in _EXACT:
        return _EXACT[n]
    # Google Form questions: "Introvert — I recharge best..." -> "introvert"
    for dash in (" — ", " – ", " - ", ":"):
        if dash in n:
            head = n.split(dash, 1)[0].strip()
            if head in _EXACT:
                return _EXACT[head]
    for label, i in _LABELS_LONGEST_FIRST:
        if label in n:
            return i
    return None


def parse_priorities(text):
    """
    Turn text like "pets, music and concerts, 10" into a list of up to 3
    attribute indexes. Numbers 1-18 and names/keys are both accepted.
    """
    found = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit() and 1 <= int(part) <= N_ATTRS:
            idx = int(part) - 1
        else:
            idx = attribute_index(part)
        if idx is not None and idx not in found:
            found.append(idx)
    return found[:3]


def load_responses(path):
    """
    Read the survey CSV exported from Google Forms / Google Sheets.

    Required columns: one per interest (header = the key such as "pets" or the
    label such as "Pets"). Optional: a participant code column ("code"), and
    the top-3 priorities either as three columns (priority1..priority3) or as
    ONE column of comma-separated names (the Google Forms checkbox export).

    Rows with a missing, non-whole, or out-of-range rating are skipped and
    reported in survey.warnings.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError("The CSV has no data rows: %s" % path)
    header, body = rows[0], rows[1:]

    code_col, prio_text_col = None, None
    attr_cols, prio_cols = {}, []
    for c, h in enumerate(header):
        n = _norm(h)
        if n in ("code", "participant code", "participant_code", "participant id", "id"):
            code_col = c
        elif re.fullmatch(r"priority ?_?[123]", n):
            prio_cols.append(c)
        elif "matter most" in n or "partner" in n or n.startswith("priorit") or n in ("top 3", "top3"):
            prio_text_col = c
        else:
            idx = attribute_index(h)
            if idx is not None and idx not in attr_cols:
                attr_cols[idx] = c

    missing = [LABELS[i] for i in range(N_ATTRS) if i not in attr_cols]
    if missing:
        raise ValueError(
            "These interests have no matching column in the CSV header: %s. "
            "Rename the header cells to the attribute keys: %s" % (", ".join(missing), ", ".join(KEYS))
        )

    codes, raw, priorities, warnings = [], [], [], []
    for line_no, row in enumerate(body, start=2):
        if not any(cell.strip() for cell in row):
            continue
        try:
            values = []
            for i in range(N_ATTRS):
                number = float(row[attr_cols[i]])
                if not number.is_integer():
                    raise ValueError("not a whole number")
                values.append(int(number))
        except (ValueError, IndexError):
            warnings.append("Row %d skipped: a rating is missing or is not a whole number." % line_no)
            continue
        if any(v < 1 or v > 5 for v in values):
            warnings.append("Row %d skipped: ratings must be between 1 and 5." % line_no)
            continue

        if code_col is not None and code_col < len(row) and row[code_col].strip():
            code = row[code_col].strip()
        else:
            code = "R%02d" % (len(codes) + 1)
        if code in codes:
            warnings.append("Row %d: duplicate participant code %s." % (line_no, code))

        if prio_cols:
            names = [row[c] for c in sorted(prio_cols) if c < len(row)]
        elif prio_text_col is not None and prio_text_col < len(row):
            names = row[prio_text_col].split(",")
        else:
            names = []
        chosen = []
        for name in names:
            if not name.strip():
                continue
            idx = attribute_index(name)
            if idx is None:
                warnings.append("Row %d: unknown priority '%s' ignored." % (line_no, name.strip()))
            elif idx not in chosen:
                chosen.append(idx)

        codes.append(code)
        raw.append(values)
        priorities.append(chosen[:3])

    if not codes:
        raise ValueError("No valid rows were found in %s" % path)
    raw = np.array(raw, dtype=int)
    return Survey(codes, raw, center(raw), priorities, warnings)


def center(raw):
    """Subtract the scale midpoint (3): ratings 1..5 become -2..+2."""
    return np.asarray(raw, dtype=int) - SCALE_MIDPOINT


def weights_from_priorities(priority_indexes, boost=PRIORITY_WEIGHT):
    """
    Diagonal of the weight matrix W: weight `boost` (default 2) on each chosen
    priority interest and 1 on all others.
    """
    w = [1.0] * N_ATTRS
    for i in priority_indexes:
        w[i] = boost
    return w


def user_vector_from_ratings(values):
    """Validate 18 ratings (1-5) typed by a user and return the centered vector."""
    values = list(values)
    if len(values) != N_ATTRS:
        raise ValueError("Expected %d ratings, got %d." % (N_ATTRS, len(values)))
    if any((not float(v).is_integer()) or v < 1 or v > 5 for v in values):
        raise ValueError("Every rating must be a whole number from 1 to 5.")
    return [int(v) - SCALE_MIDPOINT for v in values]


def find_index(survey, code):
    """Position of a participant code in the survey (case-insensitive)."""
    wanted = code.strip().lower()
    for i, c in enumerate(survey.codes):
        if c.lower() == wanted:
            return i
    raise KeyError("No respondent with code '%s'. Codes: %s" % (code, ", ".join(survey.codes)))
