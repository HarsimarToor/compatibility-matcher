# Compatibility Matcher

**Math 2138 Linear Algebra: Linear Algebra in Computer Science Project**
Group: Patrick Brost, Enri Miguel Costan, Enzo Gabriel Costan, Ameg Kahlel Deriada, Harsimar Toor

A dating and matchmaking algorithm in Python. Each person is a vector of 18 interest scores
from a Google Form. The program ranks the most similar people, explains which shared interests
drove each match, lets each user's top 3 interests count more, and describes each person as a mix
of three personality types by solving a system of equations.

All linear algebra is written by us in `src/linalg_tools.py` and `src/similarity.py`, and checked
against NumPy in `tests/tests.py`.

## Quick start

```bash
# 1. create and activate a virtual environment (once)
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Mac / Linux

# 2. install the packages (once)
pip install -r requirements.txt

# 3. check that the math is correct (should print "18 of 18 tests passed")
python tests/tests.py

# 4. run the matcher
python src/main.py                         # interactive menu
python src/main.py --code P07 --plots      # matches for respondent P07 + charts in report/figures/
python src/main.py --code P07 --steps      # also show every Gauss-Jordan row operation

# 5. open the notebook used for the presentation
jupyter notebook notebooks/main.ipynb      # or open it directly in VS Code
```

## Data

* `data/demo_responses.csv` is **fake** demo data so the code can be tested now.
  Regenerate it with `python src/make_demo_data.py`.
* Put the real Google Form export in **`data/responses.csv`**. The program uses it automatically.

How to export: Google Form > Responses > Link to Sheets > in Google Sheets, File > Download >
Comma-separated values (.csv). Rename the file to `responses.csv` and put it in `data/`.

The header row must contain:

| Column | Accepted header text |
| --- | --- |
| participant code | `code` or `Participant code` |
| 18 interests (ratings 1 to 5) | the keys below, or the interest labels (for example `Pets`), or a question that contains the label |
| top 3 priorities | `priority1`, `priority2`, `priority3`, **or** one checkbox column whose question contains "matter most" or "partner" |

Interest keys, in order: `adventurous, introvert, athletic, outdoors, music, movies, gaming, reading,
art, foodie, coffee, pets, party, fashion, tech, humor, family, career`

Rows with missing or out-of-range ratings are skipped with a warning. The repository must stay
**private** because it contains survey answers.

## Folder layout

```
data/            demo_responses.csv (fake), responses.csv (real, added later)
src/
  data.py          loading the CSV, centering (rating - 3), priority weights
  linalg_tools.py  OUR dot, norm, matrix-vector product, Gauss-Jordan, inverse, det, Cramer, rank, null space
  similarity.py    cosine, weighted cosine, ranking, "why you matched", mutual score
  personality.py   personality types: solve M c = b, det check, Cramer cross-check
  checks.py        survey redundancy check with rank and null space
  plots.py         charts for the report
  main.py          the command-line program
  make_demo_data.py  creates the fake demo data
tests/tests.py   18 tests: every expected value worked out by hand, plus NumPy comparisons
notebooks/main.ipynb  step-by-step sample run for the report and presentation
report/figures/  charts saved by --plots
```

## Where each concept lives

| Concept | Chapter | Code |
| --- | --- | --- |
| Vectors, centering | 4.1 | `data.center` |
| Dot product, norm | 4.1 | `linalg_tools.dot`, `linalg_tools.norm` |
| Matrix-vector product | 1, 4 | `linalg_tools.mat_vec`, `similarity.score_all` |
| Cosine and weighted cosine (W = diag) | 4.1 | `similarity.cosine`, `similarity.weighted_cosine` |
| Gauss-Jordan, solving Ax = b | 2.1, 2.2 | `linalg_tools.gauss_jordan`, `linalg_tools.solve_system` |
| Inverse with [A \| I] | 2.3 | `linalg_tools.inverse` |
| Determinant (row reduction and cofactors) | 3.2, 3.3 | `linalg_tools.det`, `linalg_tools.det_cofactor` |
| Cramer's rule | 3.5 | `linalg_tools.cramer` |
| Basis, coordinates | 4.6, 4.8 | `personality.personality_coordinates` |
| Rank, null space | 4.7, 4.9 | `linalg_tools.rank`, `linalg_tools.null_space`, `checks.survey_rank_report` |

The three personality type profiles in `src/personality.py` are examples. They can be changed after
looking at the real data, as long as det(M) stays nonzero.

## Working together (Git)

```bash
git pull                                  # get everyone's latest work first
git checkout -b yourname/task             # work on your own branch
git add .
git commit -m "Describe the change"
git push -u origin yourname/task          # then open a Pull Request on GitHub
```
