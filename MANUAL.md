# Team Manual: Compatibility Matcher

Read this after you clone the repository. It tells you how to set up your laptop, how to check
that the program works, how the program works inside, and which code **you** must be able to
explain in the defense.

**Status:** the code is complete and tested (18 of 18 tests pass), and `data/responses.csv` holds
the **real** Google Form answers of our 25 respondents (codes P01 to P25, in the order they
answered). The only optional change left is fine-tuning the personality type profiles.

---

## 1. Set up your laptop (Windows, one time only)

You need **Python**, **Git**, and **VS Code** installed. In VS Code, install the **Python** and
**Jupyter** extensions (Ctrl+Shift+X).

1. **Clone the repository.** In VS Code press **Ctrl+Shift+P**, choose **Git: Clone**, paste the
   repository link from GitHub, pick a folder, and click **Open**.
2. **Open the terminal:** press **Ctrl+`** (the key above Tab).
3. **Create the virtual environment** (a private box of packages for this project):
   ```
   python -m venv .venv
   ```
4. **Activate it:**
   ```
   .venv\Scripts\activate
   ```
   If you get a red error saying *running scripts is disabled*, run this once and try again:
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
   It worked if the terminal line now starts with **(.venv)**.
5. **Install the packages.** Always type `python -m pip`, never plain `pip`, because Windows
   may block `pip.exe`:
   ```
   python -m pip install -r requirements.txt
   ```
6. **Tell VS Code to use the environment:** Ctrl+Shift+P, then **Python: Select Interpreter**, then
   pick the one with **.venv**. If it is not listed, choose **Enter interpreter path...** and type
   `.venv\Scripts\python.exe`.

Every time you open the project later, you only need step 4 (activate), and only if the
terminal does not already show **(.venv)**.

---

## 2. Check that everything works (5 minutes)

Run these in the terminal, inside the project folder, with **(.venv)** showing.

**A. The tests**
```
python tests/tests.py
```
Expected: 18 lines starting with `PASS`, then **18 of 18 tests passed**.

**B. The program**
```
python src/main.py --code P01
```
Expected: the first match is **P16** with score **0.933**, with common priorities Gaming and
Party. Below that you see P01's personality type (**Solo Athlete**) and the survey rank
check.

Other ways to run it:

| Command | What it does |
| --- | --- |
| `python src/main.py` | Interactive: type a code like `P01`, or press Enter to answer the 18 questions yourself |
| `python src/main.py --code P01 --top 8` | Show 8 matches instead of 5 |
| `python src/main.py --code P01 --steps` | Also print **every Gauss-Jordan row operation** (great for the defense) |
| `python src/main.py --code P01 --plots` | Also save charts to `report/figures/` |

**C. The notebook**
Open `notebooks/main.ipynb`. In the top right, the kernel must say **.venv**. If it says
something else, click it, then **Select Another Kernel**, then **Python Environments**, then
**.venv**. Click **Run All**. Every grey code box should get a green check, with results below it.

---

## 3. How the program works

### The idea in one sentence
Each person is a **vector** of 18 numbers. People whose vectors point in a similar direction
are good matches.

### Where the data comes from
From a **file**, not typed in. Each row of the CSV is one person: a code (P01, P02, ...), 18
ratings from 1 to 5, and their top 3 priorities. The program reads `data/responses.csv`.

You only type data by hand when the user is a **new person who is not in the file**: either
answer the 18 questions in `python src/main.py`, or fill in `CUSTOM_RATINGS` in the notebook's
**EDIT HERE** cell.

### The flow

| Step | What happens | Math | Where in the code |
| --- | --- | --- | --- |
| 1 | Read the CSV. Each person becomes a vector; the group becomes a matrix X (people x 18) | Vectors, matrix (Ch 4.1) | `data.py`: `load_responses` |
| 2 | Subtract 3 from every rating, so 1..5 becomes -2..+2 | Vector subtraction | `data.py`: `center` |
| 3 | The user's top 3 interests get weight 2, all others weight 1 | Diagonal matrix W | `data.py`: `weights_from_priorities` |
| 4 | Score the user against everyone at once | Matrix-vector product, weighted cosine | `similarity.py`: `score_all`, `weighted_cosine` |
| 5 | Sort and keep the best matches | | `similarity.py`: `rank_matches` |
| 6 | Find the shared interests and the differences | Terms u_i v_i of the dot product | `similarity.py`: `explain_match` |
| 7 | Personality type: solve M c = b for the first three interests | Gauss-Jordan (Ch 2), basis and coordinates (Ch 4) | `personality.py`: `personality_coordinates` |
| 8 | Check that the three types are independent, and cross-check the answer | Determinant, Cramer's rule (Ch 3) | `linalg_tools.py`: `det`, `cramer` |
| 9 | Does the survey have redundant questions? | Rank, null space (Ch 4.7, 4.9) | `checks.py`: `survey_rank_report` |
| 10 | Charts | | `plots.py` |

### The key formulas

* Dot product: `u . v = u1*v1 + u2*v2 + ... + u18*v18`
* Length: `||u|| = sqrt(u . u)`
* Cosine similarity: `cos = (u . v) / (||u|| * ||v||)`, from -1 (opposite) to +1 (same direction)
* Weighted cosine: the same, but each term `u_i * v_i` is multiplied by the weight `w_i`
* Personality: `c1*type1 + c2*type2 + c3*type3 = b`, solved for c1, c2, c3

---

## 4. The files, and how deeply to read each one

| File | What it does | How deeply |
| --- | --- | --- |
| `src/linalg_tools.py` | **The math, written from scratch**: `dot`, `norm`, `mat_vec`, `gauss_jordan`, `solve_system`, `inverse`, `rank`, `null_space`, `det`, `det_cofactor`, `cramer` | **Every line.** Most panel questions land here |
| `src/similarity.py` | `cosine`, `weighted_dot`, `weighted_cosine`, `score_all`, `rank_matches`, `explain_match` | **Every line** |
| `src/personality.py` | `ARCHETYPES`, `archetype_matrix`, `archetypes_independent`, `personality_coordinates` | **Every line** |
| `src/checks.py` | `survey_rank_report` (rank and null space of the survey) | Every line (it is short) |
| `src/data.py` | `center`, `weights_from_priorities`: every line. `load_responses`: know what it does (reads the CSV, skips bad rows), not every line | Mixed |
| `src/main.py` | Runs everything in order and prints the results. `show_results` is the flow from Section 3 | Understand the order |
| `tests/tests.py` | 18 checks with answers worked out by hand; test 13 compares our functions with NumPy | Know what each test proves |
| `notebooks/main.ipynb` | The step-by-step run used for the report and presentation | Run it and read the text |
| `src/plots.py` | Charts. No linear algebra | Skim |

Tips for reading in VS Code: **Ctrl+Shift+O** lists the functions in the open file, and
**F12** on a function name jumps to where it is written.

Note: `mutual_score` in `similarity.py` is an optional extra. It is tested but not used by the
program yet.

---

## 5. Who focuses on what

Everyone must be able to explain the flow in Section 3. Each member also goes deep on one
part (the same split as the Project Blueprint):

| Member | Must explain line by line | Study Guide sections |
| --- | --- | --- |
| Harsimar Toor | `data.center`, `data.weights_from_priorities`, `linalg_tools.dot`, `linalg_tools.norm`, `similarity.cosine` | 2, 3 |
| Kahl Deriada | `linalg_tools.mat_vec`, `similarity.weighted_dot`, `weighted_cosine`, `score_all`, `rank_matches`, `explain_match` | 4 |
| Patrick Brost | `personality.archetype_matrix`, `personality_coordinates`, `linalg_tools.rank`, `null_space`, `checks.survey_rank_report` | 5, 6 |
| Enzo Costan | `linalg_tools.gauss_jordan`, `solve_system`, `inverse` | 7 |
| Enri Costan | `linalg_tools.det`, `det_cofactor`, `cramer`, and test 13 in `tests/tests.py` | 8 |

### Python you need to recognise (for beginners)

| You see | It means |
| --- | --- |
| `def dot(u, v):` | Defines a function named `dot` that takes two inputs |
| `return total` | The function's answer |
| `for a, b in zip(u, v):` | Walk through both vectors together, one pair of entries at a time |
| `[dot(row, u) for row in M]` | Build a list: the dot product of each row of M with u |
| `A[i][j]` | Row i, column j of matrix A (counting starts at 0) |
| `Fraction(12, 5)` | The exact number 12/5, so answers do not turn into 2.4000000001 |
| `import numpy as np` | Load NumPy. It is used only to store data and to **check** the from-scratch functions |
| `# text` | A comment for humans; Python ignores it |

---

## 6. Exercises: prove to yourself that you understand

Do each one on paper first, then check with the program. Undo any code change afterwards with
`git restore <file>` (for example `git restore src/personality.py`).

1. **Dot product.** Compute A . B for A = (3, -1, 4) and B = (2, 0, 4). Answer: 22 (test 1).
2. **Gauss-Jordan by hand.** P01 rates Adventurous 3, Introvert 4, Athletic 4, so
   b = (0, 1, 1) after subtracting 3. Solve M c = b with M's columns (2, 0, 1), (1, 1, 0),
   (0, 1, 2). Then run `python src/main.py --code P01 --steps` and compare every row operation.
   Answer: c = (-1/5, 2/5, 3/5). (Bonus: P07 gives b = (2, 0, 1), exactly the Outgoing Explorer
   profile, so c = (1, 0, 0). Why?)
3. **Determinant.** Compute det(M) for the same M by cofactor expansion. Answer: 5.
4. **What do the weights do?** In `src/data.py`, change `PRIORITY_WEIGHT = 2.0` to `1.0` and run
   `python src/main.py --code P01`. The Score column now equals the "Without priorities" column,
   and the order changes: P11 moves into third place and P05 drops out. Explain why. Then undo
   the change.
5. **What if the types are dependent?** In `src/personality.py`, change the third type to
   `(3, 1, 1)` (the sum of the first two). Run the program: det(M) becomes 0 and it stops with
   *The archetypes are not independent*. Explain why using the Equivalent Statements from
   Chapter 2. Then undo the change.
6. **What does a test catch?** In `tests/tests.py`, change `assert dot(A, B) == 22` to `23` and
   run the tests. One test now fails. Undo the change.

---

## 7. Using the real survey data

`data/responses.csv` already holds the 25 real responses. If more answers come in, add them as
new rows in the same format (code, 18 ratings, 3 priorities), or export the form again:

1. In the Google Form, open **Responses**, then **Link to Sheets**.
2. In Google Sheets: **File > Download > Comma-separated values (.csv)**.
3. Save it as `data/responses.csv` (replacing the old one).
4. Run `python tests/tests.py`, then `python src/main.py`. Test 18 expects exactly 25 rows, so
   update that number in `tests/tests.py` if the count changes.

The header row must name each interest with its key (`adventurous`, `introvert`, `athletic`,
`outdoors`, `music`, `movies`, `gaming`, `reading`, `art`, `foodie`, `coffee`, `pets`, `party`,
`fashion`, `tech`, `humor`, `family`, `career`) or its label (for example `Pets`). Questions that
contain the label also work. If a column is not recognised, the program says which one; rename
that header cell in the CSV. Rows with missing or invalid answers are skipped with a warning.

Keep the GitHub repository **private**, because it holds survey answers.

---

## 8. Problems and fixes

| Problem | Fix |
| --- | --- |
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `An Application Control policy has blocked this file` (pip) | Use `python -m pip install ...` instead of `pip install ...` |
| `Failed to build 'pyyaml'` | Make sure `requirements.txt` lists `ipykernel`, not `jupyter`, then reinstall |
| Notebook says `No module named 'numpy'` | The notebook uses the wrong Python. Switch the kernel to **.venv** (Section 2C) |
| `python is not recognized` | Install Python from python.org and tick **Add python.exe to PATH** |
| Terminal line does not start with `(.venv)` | Run `.venv\Scripts\activate` |
| `No respondent with code ...` | The error lists the valid codes; use one of them |
| `Please tell me who you are` (Git) | `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"` |

---

## 9. Working together with Git

```
git pull                              # always first: get everyone's latest work
git checkout -b yourname/task         # your own branch, for example enri/cramer-notes
git add .
git commit -m "Describe what you changed"
git push -u origin yourname/task      # then open a Pull Request on GitHub
```

One other member reviews the Pull Request and clicks **Merge**. Afterwards everyone runs
`git checkout main` and `git pull`.
