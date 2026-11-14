"""
linalg_tools.py - Linear algebra functions written from scratch (no NumPy shortcuts).

Every function here is written step by step so it can be explained in the
defense. tests/tests.py checks each one against NumPy.

Chapter map
-----------
dot, norm, mat_vec ............ Ch 4.1 (vectors) and Ch 1/4 (matrix-vector product)
gauss_jordan, solve_system .... Ch 2.1, 2.2 (echelon form, Gauss-Jordan)
inverse ....................... Ch 2.3 (finding A^-1 with [A | I])
det, det_cofactor ............. Ch 3.1-3.3 (determinants, cofactor expansion)
cramer ........................ Ch 3.5 (Cramer's rule)
rank, null_space .............. Ch 4.7, 4.9 (homogeneous systems, rank)

Exact arithmetic: if every entry is an integer or a Fraction, the functions
automatically use Python Fractions, so answers like 12/5 stay exact instead of
becoming 2.4000000000000004.
"""

import math
from fractions import Fraction
from numbers import Integral, Rational

TOL = 1e-9  # a float smaller than this counts as zero


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _is_zero(x):
    """True if x is zero (exactly for Fractions/ints, within TOL for floats)."""
    if isinstance(x, Rational):
        return x == 0
    return abs(x) < TOL


def _is_exact(M):
    """True if every entry is an integer or Fraction."""
    return all(isinstance(x, Rational) for row in M for x in row)


def to_fractions(M):
    """Convert a matrix (list of rows) to Fractions so arithmetic is exact."""
    out = []
    for row in M:
        new_row = []
        for x in row:
            if isinstance(x, Integral):
                new_row.append(Fraction(int(x)))
            else:
                new_row.append(Fraction(x).limit_denominator(10 ** 9))
        out.append(new_row)
    return out


def fmt(x):
    """Readable text for a number: Fractions as 12/5, floats with 4 digits."""
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else "%d/%d" % (x.numerator, x.denominator)
    if isinstance(x, Integral):
        return str(int(x))
    return "%.4g" % x


def format_matrix(A):
    """Return a matrix as aligned text, one row per line."""
    cells = [[fmt(x) for x in row] for row in A]
    widths = [max(len(cells[i][j]) for i in range(len(cells))) for j in range(len(cells[0]))]
    lines = []
    for row in cells:
        lines.append("  [ " + "  ".join(c.rjust(w) for c, w in zip(row, widths)) + " ]")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Vectors and matrix-vector product (Ch 4.1)
# ----------------------------------------------------------------------------
def dot(u, v):
    """Dot product: u . v = u1*v1 + u2*v2 + ... + un*vn."""
    if len(u) != len(v):
        raise ValueError("dot: vectors must have the same length")
    total = 0
    for a, b in zip(u, v):
        total += a * b
    return total


def norm(u):
    """Length of a vector: ||u|| = sqrt(u . u)."""
    return math.sqrt(dot(u, u))


def mat_vec(M, u):
    """Matrix-vector product M u. Entry i is (row i of M) . u."""
    return [dot(row, u) for row in M]


# ----------------------------------------------------------------------------
# Gauss-Jordan elimination (Ch 2.1 - 2.2)
# ----------------------------------------------------------------------------
def gauss_jordan(M, verbose=False, n_cols=None):
    """
    Reduce M to reduced row echelon form (RREF) using the three elementary
    row operations (Definition 2.2): swap rows, scale a row, add a multiple
    of one row to another.

    n_cols: only look for pivots in the first n_cols columns. Use this for an
            augmented matrix [A | b] so the b column is never used as a pivot.
    verbose: print every row operation and the matrix after it.

    Returns (R, pivot_columns). The RREF is unique (Theorem 2.2), even though
    different pivot choices produce different intermediate steps.
    """
    A = [list(row) for row in M]
    exact = _is_exact(A)
    if exact:
        A = to_fractions(A)
    rows, cols = len(A), len(A[0])
    limit = cols if n_cols is None else n_cols
    pivots = []
    r = 0

    def log(text):
        if verbose:
            print(text)
            print(format_matrix(A))

    for c in range(limit):
        if r >= rows:
            break
        # Choose the pivot row. Exact: first nonzero (like by hand).
        # Floats: largest absolute value (more accurate).
        if exact:
            p = next((i for i in range(r, rows) if not _is_zero(A[i][c])), None)
        else:
            p = max(range(r, rows), key=lambda i: abs(A[i][c]))
            if _is_zero(A[p][c]):
                p = None
        if p is None:
            continue
        if p != r:                                   # Type I: swap
            A[r], A[p] = A[p], A[r]
            log("R%d <-> R%d" % (r + 1, p + 1))
        pivot = A[r][c]
        if pivot != 1:                               # Type II: scale
            A[r] = [x / pivot for x in A[r]]
            log("R%d <- R%d / (%s)" % (r + 1, r + 1, fmt(pivot)))
        for i in range(rows):                        # Type III: eliminate
            if i != r and not _is_zero(A[i][c]):
                factor = A[i][c]
                A[i] = [a - factor * b for a, b in zip(A[i], A[r])]
                log("R%d <- R%d - (%s) R%d" % (i + 1, i + 1, fmt(factor), r + 1))
        pivots.append(c)
        r += 1
    return A, pivots


def solve_system(A, b, verbose=False):
    """
    Solve A x = b by Gauss-Jordan on the augmented matrix [A | b].

    Returns a dict:
      status   "unique", "none" (inconsistent), or "infinite" (free variables)
      solution the solution list (unique), or one particular solution (infinite)
      pivots   pivot column numbers
      free     free column numbers (empty when unique)
      rref     the reduced augmented matrix
    """
    n = len(A[0])
    aug = [list(A[i]) + [b[i]] for i in range(len(A))]
    R, pivots = gauss_jordan(aug, verbose=verbose, n_cols=n)

    # A row (0 0 ... 0 | nonzero) means no solution (remark 1 in the slides).
    for row in R:
        if all(_is_zero(x) for x in row[:n]) and not _is_zero(row[n]):
            return {"status": "none", "solution": None, "pivots": pivots,
                    "free": [c for c in range(n) if c not in pivots], "rref": R}

    free = [c for c in range(n) if c not in pivots]
    solution = [0 * R[0][0]] * n
    solution = list(solution)
    for row_index, col in enumerate(pivots):
        solution[col] = R[row_index][n]
    status = "unique" if not free else "infinite"
    return {"status": status, "solution": solution, "pivots": pivots, "free": free, "rref": R}


def inverse(M):
    """
    Inverse by reducing [M | I] to [I | M^-1] (Section 2.3).
    Returns None when M is singular (no inverse).
    """
    n = len(M)
    aug = [list(M[i]) + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    R, pivots = gauss_jordan(aug, n_cols=n)
    if len(pivots) < n:
        return None
    return [row[n:] for row in R]


def rank(M):
    """Rank = number of pivots (nonzero rows) in the RREF (Section 4.9)."""
    _, pivots = gauss_jordan(M)
    return len(pivots)


def null_space(A):
    """
    Basis of the solutions of A x = 0 (Section 4.7), read from the RREF:
    one basis vector per free column.
    """
    R, pivots = gauss_jordan(A)
    n = len(A[0])
    zero = 0 * R[0][0]
    basis = []
    for f in range(n):
        if f in pivots:
            continue
        vec = [zero] * n
        vec[f] = zero + 1
        for row_index, col in enumerate(pivots):
            vec[col] = -R[row_index][f]
        basis.append(vec)
    return basis


# ----------------------------------------------------------------------------
# Determinants (Ch 3) and Cramer's rule
# ----------------------------------------------------------------------------
def det(M):
    """
    Determinant by reduction to triangular form (Section 3.2):
    swapping two rows flips the sign, adding a multiple of a row changes
    nothing, and a triangular matrix has det = product of the diagonal.
    """
    n = len(M)
    if any(len(row) != n for row in M):
        raise ValueError("det: matrix must be square")
    A = [list(row) for row in M]
    exact = _is_exact(A)
    if exact:
        A = to_fractions(A)
    sign = 1
    result = Fraction(1) if exact else 1.0
    for c in range(n):
        if exact:
            p = next((i for i in range(c, n) if not _is_zero(A[i][c])), None)
        else:
            p = max(range(c, n), key=lambda i: abs(A[i][c]))
            if _is_zero(A[p][c]):
                p = None
        if p is None:
            return Fraction(0) if exact else 0.0
        if p != c:
            A[c], A[p] = A[p], A[c]
            sign = -sign
        result = result * A[c][c]
        for i in range(c + 1, n):
            factor = A[i][c] / A[c][c]
            A[i] = [a - factor * b for a, b in zip(A[i], A[c])]
    return sign * result


def det_cofactor(M):
    """
    Determinant by cofactor expansion along row 1 (Section 3.3).
    Costs about n! operations, so it is only allowed for small matrices.
    Used to cross-check det().
    """
    n = len(M)
    if n > 8:
        raise ValueError("det_cofactor is too slow for n > 8 (it needs about n! steps)")
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total = 0
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in M[1:]]   # delete row 1 and column j
        total += ((-1) ** j) * M[0][j] * det_cofactor(minor)
    return total


def cramer(A, b):
    """
    Cramer's rule (Section 3.5): x_i = det(A_i) / det(A), where A_i is A with
    column i replaced by b. Needs det(A) != 0.
    """
    n = len(A)
    D = det(A)
    if _is_zero(D):
        raise ValueError("cramer: det(A) = 0, so Cramer's rule does not apply")
    solution = []
    for i in range(n):
        Ai = [list(row) for row in A]
        for r in range(n):
            Ai[r][i] = b[r]
        solution.append(det(Ai) / D)
    return solution
