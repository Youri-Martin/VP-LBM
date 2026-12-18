"""Build the MRT moment matrices in transformation_matrices/ from the stencils in stencils/.

    python utils/MRT_matrices.py --basis unweighted  --stencil D2Q37   # M_D2Q37.csv, M_D2Q37_meta.csv
    python utils/MRT_matrices.py --basis weighted --stencil D2Q37   # M_D2Q37_w.csv
    python utils/MRT_matrices.py --basis weighted --all             # every stencil, 2D and 1D
    python utils/MRT_matrices.py --check                            # rebuild both bases, compare with the stored files

--basis unweighted. 2D: the candidate moment polynomials are the
harmonics Re z^n and Im z^n (z = c_x + i c_y) times powers of r^2 = c_x^2 + c_y^2, ordered by
total degree. The lowest-degree candidates that are linearly independent on the stencil are
kept and orthogonalised with Gram-Schmidt under the plain sum over the velocities. 1D
(D1Q{n}_from_{parent}): row k is the monic polynomial c_x^k, orthogonalised the same way;
the matrix depends on the velocities only, so it is written once per D1Q{n}. Every step is
exact (fractions.Fraction); floating point is used only when the matrix is written. The
(degree, n, k) of each row goes to M_{name}_meta.csv (1D: (k, k mod 2, k // 2)).

--basis weighted (stable by construction). The same rows, in the same order, orthonormalised
under <a, b>_w = sum_j w_j a_j b_j, so that M_w diag(w) M_w^T = I and M_w^-1 = diag(w) M_w^T.
The transform is lower triangular, so the nested polynomial spans and the meta file are
unchanged. With the unweighted basis, A = M^-1 diag(s) M is not self-adjoint in the 1/w norm
and a collision with every rate in [0, 2] can still amplify perturbations; with the weighted
basis I - A is self-adjoint with eigenvalues 1 - s and the field-free update cannot grow.
It depends on the weights, so it is written per stencil (M_{name}_w.csv, also for 1D).
Gram-Schmidt runs twice per row in double precision (agrees with 60 digits to < 1e-13).
"""

import argparse
import struct
import sys
from decimal import Decimal
from fractions import Fraction
from math import comb, lcm
from pathlib import Path

import numpy as np

UTILS_DIR = Path(__file__).resolve().parent
STENCIL_DIR = UTILS_DIR / "stencils"
OUT_DIR = UTILS_DIR / "transformation_matrices"


def load_stencil(name):
    """Velocities (cx, cy) of stencils/{name}.csv in file order, as exact integers."""
    lines = [l for l in (STENCIL_DIR / f"{name}.csv").read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    # lines[0] is the header; the weights are not needed. int() refuses non-integers.
    return [(int(f[0]), int(f[1])) for f in (l.split(",") for l in lines[1:])]


# ---------------------------------------------------------------------------
# Candidate polynomials. A polynomial is a dict {(a, b): c} for c x^a y^b.
# ---------------------------------------------------------------------------

def poly_mul(p, q):
    out = {}
    for (a1, b1), c1 in p.items():
        for (a2, b2), c2 in q.items():
            out[a1 + a2, b1 + b2] = out.get((a1 + a2, b1 + b2), 0) + c1 * c2
    return {m: c for m, c in out.items() if c != 0}


def poly_pow(p, k):
    out = {(0, 0): 1}
    for _ in range(k):
        out = poly_mul(out, p)
    return out


R2 = {(2, 0): 1, (0, 2): 1}   # r^2 = x^2 + y^2


def harmonic_parts(n):
    """[Re z^n, Im z^n] without the one that is identically zero (Im z^0).

    Term j of the binomial expansion of (x + i y)^n is C(n, j) x^(n-j) (i y)^j.
    """
    re, im = {}, {}
    for j in range(n + 1):
        (re if j % 2 == 0 else im)[n - j, j] = comb(n, j) * (1, 1, -1, -1)[j % 4]
    return [p for p in (re, im) if p]


def y_degree(p):
    return max(b for a, b in p)


def candidates(max_deg):
    """Candidates (deg, n, k, h) up to total degree max_deg, h = harmonic part.

    The polynomial is h (x^2 + y^2)^k with deg = n + 2k. Multiplying a harmonic
    by powers of r^2 gives higher copies of the same irrep. The candidates are
    ordered by total degree, then by angular order n. The Re and Im parts of the
    same (deg, n) are ordered by their highest power of y, lowest first, so the
    one without a y^n term comes first: Re z^n for odd n, Im z^n for even n
    (x before y, but 2xy before x^2 - y^2). This fixes the row order of M.
    """
    for deg in range(max_deg + 1):
        for n in range(deg % 2, deg + 1, 2):
            for h in sorted(harmonic_parts(n), key=y_degree):
                yield deg, n, (deg - n) // 2, h


def candidate_poly(cand):
    deg, n, k, h = cand
    return poly_mul(h, poly_pow(R2, k))


def eval_row(p, stencil):
    """Values of polynomial p at every stencil velocity (exact integers)."""
    return [sum(c * cx**a * cy**b for (a, b), c in p.items()) for cx, cy in stencil]


# ---------------------------------------------------------------------------
# Selection and orthogonalisation
# ---------------------------------------------------------------------------

def reduce_row(row, echelon):
    """Reduce row against echelon = [(pivot, row), ...].

    The result is zero exactly when row lies in the span of the echelon rows.
    """
    r = [Fraction(v) for v in row]
    for p, e in echelon:
        if r[p]:
            f = r[p] / e[p]
            r = [ri - f * ei for ri, ei in zip(r, e)]
    return r


def select_moments(stencil):
    """Keep each candidate whose stencil values are independent of those kept so far.

    The test is exact. At most NN rows can be independent, so the search stops
    once NN moments are kept.
    """
    NN = len(stencil)
    kept, echelon = [], []
    for cand in candidates(2 * NN):   # degree 2 NN is a generous search ceiling
        r = reduce_row(eval_row(candidate_poly(cand), stencil), echelon)
        pivot = next((i for i, v in enumerate(r) if v != 0), None)
        if pivot is None:
            continue
        echelon.append((pivot, r))
        kept.append(cand)
        if len(kept) == NN:
            return kept
    raise RuntimeError(f"only {len(kept)} independent moments up to degree {2 * NN}")


def moment_matrix(kept, stencil):
    return [eval_row(candidate_poly(c), stencil) for c in kept]


def gram_schmidt(M):
    """Exact Gram-Schmidt without normalisation. Returns (Mraw, T) with Mraw = T M.

    Row k of M is replaced by its part orthogonal to rows 0, ..., k-1. In terms
    of a QR decomposition M^T = Q^T R this is Mraw = diag(R) Q, since row k of
    M is sum_{j<=k} R_jk q_j and so R_kk q_k = M_k - sum_{j<k} R_jk q_j. Each
    row is the projection of an integer vector onto a rational subspace, so it
    is rational and computed exactly; the square roots in Q and R never appear.
    T is unit lower-triangular (T = diag(R) R^-T).
    """
    Mraw, T, norms = [], [], []
    for k, m in enumerate(M):
        v = [Fraction(a) for a in m]
        t = [Fraction(int(j == k)) for j in range(len(M))]
        for vj, tj, nj in zip(Mraw, T, norms):
            c = sum(a * b for a, b in zip(m, vj)) / nj   # <M_k, v_j> / <v_j, v_j>
            if c:
                v = [a - c * b for a, b in zip(v, vj)]
                t = [a - c * b for a, b in zip(t, tj)]
        Mraw.append(v)
        T.append(t)
        norms.append(sum(a * a for a in v))
    return Mraw, T


def orthogonal_polys(T, polys):
    """p_k = sum_j T_kj polys_j: the polynomial whose stencil values are row k of Mraw."""
    out = []
    for t in T:
        p = {}
        for tj, q in zip(t, polys):
            if tj:
                for mono, c in q.items():
                    p[mono] = p.get(mono, 0) + tj * c
        out.append({m: c for m, c in p.items() if c != 0})
    return out


def is_orthogonal(Mraw):
    """True if Mraw Mraw^T is diagonal. Rows are scaled to integers to keep this fast."""
    scaled = [[int(v * lcm(*(w.denominator for w in row))) for v in row] for row in Mraw]
    return all(sum(a * b for a, b in zip(scaled[i], scaled[j])) == 0 for i in range(len(scaled)) for j in range(i + 1, len(scaled)))


def build(name):
    stencil = load_stencil(name)
    kept = select_moments(stencil)
    Mraw, T = gram_schmidt(moment_matrix(kept, stencil))
    return stencil, kept, Mraw, T


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

def to_double(q):
    """Convert p/q as float(p) / float(q), the convention of the stored matrices.

    Numerator and denominator are rounded separately, then divided. When p or q
    exceeds 2^53 (only for D2Q49, D2Q81 and D2Q141) this can differ by one or
    two units in the last place from the correctly rounded float(q), a relative
    difference below 5e-16.
    """
    return float(q.numerator) / float(q.denominator)


def csv_number(x):
    """Number format of the stored matrices.

    Shortest digits that read back as the same double, exponent notation outside
    1e-6 <= |x| < 1e10, whole numbers without a decimal point.
    """
    if x == 0:
        return "0"
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    digits = "".join(map(str, digits))
    e = len(digits) + exp - 1                        # |x| = d.ddd * 10^e
    digits = digits.rstrip("0")
    sign = "-" if x < 0 else ""
    if e >= 10 or e <= -7:
        mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        return f"{sign}{mantissa}e{'+' if e > 0 else '-'}{abs(e)}"
    if e < 0:
        return f"{sign}0.{'0' * (-e - 1)}{digits}"
    whole, frac = digits[:e + 1].ljust(e + 1, "0"), digits[e + 1:]
    return sign + whole + ("." + frac if frac else "")


def matrix_csv(Mraw):
    return "".join(",".join(csv_number(to_double(v)) for v in row) + "\n" for row in Mraw)


def meta_csv(kept):
    return "".join(f"{deg},{n},{k}\n" for deg, n, k, _ in kept)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def monomial_str(a, b):
    return " ".join(s if e == 1 else f"{s}^{e}" for s, e in (("x", a), ("y", b)) if e)


def terms_str(terms):
    """Join (coefficient, symbol) pairs into 'c1 s1 + c2 s2 - ...'."""
    out = ""
    for c, s in terms:
        c = Fraction(c)
        body = s if (s and abs(c) == 1) else f"{abs(c)} {s}".strip()
        out += (("-" if c < 0 else "") if not out else (" - " if c < 0 else " + ")) + body
    return out or "0"


def sorted_monomials(p):
    return sorted(p, key=lambda m: (-sum(m), -m[0]))   # highest total degree first


def poly_str(p):
    return terms_str([(p[m], monomial_str(*m)) for m in sorted_monomials(p)])


def candidate_str(cand):
    deg, n, k, h = cand
    hs = poly_str(h)
    if k == 0:
        return hs
    if hs == "1":
        return f"(x^2 + y^2)^{k}" if k > 1 else "x^2 + y^2"
    r = "(x^2 + y^2)" + (f"^{k}" if k > 1 else "")
    return (f"({hs})" if len(h) > 1 else hs) + " " + r


def moment_str(p):
    """Like poly_str, but with the conserved moments 1 -> rho, x -> rho u_x, y -> rho u_y."""
    rest = {m: c for m, c in p.items() if sum(m) > 1}
    terms = [(rest[m], monomial_str(*m)) for m in sorted_monomials(rest)]
    for mono, name in (((0, 0), "rho"), ((1, 0), "rho u_x"), ((0, 1), "rho u_y")):
        if p.get(mono):
            terms.append((p[mono], name))
    return terms_str(terms)


# ---------------------------------------------------------------------------
# 1D stencils and the weighted basis
# ---------------------------------------------------------------------------

def velocities(name):
    """D1Q{n}_from_{parent} -> D1Q{n}: the unweighted matrix and the meta file depend on the velocities only."""
    return name.split("_from_")[0]


def build_1d(name):
    """Monic polynomials in c_x orthogonal under the plain sum, row k of degree k (exact)."""
    cx = [cx for cx, _ in load_stencil(name)]
    rows = []
    for k in range(len(cx)):
        p = [Fraction(c) ** k for c in cx]
        for q in rows:
            p = [a - sum(x * y for x, y in zip(p, q)) / sum(y * y for y in q) * b for a, b in zip(p, q)]
        rows.append(p)
    return rows, [(k, k % 2, k // 2, None) for k in range(len(cx))]


def unweighted(name):
    """(exact rows of M, kept candidates) in the unweighted basis."""
    if name.startswith("D1Q"):
        return build_1d(name)
    _, kept, Mraw, _ = build(name)
    return Mraw, kept


def weights(name):
    return np.loadtxt(STENCIL_DIR / f"{name}.csv", delimiter=",", skiprows=3)[:, 2]


def weighted_basis(M, w, passes=2):
    """Gram-Schmidt of the rows of M under <a, b>_w = sum_j w_j a_j b_j, rows normalised."""
    R = np.array(M, dtype=float)
    for a in range(len(R)):
        for _ in range(passes):
            for b in range(a):
                R[a] -= (w * R[a] * R[b]).sum() * R[b]
        R[a] /= np.sqrt((w * R[a] ** 2).sum())
    return R


def files(name, basis):
    """{path: text} of the stored files of one stencil in one basis."""
    Mraw, kept = unweighted(name)
    if basis == "weighted":
        Mw = weighted_basis([[to_double(v) for v in row] for row in Mraw], weights(name))
        return {OUT_DIR / f"M_{name}_w.csv": "".join(",".join(csv_number(float(v)) for v in r) + "\n" for r in Mw)}
    v = velocities(name)
    return {OUT_DIR / f"M_{v}.csv": matrix_csv(Mraw), OUT_DIR / f"M_{v}_meta.csv": meta_csv(kept)}


def verify_weighted(name):
    """max |M_w W M_w^T - I| and the conserved rows 1, c_x/c_s(, c_y/c_s) of the stored M_w."""
    Mw = np.loadtxt(OUT_DIR / f"M_{name}_w.csv", delimiter=",", ndmin=2)
    data = np.loadtxt(STENCIL_DIR / f"{name}.csv", delimiter=",", skiprows=3)
    c, w = data[:, :2], data[:, 2]
    cs = np.sqrt((w * c[:, 0] ** 2).sum())
    cons = [np.abs(Mw[0] - 1).max(), np.abs(Mw[1] - c[:, 0] / cs).max()]
    if not name.startswith("D1Q"):
        cons.append(np.abs(Mw[2] - c[:, 1] / cs).max())
    return np.abs(Mw @ (w[:, None] * Mw.T) - np.eye(len(w))).max(), max(cons)


def stencils():
    key = lambda s: (s.startswith("D1Q"), int(s.split("_")[0][3:]), s)
    return sorted((p.stem for p in STENCIL_DIR.glob("D*Q*.csv")), key=key)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def print_moments(name):
    stencil, kept, Mraw, T = build(name)
    print(f"{name}: {len(stencil)} velocities\n")
    print("Selected moments (deg = n + 2k):")
    print(f"{'row':>4} {'deg':>4} {'n':>3} {'k':>3}  polynomial")
    for row, c in enumerate(kept):
        print(f"{row:>4} {c[0]:>4} {c[1]:>3} {c[2]:>3}  {candidate_str(c)}")
    polys = orthogonal_polys(T, [candidate_poly(c) for c in kept])
    assert all(eval_row(p, stencil) == row for p, row in zip(polys, Mraw))
    assert is_orthogonal(Mraw)
    print(f"\nOrthogonalised moments, the rows of M_{name}.csv (x = c_x, y = c_y):")
    for row, p in enumerate(polys):
        print(f"{row:>4}  {moment_str(p)}")
    print()


def make(name, basis):
    """Build one stencil and write its files if they changed."""
    if basis == "unweighted" and not name.startswith("D1Q"):
        print_moments(name)
    OUT_DIR.mkdir(exist_ok=True)
    for path, text in files(name, basis).items():
        if path.exists() and path.read_bytes() == text.encode():
            print(f"{path.name}: unchanged")
        else:
            path.write_bytes(text.encode())
            print(f"{path.name}: written")


def check():
    """Rebuild every stencil in both bases and compare with the stored files. Returns True if all match.

    unweighted: the CSV files are byte-for-byte identical (2D: also the meta file).
    weighted: byte-for-byte identical, w-orthonormal and with the conserved rows exact.
    """
    print(f"{'stencil':20}{'unweighted':>11}{'weighted':>10}{'|M W M^T - I|':>15}{'conserved':>11}")
    all_ok = True
    for name in stencils():
        res = {}
        for basis in ("unweighted", "weighted"):
            res[basis] = all(p.exists() and p.read_bytes() == t.encode() for p, t in files(name, basis).items())
        orth, cons = verify_weighted(name) if res["weighted"] else (np.nan, np.nan)
        ok = res["unweighted"] and res["weighted"] and orth < 1e-12 and cons < 1e-12
        all_ok &= ok
        f = lambda b: "ok" if b else "FAIL"
        print(f"{name:20}{f(res['unweighted']):>11}{f(res['weighted']):>10}{orth:>15.1e}{cons:>11.1e}")
    print("\nAll stored matrices are reproduced." if all_ok else "\nMISMATCH, see above.")
    return all_ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basis", choices=["unweighted", "weighted"], default="weighted")
    p.add_argument("--stencil", default="D2Q9", help="one of the files in stencils/ (D2Q* or D1Q*_from_D2Q*)")
    p.add_argument("--all", action="store_true", help="every stencil")
    p.add_argument("--check", action="store_true", help="rebuild every stencil in both bases and compare, without writing")
    args = p.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    for name in (stencils() if args.all else [args.stencil]):
        make(name, args.basis)


if __name__ == "__main__":
    main()
