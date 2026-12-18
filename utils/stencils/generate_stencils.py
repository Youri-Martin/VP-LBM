"""Write the 2D velocity sets used in this project to D2Q{Q}.csv, and the 1D stencils
D1Q{n}_from_D2Q{Q}.csv of Fig. 9 that follow from them.

A wave along x on an nx-by-1 grid only sees the cx component of the velocities, so the 1D
stencil sums the parent's weights over cy, w_1d(cx) = sum_cy w(cx, cy), and keeps its cs2.

File format:

    # D2Q9
    # cs2 = 0.3333333333333333
    cx,cy,w
    0,0,0.4444444444444444
    ...

The order of the velocities fixes the column order of the moment matrices in
../transformation_matrices, so do not reorder them.
"""

from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# (cs2, [(cx, cy, w), ...]); every (cx, cy) is expanded over the 8 symmetries
# of the square.
STENCILS = {
    "D2Q9": (1.0 / 3.0, [
        (0, 0, 4.0 / 9.0),
        (1, 0, 1.0 / 9.0),
        (1, 1, 1.0 / 36.0),
    ]),
    # doi:10.1016/j.compfluid.2019.104257
    "D2Q13": (2.0 / 5.0, [
        (0, 0, 2.0 / 5.0),
        (1, 0, 8.0 / 75.0),
        (1, 1, 1.0 / 25.0),
        (2, 0, 1.0 / 300.0),
    ]),
    "D2Q17": (0.370251867018339, [
        (0, 0, 0.4020051469091126),
        (1, 0, 0.11615486649778154),
        (1, 1, 0.03300635362298691),
        (2, 2, 0.00007907860216591813),
        (3, 0, 0.00025841454978746756),
    ]),
    # doi:10.1016/j.compfluid.2019.104257
    "D2Q25": (4.0 / 7.0, [
        (0, 0, 72.0 / 245.0),
        (1, 0, 16.0 / 147.0),
        (1, 1, 16.0 / 315.0),
        (2, 0, 1.0 / 105.0),
        (2, 1, 8.0 / 2205.0),
        (2, 2, 1.0 / 8820.0),
    ]),
    "D2Q37": (0.697953322019683, [
        (0, 0, 0.2331506691323525),
        (1, 0, 0.1073060915422190),
        (1, 1, 0.05766785988879488),
        (2, 0, 0.01420821615845075),
        (2, 1, 0.005353049000513775),
        (2, 2, 0.0010119375926735755),
        (3, 0, 0.00024530102775771735),
        (3, 1, 0.0002834142529941982),
    ]),
    "D2Q49": (0.757813562042553, [
        (0, 0, 0.2148621569562159),
        (1, 0, 0.10466324937773665),
        (1, 1, 0.05927990283603212),
        (2, 0, 0.016329411241508003),
        (2, 1, 0.006656072851564518),
        (2, 2, 0.0014236189699711052),
        (3, 0, 0.00038641376938724455),
        (3, 1, 0.00044284732290059493),
        (3, 3, 2.916903914066643e-6),
        (4, 4, 2.2046291628739508e-7),
        (5, 0, 8.868505503256195e-7),
    ]),
    # doi:10.1155/2014/142907
    "D2Q81": (1.06279, [
        (0, 0, 1.5381368561993594e-1),
        (1, 0, 9.038457722402873e-2),
        (1, 1, 6.091501693603992e-2),
        (2, 0, 2.422094497451114e-2),
        (2, 1, 1.3146486542343966e-2),
        (2, 2, 3.962506947769071e-3),
        (3, 0, 1.8542634450574055e-3),
        (3, 1, 1.6035095499280431e-3),
        (3, 2, 2.224914209115689e-4),
        (4, 0, 1.0005397521769796e-4),
        (4, 1, 3.4398327658312326e-5),
        (3, 3, 5.449480432769598e-5),
        (4, 2, 1.8837067344235765e-5),
        (5, 0, 2.404449821096885e-6),
        (5, 2, 4.3501093550344725e-7),
    ]),
    # doi:10.1155/2014/142907
    "D2Q141": (1.42768, [
        (0, 0, 1.1508949125706189e-1),
        (1, 0, 7.5595334899625166e-2),
        (1, 1, 5.773436312195037e-2),
        (2, 0, 2.9033095241565582e-2),
        (2, 1, 1.8074672747613353e-2),
        (2, 2, 7.4435479269746455e-3),
        (3, 0, 4.254992888722846e-3),
        (3, 1, 3.775914545152792e-3),
        (3, 2, 9.551066151606263e-4),
        (4, 0, 4.992697370124828e-4),
        (4, 1, 2.1766901272228135e-4),
        (3, 3, 2.7427360033189315e-4),
        (4, 2, 1.3852638332696371e-4),
        (5, 0, 1.2905073342509215e-5),
        (4, 3, 5.932364890382031e-6),
        (5, 1, 1.616118588730981e-5),
        (5, 2, 2.4159493337948245e-6),
        (4, 4, 3.310185352787565e-6),
        (5, 3, 1.308641070189205e-6),
        (6, 0, 1.1118416570950374e-7),
        (6, 1, 4.61213051379326e-7),
        (6, 3, 3.653051872736459e-8),
        (7, 0, 8.327385375339578e-9),
        (7, 2, 2.310924781434726e-9),
    ]),
}


def expand(shells):
    """All distinct images of each (cx, cy) under the symmetries of the square."""
    velocities, seen = [], set()
    for a, b, w in shells:
        images = [(a, b), (-a, b), (a, -b), (-a, -b), (b, a), (-b, a), (b, -a), (-b, -a)]
        for c in images:
            if c not in seen:
                seen.add(c)
                velocities.append((*c, w))
    return velocities


def collapse(name, cs2, velocities):
    """The 1D stencil of a 2D parent: weights summed over cy, same cs2 (as written to file)."""
    cx = sorted({v[0] for v in velocities})
    # numpy's (pairwise) sum over the weights in file order, as the stored files were made
    w = [float(np.array([float(repr(wi)) for c, _, wi in velocities if c == x]).sum()) for x in cx]
    return f"D1Q{len(cx)}_from_{name}", [(x, 0, wi) for x, wi in zip(cx, w)]


def write(name, cs2, velocities):
    with open(OUT_DIR / f"{name}.csv", "w") as f:
        f.write(f"# {name}\n# cs2 = {cs2!r}\ncx,cy,w\n")
        for cx, cy, w in velocities:
            f.write(f"{cx},{cy},{w!r}\n")


def main():
    for name, (cs2, shells) in STENCILS.items():
        velocities = expand(shells)
        assert len(velocities) == int(name.split("Q")[1]), name
        total = sum(w for _, _, w in velocities)
        write(name, cs2, velocities)
        print(f"{name:7s} Q={len(velocities):3d}  cs2={cs2:.6f}  sum(w)={total:.12f}")
        name_1d, velocities_1d = collapse(name, cs2, velocities)
        write(name_1d, cs2, velocities_1d)
        print(f"  {name_1d}")


if __name__ == "__main__":
    main()
