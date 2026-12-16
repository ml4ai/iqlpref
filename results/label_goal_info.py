#!/usr/bin/env python
"""label_goal_info.py -- how much goal information do the AntMaze human labels carry?
(gp_reward-priors HANDOFF §14.210; DESCRIPTIVE: no IQL, no learned reward, nothing selected)

The four AntMaze preference datasets (PT's labels, 1,000 pairs each, 100-step segments), read
from gp_reward-priors/data/antmaze/<env>/<env>_pref.hdf5.  Those files hold the segments' own
states, cut from d4rl.qlearning_dataset's arrays by PT's indices; ties are [0.5, 0.5].  Ties are
excluded from every agreement figure and counted.

PER SEGMENT (torso x, y = observation dims 0-1, valid steps only):
  path      path length: the summed step distance of the torso
  straight  straight-line progress: |p_first - goal| - |p_last - goal|
  sp        shortest-path progress: D(p_first) - D(p_last), D = the BFS distance through the
            maze's free cells to the evaluation goal's cell, in maze units (cells x
            maze_size_scaling); maze, scaling, offset and goal from the LIVE env (as
            goal_structure.py does; the hardcoded large layout is a different maze, §4.3.110)
  D within a cell -- BILINEAR interpolation between D at the four surrounding free-cell
            centres; a wall corner is dropped and the weights renormalized; the diagonal
            corner only when one of the two cells it shares with the point's own cell is
            free (so no distance leaks across a wall corner).
ANALYSES (per dataset, and pooled):
  1. each measure's agreement with the labels (the segment with the larger measure is
     preferred), ties and equal-measure pairs dropped and counted; exact binomial 95%
     (Clopper-Pearson) intervals.  Paths and straight-line reproduce September's 0.79-0.88 and
     0.55-0.77 as a check.
  2. DISCORDANT pairs: the longer-path segment is not the one with more shortest-path
     progress (neither difference exactly zero).  Their count; the share of labels that
     favour more shortest-path progress, exact 95% interval, two-sided exact binomial p vs 0.5.
  3. (descriptive) logistic regression of "first preferred" on the two segment differences
     (path, sp), each standardised within dataset; coefficients with Wald 95% intervals.

    ON THE BOX, from ~/iqlpref, in pt (needs the live D4RL envs):
        python results/label_goal_info.py > results/label_goal_info_latest.txt
    /opt/anaconda3/envs/irl/bin/python results/label_goal_info.py --selftest
"""

import argparse
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GPR = os.path.join(ROOT, "gp_reward-priors")
for p in (ROOT, GPR):
    sys.path.insert(0, p)
DATA = os.path.join(GPR, "data", "antmaze")
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
INTERP = ("bilinear between the shortest-path distances at the four surrounding free-cell centres; wall "
          "corners dropped and weights renormalized; the diagonal corner only if one of the two cells it "
          "shares with the point's own cell is free")


# --------------------------------------------------------------------------
# Geometry (pure; self-tested)
# --------------------------------------------------------------------------
def cells_of(xy, scaling, offset):
    """As goal_structure.cells_of: the maze cell (row, col) of each (x, y)."""
    row_off, col_off = offset
    col = np.rint(xy[:, 0] / scaling + col_off).astype(np.int64)
    row = np.rint(xy[:, 1] / scaling + row_off).astype(np.int64)
    return row, col


def bfs_distance(free, start):
    """{(row, col): steps} over 4-connected free cells from start (goal_structure.bfs_distance)."""
    free = np.asarray(free, dtype=bool)
    dist = {tuple(start): 0}
    q = deque([tuple(start)])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and n not in dist:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def sp_distance(xy, dist, scaling, offset):
    """Shortest-path distance to the goal at each continuous point, in maze units (see INTERP)."""
    row_off, col_off = offset
    gx = xy[:, 0] / scaling + col_off                         # continuous grid coordinates
    gy = xy[:, 1] / scaling + row_off
    out = np.full(len(xy), np.nan)
    for i, (x, y) in enumerate(zip(gx, gy)):
        own = (int(np.rint(y)), int(np.rint(x)))
        c0, r0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - c0, y - r0
        corners = {(r0, c0): (1 - fy) * (1 - fx), (r0, c0 + 1): (1 - fy) * fx,
                   (r0 + 1, c0): fy * (1 - fx), (r0 + 1, c0 + 1): fy * fx}
        use = {}
        for cell, w in corners.items():
            if cell not in dist:
                continue                                        # a wall (or unreachable)
            if cell[0] != own[0] and cell[1] != own[1]:         # the diagonal of the point's own cell
                if (own[0], cell[1]) not in dist and (cell[0], own[1]) not in dist:
                    continue                                    # both shared neighbours walls: across a corner
            use[cell] = w
        tot = sum(use.values())
        if tot > 1e-12:
            out[i] = sum(w * dist[c] for c, w in use.items()) / tot
        elif own in dist:
            out[i] = dist[own]
    return out * scaling


def segment_measures(xy, mask, goal_xy, dist, scaling, offset):
    """xy [B, T, 2], mask [B, T] -> path, straight, sp per segment."""
    B = len(xy)
    path, straight, sp = np.zeros(B), np.zeros(B), np.zeros(B)
    for b in range(B):
        p = xy[b][mask[b] > 0.5]
        path[b] = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        straight[b] = np.linalg.norm(p[0] - goal_xy) - np.linalg.norm(p[-1] - goal_xy)
        d = sp_distance(p[[0, -1]], dist, scaling, offset)
        sp[b] = d[0] - d[1]
    return path, straight, sp


# --------------------------------------------------------------------------
# Statistics (pure; self-tested)
# --------------------------------------------------------------------------
def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def binom_two_sided(k, n):
    from scipy.stats import binomtest
    return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue) if n else float("nan")


def agreement(first_pref, m1, m2):
    """first_pref: True / False / None (tie).  The label agrees when the larger measure is preferred."""
    fp = np.asarray(first_pref, dtype=object)
    nontie = np.array([x is not None for x in fp])
    d = np.asarray(m1, float) - np.asarray(m2, float)
    ok = nontie & (d != 0)
    agree = np.array([bool(x) for x in fp[ok]]) == (d[ok] > 0)
    k, n = int(agree.sum()), int(ok.sum())
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci": clopper_pearson(k, n) if n else (np.nan, np.nan),
            "ties": int((~nontie).sum()), "equal": int((nontie & (d == 0)).sum())}


def discordant(first_pref, path1, path2, sp1, sp2):
    """Pairs where the longer path is not the one with more shortest-path progress (both nonzero)."""
    fp = np.asarray(first_pref, dtype=object)
    nontie = np.array([x is not None for x in fp])
    dp, ds = np.asarray(path1) - np.asarray(path2), np.asarray(sp1) - np.asarray(sp2)
    dis = nontie & (dp != 0) & (ds != 0) & (np.sign(dp) != np.sign(ds))
    favour_sp = np.array([bool(x) for x in fp[dis]]) == (ds[dis] > 0)
    k, n = int(favour_sp.sum()), int(dis.sum())
    return {"n": n, "k_sp": k, "share_sp": k / n if n else float("nan"),
            "ci": clopper_pearson(k, n) if n else (np.nan, np.nan), "p": binom_two_sided(k, n),
            "of_nontie": int(nontie.sum())}


def logistic(y, X, iters=50):
    """Logit P(y=1) = a + X b by Newton-Raphson; returns coefficients (b) and Wald 95% intervals."""
    X1 = np.column_stack([np.ones(len(y)), X])
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        H = X1.T @ (X1 * (p * (1 - p))[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(len(w)), X1.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X1 @ w))
    se = np.sqrt(np.diag(np.linalg.inv(X1.T @ (X1 * (p * (1 - p))[:, None]))))
    return [(float(w[j]), float(w[j] - 1.96 * se[j]), float(w[j] + 1.96 * se[j])) for j in range(1, len(w))]


# --------------------------------------------------------------------------
# The data and the run (box)
# --------------------------------------------------------------------------
def load_pairs(variant):
    import h5py
    f = os.path.join(DATA, f"antmaze-{variant}-v2", f"antmaze-{variant}-v2_pref.hdf5")
    with h5py.File(f, "r") as h:
        lab = h["labels"][:]
        xy1, xy2 = h["states"][:, :, :2], h["states_2"][:, :, :2]
        m1, m2 = h["attn_mask"][:], h["attn_mask_2"][:]
    fp = [None if abs(a - 0.5) < 1e-9 else bool(a > 0.5) for a in lab[:, 0]]
    return f, fp, xy1, m1, xy2, m2


def maze(variant):
    import d4rl  # noqa: F401
    import gym
    from optbnn.gp.maze_layouts import extract_maze_from_env
    name = f"antmaze-{variant}-v2"
    env = gym.make(name)
    free, scaling, offset = extract_maze_from_env(name)
    u = env.unwrapped
    goal_xy = np.asarray(u.target_goal, dtype=float).reshape(-1)[:2]
    gr, gc = cells_of(goal_xy.reshape(1, 2), scaling, offset)
    dist = bfs_distance(free, (int(gr[0]), int(gc[0])))
    if dist.get((int(gr[0]), int(gc[0]))) != 0:
        raise SystemExit(f"{name}: the goal cell is not a free cell")
    return name, goal_xy, dist, scaling, offset, free


def fmt(a):
    return f"{a['rate']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] ({a['k']}/{a['n']})"


def run(out=print):
    out("HUMAN LABELS' GOAL INFORMATION (handoff §14.210; descriptive; no IQL, no learned reward)")
    out(f"shortest-path distance within a cell: {INTERP}")
    out("agreement = the label prefers the segment with the larger measure; ties and equal-measure pairs dropped")
    pooled = {"fp": [], "p": [[], []], "st": [[], []], "sp": [[], []], "z": []}
    for v in VARIANTS:
        name, goal_xy, dist, scaling, offset, free = maze(v)
        f, fp, xy1, m1, xy2, m2 = load_pairs(v)
        p1, s1, q1 = segment_measures(xy1, m1, goal_xy, dist, scaling, offset)
        p2, s2, q2 = segment_measures(xy2, m2, goal_xy, dist, scaling, offset)
        out(f"\n=== {name}: {len(fp)} pairs; goal {goal_xy.round(2).tolist()}; scaling {scaling}; "
            f"{int(np.asarray(free).sum())} free cells; max BFS distance {max(dist.values())} cells")
        if np.isnan(np.r_[q1, q2]).any():
            out(f"  !! {int(np.isnan(np.r_[q1, q2]).sum())} segment ends off the free cells: shortest-path progress undefined there")
        A = {"path length": agreement(fp, p1, p2), "straight-line progress": agreement(fp, s1, s2),
             "shortest-path progress": agreement(fp, q1, q2)}
        out(f"  ties {A['path length']['ties']} of {len(fp)} (excluded everywhere)")
        for k, a in A.items():
            out(f"  (1) {k:24s} agreement {fmt(a)}; equal-measure pairs {a['equal']}")
        D = discordant(fp, p1, p2, q1, q2)
        out(f"  (2) discordant pairs (longer path != more shortest-path progress): {D['n']} of {D['of_nontie']} non-tie; "
            f"labels favouring more shortest-path progress {D['share_sp']:.3f} [{D['ci'][0]:.3f}, {D['ci'][1]:.3f}] "
            f"({D['k_sp']}/{D['n']}), two-sided p {D['p']:.3g}")
        keep = np.array([x is not None for x in fp])
        dp, dq = (p1 - p2)[keep], (q1 - q2)[keep]
        Z = np.column_stack([(dp - dp.mean()) / dp.std(), (dq - dq.mean()) / dq.std()])
        y = np.array([float(x) for x in np.asarray(fp, dtype=object)[keep]])
        try:
            (bp, lp, hp), (bq, lq, hq) = logistic(y, Z)
            out(f"  (3) logistic, standardised within dataset: path {bp:+.3f} [{lp:+.3f}, {hp:+.3f}]; "
                f"shortest-path progress {bq:+.3f} [{lq:+.3f}, {hq:+.3f}] (n {len(y)})")
        except np.linalg.LinAlgError:
            out("  (3) logistic: singular -- not reported")
        pooled["fp"] += list(fp)
        for key, (a, b) in (("p", (p1, p2)), ("st", (s1, s2)), ("sp", (q1, q2))):
            pooled[key][0] += list(a)
            pooled[key][1] += list(b)
        pooled["z"].append((Z, y))
    fp = pooled["fp"]
    out(f"\n=== POOLED over the four datasets: {len(fp)} pairs")
    for k, key in (("path length", "p"), ("straight-line progress", "st"), ("shortest-path progress", "sp")):
        out(f"  (1) {k:24s} agreement {fmt(agreement(fp, *pooled[key]))}")
    D = discordant(fp, pooled["p"][0], pooled["p"][1], pooled["sp"][0], pooled["sp"][1])
    out(f"  (2) discordant pairs: {D['n']} of {D['of_nontie']} non-tie; labels favouring more shortest-path progress "
        f"{D['share_sp']:.3f} [{D['ci'][0]:.3f}, {D['ci'][1]:.3f}] ({D['k_sp']}/{D['n']}), two-sided p {D['p']:.3g}")
    Z = np.vstack([z for z, _ in pooled["z"]])
    y = np.concatenate([y for _, y in pooled["z"]])
    (bp, lp, hp), (bq, lq, hq) = logistic(y, Z)
    out(f"  (3) logistic (standardised within dataset, pooled): path {bp:+.3f} [{lp:+.3f}, {hp:+.3f}]; "
        f"shortest-path progress {bq:+.3f} [{lq:+.3f}, {hq:+.3f}] (n {len(y)})")
    return 0


def selftest():
    # a 5 x 7 maze: walls (0) and a corridor that bends; the goal at the far end
    free = np.array([[0, 0, 0, 0, 0, 0, 0],
                     [0, 1, 1, 1, 1, 1, 0],
                     [0, 0, 0, 0, 0, 1, 0],
                     [0, 1, 1, 1, 1, 1, 0],
                     [0, 0, 0, 0, 0, 0, 0]], bool)
    dist = bfs_distance(free, (3, 1))                         # goal at row 3, col 1
    assert dist[(3, 1)] == 0 and dist[(3, 5)] == 4 and dist[(2, 5)] == 5 and dist[(1, 1)] == 10
    scaling, offset = 4.0, (0.0, 0.0)                         # x = col * 4, y = row * 4
    ctr = lambda r, c: np.array([[c * scaling, r * scaling]])
    assert abs(sp_distance(ctr(1, 3), dist, scaling, offset)[0] - 8 * scaling) < 1e-9          # a centre: exact
    mid = np.array([[3.5 * scaling, 1 * scaling]])                                             # between (1,3) and (1,4)
    assert abs(sp_distance(mid, dist, scaling, offset)[0] - 7.5 * scaling) < 1e-9
    # near the wall between row 1 and row 3 at column 3: rows 1 and 3 are 4 apart through the bend,
    # but only 2 apart in y -- the row-2 wall cell is dropped, so no leak across the wall
    near = np.array([[3 * scaling, 1.4 * scaling]])
    assert abs(sp_distance(near, dist, scaling, offset)[0] - 8 * scaling) < 1e-9
    # a diagonal across a wall corner is dropped: point in (1,4) toward (2,5) where (2,4) is a wall and (1,5) free
    pt = np.array([[4.4 * scaling, 1.4 * scaling]])
    d = sp_distance(pt, dist, scaling, offset)[0]
    assert np.isfinite(d) and 5 * scaling < d < 8 * scaling, d
    # the bend: along row 1 from col 1 (BFS 10) to col 3 (BFS 8) the torso moves AWAY from the goal in a
    # straight line but TOWARD it through the corridor
    goal = ctr(3, 1)[0]
    seg = np.array([[[c * scaling, 1 * scaling] for c in (1, 2, 3)]])
    path, straight, sp = segment_measures(seg, np.ones((1, 3)), goal, dist, scaling, offset)
    assert abs(path[0] - 2 * scaling) < 1e-9 and abs(sp[0] - 2 * scaling) < 1e-9 and straight[0] < 0, (path, sp, straight)
    seg2 = np.array([[[c * scaling, 1 * scaling] for c in (3, 4, 5)]])
    _, st2, sp2 = segment_measures(seg2, np.ones((1, 3)), goal, dist, scaling, offset)
    assert sp2[0] > 0 and st2[0] < 0, (sp2, st2)                 # bending corridor: closer by path, farther in a straight line
    # statistics
    lo, hi = clopper_pearson(5, 10)
    assert abs(lo - 0.187) < 1e-3 and abs(hi - 0.813) < 1e-3
    assert abs(binom_two_sided(8, 10) - 0.109375) < 1e-9
    fp = [True, False, None, True, True]
    a = agreement(fp, [2, 1, 5, 3, 1], [1, 2, 0, 3, 2])
    assert (a["k"], a["n"], a["ties"], a["equal"]) == (2, 3, 1, 1), a
    D = discordant(fp, [2, 1, 5, 3, 1], [1, 2, 0, 1, 2], [0, 2, 9, 1, 3], [1, 1, 0, 0, 1])
    # discordant: pair 0 (dp +1, ds -1; label first: the longer path), pair 1 (dp -1, ds +1; label second:
    # the longer path), pair 4 (dp -1, ds +2; label first: more shortest-path progress); pair 3 agrees in sign
    assert D["n"] == 3 and D["k_sp"] == 1 and D["of_nontie"] == 4, D
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.2 + 1.5 * X[:, 0] - 0.5 * X[:, 1])))).astype(float)
    (b1, l1, h1), (b2, l2, h2) = logistic(y, X)
    assert l1 < 1.5 < h1 and l2 < -0.5 < h2, (b1, b2)
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    return selftest() if a.selftest else run()


if __name__ == "__main__":
    sys.exit(main())
