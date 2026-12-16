#!/usr/bin/env python
"""goalprog_labels.py -- the positive control's simulated labels (gp_reward-priors HANDOFF §14.213; built §14.214).

For each of the replication's own split files, the same file with ONLY its labels replaced by the
goal-progress rule: the segment with more SHORTEST-PATH PROGRESS toward the evaluation goal is
preferred.  Progress is §14.210's measure, computed by label_goal_info.py's own functions: BFS
through the live maze's free cells, x maze_size_scaling, bilinear within a cell; progress = D at a
segment's first valid step minus D at its last.  A pair whose two progresses are exactly equal keeps
its human label (counted).  Every other dataset in the file (states, actions, masks, timesteps) is
copied unchanged, so the pairs, the splits and the nested reductions are the human-label files'
own: only the label content differs.

  datasets   medium_play, medium_diverse, large_play (§14.213: the three usable, §14.201)
  seeds      101-110 (the replication's evaluation seeds)
  files      per seed: the base train / val / test splits, and the r64 and r16 training subsets
  out        <seed dir>/goalprog/<same name>, and <seed dir>/goalprog/reduction/<same name>

    ON THE BOX, from ~/iqlpref, in pt (needs the live D4RL envs and the split files):
        python results/goalprog_labels.py              # dry run: what would be written, agreement with the human labels
        python results/goalprog_labels.py --write      # writes the files (refuses to overwrite unless --force)
        python results/goalprog_labels.py --check      # verifies every written file against its source
    /opt/anaconda3/envs/irl/bin/python results/goalprog_labels.py --selftest
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import label_goal_info as L                                  # noqa: E402

VARIANTS = ("medium-play", "medium-diverse", "large-play")
SEEDS = tuple(range(101, 111))
REDUCTIONS = (64, 16)
SUB = "goalprog"


def relabel(labels, sp1, sp2):
    """New one-hot labels: [1, 0] if segment 1 makes more shortest-path progress, [0, 1] if segment 2
    does; the human label where they are exactly equal.  -> (labels, n_equal, n_agree_with_human)."""
    lab = np.asarray(labels, dtype=np.float64)
    new = lab.copy()
    first = sp1 > sp2
    second = sp2 > sp1
    new[first] = (1.0, 0.0)
    new[second] = (0.0, 1.0)
    equal = ~(first | second)
    human_first = lab[:, 0] > 0.5
    agree = int(((first & human_first) | (second & ~human_first & (lab[:, 1] > 0.5))).sum())
    return new, int(equal.sum()), agree


def files_for(data_root, variant, seed):
    """[(source, output)] for one dataset and seed."""
    env = f"antmaze-{variant}-v2"
    sd = os.path.join(data_root, env, "eval", f"seed_{seed}")
    out = [(os.path.join(sd, f"{env}_pref_{part}_{seed}.hdf5"),
            os.path.join(sd, SUB, f"{env}_pref_{part}_{seed}.hdf5")) for part in ("train", "val", "test")]
    out += [(os.path.join(sd, "reduction", f"{env}_pref_train_{seed}_{n}.hdf5"),
             os.path.join(sd, SUB, "reduction", f"{env}_pref_train_{seed}_{n}.hdf5")) for n in REDUCTIONS]
    return out


def progress_of(h, geo):
    """Shortest-path progress of both segments of every pair in an open hdf5 file."""
    goal_xy, dist, scaling, offset = geo
    xy1, xy2 = h["states"][:, :, :2], h["states_2"][:, :, :2]
    m1, m2 = h["attn_mask"][:], h["attn_mask_2"][:]
    _, _, sp1 = L.segment_measures(xy1, m1, goal_xy, dist, scaling, offset)
    _, _, sp2 = L.segment_measures(xy2, m2, goal_xy, dist, scaling, offset)
    if np.isnan(np.r_[sp1, sp2]).any():
        raise ValueError("a segment end lies off the maze's free cells: progress undefined")
    return sp1, sp2


def process(src, dst, geo, write, force):
    import h5py
    with h5py.File(src, "r") as h:
        lab = h["labels"][:]
        if np.any(np.abs(lab[:, 0] - 0.5) < 1e-9):
            raise ValueError(f"{src}: has tied pairs; the replication's split files hold none (§14.213)")
        sp1, sp2 = progress_of(h, geo)
        new, n_eq, agree = relabel(lab, sp1, sp2)
        rec = {"pairs": len(lab), "equal": n_eq, "agree_human": agree,
               "first": int((new[:, 0] > 0.5).sum())}
        if write:
            if os.path.exists(dst) and not force:
                raise FileExistsError(f"{dst} exists (use --force to rewrite)")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".tmp"
            with h5py.File(tmp, "w") as o:
                for k, v in h.attrs.items():
                    o.attrs[k] = v
                o.attrs["goalprog_source"] = os.path.basename(src)
                o.attrs["goalprog_rule"] = ("shortest-path progress (handoff 14.213; label_goal_info.sp_distance: "
                                            + L.INTERP + "); equal progress keeps the human label")
                for k in h.keys():
                    data = new if k == "labels" else h[k][:]
                    o.create_dataset(k, data=data.astype(h[k].dtype))
            os.replace(tmp, dst)
    return rec


def check(src, dst, geo):
    """[problems]: every dataset equal to the source but labels; labels follow the rule."""
    import h5py
    probs = []
    with h5py.File(src, "r") as a, h5py.File(dst, "r") as b:
        if set(a.keys()) != set(b.keys()):
            return [f"datasets differ: {sorted(set(a.keys()) ^ set(b.keys()))}"]
        for k in a.keys():
            if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
                probs.append(f"{k}: shape/dtype {a[k].shape}/{a[k].dtype} vs {b[k].shape}/{b[k].dtype}")
            elif k != "labels" and not np.array_equal(a[k][:], b[k][:]):
                probs.append(f"{k}: differs from the source")
        sp1, sp2 = progress_of(a, geo)
        want, _, _ = relabel(a["labels"][:], sp1, sp2)
        if not np.array_equal(want, b["labels"][:]):
            probs.append("labels do not follow the goal-progress rule")
    return probs


def run(a):
    total = {"pairs": 0, "equal": 0, "agree_human": 0}
    bad = 0
    for v in VARIANTS:
        name, goal_xy, dist, scaling, offset, _ = L.maze(v)
        geo = (goal_xy, dist, scaling, offset)
        print(f"\n=== {name}: goal {goal_xy.round(2).tolist()}, scaling {scaling}")
        for s in SEEDS:
            for src, dst in files_for(a.data_root, v, s):
                rel = os.path.relpath(dst, a.data_root)
                if not os.path.exists(src):
                    print(f"  !! missing source {os.path.relpath(src, a.data_root)}")
                    bad += 1
                    continue
                if a.check:
                    p = check(src, dst, geo) if os.path.exists(dst) else ["not written"]
                    print(f"  {rel}: {'OK' if not p else 'FAILED: ' + '; '.join(p)}")
                    bad += bool(p)
                    continue
                try:
                    r = process(src, dst, geo, a.write, a.force)
                except (ValueError, FileExistsError) as e:
                    print(f"  !! {rel}: {e}")
                    bad += 1
                    continue
                for k in total:
                    total[k] += r[k]
                print(f"  {rel}: {r['pairs']} pairs; equal progress {r['equal']} (human label kept); "
                      f"agreement with the human labels {r['agree_human'] / r['pairs']:.3f}"
                      f"{'  (written)' if a.write else ''}")
    if not a.check:
        print(f"\n{total['pairs']} pairs over all files; equal progress {total['equal']}; "
              f"agreement with the human labels {total['agree_human'] / max(total['pairs'], 1):.3f}; "
              f"{bad} problem(s); {'written' if a.write else 'dry run (--write to write)'}")
    else:
        print(f"\ncheck: {bad} problem(s)")
    return 1 if bad else 0


def selftest():
    import tempfile
    import h5py
    lab = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    new, n_eq, agree = relabel(lab, np.array([3.0, 3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0, 5.0]))
    assert new.tolist() == [[1, 0], [1, 0], [1, 0], [0, 1]] and n_eq == 1, new
    assert agree == 2, agree                      # pair 0 (first) and pair 3 (second); pair 2 is equal, not counted
    # a small maze; a training file with two pairs, one where the human followed motion against progress
    free = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]], bool)
    dist = L.bfs_distance(free, (1, 1))           # the goal in (1, 1); D grows to the right
    geo = (np.array([4.0, 4.0]), dist, 4.0, (0.0, 0.0))
    T = 3
    toward = np.array([[12.0, 4.0], [10.0, 4.0], [8.0, 4.0]])        # 1 cell toward the goal: progress +4
    away = np.array([[4.0, 4.0], [8.0, 4.0], [12.0, 4.0]])           # 2 cells away (longer path): progress -8
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "data")
        env = "antmaze-medium-play-v2"
        sd = os.path.join(root, env, "eval", "seed_101")
        os.makedirs(os.path.join(sd, "reduction"))
        def mk(p, n):
            with h5py.File(p, "w") as h:
                h.attrs["note"] = "x"
                st1 = np.zeros((n, T, 29))
                st2 = np.zeros((n, T, 29))
                st1[0, :, :2], st2[0, :, :2] = toward, away           # human chose `away` (label [0, 1])
                st1[1, :, :2], st2[1, :, :2] = away, toward           # human chose `toward` (label [0, 1])
                h["states"], h["states_2"] = st1, st2
                h["actions"], h["actions_2"] = np.ones((n, T, 8)), np.ones((n, T, 8))
                h["attn_mask"], h["attn_mask_2"] = np.ones((n, T)), np.ones((n, T))
                h["timesteps"], h["timesteps_2"] = np.zeros((n, T), np.int32), np.zeros((n, T), np.int32)
                h["labels"] = np.array([[0.0, 1.0], [0.0, 1.0]])
        for src, _ in files_for(root, "medium-play", 101):
            mk(src, 2)
        for src, dst in files_for(root, "medium-play", 101):
            r = process(src, dst, geo, True, False)
            assert r["pairs"] == 2 and r["equal"] == 0 and r["agree_human"] == 1, r
            assert check(src, dst, geo) == []
            with h5py.File(dst) as h:
                assert h["labels"][:].tolist() == [[1, 0], [0, 1]], h["labels"][:]
                assert h.attrs["note"] == "x" and "goalprog_rule" in h.attrs
                assert np.array_equal(h["states"][:, :, :2][0], toward)
            try:
                process(src, dst, geo, True, False)
                raise AssertionError("overwrote without --force")
            except FileExistsError:
                pass
        # a tampered output fails the check
        _, dst = files_for(root, "medium-play", 101)[0]
        with h5py.File(dst, "a") as h:
            h["labels"][0] = [0.0, 1.0]
        assert check(files_for(root, "medium-play", 101)[0][0], dst, geo) == ["labels do not follow the goal-progress rule"]
        # ties in a source are refused
        src = files_for(root, "medium-play", 101)[1][0]
        with h5py.File(src, "a") as h:
            h["labels"][0] = [0.5, 0.5]
        try:
            process(src, src + ".x", geo, False, False)
            raise AssertionError("a tied source was accepted")
        except ValueError:
            pass
    assert files_for("/r", "large-play", 105)[3][1].endswith("seed_105/goalprog/reduction/antmaze-large-play-v2_pref_train_105_64.hdf5")
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--data-root", default=L.DATA)
    a = ap.parse_args()
    return selftest() if a.selftest else run(a)


if __name__ == "__main__":
    sys.exit(main())
