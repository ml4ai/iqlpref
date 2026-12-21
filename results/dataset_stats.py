#!/usr/bin/env python
"""dataset_stats.py -- the D4RL AntMaze datasets' own statistics, for the ICML appendix A table
(gp_reward-priors HANDOFF §14.255 item 1).  Read-only: no model, no IQL, no W&B.

Per dataset, from the raw arrays (env.get_dataset()) and from d4rl.qlearning_dataset (what IQL trains on):
  - rows, timeouts, logged episodes (segments ended by a timeout, plus a final unterminated one), terminals;
  - runs of consecutive terminal steps (count, mean, max length), on the raw rows and within logged episodes;
  - qlearning_dataset's transitions and terminals;
  - the terminal-cut split IQL's return-range normalization uses (iql_eval.return_reward_range: a segment ends at a
    terminal or after H = 1000 steps), on qlearning_dataset: segment count, and how many are one step long, and how
    many of those are terminals.
Prints one JSON object.

Run ON THE BOX (needs d4rl), from ~/iqlpref:
    python results/dataset_stats.py > exp/dataset_stats.json
    python results/dataset_stats.py --selftest
"""

import argparse
import json
import sys

import numpy as np

H = 1000
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")


def runs(flags, breaks=None):
    """Lengths of the runs of consecutive True in flags; a True in breaks ends the run after that row."""
    f = np.asarray(flags).astype(bool)
    b = np.zeros(len(f), dtype=bool) if breaks is None else np.asarray(breaks).astype(bool)
    out, n = [], 0
    for j in range(len(f)):
        if f[j]:
            n += 1
        elif n:
            out.append(n)
            n = 0
        if b[j] and n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def segments(terminals, H=H):
    """Segment lengths and whether each ends at a terminal, under iql_eval.return_reward_range's cut."""
    d = np.asarray(terminals).astype(bool)
    lens, ends, n = [], [], 0
    for j in range(len(d)):
        n += 1
        if d[j] or n == H:
            lens.append(n)
            ends.append(bool(d[j]))
            n = 0
    if n:
        lens.append(n)
        ends.append(False)
    return np.asarray(lens), np.asarray(ends)


def summary(lens):
    return {"count": len(lens), "mean": float(np.mean(lens)) if lens else 0.0, "max": int(max(lens)) if lens else 0}


def stats(raw, ql):
    term, tout = np.asarray(raw["terminals"]).astype(bool), np.asarray(raw["timeouts"]).astype(bool)
    qterm = np.asarray(ql["terminals"]).astype(bool)
    lens, ends = segments(qterm)
    one = lens == 1
    return {"rows": int(len(term)), "timeouts": int(tout.sum()),
            "episodes": int(tout.sum() + (0 if tout[-1] else 1)),
            "terminals": int(term.sum()), "terminal_share": float(term.mean()),
            "rewards_equal_terminals": bool(np.array_equal(np.asarray(raw["rewards"]) > 0, term)),
            "terminal_runs": summary(runs(term)),
            "terminal_runs_within_episodes": summary(runs(term, tout)),
            "ql_transitions": int(len(qterm)), "ql_terminals": int(qterm.sum()),
            "ql_terminal_runs": summary(runs(qterm)),
            "split_segments": int(len(lens)), "split_one_step": int(one.sum()),
            "split_one_step_terminal": int((one & ends).sum()),
            "split_one_step_share_of_transitions": float(lens[one].sum() / len(qterm))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import d4rl  # noqa: F401
    import gym
    out = {}
    for v in VARIANTS:
        env = gym.make(f"antmaze-{v}-v2")
        raw = env.get_dataset()
        ql = d4rl.qlearning_dataset(env, dataset=raw)
        out[v] = stats(raw, ql)
        print(f"{v}: done", file=sys.stderr)
    print(json.dumps(out, indent=1))
    return 0


def selftest():
    assert runs([0, 1, 1, 0, 1, 0, 0, 1, 1, 1]) == [2, 1, 3]
    assert runs([1, 1, 1, 1], breaks=[0, 1, 0, 0]) == [2, 2]
    lens, ends = segments([0, 0, 1, 1, 0, 1], H=3)
    assert lens.tolist() == [3, 1, 2] and ends.tolist() == [True, True, True], (lens, ends)
    lens, ends = segments([0] * 7, H=3)
    assert lens.tolist() == [3, 3, 1] and ends.tolist() == [False, False, False]
    raw = {"terminals": np.array([0, 1, 1, 0, 0, 1]), "timeouts": np.array([0, 0, 1, 0, 0, 0]),
           "rewards": np.array([0, 1, 1, 0, 0, 1.0])}
    s = stats(raw, {"terminals": np.array([0, 1, 1, 0, 1])})
    assert s["episodes"] == 2 and s["terminals"] == 3 and s["terminal_runs"] == {"count": 2, "mean": 1.5, "max": 2}
    assert s["terminal_runs_within_episodes"]["count"] == 2 and s["split_one_step"] == 1 and s["rewards_equal_terminals"]
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
