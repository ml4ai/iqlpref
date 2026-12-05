#!/usr/bin/env python
"""addsel_step0.py -- step 0 of choosing Study 2's two added datasets (gp_reward-priors HANDOFF
§14.185): three measurements that need no IQL and no learned reward.

  (1) TIES.  For each candidate, PT's human labels: the label values and their counts, the tie
      fraction, and the tie-free TRAINING pool under our 70/15/15 split (as
      split_pref_nt_seeds.py: round(0.70 x the tie-free pairs); the size does not depend on the
      seed).  Flags: pool >= 64 (§14.185's eligibility) and >= 128 (a ladder starting at r128).
  (2) ROBOMIMIC TERMINALS.  For Lift / Can / Square (mh, low_dim), in every file version found:
      per demo, where dones == 1, whether that is the demo's last step, the reward there,
      whether the demo ends in success.  And what a loader that loops range(traj_len - 1)
      keeps of them.  PT's own loader (qlearning_robosuite_dataset) is located in the PT clone
      and printed verbatim, so the report shows what it does instead of assuming it.
  (3) LABEL ALIGNMENT.  PT's segment start indices (both members of each pair) against each
      dataset version and flattening we might load: do all segments fit inside the array,
      and how many cross an episode / demo boundary.  A version under which every segment
      fits and none crosses is consistent with the labels; a candidate with no consistent
      version leaves the list (§14.185: the labels are not repaired).
  (3b) CONTENT CHECK (§14.188, --amend188).  A parameter-free rule's agreement with the human labels
      under PT's loading against every alternative loading: locomotion, the larger task-reward sum
      (PT's scripted teacher); robomimic, the farther net move of the target object (the first 3
      dims of `object`, its position), with the success-reward sum beside it.  Ties and pairs the
      rule cannot order are dropped and counted.  CONFIRMED if PT's loading beats 50% (exact
      one-sided binomial, 0.025) and every alternative.  Label convention from PT's
      load_queries_with_indices: 0 = the FIRST segment (indices_num*) preferred, 1 = the second,
      -1 = tie.  Also: each segment that crosses a demo boundary under PT's flattening, with its
      demo, offset and overrun (the off-by-one question of §14.187).  Can/Square's straddling
      pair is excluded from their agreement count, and the exclusion reported.
  CROSS-CHECK: the same tie count on PT's AntMaze labels, against our measured tie rates
      (large_play 64%, medium_diverse 29%, §14.2), so the label decoding is validated on data
      whose answer is known.

Only reference data are read: PT's label files, the D4RL datasets, the robomimic hdf5 files.
PT's labels are pickles; they are read with a RESTRICTED unpickler that admits only numpy
arrays and builtin containers, so a pickle cannot run code.

ON THE BOX, from ~/iqlpref (downloads are separate box commands; see handoff §14.186):
    python results/addsel_step0.py --pt-dir ~/PreferenceTransformer \\
        --robomimic-root ~/robomimic [--query-len 100]
    -> prints the report; writes exp/addsel_step0/step0.json (copy it, and the printout, over)
    python results/addsel_step0.py --amend188 --pt-dir ~/PreferenceTransformer --robomimic-root ~/robomimic
    -> the §14.188 content check and the crossing detail only; writes exp/addsel_step0/step0_188.json
    /opt/anaconda3/envs/irl/bin/python results/addsel_step0.py --selftest
"""

import argparse
import glob
import io
import json
import os
import pickle
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "exp", "addsel_step0")
TRAIN_FRAC = 0.70
LOCO = {"hopper-medium-replay-v2": "hopper-medium-replay", "walker2d-medium-replay-v2": "walker2d-medium-replay"}
ROBO = {"lift": "lift_mh", "can": "can_mh", "square": "square_mh"}
ANTMAZE_KNOWN = {"antmaze-large-play-v2": 0.64, "antmaze-medium-diverse-v2": 0.29}   # §14.2 item 3
POOL_ELIGIBLE, POOL_LADDER = 64, 128


# --------------------------------------------------------------------------
# PT's label files
# --------------------------------------------------------------------------
class SafeUnpickler(pickle.Unpickler):
    """Admits numpy arrays / scalars / dtypes and builtin containers only."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
          ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),   # numpy >= 1.24 arrays
          ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "list"), ("builtins", "dict"),
          ("builtins", "tuple"), ("builtins", "set"), ("builtins", "int"), ("builtins", "float"),
          ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def safe_load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(io.BytesIO(f.read())).load()


def classify(files):
    """PT's three label files by name -> {"idx1", "idx2", "labels"}; ambiguity -> error."""
    out = {}
    for f in files:
        b = os.path.basename(f).lower()
        if "indices_2" in b or "indices2" in b:
            key = "idx2"
        elif b.startswith("indices") or "_indices" in b:
            key = "idx1"
        elif "label" in b:
            key = "labels"
        else:
            continue
        if key in out:
            raise ValueError(f"two files look like {key}: {out[key]} and {f}")
        out[key] = f
    missing = {"idx1", "idx2", "labels"} - set(out)
    if missing:
        raise ValueError(f"missing {sorted(missing)} among {[os.path.basename(f) for f in files]}")
    return out


def find_label_dirs(pt_dir):
    """{dir name: path} of every directory directly under PT's human_label/ (searched)."""
    roots = [p for p in glob.glob(os.path.join(pt_dir, "**", "human_label"), recursive=True) if os.path.isdir(p)]
    if not roots:
        raise FileNotFoundError(f"no human_label/ directory under {pt_dir}")
    out = {}
    for r in roots:
        for d in sorted(os.listdir(r)):
            if os.path.isdir(os.path.join(r, d)):
                out.setdefault(d, os.path.join(r, d))
    return out


def match_dirs(names, key):
    k = key.lower().replace("-", "_")
    return [n for n in names if n.lower().replace("-", "_").startswith(k)]


def load_labels(path):
    files = sorted(glob.glob(os.path.join(path, "*")))
    c = classify(files)
    a = {k: np.asarray(safe_load(f)).reshape(-1) for k, f in c.items()}
    if not (len(a["idx1"]) == len(a["idx2"]) == len(a["labels"])):
        raise ValueError(f"lengths differ: {[(k, len(v)) for k, v in a.items()]}")
    return {"files": {k: os.path.basename(f) for k, f in c.items()},
            "all_files": [os.path.basename(f) for f in files], **a}


def tie_stats(labels):
    """Ties = any label value other than 0 and 1 (PT encodes a tie apart from the two choices)."""
    lab = np.asarray(labels, float).reshape(-1)
    vals, cnt = np.unique(lab, return_counts=True)
    tie = ~np.isin(lab, (0.0, 1.0))
    n, nt = int(lab.size), int(tie.sum())
    pool = int(round(TRAIN_FRAC * (n - nt)))
    return {"n": n, "values": {f"{v:g}": int(c) for v, c in zip(vals, cnt)}, "ties": nt,
            "tie_frac": nt / n if n else float("nan"), "tie_free": n - nt, "pool": pool,
            "pool_ge_64": pool >= POOL_ELIGIBLE, "pool_ge_128": pool >= POOL_LADDER}


# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------
def boundaries_from_lengths(lengths):
    """Episode end positions (exclusive) of a flattened array of episodes of these lengths."""
    return np.cumsum(np.asarray(lengths, int))


def alignment(starts, qlen, ends):
    """starts: segment starts; ends: cumulative episode ends (the last = array length).
    -> fits (every segment inside the array), crossing (segments spanning a boundary)."""
    s = np.asarray(starts, int).reshape(-1)
    ends = np.asarray(ends, int)
    n = int(ends[-1])
    fits = bool(s.min() >= 0 and (s + qlen).max() <= n)
    ep = np.searchsorted(ends, s, side="right")             # the episode each start falls in
    ep_end = ends[np.minimum(ep, len(ends) - 1)]
    crossing = int(((s + qlen) > ep_end).sum())
    return {"length": n, "fits": fits, "max_end": int((s + qlen).max()), "crossing": crossing,
            "consistent": fits and crossing == 0}


def both_alignment(lab, qlen, ends):
    a1, a2 = alignment(lab["idx1"], qlen, ends), alignment(lab["idx2"], qlen, ends)
    return {"seg1": a1, "seg2": a2, "consistent": a1["consistent"] and a2["consistent"]}


# --------------------------------------------------------------------------
# D4RL locomotion
# --------------------------------------------------------------------------
def d4rl_versions(env_name):
    """{version: episode ends} for get_dataset() (raw) and qlearning_dataset()."""
    import gym
    import d4rl  # noqa: F401
    env = gym.make(env_name)
    raw = env.get_dataset()
    term = np.asarray(raw["terminals"], bool)
    tout = np.asarray(raw.get("timeouts", np.zeros_like(term)), bool)
    ends_raw = np.flatnonzero(term | tout) + 1
    n_raw = len(term)
    if not len(ends_raw) or ends_raw[-1] != n_raw:
        ends_raw = np.append(ends_raw, n_raw)
    q = d4rl.qlearning_dataset(env)
    o, no, qt = q["observations"], q["next_observations"], np.asarray(q["terminals"], bool)
    jump = np.r_[np.any(no[:-1] != o[1:], axis=1), True]   # next_obs[t] is not obs[t+1]: a new episode
    ends_q = np.flatnonzero(jump | qt) + 1
    if ends_q[-1] != len(qt):
        ends_q = np.append(ends_q, len(qt))
    return {"get_dataset": ends_raw, "qlearning_dataset": ends_q}, {
        "raw_len": int(n_raw), "terminals": int(term.sum()), "timeouts": int(tout.sum()),
        "qlearning_len": int(len(qt)), "qlearning_terminals": int(qt.sum())}


# --------------------------------------------------------------------------
# robomimic
# --------------------------------------------------------------------------
def natural_key(k):
    m = re.search(r"(\d+)$", k)
    return int(m.group(1)) if m else -1


def robomimic_file(path):
    """Per-demo terminal facts, and episode ends for each flattening a loader might use."""
    import h5py
    with h5py.File(path, "r") as f:
        g = f["data"]
        keys = list(g.keys())
        env_args = g.attrs.get("env_args")
        demos = {}
        for k in keys:
            d = g[k]
            r = np.asarray(d["rewards"], float)
            dn = np.asarray(d["dones"], float) if "dones" in d else np.zeros_like(r)
            T = len(r)
            pos = np.flatnonzero(dn > 0.5)
            demos[k] = {"T": T, "done_pos": pos.tolist(), "done_last_only": bool(len(pos) == 1 and pos[0] == T - 1),
                        "reward_at_done": [float(r[p]) for p in pos], "last_reward": float(r[-1]),
                        "max_reward": float(r.max()), "success": bool(r.max() >= 1.0)}
    orders = {"natural": sorted(keys, key=natural_key), "file": keys}
    ends = {}
    for oname, ks in orders.items():
        for keep_last in (True, False):
            lens = [demos[k]["T"] - (0 if keep_last else 1) for k in ks]
            ends[f"{oname}_order,{'all_steps' if keep_last else 'drop_last'}"] = boundaries_from_lengths(lens)
    T = np.array([d["T"] for d in demos.values()])
    pos_last = sum(d["done_last_only"] for d in demos.values())
    kept = sum(sum(1 for p in d["done_pos"] if p < d["T"] - 1) for d in demos.values())   # range(T - 1) keeps t < T-1
    summary = {"file": path, "demos": len(demos), "steps": int(T.sum()), "T_min": int(T.min()), "T_max": int(T.max()),
               "demos_done_only_at_last_step": int(pos_last),
               "demos_with_any_done": int(sum(bool(d["done_pos"]) for d in demos.values())),
               "dones_total": int(sum(len(d["done_pos"]) for d in demos.values())),
               "reward_at_done_values": sorted({x for d in demos.values() for x in d["reward_at_done"]}),
               "demos_ending_in_success": int(sum(d["success"] for d in demos.values())),
               "demos_last_reward_1": int(sum(d["last_reward"] >= 1.0 for d in demos.values())),
               "dones_kept_by_range_T_minus_1": int(kept),
               "env_args": (env_args.decode() if isinstance(env_args, bytes) else str(env_args))[:400]}
    return summary, ends


def pt_loader_source(pt_dir, name="qlearning_robosuite_dataset"):
    """The function's source text from the PT clone, verbatim (or None)."""
    for f in glob.glob(os.path.join(pt_dir, "**", "*.py"), recursive=True):
        src = open(f, errors="replace").read()
        m = re.search(rf"^def {name}\(.*?(?=^\S)", src + "\n#END", re.S | re.M)
        if m:
            return os.path.relpath(f, pt_dir), m.group(0).rstrip()
    return None, None


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------
def run(pt_dir, robo_root, qlen, out=print, loco_versions=d4rl_versions):
    rep = {"query_len": qlen, "pt_dir": pt_dir, "candidates": {}, "antmaze_check": {}}
    dirs = find_label_dirs(pt_dir)
    out(f"ADDED-DATASET SELECTION, STEP 0 (handoff §14.185): no IQL, no learned reward.  query_len {qlen}")
    out(f"PT human_label directories: {', '.join(dirs)}")

    out("\n(cross-check) PT's AntMaze labels against our measured tie rates")
    for env, known in ANTMAZE_KNOWN.items():
        m = match_dirs(dirs, env)
        if not m:
            out(f"  {env}: no PT label directory")
            continue
        try:
            st = tie_stats(load_labels(dirs[m[0]])["labels"])
        except Exception as e:                                  # noqa: BLE001
            out(f"  {env}: FAILED ({e})")
            continue
        ok = abs(st["tie_frac"] - known) < 0.02
        rep["antmaze_check"][env] = {**st, "known": known, "agrees": ok}
        out(f"  {m[0]}: {st['n']} labels, values {st['values']}, ties {st['tie_frac']:.0%} vs ours {known:.0%}"
            + ("  OK" if ok else "  !! DISAGREES -- the tie decoding below is not trusted"))

    for cand, key in list(LOCO.items()) + [(k, v) for k, v in ROBO.items()]:
        m = match_dirs(dirs, key)
        c = rep["candidates"].setdefault(cand, {"label_dirs": m})
        out(f"\n=== {cand}: PT label director{'y' if len(m) == 1 else 'ies'} {m or 'NONE'}")
        if not m:
            c["error"] = "no PT label directory"
            continue
        if len(m) > 1:
            out(f"  note: several directories match; each is reported (their name suffixes are the question)")
        for dname in m:
            try:
                lab = load_labels(dirs[dname])
            except Exception as e:                              # noqa: BLE001
                out(f"  {dname}: FAILED reading labels ({e})")
                c.setdefault("dirs", {})[dname] = {"error": str(e)}
                continue
            st = tie_stats(lab["labels"])
            dd = c.setdefault("dirs", {})[dname] = {"files": lab["all_files"], "ties": st,
                                                     "start_range": [int(min(lab["idx1"].min(), lab["idx2"].min())),
                                                                     int(max(lab["idx1"].max(), lab["idx2"].max()))]}
            out(f"  {dname}: files {lab['all_files']}")
            out(f"  (1) {st['n']} labels, values {st['values']}; ties {st['ties']} ({st['tie_frac']:.0%}); "
                f"tie-free {st['tie_free']}; 70% training pool {st['pool']}  "
                f"[>=64: {'yes' if st['pool_ge_64'] else 'NO'}; >=128: {'yes' if st['pool_ge_128'] else 'no'}]")
            out(f"      segment starts {dd['start_range'][0]}..{dd['start_range'][1]}")
            versions = {}
            if cand in LOCO:
                try:
                    ends, info = loco_versions(cand)
                    dd["d4rl"] = info
                    out(f"      D4RL: {info}")
                    versions = {f"d4rl {k}": v for k, v in ends.items()}
                except Exception as e:                          # noqa: BLE001
                    out(f"  (3) D4RL could not be loaded ({type(e).__name__}: {str(e)[:160]})")
            else:
                files = sorted(glob.glob(os.path.join(robo_root, cand, "**", "low_dim*.hdf5"), recursive=True))
                files = [f for f in files if "/mh/" in f.replace(os.sep, "/") or "_mh" in f]
                if not files:
                    out(f"  (2)(3) no robomimic file under {os.path.join(robo_root, cand)} (expected <task>/mh/low_dim*.hdf5)")
                for f in files:
                    try:
                        summ, ends = robomimic_file(f)
                    except Exception as e:                      # noqa: BLE001
                        out(f"  (2) {f}: FAILED ({type(e).__name__}: {str(e)[:160]})")
                        continue
                    rel = os.path.relpath(f, robo_root)
                    dd.setdefault("robomimic", {})[rel] = summ
                    out(f"  (2) {rel}: {summ['demos']} demos, {summ['steps']} steps (T {summ['T_min']}-{summ['T_max']})")
                    out(f"      dones: {summ['dones_total']} in {summ['demos_with_any_done']} demos; only at the last step in "
                        f"{summ['demos_done_only_at_last_step']}; reward at a done {summ['reward_at_done_values']}")
                    out(f"      success: {summ['demos_ending_in_success']} of {summ['demos']} demos reach reward 1 "
                        f"({summ['demos_last_reward_1']} on their last step); dones a range(T-1) loader keeps: "
                        f"{summ['dones_kept_by_range_T_minus_1']}")
                    out(f"      env_args: {summ['env_args'][:200]}")
                    versions.update({f"{rel} {k}": v for k, v in ends.items()})
            res = {}
            for vname, ends in versions.items():
                al = both_alignment(lab, qlen, ends)
                res[vname] = {k: v for k, v in al.items()}
                a1, a2 = al["seg1"], al["seg2"]
                out(f"  (3) {vname}: length {a1['length']}; segments fit {a1['fits'] and a2['fits']} (max end "
                    f"{max(a1['max_end'], a2['max_end'])}); crossing a boundary {a1['crossing']} + {a2['crossing']}"
                    + ("  CONSISTENT" if al["consistent"] else ""))
            dd["alignment"] = res
            if versions:
                ok = [v for v, a in res.items() if a["consistent"]]
                dd["aligned"] = bool(ok)
                out(f"      -> {'aligned under ' + '; '.join(ok) if ok else 'NO version is consistent: leaves the list (§14.185, no repair)'}")

    path, src = pt_loader_source(pt_dir)
    rep["pt_loader"] = {"file": path, "source": src}
    out("\n(2) PT's robomimic loader, verbatim" + (f" ({path}):" if src else ": NOT FOUND in the PT clone"))
    if src:
        for ln in src.splitlines():
            out("    " + ln)
    return rep


# --------------------------------------------------------------------------
# §14.188: the content check, and the crossing detail
# --------------------------------------------------------------------------
PT_LOADING = {"loco": "d4rl qlearning_dataset", "robo": "file_order,drop_last"}
FIRST_PREFERRED = 0                    # PT: saved label 0 -> [1, 0], the first segment (indices_num*)


def binom_greater(k, n):
    """Exact one-sided P(X >= k), X ~ Binomial(n, 1/2)."""
    from math import comb
    return float(sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else float("nan")


def agreement(lab, score, exclude=()):
    """The rule (higher score preferred) against the human labels.  Ties (label -1), unorderable
    pairs (equal scores) and the excluded pairs are dropped and counted."""
    y = np.asarray(lab["labels"], float).reshape(-1)
    s1 = np.array([score(int(a)) for a in lab["idx1"]])
    s2 = np.array([score(int(b)) for b in lab["idx2"]])
    ex = np.zeros(len(y), bool)
    ex[list(exclude)] = True
    nontie = np.isin(y, (0.0, 1.0))
    order = s1 != s2
    use = nontie & order & ~ex
    agree = ((s1 > s2) == (y == FIRST_PREFERRED))[use]
    n, k = int(use.sum()), int(agree.sum())
    return {"n": n, "agree": k, "rate": k / n if n else float("nan"), "p_greater": binom_greater(k, n),
            "ties": int((~nontie).sum()), "unorderable": int((nontie & ~order & ~ex).sum()), "excluded": int(ex.sum())}


def crossing_detail(starts, qlen, ends, keys):
    """Each segment crossing a boundary: its demo, offset in the demo, the demo's kept length, overrun."""
    s = np.asarray(starts, int).reshape(-1)
    ends = np.asarray(ends, int)
    out = []
    for j, a in enumerate(s):
        e = int(np.searchsorted(ends, a, side="right"))
        if e >= len(ends):
            continue
        b0 = int(ends[e - 1]) if e else 0
        if a + qlen > ends[e]:
            out.append({"pair": j, "demo": keys[e], "offset": int(a - b0), "kept_len": int(ends[e] - b0),
                        "overrun": int(a + qlen - ends[e])})
    return out


def d4rl_arrays(env_name):
    """{loading: (ends, rewards)} for get_dataset() and qlearning_dataset()."""
    import d4rl
    import gym
    env = gym.make(env_name)
    ends, _ = d4rl_versions(env_name)
    raw, q = env.get_dataset(), d4rl.qlearning_dataset(env)
    return {"d4rl get_dataset": (ends["get_dataset"], np.asarray(raw["rewards"], float)),
            "d4rl qlearning_dataset": (ends["qlearning_dataset"], np.asarray(q["rewards"], float))}


def robomimic_arrays(path):
    """{flattening: (ends, object position [N, 3], rewards [N], demo keys)}, and a sanity number."""
    import h5py
    with h5py.File(path, "r") as f:
        g = f["data"]
        keys = list(g.keys())
        pos = {k: np.asarray(g[k]["obs"]["object"][:, :3], float) for k in keys}
        rew = {k: np.asarray(g[k]["rewards"], float) for k in keys}
    out = {}
    for oname, ks in (("natural", sorted(keys, key=natural_key)), ("file", keys)):
        for keep in (True, False):
            sl = (lambda a: a) if keep else (lambda a: a[:-1])
            P = np.concatenate([sl(pos[k]) for k in ks])
            R = np.concatenate([sl(rew[k]) for k in ks])
            ends = boundaries_from_lengths([len(sl(rew[k])) for k in ks])
            out[f"{oname}_order,{'all_steps' if keep else 'drop_last'}"] = (ends, P, R, ks)
    moved = float(np.mean([np.linalg.norm(pos[k][-1] - pos[k][0]) > 0.01 for k in keys]))   # dims 0-2 a position?
    return out, moved


def verdict_188(res, pt_name):
    if pt_name not in res:
        return "PT's loading not measured"
    pt = res[pt_name]
    others = [v["rate"] for k, v in res.items() if k != pt_name]
    ok = pt["p_greater"] < 0.025 and pt["rate"] > 0.5 and all(pt["rate"] > r for r in others)
    return "CONFIRMED" if ok else "NOT confirmed -- the author decides (§14.188; nothing is changed)"


def run_188(pt_dir, robo_root, qlen, out=print, loco_arrays=d4rl_arrays):
    rep = {"query_len": qlen, "convention": "label 0 = first segment (indices_num*) preferred", "candidates": {}}
    dirs = find_label_dirs(pt_dir)
    out(f"§14.188 CONTENT CHECK and §14.187 CROSSING DETAIL (no IQL, no learned reward).  query_len {qlen}")
    out("label convention (PT's load_queries_with_indices): 0 = the first segment preferred, 1 = the second, -1 = tie")
    for cand, key in list(LOCO.items()) + list(ROBO.items()):
        m = match_dirs(dirs, key)
        if not m:
            out(f"\n=== {cand}: no PT label directory")
            continue
        lab = load_labels(dirs[m[0]])
        c = rep["candidates"][cand] = {"label_dir": m[0], "rule": {}, "descriptive": {}}
        out(f"\n=== {cand} ({m[0]})")
        if cand in LOCO:
            try:
                arrs = loco_arrays(cand)
            except Exception as e:                                  # noqa: BLE001
                out(f"  D4RL could not be loaded ({type(e).__name__}: {str(e)[:160]})")
                continue
            for name, (ends, r) in arrs.items():
                cs = np.r_[0.0, np.cumsum(r)]
                c["rule"][name] = agreement(lab, lambda a, cs=cs: cs[a + qlen] - cs[a])
            pt_name, rule_txt = PT_LOADING["loco"], "larger task-reward sum"
        else:
            files = sorted(glob.glob(os.path.join(robo_root, cand, "**", "low_dim*.hdf5"), recursive=True))
            files = [f for f in files if "/mh/" in f.replace(os.sep, "/")]
            if not files:
                out(f"  no robomimic file under {os.path.join(robo_root, cand)}")
                continue
            rel = os.path.relpath(files[0], robo_root)
            arrs, moved = robomimic_arrays(files[0])
            c["file"], c["object_moved_frac"] = rel, moved
            out(f"  {rel}: the object (dims 0-2 of `object`) moves > 1 cm over the demo in {moved:.0%} of demos "
                f"(every demo succeeds, so ~100% supports reading dims 0-2 as its position)")
            ends_pt, _, _, keys_pt = arrs[PT_LOADING["robo"]]
            cross = [dict(x, member=mm) for mm, st in (("seg1", lab["idx1"]), ("seg2", lab["idx2"]))
                     for x in crossing_detail(st, qlen, ends_pt, keys_pt)]
            c["crossing_under_pt"] = cross
            for x in cross:
                out(f"  crossing under PT's flattening: pair {x['pair']} ({x['member']}), {x['demo']}: starts at offset "
                    f"{x['offset']} of {x['kept_len']} kept steps -> overruns into the next demo by {x['overrun']} step(s)")
            if not cross:
                out("  no segment crosses a demo boundary under PT's flattening")
            excl = sorted({x["pair"] for x in cross})
            for name, (ends, P, R, _) in arrs.items():
                c["rule"][name] = agreement(lab, lambda a, P=P: float(np.linalg.norm(P[a + qlen - 1] - P[a])), excl)
                cs = np.r_[0.0, np.cumsum(R)]
                c["descriptive"][name] = agreement(lab, lambda a, cs=cs: cs[a + qlen] - cs[a], excl)
            pt_name, rule_txt = PT_LOADING["robo"], "farther net move of the object"
        for name, a in c["rule"].items():
            tag = "  <- PT's loading" if name == pt_name else ""
            d = c["descriptive"].get(name)
            out(f"  {name:30s} rule ({rule_txt}): {a['agree']}/{a['n']} = {a['rate']:.3f}, p = {a['p_greater']:.2g} "
                f"[ties {a['ties']}, unorderable {a['unorderable']}, excluded {a['excluded']}]{tag}"
                + (f"\n  {'':30s} success-reward sum (descriptive): {d['agree']}/{d['n']} = {d['rate']:.3f} "
                   f"[unorderable {d['unorderable']}]" if d else ""))
        c["verdict"] = verdict_188(c["rule"], pt_name)
        out(f"  -> {c['verdict']}")
    return rep


def selftest():
    import tempfile
    import h5py
    # restricted unpickler: arrays pass, code does not
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x")
        pickle.dump(np.arange(5), open(p, "wb"))
        assert (safe_load(p) == np.arange(5)).all()

        class Evil:
            def __reduce__(self):
                return (os.system, ("echo pwned",))
        pickle.dump(Evil(), open(p, "wb"))
        try:
            safe_load(p)
            raise AssertionError("unsafe pickle loaded")
        except pickle.UnpicklingError:
            pass
    # ties and pools
    st = tie_stats([0, 1, 1, -1, 0, -1, 1, 0, 1, 0])
    assert st["ties"] == 2 and st["tie_free"] == 8 and st["pool"] == round(0.7 * 8) and st["values"]["-1"] == 2
    st = tie_stats([0.5, 0, 1, 0.5])
    assert st["ties"] == 2
    # alignment
    ends = boundaries_from_lengths([10, 10, 10])
    assert alignment([0, 10, 20], 10, ends)["consistent"]
    a = alignment([5, 10, 21], 10, ends)
    assert a["crossing"] == 2 and not a["fits"] and not a["consistent"]
    # a full synthetic run: PT labels for two candidates + an antmaze check, D4RL stubbed, a robomimic file
    with tempfile.TemporaryDirectory() as d:
        hl = os.path.join(d, "pt", "human_label")
        rng = np.random.default_rng(0)
        L = {"hopper-medium-replay-v2": (np.arange(0, 5000, 10), 0.3),
             "Lift_mh_q100": (np.arange(500) * 40, 0.2),        # starts 0, 40, ...: one per demo of 40 steps
             "antmaze-large-play-v2": (np.arange(1000) * 5, 0.64)}
        for name, (starts, tf) in L.items():
            os.makedirs(os.path.join(hl, name))
            lab = rng.integers(0, 2, len(starts)).astype(float)
            lab[: int(round(tf * len(starts)))] = -1
            pickle.dump(starts, open(os.path.join(hl, name, "indices_num500_q100"), "wb"))
            pickle.dump(starts + 0, open(os.path.join(hl, name, "indices_2_num500_q100"), "wb"))
            pickle.dump(lab, open(os.path.join(hl, name, "label_human"), "wb"))
        os.makedirs(os.path.join(d, "pt", "JaxPref"))
        open(os.path.join(d, "pt", "JaxPref", "reward_transform.py"), "w").write(
            "import x\n\ndef qlearning_robosuite_dataset(env, dataset):\n    for i in range(traj_len - 1):\n        pass\n    return 1\n\ndef other():\n    pass\n")
        rf = os.path.join(d, "robo", "lift", "mh", "low_dim.hdf5")
        os.makedirs(os.path.dirname(rf))
        with h5py.File(rf, "w") as f:
            g = f.create_group("data")
            g.attrs["env_args"] = json.dumps({"env_name": "Lift", "env_version": "1.2.0"})
            for i in range(500):
                dm = g.create_group(f"demo_{i}")
                r = np.zeros(41)
                r[-1] = 1.0
                dn = np.zeros(41)
                dn[-1] = 1.0
                dm["rewards"], dm["dones"] = r, dn
        stub = lambda env: ({"get_dataset": boundaries_from_lengths([1000] * 6),
                             "qlearning_dataset": boundaries_from_lengths([999] * 6)}, {"raw_len": 6000})
        lines = []
        rep = run(os.path.join(d, "pt"), os.path.join(d, "robo"), 10, out=lines.append, loco_versions=stub)
        txt = "\n".join(lines)
        assert rep["antmaze_check"]["antmaze-large-play-v2"]["agrees"], txt
        h = rep["candidates"]["hopper-medium-replay-v2"]["dirs"]["hopper-medium-replay-v2"]
        assert h["ties"]["tie_frac"] == 0.3 and h["aligned"] and h["alignment"]["d4rl get_dataset"]["consistent"]
        lift = rep["candidates"]["lift"]["dirs"]["Lift_mh_q100"]
        s = lift["robomimic"]["lift/mh/low_dim.hdf5"]
        assert s["demos"] == 500 and s["demos_done_only_at_last_step"] == 500 and s["dones_kept_by_range_T_minus_1"] == 0
        assert s["reward_at_done_values"] == [1.0] and s["demos_ending_in_success"] == 500
        al = lift["alignment"]
        # starts every 40 steps: consistent with demos of 40 steps (drop_last), not of 41
        assert al["lift/mh/low_dim.hdf5 natural_order,drop_last"]["consistent"]
        assert not al["lift/mh/low_dim.hdf5 natural_order,all_steps"]["consistent"]
        assert rep["candidates"]["walker2d-medium-replay-v2"]["error"] == "no PT label directory"
        assert rep["pt_loader"]["source"].startswith("def qlearning_robosuite_dataset") and "range(traj_len - 1)" in rep["pt_loader"]["source"]
        assert "def other" not in rep["pt_loader"]["source"]
    # §14.188: the binomial tail, agreement, crossing detail, and a full synthetic content check
    assert abs(binom_greater(8, 10) - 56 / 1024) < 1e-12 and binom_greater(0, 4) == 1.0
    lab = {"idx1": np.array([0, 10, 20, 30]), "idx2": np.array([5, 15, 25, 35]), "labels": np.array([0, 1, -1, 0])}
    sc = {0: 2, 5: 1, 10: 1, 15: 3, 20: 0, 25: 0, 30: 4, 35: 4}
    a = agreement(lab, lambda x: sc[x])
    assert a["n"] == 2 and a["agree"] == 2 and a["ties"] == 1 and a["unorderable"] == 1, a
    a = agreement(lab, lambda x: sc[x], exclude=[0])
    assert a["n"] == 1 and a["excluded"] == 1, a
    lab["labels"] = np.array([1, 0, -1, 0])                     # the convention flipped: both disagree
    assert agreement(lab, lambda x: sc[x])["agree"] == 0
    cd = crossing_detail([0, 55, 61], 10, boundaries_from_lengths([30, 30, 30]), ["d0", "d1", "d2"])
    assert len(cd) == 1 and cd[0]["demo"] == "d1" and cd[0]["offset"] == 25 and cd[0]["overrun"] == 5, cd
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(1)
        hl = os.path.join(d, "pt", "human_label")
        # locomotion: labels follow the reward sums under the "qlearning" loading only (85% of the time)
        n_pairs, q = 200, 10
        r_q = rng.normal(0, 1, 5000)
        r_raw = np.r_[r_q[:1000], rng.normal(0, 1, 7), r_q[1000:]]   # rows inserted: later segments shift
        s1 = rng.integers(0, 4900, n_pairs)
        s2 = rng.integers(0, 4900, n_pairs)
        cs = np.r_[0, np.cumsum(r_q)]
        y = np.where(cs[s1 + q] - cs[s1] > cs[s2 + q] - cs[s2], 0.0, 1.0)
        flip = rng.random(n_pairs) < 0.15
        y[flip] = 1 - y[flip]
        os.makedirs(os.path.join(hl, "hopper-medium-replay-v2"))
        for nm, v in (("indices_num500", s1), ("indices_2_num500", s2), ("label_human", y)):
            pickle.dump(v, open(os.path.join(hl, "hopper-medium-replay-v2", nm), "wb"))
        # robomimic: 50 demos of 41 steps; labels follow the object's net move under file order, drop last
        rf = os.path.join(d, "robo", "lift", "mh", "low_dim.hdf5")
        os.makedirs(os.path.dirname(rf))
        with h5py.File(rf, "w") as f:
            g = f.create_group("data")
            for i in range(50):
                dm = g.create_group(f"demo_{i}")
                dm.create_dataset("obs/object", data=np.cumsum(rng.normal(0, 0.02, (41, 10)), 0))
                r = np.zeros(41)
                r[-3:] = 1
                dm["rewards"], dm["dones"] = r, r.copy()
        arrs, moved = robomimic_arrays(rf)
        ends, P, _, keys = arrs["file_order,drop_last"]
        demo_starts = np.r_[0, ends[:-1]]
        t1 = np.array([demo_starts[i % 50] + rng.integers(0, 40 - q + 1) for i in range(300)])
        t2 = np.array([demo_starts[(i * 7) % 50] + rng.integers(0, 40 - q + 1) for i in range(300)])
        t1[0] = demo_starts[3] + 40 - q + 1                     # one segment overruns by one step
        disp = lambda a: np.linalg.norm(P[a + q - 1] - P[a])
        yl = np.array([0.0 if disp(a) > disp(b) else 1.0 for a, b in zip(t1, t2)])
        os.makedirs(os.path.join(hl, "Lift_mh_q100"))
        for nm, v in (("indices_num500_q100", t1), ("indices_2_num500_q100", t2), ("label_human", yl)):
            pickle.dump(v, open(os.path.join(hl, "Lift_mh_q100", nm), "wb"))
        stub = lambda env: {"d4rl get_dataset": (boundaries_from_lengths([5007]), r_raw),
                            "d4rl qlearning_dataset": (boundaries_from_lengths([5000]), r_q)}
        lines = []
        r188 = run_188(os.path.join(d, "pt"), os.path.join(d, "robo"), q, out=lines.append, loco_arrays=stub)
        txt = "\n".join(lines)
        h = r188["candidates"]["hopper-medium-replay-v2"]
        assert h["verdict"] == "CONFIRMED", txt
        assert h["rule"]["d4rl qlearning_dataset"]["rate"] > h["rule"]["d4rl get_dataset"]["rate"] + 0.1, txt
        L = r188["candidates"]["lift"]
        assert L["verdict"] == "CONFIRMED" and L["rule"]["file_order,drop_last"]["rate"] == 1.0, txt
        assert len(L["crossing_under_pt"]) == 1 and L["crossing_under_pt"][0]["overrun"] == 1, txt
        assert L["crossing_under_pt"][0]["demo"] == keys[3] and L["rule"]["file_order,drop_last"]["excluded"] == 1, txt
        assert L["object_moved_frac"] > 0.9
        assert "NOT confirmed" in verdict_188({"a": {"rate": 0.6, "p_greater": 0.001}, "b": {"rate": 0.7}}, "a")
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pt-dir")
    ap.add_argument("--robomimic-root", default="")
    ap.add_argument("--query-len", type=int, default=100, help="PT's segment length (default 100)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--amend188", action="store_true", help="only the §14.188 content check and the crossing detail")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.pt_dir:
        ap.error("--pt-dir is required")
    if a.amend188:
        rep = run_188(a.pt_dir, a.robomimic_root, a.query_len)
        name = "step0_188.json"
    else:
        rep = run(a.pt_dir, a.robomimic_root, a.query_len)
        name = "step0.json"
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, name)
    json.dump(rep, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\nwritten {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
