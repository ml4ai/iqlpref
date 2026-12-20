#!/usr/bin/env python
"""leak2x2.py -- the terminals x normalization 2x2's IQL sweep files and queues (gp_reward-priors HANDOFF
§14.228 item 2; option (i), every level, chosen by the author 2026-12-19; built §14.230).  DESCRIPTIVE.

The 2x2 on the replication's seeds (101-110) and reward models:
                      rule N (index 0, leak-free)          PT's index 7 (the leak)
    with terminals    the replication's std cells (exist)   NEW: idx7_std_*
    without           the replication's cand cells (exist)  NEW: idx7_cand_*
An index-7 file is the replication's own cell file with exactly two parameters changed:
    normalize_reward   0 -> 7      iql_eval's index 7 = PT's train_offline.py 76-81, then -1:
                                   r -= min_ret / trajectory length; r /= return range; r *= 1000; r -= 1
    return_range_split length -> terminals   return ranges from trajectories cut at the terminals
drop_terminals stays as the cell had it; iql_eval zeroes the terminals AFTER normalizing, so the
no-terminals x index-7 cell carries the leak, as Study 1's did.  The shift stays the default max0
(§14.229's recommendation): only the normalization differs from rule N, as in Study 1's own cells.
`write` checks every file against its source and refuses any other difference.

THE REFERENCES (the replication has only no-terminals task / zero / mean and no motion heuristic):
    idx7_{std,cand}_full_antmaze_<v>_task     the task reward at index 7
    idx1_std_full_antmaze_<v>_task            the task reward WITH terminals at rule N's task index (1)
    idx0_std_zero_antmaze_<v>                 the zero reward WITH terminals (index-free: a constant has no
                                              return range, so it cannot run at index 7; it serves both columns)
    idx{0,7}_{std,cand}_motion_antmaze_<v>    the motion heuristic (path length, gauged max0) at both indices
Every new file carries return_range_split explicitly, so no existing spec entry (the replication's, Study
1's) can match it: phase2_sweeps.match_entry is exact on every non-lineage parameter.

    cells   learned 4 families x 4 datasets x 10 levels x 2 protocols = 320; references 32; 352 files,
            3,520 runs (10 seeds each)
    queues  queues/leak2x2_X{A..I}.txt on the replication lanes' GPU lists; references first, large_diverse
            LAST in every lane (so dropping it -- 880 runs -- is a cut at each queue's tail)

    python leak2x2.py write [--write]
    python leak2x2.py --selftest
Launch: queues/leak2x2_launch.sh, on the author's word only.
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
DIR = "leak2x2_sweeps"
REPL = "repl_sweeps"
MARK = "Lineage: LEAK2X2"
FAMS = ("mr", "pt", "nmr", "ens_mean")
VARIANTS = ("medium_play", "medium_diverse", "large_play", "large_diverse")
LEVELS = ("full", "r128", "r64", "r32", "r16", "n01", "n02", "n03", "n04", "n045")
PROTOCOLS = ("std", "cand")
SEEDS = list(range(101, 111))
LANES = {"XA": "0 1 2 3 4", "XB": "1 2 3 4 5", "XC": "0 1 3 4 5", "XD": "5 0 1 2 3", "XE": "0 1 2 4 5",
         "XF": "2 3 4 5 0", "XG": "4 5 0 1 2", "XH": "3 4 5 0 1", "XI": "0 2 3 4 5"}


def _flat(params):
    return {k: (v.get("value", v.get("values")) if isinstance(v, dict) else v) for k, v in params.items()}


def _load(name, root=ROOT):
    return yaml.safe_load(open(os.path.join(root, REPL, name + ".yaml")))


def _cfg(v):
    return f"configs/offline/iql/antmaze/{v}_v2.yaml"


def plan():
    """[(name, kind, dict(prot, lv, v, fam, idx))] in a fixed order."""
    out = []
    for v in VARIANTS:
        for prot in PROTOCOLS:
            out.append((f"idx7_{prot}_full_antmaze_{v}_task", "task7", dict(prot=prot, v=v, idx=7)))
            for idx in (0, 7):
                out.append((f"idx{idx}_{prot}_motion_antmaze_{v}", "motion", dict(prot=prot, v=v, idx=idx)))
        out.append((f"idx1_std_full_antmaze_{v}_task", "task1", dict(prot="std", v=v, idx=1)))
        out.append((f"idx0_std_zero_antmaze_{v}", "zero", dict(prot="std", v=v, idx=0)))
    for v in VARIANTS:
        for lv in LEVELS:
            for fam in FAMS:
                for prot in PROTOCOLS:
                    out.append((f"idx7_{prot}_{lv}_antmaze_{v}_{fam}", "learned",
                                dict(prot=prot, lv=lv, v=v, fam=fam, idx=7)))
    return out


def params_for(kind, p, root=ROOT):
    """(params dict in file order, source description)."""
    v, prot = p["v"], p["prot"]
    if kind == "learned":
        src = f"{p['prot']}_{p['lv']}_antmaze_{v}_{p['fam']}"
        doc = _load(src, root)["parameters"]
        doc = dict(doc)
        doc["normalize_reward"] = {"value": 7}
        doc["return_range_split"] = {"value": "terminals"}
        return doc, f"{REPL}/{src}.yaml"
    if kind in ("task7", "task1"):
        src = f"cand_full_antmaze_{v}_task"
        doc = dict(_load(src, root)["parameters"])
        if prot == "std":
            doc.pop("drop_terminals")
        if kind == "task7":
            doc["normalize_reward"] = {"value": 7}
            doc["return_range_split"] = {"value": "terminals"}
        return doc, f"{REPL}/{src}.yaml"
    if kind == "zero":
        src = f"cand_zero_antmaze_{v}"
        doc = dict(_load(src, root)["parameters"])
        doc.pop("drop_terminals")
        return doc, f"{REPL}/{src}.yaml"
    if kind == "motion":
        doc = {"config_path": {"value": _cfg(v)}, "heuristic_reward": {"value": "path_length"}}
        if prot == "cand":
            doc["drop_terminals"] = {"value": True}
        doc["return_range_split"] = {"value": "terminals" if p["idx"] == 7 else "length"}
        doc["seed"] = {"values": list(SEEDS)}
        doc["normalize_reward"] = {"value": p["idx"]}
        return doc, "(new: the motion heuristic, gauged max0, as Study 1's ctrl_sweeps/heuristic_*)"
    raise ValueError(kind)


def render(name, kind, p, root=ROOT):
    params, src = params_for(kind, p, root)
    what = (f"{p['fam'].upper()} at level {p['lv']}" if kind == "learned" else
            {"task7": "the task reward", "task1": "the task reward", "zero": "the zero reward",
             "motion": "the motion heuristic"}[kind])
    prot = "WITHOUT terminals" if p["prot"] == "cand" else "WITH terminals"
    split = params["return_range_split"]["value"]
    head = ["# GENERATED by leak2x2.py -- do not hand-edit; regenerate instead",
            f"# (gp_reward-priors HANDOFF §14.228 item 2, §14.230).  {MARK}, seeds 101-110, normalize_reward {p['idx']}.",
            f"# {what}, {prot}, return_range_split {split!r}"
            + (" (the leak: return ranges cut at the terminals)." if split == "terminals" else " (leak-free)."),
            f"# Source: {src}"]
    doc = {"project": "IQL-pref", "program": "algorithms/offline/iql_eval.py", "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


def check(name, kind, p, text, root=ROOT):
    """[problems] -- each file against what it must be."""
    d = yaml.safe_load(text)
    f = _flat(d["parameters"])
    probs = []
    if MARK not in text or d.get("program") != "algorithms/offline/iql_eval.py" or d.get("project") != "IQL-pref":
        probs.append("lineage / program / project")
    if f.get("seed") != SEEDS:
        probs.append("seeds")
    if f.get("normalize_reward") != p["idx"]:
        probs.append(f"normalize_reward {f.get('normalize_reward')}")
    want_split = "terminals" if p["idx"] == 7 else "length"
    if f.get("return_range_split") != want_split:
        probs.append(f"return_range_split {f.get('return_range_split')!r}")
    if (p["prot"] == "cand") != (f.get("drop_terminals") is True):
        probs.append(f"drop_terminals under {p['prot']}")
    if f.get("config_path") != _cfg(p["v"]):
        probs.append("config_path")
    if kind == "learned":
        src = _flat(_load(f"{p['prot']}_{p['lv']}_antmaze_{p['v']}_{p['fam']}", root)["parameters"])
        diff = {k for k in set(src) | set(f) if src.get(k) != f.get(k)}
        if diff != {"normalize_reward", "return_range_split"}:
            probs.append(f"differs from its replication cell in {sorted(diff)}")
    if kind == "zero" and f.get("trivial_reward") != "zero":
        probs.append("not the zero reward")
    if kind == "motion" and (f.get("heuristic_reward") != "path_length" or "reward_model_root" in f):
        probs.append("not the motion heuristic")
    if kind in ("task7", "task1") and ("reward_model_root" in f or "heuristic_reward" in f or "trivial_reward" in f):
        probs.append("not the task reward")
    return probs


def queues():
    """Round-robin over a global order: references (all datasets but large_diverse), learned cells
    interleaving datasets, then large_diverse's references and cells -- so large_diverse ends every lane."""
    items = plan()
    ld = [x for x in items if x[2]["v"] == "large_diverse"]
    rest = [x for x in items if x[2]["v"] != "large_diverse"]
    refs = [x for x in rest if x[1] != "learned"]
    learned = sorted((x for x in rest if x[1] == "learned"),
                     key=lambda x: (LEVELS.index(x[2]["lv"]), FAMS.index(x[2]["fam"]), x[2]["prot"],
                                    VARIANTS.index(x[2]["v"])))
    ld = [x for x in ld if x[1] != "learned"] + sorted((x for x in ld if x[1] == "learned"),
                                                        key=lambda x: (LEVELS.index(x[2]["lv"]), FAMS.index(x[2]["fam"]), x[2]["prot"]))
    order = refs + learned + ld
    names = list(LANES)
    out = {L: [] for L in names}
    for i, (n, *_) in enumerate(order[:len(order) - len(ld)]):
        out[names[i % len(names)]].append(n)
    for i, (n, *_) in enumerate(ld):
        out[names[i % len(names)]].append(n)
    return out


def cmd_write(do_write, root=ROOT):
    bad = 0
    for name, kind, p in plan():
        text = render(name, kind, p, root)
        probs = check(name, kind, p, text, root)
        if probs:
            bad += 1
            print(f"  !! {name}: {'; '.join(probs)}")
            continue
        if do_write:
            os.makedirs(os.path.join(root, DIR), exist_ok=True)
            open(os.path.join(root, DIR, name + ".yaml"), "w").write(text)
    q = queues()
    if do_write and not bad:
        for L, items in q.items():
            open(os.path.join(root, "queues", f"leak2x2_{L}.txt"), "w").write(
                f"# The 2x2 (handoff §14.228 item 2, §14.230): lane {L}, {len(items)} cells, GPUs \"{LANES[L]}\"; "
                f"large_diverse last.\n# Launched by queues/leak2x2_launch.sh, on the author's word.\n"
                + "".join(f"leak2x2:{x}\n" for x in items))
    n = len(plan())
    print(f"  {n} file(s) {'written' if do_write and not bad else 'checked'}; {bad} FAILED; {10 * n} runs; "
          f"queues {', '.join(f'{L} {len(v)}' for L, v in q.items())}")
    return 1 if bad else 0


def selftest():
    p = plan()
    names = [n for n, *_ in p]
    assert len(p) == 352 and len(set(names)) == 352
    assert sum(k == "learned" for _, k, _ in p) == 320
    for name, kind, q in p:
        t = render(name, kind, q)
        assert not check(name, kind, q, t), (name, check(name, kind, q, t))
    # a learned file differs from its source in exactly the two parameters
    t = render("idx7_cand_n03_antmaze_large_play_pt", "learned", dict(prot="cand", lv="n03", v="large_play", fam="pt", idx=7))
    f = _flat(yaml.safe_load(t)["parameters"])
    assert f["normalize_reward"] == 7 and f["return_range_split"] == "terminals" and f["drop_terminals"] is True
    bad = t.replace("value: terminals", "value: length")
    assert check("x", "learned", dict(prot="cand", lv="n03", v="large_play", fam="pt", idx=7), bad)
    # references: zero only at index 0, with terminals; motion at both indices
    z = _flat(yaml.safe_load(render("idx0_std_zero_antmaze_medium_play", "zero", dict(prot="std", v="medium_play", idx=0)))["parameters"])
    assert z["normalize_reward"] == 0 and "drop_terminals" not in z and z["trivial_reward"] == "zero"
    m = _flat(yaml.safe_load(render("idx7_cand_motion_antmaze_large_play", "motion", dict(prot="cand", v="large_play", idx=7)))["parameters"])
    assert m["return_range_split"] == "terminals" and m["drop_terminals"] is True and m["heuristic_reward"] == "path_length"
    # queues: every file once, large_diverse at each lane's tail
    q = queues()
    allq = [x for v in q.values() for x in v]
    assert sorted(allq) == sorted(names)
    for v in q.values():
        ld = [i for i, x in enumerate(v) if "large_diverse" in x]
        assert ld == list(range(len(v) - len(ld), len(v))), "large_diverse not last"
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("write",))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == "write":
        return cmd_write(a.write)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
