#!/usr/bin/env python
"""goalprog_readout.py -- the positive control's REGISTERED reading (gp_reward-priors HANDOFF §14.213; built §14.215).

§14.5's test, UNCHANGED (rq1_readout's own functions, as repl_readout.py runs them), on the positive
control's cells: reward models trained on simulated goal-progress labels (experiment_conditions gp /
gpr64 / gpr16), IQL under rule N at seeds 101-110 in both protocols (goalprog.py), on the reduced
sparsity ladder (full, r64, r16) and the three datasets that passed the replication's usability check
(§14.201).  The references (task reward, zero, mean-constant) are the replication's own cells, and A
is each model's accuracy on its own simulated-label validation split (rq1_accuracy.py measure
--goalprog -> exp/rq1_accuracy_goalprog.json; no logged-accuracy cross-check: the training runs log
against the same split, and the readout checks each model set is present).

THE REGISTERED INTERPRETATION (§14.213), per family, against the human-label replication (§14.201):
  NOT SENSITIVE under the human labels (PT, NMR):
      SENSITIVE here      -> the limit lies in the human labels
      NOT SENSITIVE here  -> the protocol, or the family in this pipeline, is the limit
  SENSITIVE under the human labels (MR, ENS_MEAN): reported beside, descriptively.
  A family that fails its manipulation check here is not read.

    python results/goalprog_readout.py [--acc exp/rq1_accuracy_goalprog.json]
    python results/goalprog_readout.py --selftest
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import hold                                                    # noqa: E402
import repl_readout as RP                                      # noqa: E402
import rq1_readout as Q                                        # noqa: E402

ACC_PATH = os.path.join(ROOT, "exp", "rq1_accuracy_goalprog.json")
LEVEL = {"gp": Q.FULL, "gpr64": "r64", "gpr16": "r16"}
VARIANTS3 = ("medium-play", "medium-diverse", "large-play")
HUMAN = {"MR": "SENSITIVE", "PT": "NOT SENSITIVE", "NMR": "NOT SENSITIVE", "ENS_MEAN": "SENSITIVE"}   # §14.201
AXIS = "goalprog"


def install_axis():
    """The reduced sparsity ladder as an axis of rq1_readout, and its three datasets."""
    Q.AXES[AXIS] = {"levels": ("r16", "r64"), "x": Q.X._x_sparsity, "sign": +1.0,
                    "title": "POSITIVE CONTROL: simulated goal-progress labels, sparsity (16, 64 pairs + the full train-pool)"}
    Q.VARIANTS = VARIANTS3


def spec():
    """{goalprog file name: dict(fam, v, prot, cond, fixed)} from the files on disk."""
    import yaml
    import goalprog as G
    import phase2_sweeps as P
    out = {}
    for nm, prot, cond, v, fam in G.plan():
        doc = yaml.safe_load(open(os.path.join(ROOT, G.DIR, nm + ".yaml")))
        fixed = {k: x for k, x in P.flat(doc["parameters"]).items() if k not in P.LINEAGE_KEYS}
        out[f"{G.DIR}/{nm}"] = {"fam": fam, "v": v, "prot": prot, "cond": cond, "fixed": fixed}
    return out


def collect(api):
    import goalprog as G
    import iql_score
    import phase2_sweeps as P
    import replication as Y
    sp = spec()
    fixed_of = {n: e["fixed"] for n, e in sp.items()}
    cells, notes = {}, []
    for sw in P.iql_sweeps(api):
        params = sw.config.get("parameters")
        hits = P.match_entry(params, fixed_of)
        if len(hits) != 1:
            continue
        name, flat = hits[0], P.flat(params)
        e = sp[name]
        if flat.get("seed") != G.SEEDS:
            continue
        if flat.get("normalize_reward") != 0:
            notes.append(f"{sw.id}: {name} at index {flat.get('normalize_reward')}, expected 0 (rule N) -- ignored")
            continue
        if not hold.shown(Y.METHOD[e["fam"]]):
            continue
        runs = []
        for r in sw.runs:
            cfg = r.config or {}
            curve = None
            if r.state == "finished":
                try:
                    _, cv = iql_score.run_curve(r)
                    curve = (iql_score.score_curve(cv, n=iql_score.LAST_N),
                             iql_score.score_curve(cv, n=iql_score.ROBUST_N),
                             iql_score.score_curve(cv, statistic="max"))
                except (iql_score.IncompleteRun, ValueError) as ex:
                    curve = ex
            runs.append((cfg.get("seed"), r.state, cfg, curve))
        if name in cells:
            notes.append(f"{name}: two sweeps ({cells[name]['sweep']}, {sw.id}) -- cell NOT read")
            cells[name]["audit"].append(f"second sweep {sw.id}")
            continue
        cells[name] = RP.build_cell(sw.id, name, e, 0, runs)
    return cells, notes


def arrange(gcells, rcells, Y):
    """rq1_readout's shapes from the goalprog cells, with the replication's references."""
    import goalprog as G
    _, _, rfull, rctrl = RP.arrange(rcells, Y)
    std, cand, full, ctrl = {}, {}, {}, {}
    for v in G.VARIANTS:
        vd = v.replace("_", "-")
        for fam, m in Y.METHOD.items():
            for cond, lv in LEVEL.items():
                std[(vd, m, lv)] = gcells.get(f"{G.DIR}/{G.name('std', cond, v, fam)}")
                cand[(vd, m, lv)] = gcells.get(f"{G.DIR}/{G.name('cand', cond, v, fam)}")
            full[(vd, m)] = cand[(vd, m, Q.FULL)]
        full[(vd, "task_reward")] = rfull.get((vd, "task_reward"))
        for k in ("trivial_zero_noterm", "trivial_mean_noterm"):
            ctrl[(vd, k)] = rctrl.get((vd, k))
    return std, cand, full, ctrl


def accuracy(path):
    """rq1_readout.load_accuracy (no logged cross-check), the gp levels mapped to the ladder's, units 1-10."""
    acc, notes = Q.load_accuracy(path, None)
    out = {}
    for (fam, vu, lv, s), x in acc.items():
        if lv in LEVEL:
            out[(fam, vu, LEVEL[lv], s)] = x
    return RP.rekey_accuracy(out), notes


def interpret(res):
    """[(family, human verdict, goalprog verdict, registered reading)]."""
    rows = []
    for fam, human in HUMAN.items():
        r = res.get(fam) or {}
        v = r.get("verdict") or "NOT READ"
        g = v.split(" (")[0].split(":")[0]
        if g not in ("SENSITIVE", "NOT SENSITIVE"):
            reading = "not read"
        elif human == "NOT SENSITIVE":
            reading = ("the limit lies in the HUMAN LABELS" if g == "SENSITIVE"
                       else "the PROTOCOL, or the family in this pipeline, is the limit")
        else:
            reading = "beside, descriptive (sensitive under the human labels)"
        rows.append((fam, human, v, reading))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acc", default=ACC_PATH)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import wandb
    import phase2_sweeps as P
    import replication as Y
    install_axis()
    api = wandb.Api(timeout=120)
    gcells, notes = collect(api)
    rcells, rnotes = RP.collect(api, P, Y)
    std, cand, full, ctrl = arrange(gcells, rcells, Y)
    acc, anotes = accuracy(a.acc)
    res, use, uwhy, beside = Q.run(AXIS, std, cand, full, ctrl, acc)
    print("#" * 100)
    print("# THE POSITIVE CONTROL (gp_reward-priors HANDOFF §14.213): reward models trained on simulated")
    print("# goal-progress labels; the replication's protocol (rule N, leak-free, seeds 101-110 as units 1-10).")
    print("#" * 100)
    Q.report(AXIS, res, use, uwhy, beside, notes + anotes + [n for n in rnotes if "BNN" not in n])
    print("\nTHE REGISTERED READING (§14.213), each family against its human-label replication verdict (§14.201):")
    for fam, human, v, reading in interpret(res):
        print(f"  {fam:9s} human labels: {human:14s} simulated labels: {v}\n  {'':9s} -> {reading}")
    return 0


def selftest():
    import yaml
    install_axis()
    assert Q.AXES[AXIS]["levels"] == ("r16", "r64") and Q.VARIANTS == VARIANTS3
    sp = spec()
    assert len(sp) == 72
    e = sp["goalprog_sweeps/cand_gpr16_antmaze_large_play_ens_mean"]
    assert e["fixed"]["reward_model_root"].endswith("antmaze_large_play_mr_gpr16_eval") and "seed" not in e["fixed"]
    # the interpretation table
    res = {"MR": {"verdict": "SENSITIVE"}, "PT": {"verdict": "SENSITIVE"},
           "NMR": {"verdict": "NOT SENSITIVE ((b) it does not respond more than the standard protocol)"}}
    rows = {f: r for f, _, _, r in interpret(res)}
    assert rows["PT"] == "the limit lies in the HUMAN LABELS"
    assert rows["NMR"].startswith("the PROTOCOL")
    assert rows["MR"].startswith("beside") and rows["ENS_MEAN"] == "not read"
    # arrange: the gp levels land on the ladder's keys, and the references come from the replication
    import replication as Y
    import goalprog as G
    g = {f"{G.DIR}/{n}": {"tag": n} for n, *_ in G.plan()}
    r = {f"{Y.REPL_DIR}/cand_full_antmaze_large_play_task": {"tag": "task"},
         f"{Y.REPL_DIR}/cand_zero_antmaze_large_play": {"tag": "zero"}}
    std, cand, full, ctrl = arrange(g, r, Y)
    assert cand[("large-play", "PT", "r16")]["tag"] == "cand_gpr16_antmaze_large_play_pt"
    assert std[("medium-play", "ENS_MEAN", Q.FULL)]["tag"] == "std_gp_antmaze_medium_play_ens_mean"
    assert full[("large-play", "task_reward")]["tag"] == "task" and ctrl[("large-play", "trivial_zero_noterm")]["tag"] == "zero"
    assert full[("large-play", "NMR")]["tag"] == "cand_gp_antmaze_large_play_nmr"
    # accuracy: gp levels mapped, seeds re-keyed to units, other levels dropped
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "acc.json")
        json.dump({"pt|gpr64|large_play|103": {"correct": 30, "n": 40},
                   "pt|gp|medium_play|110": {"correct": 10, "n": 20},
                   "pt|r64|large_play|103": {"correct": 1, "n": 2}}, open(p, "w"))
        acc, _ = accuracy(p)
        assert acc == {("PT", "large-play", "r64", 3): 0.75, ("PT", "medium-play", Q.FULL, 10): 0.5}, acc
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
