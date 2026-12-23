#!/usr/bin/env python
"""phase2_sweeps.py -- generate the Phase-2 IQL sweep files from ONE canonical spec.

PIPELINE.md's Phase 2 runs the same 24 sweep files in two lineages:

  stage4   seed 0, normalize_reward grid 0-7    (selects the normalization index)
  eval     seeds 1-10, the winning index         (the reported evaluation)

and requires that "nothing else changes" between them.  Hand-flipping 24 files
failed that in practice (gp_reward-priors HANDOFF §4.3.139).  Found on 2026-09-25:

  * `centre_draws` was set in NO deployment file, though §4.3.114 decided
    centring for the deployed reward too, BNN *and* MR-ensemble ("or §3.1's
    cross-family comparability breaks").  `iql_eval` defaults it to False, so
    every BNN and MR-ensemble IQL run would have deployed RAW CVaR while the BNN
    winners were SELECTED on centred CVaR: the selection/deployment mismatch
    §3.2.1 exists to prevent.
  * 16 of the 24 files were still flipped to seeds 1-10 with stage-4 indices from
    the OLD reward models.

So both lineages are generated from the spec below.  Every value a lineage
depends on is written explicitly, including ones equal to an iql_eval default
(`bnn_alpha: 0.95`), so a changed default cannot silently change a run.  The
generator checks that the two lineages differ ONLY in `seed` and
`normalize_reward`.

The oracle `tr_sweeps` (task reward, `iql.py`, no reward model) are covered since
2026-10-07 (HANDOFF §4.3.157).  They were run at a FIXED normalize_reward 1 while
every learned reward had its index selected, so "learned beats oracle" was partly
a statement about normalization selection.  The oracle now gets the same stage 4.
Its grid is indices 0-3 only: for a 0/1 reward whose minimum trajectory return is
0, index 4 is identical to 2, 6 to 2, 5 to 3 and 7 to 3, so 0-3 are the four
DISTINCT transformations and running 4-7 would give indices 2 and 3 two noisy
draws each in the argmax.

Subcommands (run from the repo root):
    python phase2_sweeps.py check                       # audit files vs spec
    python phase2_sweeps.py stage4 [--write]            # seed-0 grid lineage
    python phase2_sweeps.py winners SWEEP_ID [...] --out winners.json
                                                        # score finished stage-4
                                                        # sweeps via iql_score
    python phase2_sweeps.py eval --winners winners.json [--write]
                                                        # seeds 1-10 lineage
    python phase2_sweeps.py exp --conds "r16 r32" [--write]
                                                        # sweep files for experiment
                                                        # conditions (sparsity, noise)
    python phase2_sweeps.py control [--write]          # the IQL control sweeps (§13.14)
    python phase2_sweeps.py register [--write]          # put every COMPLETE
                                                        # evaluation sweep into
                                                        # results/results_table.ipynb
    phase2_sweeps.py listing, with IQL_SWEEP_LISTING set: a sweep check's shared listing (§14.264)
    python phase2_sweeps.py --selftest
Dry-run by default; --write applies.  `eval` writes only the files whose winner
is known, so families can move to evaluation as their stage 4 finishes.
"""

import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
ENTITY, IQL_PROJECT = "champlin-university-of-arizona", "IQL-pref"
VARIANTS = ("medium_play", "medium_diverse", "large_play", "large_diverse")
STAGE4_INDICES = list(range(8))
ORACLE_INDICES = [0, 1, 2, 3]                  # the distinct transformations (above)
DEFAULT_PROGRAM = "algorithms/offline/iql_eval.py"
ORACLE_PROGRAM = "algorithms/offline/iql.py"   # no seed-derived model path needed


def is_oracle(name):
    return name.startswith("tr_sweeps/")


def grid_of(name):
    return ORACLE_INDICES if is_oracle(name) else STAGE4_INDICES


def program_of(name):
    return ORACLE_PROGRAM if is_oracle(name) else DEFAULT_PROGRAM
EVAL_SEEDS = list(range(1, 11))
LINEAGE_KEYS = ("seed", "normalize_reward")    # the ONLY keys that may differ


# The PT winners with one attention head (embd_dim // min(head_dim, embd_dim) == 1);
# their IQL labels under seq_labeller 2 came from a 4-head rebuild (handoff §14.28).
PT_ONE_HEAD = ("medium_diverse", "large_diverse")


def spec():
    """{relative_path_without_.yaml: ordered {param: value}} for all 32 files
    (24 learned-reward sweeps + 4 oracle + 4 NMR, added 2026-10-22, handoff 14.17)."""
    out = {}
    for v in VARIANTS:
        base = {"config_path": f"configs/offline/iql/antmaze/{v}_v2.yaml"}
        root = lambda fam: f"~/iqlpref/exp/reward_learning/antmaze_{v}_{fam}_eval"
        for kind, alpha in (("cvar", 0.95), ("mean", 0.0)):
            out[f"bnn_sweeps/sweep_antmaze_{v}_{kind}"] = dict(
                base, reward_model_root=root("bnn"), bnn_reward_model=True,
                bnn_n_samples=-1,          # all draws: label-cache key (4.3.129)
                query_length=1, bnn_alpha=alpha,
                centre_draws=True)         # item F, deployment side (4.3.114)
            out[f"ensemble_sweeps/sweep_antmaze_{v}_{kind}"] = dict(
                base, reward_model_root=root("mr"), mr_ensemble=True,
                query_length=1, mr_alpha=alpha,
                mr_burn_in=100,            # inherited, not revisited
                centre_draws=True)         # 4.3.114: MR-ensemble-CVaR centred too
        out[f"mr_sweeps/sweep_antmaze_{v}"] = dict(
            base, reward_model_root=root("mr"), query_length=1)
        out[f"pt_sweeps/sweep_antmaze_{v}"] = dict(
            base, reward_model_root=root("pt"), query_length=100,
            # the fixed PT labeller (§14.10); older PT sweeps match nothing.  3 where the
            # winner has ONE attention head (§14.28: the loader rebuilt it with 4 under 2);
            # 2 stays where the winner has 4 heads, so those correct runs remain matched.
            seq_labeller=3 if v in PT_ONE_HEAD else 2)
        out[f"nmr_sweeps/sweep_antmaze_{v}"] = dict(
            base, reward_model_root=root("nmr"), nmr_reward_model=True, query_length=100,
            seq_labeller=2)            # NMR (§14.14): PT's fixed sequence labeller, same window
        out[f"tr_sweeps/sweep_antmaze_{v}"] = dict(base)     # oracle: nothing else
    return out


def lineage_params(fixed, lineage, index=None, grid=STAGE4_INDICES):
    p = dict(fixed)
    if lineage == "stage4":
        p["seed"] = {"value": 0}
        p["normalize_reward"] = {"values": list(grid)}
    elif lineage == "eval":
        if index not in grid:
            raise ValueError(f"winning index must be in {list(grid)}, got {index!r}")
        p["seed"] = {"values": EVAL_SEEDS}
        p["normalize_reward"] = {"value": index}
    else:
        raise ValueError(lineage)
    return {k: (v if isinstance(v, dict) else {"value": v}) for k, v in p.items()}


def render(name, params, lineage, index=None):
    g = grid_of(name)
    head = [
        "# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
        "# (gp_reward-priors HANDOFF §4.3.139).  Lineage: "
        + (f"STAGE 4, seed 0, normalize_reward grid {g[0]}-{g[-1]} (selection)."
           if lineage == "stage4" else
           f"EVALUATION, seeds 1-10, normalize_reward {index} (stage-4 winner)."),
    ]
    doc = {"project": IQL_PROJECT, "program": program_of(name),
           "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


def flat(params):
    """{k: value-or-values} from a sweep 'parameters' block."""
    return {k: (v.get("value", v.get("values")) if isinstance(v, dict) else v)
            for k, v in (params or {}).items()}


def lineage_of(p, grid=STAGE4_INDICES):
    s, n = p.get("seed"), p.get("normalize_reward")
    if s == 0 and n == list(grid):
        return "stage4"
    if s == EVAL_SEEDS and isinstance(n, int):
        return "eval"
    return "INVALID"


def audit(name, doc, fixed):
    """(lineage, [problems]) for one existing file against the spec."""
    p = flat((doc or {}).get("parameters"))
    probs = []
    for k, v in fixed.items():
        if k not in p:
            probs.append(f"{k} missing (spec {v!r})")
        elif p[k] != v:
            probs.append(f"{k}={p[k]!r} (spec {v!r})")
    for k in p:
        if k not in fixed and k not in LINEAGE_KEYS:
            probs.append(f"{k} not in spec")
    if (doc or {}).get("program") != program_of(name):
        probs.append(f"program {(doc or {}).get('program')!r}")
    return lineage_of(p, grid_of(name)), probs


def match_entry(sweep_params, sp):
    """The spec entries whose fixed params EXACTLY equal a sweep's non-lineage
    params.  Exact, not subset: MR best-model's params {config_path, root,
    query_length} are a strict subset of the MR ensemble's, so a subset match
    would file an ensemble sweep under MR best-model as well."""
    p = {k: v for k, v in flat(sweep_params).items() if k not in LINEAGE_KEYS}
    return [n for n, fixed in sp.items() if p == fixed]


# Sweeps damaged beyond repair and replaced by a fresh sweep of the SAME file (handoff §14.73):
# {sweep id: {"file": ..., "reason": ...}}.  A grid sweep never retries a failed seed, so a
# cell whose sweep lost seeds is re-run whole; skipping the old sweep here keeps every
# collector at one sweep per cell.
SUPERSEDED = os.path.join("results", "superseded_sweeps.json")


def superseded(path=None):
    path = path or os.path.join(ROOT, SUPERSEDED)
    return json.load(open(path)) if os.path.exists(path) else {}


KNOWN_SWEEPS = os.path.join("results", "known_sweeps.json")   # every IQL sweep id ever listed (untracked cache, §14.264)


def _load_known(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {}


def _remember(path, ids):
    """Merge `ids` into the known-sweeps file (atomic; concurrent readouts each merge their own listing)."""
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    cur = _load_known(path)
    new = {i: now for i in ids if i not in cur}
    if not new:
        return
    cur.update(new)
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(cur, open(tmp, "w"), indent=0, sort_keys=True)
    os.replace(tmp, path)


def _real_api(api):
    try:
        import wandb
    except ImportError:
        return False
    return isinstance(api, wandb.Api)


LISTING_ENV = "IQL_SWEEP_LISTING"   # a sweep check's shared listing (§14.264): set by the check, built by `listing`


class _ListedSweep:
    """A sweep from a check's shared listing.  id and config (which never change) come from the file;
    anything else -- runs, state, url -- from the live sweep, fetched by id on first use."""

    def __init__(self, api, sid, config):
        self.__dict__.update(id=sid, config=config, _api=api, _live=None)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        if self.__dict__["_live"] is None:
            self.__dict__["_live"] = self._api.sweep(f"{ENTITY}/{IQL_PROJECT}/{self.id}")
        return getattr(self.__dict__["_live"], k)


def cmd_listing(path=None):
    """Write the shared listing a sweep check's tools read (§14.264): every IQL sweep's id and config, from
    the live listing (its passes and the backfill by id), superseded sweeps included (each reader skips them)."""
    import datetime
    import wandb
    path = path or os.environ.get(LISTING_ENV)
    if not path:
        raise SystemExit(f"listing needs a path: set {LISTING_ENV}")
    api = wandb.Api(timeout=120)
    made = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    sweeps = [{"id": sw.id, "config": dict(sw.config)} for sw in iql_sweeps(api, skip=(), shared=False)]
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump({"made_utc": made, "sweeps": sweeps}, open(tmp, "w"))
    os.replace(tmp, path)
    print(f"listing: {len(sweeps)} sweeps -> {path} ({made})")
    return 0


def iql_sweeps(api, skip=None, passes=2, known=None, shared=True):
    """The IQL project's sweeps, each ONCE.  wandb pages the listing, and a sweep created
    while it is being read shifts the pages, so one sweep can come back twice (seen
    2026-10-26: g68x036g, as NMR's A2 sweep started) and be taken for a second sweep of
    its own cell -- or be SKIPPED, pushed past a page boundary (seen 2026-12-19: h7h91p6h and
    q4y37y5t, two replication cells, while step 1 and the 2x2 created sweeps; §14.233).  So the
    listing is read `passes` times and each later pass yields only the sweeps the earlier ones
    missed.  Superseded sweeps (SUPERSEDED, §14.73) are not returned at all.

    In a sweep check, IQL_SWEEP_LISTING names one shared listing built at the check's start
    (the `listing` command), and every tool reads it instead of listing twice itself;
    runs and everything but id and config stay live (§14.264).

    Two passes are not always enough (2026-12-22: bptkboa9 skipped by two tools' double
    listings, §14.263).  So every id ever listed is kept in KNOWN_SWEEPS, and a known id that
    no pass returned is fetched directly by id and yielded like a listed sweep (§14.264): once
    seen, a sweep cannot be skipped.  `known`: the file (None: KNOWN_SWEEPS), or False to
    disable (self-tests)."""
    skip = set(superseded()) if skip is None else set(skip)
    lp = os.environ.get(LISTING_ENV) if shared else None
    if lp and (_real_api(api) or known not in (None, False)):
        if os.path.exists(lp):
            for x in json.load(open(lp))["sweeps"]:
                if x["id"] not in skip:
                    yield _ListedSweep(api, x["id"], x["config"])
            return
        print(f"iql_sweeps: {LISTING_ENV}={lp} does not exist -- listing live", file=sys.stderr)
    seen = set()
    for _ in range(passes):
        for sw in api.project(IQL_PROJECT, entity=ENTITY).sweeps():
            if sw.id not in seen:
                seen.add(sw.id)
                if sw.id not in skip:
                    yield sw
    if known is False or (known is None and not _real_api(api)):
        return                       # a fake api (another tool's self-test) never touches the real file
    path = os.path.join(ROOT, KNOWN_SWEEPS) if known is None else known
    for i in sorted(set(_load_known(path)) - seen - skip):
        try:
            sw = api.sweep(f"{ENTITY}/{IQL_PROJECT}/{i}")
        except Exception as e:                                   # noqa: BLE001
            print(f"iql_sweeps: known sweep {i} not fetchable ({type(e).__name__}) -- skipped", file=sys.stderr)
            continue
        print(f"iql_sweeps: {i} missed by the listing ({passes} passes), fetched by id", file=sys.stderr)
        seen.add(i)
        yield sw
    _remember(path, seen)


GENERATED_MARK = "# GENERATED by phase2_sweeps.py"


def cmd_check(sp):
    bad = 0
    for name, fixed in sp.items():
        path = os.path.join(ROOT, name + ".yaml")
        text = open(path).read() if os.path.exists(path) else ""
        doc = yaml.safe_load(text) if text else None
        lin, probs = audit(name, doc, fixed)
        # A hand-made file cannot show WHICH stage 4 its index came from; an
        # evaluation-lineage file from before the generator carries an index
        # from the old reward models.
        if text and GENERATED_MARK not in text:
            probs = probs + ["not generated (predates phase2_sweeps.py; an eval "
                             "index here is from an unknown stage 4)"]
        bad += bool(probs) or lin == "INVALID"
        print(f"  {name:48s} {lin:8s} {'OK' if not probs else '; '.join(probs)}")
    print(f"\n  {len(sp) - bad}/{len(sp)} files match the spec")
    return 0 if not bad else 1


def write_all(sp, lineage, winners, do_write, only=None):
    n = 0
    for name, fixed in sp.items():
        if only and not name.startswith(only):
            continue
        idx = None
        if lineage == "eval":
            if name not in winners:
                print(f"  {name:48s} SKIP (no stage-4 winner yet)")
                continue
            idx = winners[name]
        params = lineage_params(fixed, lineage, idx, grid_of(name))
        text = render(name, params, lineage, idx)
        back = yaml.safe_load(text)
        # audit() requires every non-lineage key to equal the spec and forbids
        # extras -- which IS the invariant that the two lineages differ only in
        # seed/normalize_reward, since both are the same spec plus those two.
        lin, probs = audit(name, back, fixed)
        assert lin == lineage and not probs, (name, lin, probs)
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        change = "unchanged" if old == text else "CHANGED"
        if do_write and old != text:
            open(path, "w").write(text)
        n += 1
        print(f"  {name:48s} {lineage}{'' if idx is None else f' idx {idx}'}  "
              f"{change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} file(s) {'written' if do_write else 'checked (dry run; --write to apply)'}")
    return 0


def cmd_winners(sweep_ids, sp, out):
    sys.path.insert(0, os.path.join(ROOT, "results"))
    import iql_score
    import wandb
    api = wandb.Api(timeout=120)
    winners = json.load(open(out)) if out and os.path.exists(out) else {}
    for sid in sweep_ids:
        path = sid if sid.count("/") == 2 else f"{ENTITY}/{IQL_PROJECT}/{sid}"
        sw = api.sweep(path)
        hits = match_entry(sw.config.get("parameters"), sp)
        if len(hits) != 1:
            sys.exit(f"{sid}: matches {len(hits)} spec entries {hits} -- "
                     "not a stage-4 sweep generated from this spec?")
        grid = grid_of(hits[0])
        if lineage_of(flat(sw.config.get("parameters")), grid) != "stage4":
            sys.exit(f"{sid}: not a stage-4 (seed 0, grid {grid[0]}-{grid[-1]}) sweep")
        if sw.config.get("program") != program_of(hits[0]):
            sys.exit(f"{sid}: program {sw.config.get('program')!r}, "
                     f"expected {program_of(hits[0])!r}")
        scored = []
        for r in sw.runs:
            s = iql_score.score_run(r)
            s["normalize_reward"] = (r.config or {}).get("normalize_reward")
            scored.append(s)
        win, table = iql_score.select_normalization(scored, expected_indices=grid)
        winners[hits[0]] = int(win)
        print(f"  {hits[0]:48s} winner idx {win}  ({table[0]['score']:.4f}; "
              f"runner-up idx {table[1]['normalize_reward']} {table[1]['score']:.4f})")
    if out:
        json.dump(winners, open(out, "w"), indent=2, sort_keys=True)
        print(f"\n  {len(winners)} winner(s) in {out}")
    return 0


# ---------------------------------------------------------------------------
# register: results/results_table.ipynb's sweep registry, from wandb
# ---------------------------------------------------------------------------
NOTEBOOK = os.path.join("results", "results_table.ipynb")
REGISTRY_CELL, REGISTRY_DOC_CELL = "732f3aed", "cbfd8e4d"     # notebook cell ids
ORACLE_DOC_CELL, ORACLE_CODE_CELL = "0c1e5e1a", "0c1e5e1b"   # appended at the end
ORACLE_CONVENTIONAL = 1                    # r - 1, the index the oracle ran at
TOTAL_STEPS = 1_000_000
# (method key, (column group, subheader)) in table order.  Labels are the user's.
# The oracle column is the STAGE-4-SELECTED index only (user, 2026-10-10); the
# conventional r - 1 sweeps go to ORACLE_CONVENTIONAL and the end-of-notebook
# comparison, never into the main tables or charts.
COLUMNS = [
    ("task_reward", ("IQL with task reward", "")),
    ("MR", ("IQL with preference learning", "MR")),
    ("PT", ("IQL with preference learning", "PT")),
    ("NMR", ("IQL with preference learning", "NMR")),           # added 2026-10-22 (handoff 14.17)
    ("ENS_MEAN", ("IQL with preference learning", "ENS w/ MEAN")),
    ("ENS_CVAR", ("IQL with preference learning", "ENS w/ CVaR")),
    ("BNN_MEAN", ("IQL with preference learning", "BNN w/ MEAN")),
    ("BNN_CVAR", ("IQL with preference learning", "BNN w/ CVaR")),
]


def method_of(name):
    fam, base = name.split("/")
    if fam == "tr_sweeps":
        return "task_reward"
    if fam in ("mr_sweeps", "pt_sweeps"):
        return fam[:2].upper()
    if fam == "nmr_sweeps":
        return "NMR"
    return ("BNN" if fam == "bnn_sweeps" else "ENS") + \
        ("_CVAR" if base.endswith("_cvar") else "_MEAN")


def dataset_of(name):
    base = name.split("/")[1][len("sweep_antmaze_"):]
    for suffix in ("_cvar", "_mean"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
    return f"antmaze-{base.replace('_', '-')}-v2"


def classify(name, index, complete, n_done, winners):
    """(status, note) for one evaluation-lineage sweep of spec entry `name`.

    REGISTER   complete, and at the stage-4 winning index
    R1         oracle only: complete at the conventional index when stage 4
               picked another one.  Kept OUT of the main table; it feeds the
               winning-vs-conventional comparison (§4.3.157, §4.3.165)
    PENDING    right index, not all 10 seeds finished yet
    REJECT     wrong index, or no stage-4 winner on record
    """
    win = winners.get(name)
    if is_oracle(name) and win is None:
        if index != ORACLE_CONVENTIONAL:
            return "REJECT", f"idx {index} but oracle stage 4 has no winner yet"
        # Not a winner until stage 4 says so: hold it as the conventional sweep.
        return (("R1", f"idx {index} (conventional; oracle stage 4 pending)")
                if complete else ("PENDING", f"idx {index}, {n_done}/10 seeds"))
    elif win is None:
        return "REJECT", f"idx {index} but no stage-4 winner on record"
    elif index == win:
        note = f"idx {index} (stage-4 winner)"
    elif is_oracle(name) and index == ORACLE_CONVENTIONAL:
        return (("R1", f"idx {index} (conventional; stage 4 picked {win})")
                if complete else ("PENDING", f"idx {index}, {n_done}/10 seeds"))
    else:
        return "REJECT", f"idx {index} but the stage-4 winner is {win}"
    return ("REGISTER", note) if complete else ("PENDING", f"{note}, {n_done}/10 seeds")


def build_registry(found, sp):
    """found: [(name, sweep_id, status, note)].
    -> (registry, notes, problems, conventional).

    registry[dataset][method] = sweep_id or None: the main table, in which the
    oracle cell is the stage-4-selected index ONLY.  conventional[dataset] = the
    oracle's complete index-1 sweep, whether or not index 1 also won.  Two
    complete sweeps for one cell is a problem, never a silent pick."""
    reg = {dataset_of(n): {} for n in sp}
    notes, probs, conventional = {}, [], {}
    for n in sp:
        reg[dataset_of(n)][method_of(n)] = None
        notes[(dataset_of(n), method_of(n))] = "no evaluation sweep yet"
    for name, sid, status, note in found:
        d, m = dataset_of(name), method_of(name)
        if is_oracle(name) and status in ("REGISTER", "R1") \
                and note.startswith(f"idx {ORACLE_CONVENTIONAL} "):
            if conventional.get(d):
                probs.append(f"{d}: two complete index-{ORACLE_CONVENTIONAL} oracle "
                             f"sweeps, {conventional[d]} and {sid}")
            else:
                conventional[d] = sid
        if status == "R1":                 # never in the main table
            if not reg[d].get(m) and not notes[(d, m)].startswith("running: "):
                notes[(d, m)] = f"winning-index sweep not there yet; {sid} is {note}"
            continue
        if status == "REGISTER":
            if reg[d].get(m):
                probs.append(f"{d} {m}: two complete sweeps, {reg[d][m]} and {sid}")
                continue
            reg[d][m], notes[(d, m)] = sid, note
        elif status == "PENDING":
            if not reg[d].get(m):
                notes[(d, m)] = f"running: {sid}, {note}"
        else:
            probs.append(f"{name} {sid}: {note}")
    return reg, notes, probs, conventional


def registry_cell(reg, notes, conventional=None, oracle_index=None):
    """Source of the notebook's registry code cell."""
    conventional, oracle_index = conventional or {}, oracle_index or {}
    out = ["# GENERATED by `phase2_sweeps.py register --write` (run from the repo root).",
           "# Do not hand-edit: re-run it.  A sweep is registered only when it is",
           "# COMPLETE (seeds 1-10 all finished) at the stage-4 winning index.",
           "# None = not there yet; the comment says why.",
           "SWEEPS = {"]
    for d in reg:
        out.append(f'    "{d}": {{')
        for m, _ in COLUMNS:
            sid = reg[d].get(m)
            val = f'"{sid}"' if sid else "None"
            out.append(f'        "{m}": {val},  # {notes.get((d, m), "")}')
        out.append("    },")
    out += ["}", "",
            "# (method_key, (column group, column subheader)): table layout and order.",
            "METHOD_COLUMNS = ["]
    out += [f'    ("{m}", ("{g}", "{s}")),' for m, (g, s) in COLUMNS]
    out += ["]", "",
            "# The oracle (task reward).  The tables and charts above use the stage-4",
            "# WINNING index only (SWEEPS[...][\"task_reward\"]).  These two feed the",
            "# winning-vs-conventional comparison at the end of the notebook:",
            "#   ORACLE_INDEX         the stage-4 winning index (None = stage 4 not done)",
            f"#   ORACLE_CONVENTIONAL  the sweep at the conventional index {ORACLE_CONVENTIONAL} (r - 1)",
            "ORACLE_INDEX = {"]
    out += [f'    "{d}": {oracle_index.get(d)!r},' for d in reg]
    out += ["}", "ORACLE_CONVENTIONAL = {"]
    for d in reg:
        sid = conventional.get(d)
        out.append(f'    "{d}": ' + (f'"{sid}"' if sid else "None") + ",")
    out.append("}")
    out += ["",
            "# The BNN/CVaR hold (gp_reward-priors HANDOFF §14.1): covered methods are",
            "# dropped from every table and chart.  Set INCLUDE_HELD = True only once the",
            "# author has lifted the hold.",
            "INCLUDE_HELD = False",
            "HELD = (\"BNN_CVAR\", \"BNN_MEAN\", \"ENS_CVAR\")",
            "if not INCLUDE_HELD:",
            "    METHOD_COLUMNS = [c for c in METHOD_COLUMNS if c[0] not in HELD]",
            "    SWEEPS = {d: {m: s for m, s in row.items() if m not in HELD} for d, row in SWEEPS.items()}"]
    return "\n".join(out)


def registry_doc(reg, notes, probs):
    done = sum(1 for d in reg for m, _ in COLUMNS if reg[d].get(m))
    todo = [f"- `{d}` **{m}**: {notes[(d, m)]}" for d in reg for m, _ in COLUMNS
            if not reg[d].get(m)]
    txt = ["## Sweep registry", "",
           "`SWEEPS[dataset][method] = sweep_id`, mapped to table columns by",
           "`METHOD_COLUMNS`. **This cell and the next are generated** by",
           "`phase2_sweeps.py register --write`, run from the repo root. It finds",
           "each evaluation sweep on W&B by an exact match on its parameters and",
           "registers it only when all of seeds 1-10 have finished at the stage-4",
           "winning index (`gp_reward-priors/HANDOFF_HP_SELECTION.md` §6).",
           "Unregistered cells render blank.", "",
           "**The task-reward (oracle) column is the stage-4 winning index only.**",
           "Where that differs from the conventional `r - 1`, the two are compared",
           "in the last section of this notebook, not in the main tables.", "",
           f"**{done} of {len(reg) * len(COLUMNS)} cells registered.**"]
    if todo:
        txt += ["", "Not yet registered:", ""] + todo
    if probs:
        txt += ["", "**Problems found (nothing was registered for these):**", ""] + \
               [f"- {x}" for x in probs]
    return "\n".join(txt)


# The no-terminals registry (user, 2026-10-25): the same tables WITHOUT terminals,
# each reward at its own no-terminals index (§14.5's candidate protocol).
NOTERM_REGISTRY_CELL, NOTERM_DOC_CELL = "5e7a0c01", "5e7a0c02"


def classify_noterm(name, index, complete, n_done, gwin):
    """classify() for the no-terminals registry, whose index is the seed-0
    no-terminals grid winner (GRID_WINNERS).  A sweep at another index is an earlier
    control at the anchor's index, superseded by its re-run: IGNORE, not a problem.
    The oracle's complete index-1 sweep is kept as its conventional (R1)."""
    win = gwin.get(name)
    if win is not None and index == win:
        note = f"idx {index} (no-terminals winner)"
        return ("REGISTER", note) if complete else ("PENDING", f"{note}, {n_done}/10 seeds")
    if is_oracle(name) and index == ORACLE_CONVENTIONAL and complete:
        return "R1", f"idx {index} (conventional; no-terminals grid picked {win})"
    return "IGNORE", f"idx {index}, no-terminals winner {win}"


def build_noterm_registry(found, ntsp, gwin):
    """build_registry() over the no-terminals spec, with the reason for every blank cell."""
    found = [f for f in found if f[2] != "IGNORE"]
    reg, notes, probs, conventional = build_registry(found, ntsp)
    for n in ntsp:
        d, m = dataset_of(n), method_of(n)
        if not reg[d].get(m) and n not in gwin:
            notes[(d, m)] = "no-terminals grid not complete"
    for d in reg:
        for m, _ in COLUMNS:
            if m not in reg[d]:
                reg[d][m], notes[(d, m)] = None, "no no-terminals grid (not in §14.5)"
    return reg, notes, probs, conventional


def registry_cell_noterm(reg, notes, conventional, gwin, ntsp):
    """Source of the notebook's no-terminals registry code cell."""
    index = {}
    for n in ntsp:
        index.setdefault(dataset_of(n), {})[method_of(n)] = gwin.get(n)
    out = ["# GENERATED by `phase2_sweeps.py register --write` (run from the repo root).",
           "# Do not hand-edit: re-run it.  WITHOUT TERMINALS: the anchor's evaluation",
           "# sweep plus drop_terminals, at the reward's own no-terminals index (the seed-0",
           "# grid winner, results/control_grid_winners.json).  Registered only when COMPLETE.",
           "# None = not there yet; the comment says why.",
           "SWEEPS_NOTERM = {"]
    for d in reg:
        out.append(f'    "{d}": {{')
        for m, _ in COLUMNS:
            sid = reg[d].get(m)
            val = f'"{sid}"' if sid else "None"
            out.append(f'        "{m}": {val},  # {notes.get((d, m), "")}')
        out.append("    },")
    out += ["}", "",
            "# The no-terminals index of every cell (None = its grid is not complete).",
            "NOTERM_INDEX = {"]
    for d in reg:
        out.append(f'    "{d}": {{' + ", ".join(f'"{m}": {index.get(d, {}).get(m)!r}'
                                              for m, _ in COLUMNS if m in index.get(d, {})) + "},")
    out += ["}",
            f"# The task reward without terminals at the conventional index {ORACLE_CONVENTIONAL} (r - 1),",
            "# for the comparison at the end of the no-terminals section.",
            "ORACLE_NOTERM_CONVENTIONAL = {"]
    for d in reg:
        sid = conventional.get(d)
        out.append(f'    "{d}": ' + (f'"{sid}"' if sid else "None") + ",")
    out += ["}", "",
            "# The hold (§14.1), as in the registry above (INCLUDE_HELD and HELD are set there).",
            "if not INCLUDE_HELD:",
            "    SWEEPS_NOTERM = {d: {m: s for m, s in row.items() if m not in HELD} for d, row in SWEEPS_NOTERM.items()}"]
    return "\n".join(out)


def registry_doc_noterm(reg, notes, probs, ntsp):
    want = {(dataset_of(n), method_of(n)) for n in ntsp}
    done = sum(1 for d, m in want if reg[d].get(m))
    todo = [f"- `{d}` **{m}**: {notes[(d, m)]}" for d in reg for m, _ in COLUMNS
            if (d, m) in want and not reg[d].get(m)]
    txt = ["## Without terminals: sweep registry", "",
           "`SWEEPS_NOTERM[dataset][method] = sweep_id`. **This cell and the next are",
           "generated** by `phase2_sweeps.py register --write`, by an exact match on",
           "the sweep parameters, exactly like the registry above. A cell is the anchor's",
           "evaluation sweep with `drop_terminals` added and the index moved to the",
           "reward's own **no-terminals index**: the winner of its seed-0 no-terminals",
           "grid (`results/control_grid_winners.json`), frozen, as §14.5's without-terminals",
           "arm uses it (`gp_reward-priors/HANDOFF_HP_SELECTION.md` §14.5). The reward models",
           "are the same as in the tables above. Registered only when all of seeds 1-10",
           "have finished.", "",
           f"**{done} of {len(want)} cells registered.** ENS w/ CVaR has no no-terminals",
           "grid (it is not in §14.5)."]
    if todo:
        txt += ["", "Not yet registered:", ""] + todo
    if probs:
        txt += ["", "**Problems found (nothing was registered for these):**", ""] + \
               [f"- {x}" for x in probs]
    return "\n".join(txt)


ORACLE_DOC = """# Oracle: winning index vs the conventional index

Every learned reward had its `normalize_reward` index selected on seed 0 (stage
4). The oracle was given the same stage 4, over the four transformations that are
distinct for a 0/1 reward (indices 0-3), so the tables above compare like with
like: **they show the oracle at its stage-4 winning index only.**

The convention for the antmaze task reward is index 1 (`r - 1`). Where stage 4
picked a different index, this section compares the two on the same seeds 1-10.
Variants where index 1 won are listed, not plotted: there the winning and the
conventional oracle are the same sweep."""

ORACLE_CODE = """# Oracle: stage-4 winning index vs the conventional index 1 (r - 1).
# Uses SWEEPS / ORACLE_INDEX / ORACLE_CONVENTIONAL from the registry cell and
# fetch_run_scores / summarize / fmt from the cells above.
oracle_cmp, oracle_status = {}, []
for dataset in SWEEPS:
    sel = SWEEPS[dataset].get("task_reward")
    conv = ORACLE_CONVENTIONAL.get(dataset)
    idx = ORACLE_INDEX.get(dataset)
    if idx is None:
        oracle_status.append((dataset, "stage 4 not finished"))
    elif idx == 1:
        oracle_status.append((dataset, "index 1 won: winning = conventional"))
    elif not sel:
        oracle_status.append((dataset, f"index {idx} won; its seeds 1-10 sweep is not complete yet"))
    elif not conv:
        oracle_status.append((dataset, f"index {idx} won; no conventional sweep registered"))
    else:
        p_sel, r_sel, _ = fetch_run_scores(sel, verbose=False)
        p_conv, r_conv, _ = fetch_run_scores(conv, verbose=False)
        oracle_cmp[dataset] = {
            "index": idx,
            "winning": summarize(p_sel), "conventional": summarize(p_conv),
            "winning_robust": summarize(r_sel), "conventional_robust": summarize(r_conv),
        }
        oracle_status.append((dataset, f"index {idx} won: compared below"))

for dataset, status in oracle_status:
    print(f"{dataset:28s} {status}")

if not oracle_cmp:
    print("\\nNothing to compare yet.")
else:
    oracle_table = pd.DataFrame(
        {
            dataset: {
                "winning index": c["index"],
                f"winning (last-{LAST_N})": fmt(c["winning"]),
                f"conventional r - 1 (last-{LAST_N})": fmt(c["conventional"]),
                "difference of means": round(c["winning"]["mean"] - c["conventional"]["mean"], 2),
                f"winning (last-{ROBUST_N})": fmt(c["winning_robust"]),
                f"conventional r - 1 (last-{ROBUST_N})": fmt(c["conventional_robust"]),
            }
            for dataset, c in oracle_cmp.items()
        }
    ).T
    oracle_table.index.name = "Dataset"
    display(oracle_table)

    # Box-and-whisker with the per-seed scores as dots and the mean as an x,
    # in the style of plot_box above.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {"winning": cycle[0], "conventional": cycle[1]}
    names = list(oracle_cmp)
    rng = np.random.default_rng(0)
    width = 0.34
    fig, ax = plt.subplots(figsize=(max(5.0, 2.6 * len(names) + 2.0), 5))
    for i, dataset in enumerate(names):
        for key, off in (("winning", -width / 2), ("conventional", width / 2)):
            vals = np.asarray(oracle_cmp[dataset][key]["values"], dtype=float)
            bp = ax.boxplot(
                [vals], positions=[i + off], widths=width * 0.85, patch_artist=True,
                showfliers=False, showmeans=True,
                meanprops=dict(marker="x", markeredgecolor="black", markersize=9,
                               markeredgewidth=2),
                medianprops=dict(color="black"),
            )
            bp["boxes"][0].set_facecolor(colors[key])
            bp["boxes"][0].set_alpha(0.35)
            bp["boxes"][0].set_edgecolor(colors[key])
            ax.scatter(i + off + rng.uniform(-0.04, 0.04, size=len(vals)), vals,
                       color=colors[key], edgecolor="white", linewidth=0.5, s=28, zorder=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(
        [f"{d}\\n(winning index {oracle_cmp[d]['index']})" for d in names]
    )
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel(f"Score (last-{LAST_N} mean of mean_score × 100)")
    ax.set_title("Oracle (task reward): stage-4 winning index vs conventional r - 1")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        handles=[
            Patch(facecolor=colors["winning"], alpha=0.35, edgecolor=colors["winning"],
                  label="winning index (used in the tables above)"),
            Patch(facecolor=colors["conventional"], alpha=0.35,
                  edgecolor=colors["conventional"], label="conventional index 1 (r - 1)"),
            Line2D([], [], marker="x", color="black", linestyle="none", label="mean"),
        ]
    )
    fig.tight_layout()
    plt.show()"""


def _as_source(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def ensure_cell(nb, cell_id, cell_type, text):
    """Append the cell with this id at the END of the notebook if it does not
    exist yet.  An existing cell is left exactly as it is: these cells are not
    generated data, and the user edits them (2026-10-14: the oracle cell was
    reformatted by hand, and rewriting it on every register would undo that)."""
    for c in nb["cells"]:
        if c.get("id") == cell_id:
            return
    cell = {"cell_type": cell_type, "id": cell_id, "metadata": {}, "source": _as_source(text)}
    if cell_type == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)


def run_done(r):
    """A run counts as complete: finished, and trained to TOTAL_STEPS by its summary _step
    OR its last history step.  wandb rewrote two finished runs' summary _step below their
    last history step (aqszat8y seeds 7 and 8, seen 2026-11-05, handoff §14.90): their
    history -- what every readout scores -- reaches 1,000,000, so summary _step alone
    under-counts them."""
    if r.state != "finished":
        return False
    last = max(r.summary.get("_step") or 0, getattr(r, "lastHistoryStep", None) or 0)
    return last >= TOTAL_STEPS


def cmd_register(sp, winners_path, do_write, notebook=NOTEBOOK):
    import wandb
    api = wandb.Api(timeout=120)
    winners = json.load(open(winners_path)) if os.path.exists(winners_path) else {}
    gpath = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(gpath)) if os.path.exists(gpath) else {}
    ntsp = noterm_spec(sp)
    found, found_nt = [], []

    def completeness(sw):
        runs = list(sw.runs)
        done = sorted(r.config.get("seed") for r in runs if run_done(r))
        return done == EVAL_SEEDS and len(runs) == len(EVAL_SEEDS), len(done)

    for sw in iql_sweeps(api):
        params = sw.config.get("parameters")
        nt = match_entry(params, ntsp)
        if len(nt) == 1 and lineage_of(flat(params), grid_of(nt[0])) == "eval":
            # a no-terminals seeds 1-10 cell (control, re-run or at-winner)
            if sw.config.get("program") != DEFAULT_PROGRAM:    # every control runs iql_eval.py
                found_nt.append((nt[0], sw.id, "REJECT", f"program {sw.config.get('program')!r}"))
                continue
            complete, n_done = completeness(sw)
            found_nt.append((nt[0], sw.id) + classify_noterm(
                nt[0], flat(params)["normalize_reward"], complete, n_done, gwin))
            continue
        hits = match_entry(params, sp)
        if len(hits) != 1:
            # An experiment condition's sweep (§13) differs from the anchor spec in
            # reward_model_root by design.  It is not an anchor cell: skip it
            # without comment.  Anything else that matches nothing is reported.
            if not (is_condition_root(flat(params).get("reward_model_root"))
                    or is_control(flat(params)) or is_pre_fix_seq(flat(params))):
                print(f"  ?? {sw.id}: matches {len(hits)} spec entries -- ignored")
            continue
        name = hits[0]
        if lineage_of(flat(params), grid_of(name)) != "eval":
            continue                                   # a stage-4 grid
        if sw.config.get("program") != program_of(name):
            found.append((name, sw.id, "REJECT", f"program {sw.config.get('program')!r}"))
            continue
        complete, n_done = completeness(sw)
        index = flat(params)["normalize_reward"]
        found.append((name, sw.id) + classify(name, index, complete, n_done, winners))
    reg, notes, probs, conventional = build_registry(found, sp)
    nreg, nnotes, nprobs, nconv = build_noterm_registry(found_nt, ntsp, gwin)
    oracle_index = {dataset_of(n): winners.get(n) for n in sp if is_oracle(n)}
    for d in reg:
        print(f"  {d}")
        for m, _ in COLUMNS:
            print(f"    {m:15s} {str(reg[d].get(m)):10s} {notes.get((d, m), '')}")
        print(f"    {'(oracle r - 1)':15s} {str(conventional.get(d)):10s} "
              f"stage-4 winning index: {oracle_index.get(d)}")
    for x in probs:
        print(f"  !! {x}")
    print("\n  WITHOUT TERMINALS (each at its no-terminals index)")
    for d in nreg:
        print(f"  {d}")
        for m, _ in COLUMNS:
            print(f"    {m:15s} {str(nreg[d].get(m)):10s} {nnotes.get((d, m), '')}")
        print(f"    {'(oracle r - 1)':15s} {str(nconv.get(d)):10s}")
    for x in nprobs:
        print(f"  !! {x}")
    path = os.path.join(ROOT, notebook)
    raw = open(path).read()
    nb = json.loads(raw)
    cells = {c.get("id"): c for c in nb["cells"]}
    for cid in (REGISTRY_CELL, REGISTRY_DOC_CELL, NOTERM_REGISTRY_CELL, NOTERM_DOC_CELL):
        if cid not in cells:
            sys.exit(f"{notebook}: registry cell {cid} not found")
    cells[REGISTRY_CELL]["source"] = _as_source(
        registry_cell(reg, notes, conventional, oracle_index))
    cells[REGISTRY_DOC_CELL]["source"] = _as_source(registry_doc(reg, notes, probs))
    cells[NOTERM_REGISTRY_CELL]["source"] = _as_source(
        registry_cell_noterm(nreg, nnotes, nconv, gwin, ntsp))
    cells[NOTERM_DOC_CELL]["source"] = _as_source(registry_doc_noterm(nreg, nnotes, nprobs, ntsp))
    ensure_cell(nb, ORACLE_DOC_CELL, "markdown", ORACLE_DOC)
    ensure_cell(nb, ORACLE_CODE_CELL, "code", ORACLE_CODE)
    # The notebook is committed with every output cell empty (user rule,
    # 2026-10-14), so the registry writes it that way.
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"], c["execution_count"] = [], None
    new = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    n_reg = sum(1 for d in reg for m in reg[d] if reg[d][m])
    n_nt = sum(1 for n in ntsp if nreg[dataset_of(n)].get(method_of(n)))
    state = "unchanged" if new == raw else "CHANGED"
    if do_write and new != raw:
        open(path, "w").write(new)
        state += " (written)"
    print(f"\n  {n_reg} of {len(reg) * len(COLUMNS)} cells registered, {n_nt} of {len(ntsp)} without "
          f"terminals; {notebook} {state}{'' if do_write else ' (dry run; --write to apply)'}")
    return 1 if probs or nprobs else 0


# ---------------------------------------------------------------------------
# exp: IQL sweep files for the ablation experiments (handoff §11, §13)
# ---------------------------------------------------------------------------
# A condition (r16 ... r128, n01 ... n045, n01o ... n045o) is a different set of
# reward models, trained on altered data.  Its IQL sweep is the ANCHOR's
# evaluation sweep with exactly one thing changed: reward_model_root.  Seeds are
# 1-10 and normalize_reward is the anchor's stage-4 winner, because nothing is
# re-selected under a condition (§11.1).  The oracle has no reward model, so it
# has no condition sweeps: its anchor result is the reference at every level.
MODEL_PARENT = "~/iqlpref/exp/reward_learning"
_MODEL_FAMILY = {"bnn_sweeps": "bnn", "ensemble_sweeps": "mr", "mr_sweeps": "mr", "pt_sweeps": "pt",
                 "nmr_sweeps": "nmr"}


def _conditions():
    sys.path.insert(0, os.path.join(ROOT, "gp_reward-priors", "scripts_bnn"))
    import experiment_conditions
    return experiment_conditions


def is_condition_root(root):
    """True for a reward_model_root that names an experiment condition's models:
    .../antmaze_<variant>_<family>_<cond>_eval (§13.2)."""
    import re
    return bool(re.search(r"/antmaze_(medium_play|medium_diverse|large_play|large_diverse)_"
                          r"(bnn|mr|pt|nmr)_(r\d+|n\d+o?|ties)_eval$", str(root or "")))


def variant_of_name(name):
    base = name.split("/")[-1][len("sweep_antmaze_"):]
    for suffix in ("_cvar", "_mean"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
    return base


def exp_name(name, cond):
    """bnn_sweeps/sweep_x  ->  bnn_sweeps/<cond>/sweep_x"""
    fam, base = name.split("/")
    return f"{fam}/{cond}/{base}"


def exp_spec(sp, cond, E=None):
    """{experiment file name: (anchor name, fixed params)} for one condition.

    Only the files the condition has models for: every learned-reward file for a
    sparsity or PRIMARY-arm condition; MR best-model and PT on medium_play for a
    SENSITIVITY-arm condition (the BNN and the snapshot ensemble are one model
    in both arms and are read from the PRIMARY directories, §11.3)."""
    E = E or _conditions()
    c = E.parse(cond)
    out = {}
    for name, fixed in sp.items():
        if is_oracle(name):
            continue
        sweep_fam = name.split("/")[0]
        fam, v = _MODEL_FAMILY[sweep_fam], variant_of_name(name)
        if c["kind"] == "ties":                       # §14.20: MR, PT, NMR on two variants
            if sweep_fam not in ("mr_sweeps", "pt_sweeps", "nmr_sweeps") or v not in E.TIES_VARIANTS:
                continue
        if c["arm"] == "oracle":
            # the sensitivity arm's families (MR, PT, NMR since 14.18), medium_play only
            if sweep_fam not in ("mr_sweeps", "pt_sweeps", "nmr_sweeps") or v not in E.ORACLE_VARIANTS:
                continue
        f = dict(fixed)
        f["reward_model_root"] = f"{MODEL_PARENT}/{E.model_base(v, fam, cond)}"
        out[exp_name(name, cond)] = (name, f)
    return out


def render_exp(name, anchor, fixed, cond, index):
    head = [
        "# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
        f"# (gp_reward-priors HANDOFF §13).  Lineage: EXPERIMENT {cond}, seeds 1-10, "
        f"normalize_reward {index}.",
        f"# The anchor sweep {anchor} with ONE change: reward_model_root.  The index is",
        "# the anchor's stage-4 winner; nothing is re-selected under a condition (§11.1).",
    ]
    params = lineage_params(fixed, "eval", index, grid_of(anchor))
    doc = {"project": IQL_PROJECT, "program": program_of(anchor),
           "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


def _held(anchor):
    """True if the anchor's method is covered by the BNN/CVaR hold (HANDOFF §14.1)."""
    sys.path.insert(0, os.path.join(ROOT, "results"))
    import hold
    return not hold.shown(method_of(anchor))


# The candidate protocol's ladders (§14.5; the form is fixed by §14.46 and by
# exp_readout.collect_exp(..., protocol="candidate")): each experiment file plus
# drop_terminals, at the anchor's frozen no-terminals grid winner.  The same reward
# models as the standard ladder, so the protocol is the only difference.
def exp_noterm_spec(sp, cond, gwin, E=None):
    """{file name: (anchor, fixed, index or None)} for one condition, uncovered
    families only.  index is None where the anchor has no no-terminals winner."""
    out = {}
    for name, (anchor, fixed) in exp_spec(sp, cond, E).items():
        if _held(anchor):
            continue
        fam, base = name.rsplit("/", 1)
        out[f"{fam}/noterm_{base}"] = (anchor, dict(fixed, drop_terminals=True), gwin.get(anchor))
    return out


def render_exp_noterm(name, anchor, fixed, cond, index):
    head = [
        "# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
        f"# (gp_reward-priors HANDOFF §14.5, §14.46).  Lineage: EXPERIMENT {cond}, CANDIDATE "
        f"protocol (no terminals), seeds 1-10, normalize_reward {index}.",
        f"# The experiment sweep {name.replace('/noterm_', '/')} plus drop_terminals, at the",
        f"# anchor's frozen no-terminals grid winner ({GRID_WINNERS}); nothing is re-selected.",
    ]
    params = lineage_params(fixed, "eval", index, grid_of(anchor))
    doc = {"project": IQL_PROJECT, "program": program_of(anchor),
           "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


def cmd_exp_noterm(sp, conds, do_write):
    path = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(path)) if os.path.exists(path) else {}
    E = _conditions()
    n = bad = 0
    for cond in conds:
        for name, (anchor, fixed, idx) in exp_noterm_spec(sp, cond, gwin, E).items():
            if idx is None:
                print(f"  {name:66s} NO NO-TERMINALS WINNER for {anchor} -- not written")
                bad += 1
                continue
            text = render_exp_noterm(name, anchor, fixed, cond, idx)
            # The invariant: the anchor's evaluation file plus drop_terminals at the
            # no-terminals index, except for reward_model_root; and the standard
            # experiment file except for drop_terminals and (perhaps) the index.
            got = flat(yaml.safe_load(text)["parameters"])
            want = flat(lineage_params(dict(sp[anchor], drop_terminals=True), "eval", idx, grid_of(anchor)))
            diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
            assert diff == {"reward_model_root"}, (name, diff)
            std = flat(lineage_params(exp_spec(sp, cond, E)[name.replace("/noterm_", "/")][1], "eval",
                                      idx, grid_of(anchor)))
            diff = {k for k in set(got) | set(std) if got.get(k) != std.get(k)}
            assert diff == {"drop_terminals"} and got["drop_terminals"] is True, (name, diff)
            assert yaml.safe_load(text)["program"] == program_of(anchor)
            fpath = os.path.join(ROOT, name + ".yaml")
            old = open(fpath).read() if os.path.exists(fpath) else ""
            change = "unchanged" if old == text else ("CHANGED" if old else "new")
            if do_write and old != text:
                os.makedirs(os.path.dirname(fpath), exist_ok=True)
                open(fpath, "w").write(text)
            n += 1
            print(f"  {name:66s} idx {idx}  {change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} candidate-protocol file(s) {'written' if do_write else 'checked (dry run; --write to apply)'}"
          + (f"; {bad} skipped" if bad else "") + "; families under the hold (§14.1) are not written")
    return 1 if bad else 0


def cmd_exp(sp, conds, winners, do_write):
    E = _conditions()
    n = bad = held = 0
    for cond in conds:
        files = exp_spec(sp, cond, E)
        for name, (anchor, fixed) in files.items():
            if _held(anchor):                         # §14.1: covered files are left as they are
                held += 1
                continue
            if anchor not in winners:
                print(f"  {name:58s} NO ANCHOR WINNER for {anchor} -- not written")
                bad += 1
                continue
            idx = winners[anchor]
            text = render_exp(name, anchor, fixed, cond, idx)
            # The invariant: identical to the anchor's evaluation file except for
            # reward_model_root.  Checked on the rendered text, not assumed.
            got = flat(yaml.safe_load(text)["parameters"])
            want = flat(lineage_params(sp[anchor], "eval", idx, grid_of(anchor)))
            diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
            assert diff == {"reward_model_root"}, (name, diff)
            assert yaml.safe_load(text)["program"] == program_of(anchor)
            path = os.path.join(ROOT, name + ".yaml")
            old = open(path).read() if os.path.exists(path) else ""
            change = "unchanged" if old == text else ("CHANGED" if old else "new")
            if do_write and old != text:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").write(text)
            n += 1
            print(f"  {name:58s} idx {idx}  {change}"
                  f"{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} file(s) {'written' if do_write else 'checked (dry run; --write to apply)'}"
          + (f"; {bad} skipped" if bad else "")
          + (f"; {held} under the hold (§14.1) left as they are" if held else ""))
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# control: the IQL controls (handoff §13.13-§13.14), at the anchor, seeds 1-10
# ---------------------------------------------------------------------------
# antmaze's terminals are exactly the goal arrivals (§13.13.1), so every IQL run
# is told where the goal is whatever its reward says.  Two controls, decided by
# the user on 2026-10-16:
#   noterm     the anchor's evaluation sweep with ONE added key, drop_terminals:
#              the learned reward is the only goal signal.  MR best-model and
#              BNN CVaR, each at its own stage-4 index.
#   heuristic  no reward model: the torso path length per step, gauged like a
#              learned reward, with the terminals, at index 3 FIXED in advance.
CONTROL_DIR = "ctrl_sweeps"
CONTROL_NOTERM = ("mr_sweeps/sweep_antmaze_{v}", "bnn_sweeps/sweep_antmaze_{v}_cvar",
                  "tr_sweeps/sweep_antmaze_{v}",   # task reward: added 2026-10-17 (§13.14.3)
                  "bnn_sweeps/sweep_antmaze_{v}_mean")   # BNN mean: added 2026-10-17 (§13.14.5)
# The no-terminals stage-4 grids (§13.14.5): the anchor's STAGE-4 file plus
# drop_terminals, seed 0, every index of the anchor's grid (0-7; 0-3 for the task
# reward).  Kept in a separate spec: their fixed params equal the seeds 1-10
# controls', so one dict would make every match ambiguous.
# PT and the ensemble's mean added 2026-10-21 (§14.2 item 5: the candidate protocol
# re-selects every family's index without terminals).  Grids only: their seeds 1-10
# cells run at the grid winner, not at the anchor's index.
CONTROL_GRID = CONTROL_NOTERM + ("pt_sweeps/sweep_antmaze_{v}", "ensemble_sweeps/sweep_antmaze_{v}_mean",
                                 "nmr_sweeps/sweep_antmaze_{v}")      # NMR: §14.17
HEURISTIC_INDEX = 3


def noterm_spec(sp):
    """{anchor name: the anchor's fixed params plus drop_terminals} for every anchor with
    a no-terminals grid.  Read at the no-terminals grid winner (GRID_WINNERS), this is
    each reward's no-terminals cell at its own frozen index: the candidate protocol's
    full-data cell (§14.5).  The original controls, the re-runs and the at-winner cells
    all have these fixed params; only the index tells them apart.  Keyed by the
    ANCHOR's name, so method_of / dataset_of / is_oracle apply unchanged."""
    return {pat.format(v=v): dict(sp[pat.format(v=v)], drop_terminals=True)
            for v in VARIANTS for pat in CONTROL_GRID}


# Trivial rewards (§14.2 item 2): zero and the task reward's mean, at index 0, not
# gauged, with and without terminals; seeds 1-10.
TRIVIAL_MODES = ("zero", "mean")
TRIVIAL_INDEX = 0


def is_pre_fix_seq(params_flat):
    """A PT sweep from before the labeller fix (§14.10): superseded, never read."""
    return (params_flat.get("query_length") or 1) > 1 and "seq_labeller" not in params_flat


def is_control(params_flat):
    return ("drop_terminals" in params_flat or "heuristic_reward" in params_flat
            or "log_final_positions" in params_flat or "trivial_reward" in params_flat
            or "gauge_reward" in params_flat                  # the leveling ablation (§14.40)
            or "return_range_split" in params_flat            # the leak control, replication, normalization test
            or "reward_model_seed_offset" in params_flat)     # (§14.82, §14.83, §14.104): not anchor cells


def control_spec(sp):
    """{control file name: (anchor name or None, fixed params, index or None)}."""
    out = {}
    for v in VARIANTS:
        for pat in CONTROL_NOTERM:
            anchor = pat.format(v=v)
            fam = _control_fam(anchor)
            out[f"{CONTROL_DIR}/noterm_antmaze_{v}_{fam}"] = (
                anchor, dict(sp[anchor], drop_terminals=True), None)
        base = {"config_path": sp[f"tr_sweeps/sweep_antmaze_{v}"]["config_path"],
                "heuristic_reward": "path_length"}
        out[f"{CONTROL_DIR}/heuristic_antmaze_{v}"] = (None, base, HEURISTIC_INDEX)
    return out


def _control_fam(anchor):
    if anchor.startswith("bnn_"):
        return "bnn_cvar" if anchor.endswith("_cvar") else "bnn_mean"
    if anchor.startswith("ensemble_"):
        return "ens_cvar" if anchor.endswith("_cvar") else "ens_mean"
    if anchor.startswith("nmr_"):
        return "nmr"
    return {"mr": "mr", "tr": "task", "pt": "pt"}[anchor[:2]]


def control_grid_spec(sp):
    """{grid file name: (anchor name, fixed params)} -- seed-0, all indices, no terminals.
    The motion reward's grid (§14.7 decision 2, author 2026-10-21) has the heuristic
    CONTROL as its anchor: that control's params plus drop_terminals."""
    out = {}
    hs = control_spec(sp)
    for v in VARIANTS:
        for pat in CONTROL_GRID:
            anchor = pat.format(v=v)
            out[f"{CONTROL_DIR}/s4noterm_antmaze_{v}_{_control_fam(anchor)}"] = (
                anchor, dict(sp[anchor], drop_terminals=True))
        h = f"{CONTROL_DIR}/heuristic_antmaze_{v}"
        out[f"{CONTROL_DIR}/s4noterm_antmaze_{v}_heuristic"] = (h, dict(hs[h][1], drop_terminals=True))
    return out


def is_heuristic_anchor(anchor):
    return anchor.startswith(f"{CONTROL_DIR}/heuristic_antmaze_")


def render_control_grid(name, anchor, fixed):
    head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
            "# (gp_reward-priors HANDOFF §13.14.5).  Lineage: CONTROL stage4-noterm, seed 0, "
            f"normalize_reward {list(grid_of(anchor))}.",
            (f"# The motion-reward control {anchor} as a seed-0 grid with ONE added key: drop_terminals"
             " (§14.7)." if is_heuristic_anchor(anchor) else
             f"# The anchor's STAGE-4 grid for {anchor} with ONE added key: drop_terminals.")]
    params = lineage_params(fixed, "stage4", grid=grid_of(anchor))
    doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM,
           "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


def render_control(name, anchor, fixed, index):
    kind = "noterm" if anchor else "heuristic"
    head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
            f"# (gp_reward-priors HANDOFF §13.14).  Lineage: CONTROL {kind}, seeds 1-10, "
            f"normalize_reward {index}."]
    if anchor:
        head.append(f"# The anchor sweep {anchor} with ONE added key: drop_terminals.  The index")
        head.append("# is the anchor's stage-4 winner; nothing is re-selected for a control.")
    else:
        head.append("# No reward model: the per-step torso path length, gauged max0, with the")
        head.append(f"# dataset's terminals, at normalize_reward {index} fixed in advance (user).")
    params = lineage_params(fixed, "eval", index)
    doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM,
           "method": "grid", "parameters": params}
    return "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)


GRID_WINNERS = os.path.join("results", "control_grid_winners.json")


def control_rerun_spec(sp, winners, gwin):
    """{re-run file name: (anchor, fixed, grid winner)} for every no-terminals control
    whose seed-0 grid picked a different index from the one its seeds 1-10 ran at
    (§13.14.5: re-run at the winner)."""
    out = {}
    for v in VARIANTS:
        for pat in CONTROL_NOTERM:
            anchor = pat.format(v=v)
            if anchor in gwin and anchor in winners and gwin[anchor] != winners[anchor]:
                out[f"{CONTROL_DIR}/rerun_noterm_antmaze_{v}_{_control_fam(anchor)}"] = (
                    anchor, dict(sp[anchor], drop_terminals=True), gwin[anchor])
    return out


def control_atwin_spec(sp, gwin):
    """{file name: (anchor, fixed, grid winner, variant, family)} for every COMPLETE
    no-terminals grid of a family that has no anchor-index no-terminals cell -- PT,
    the ensemble's mean (§14.2 item 5) and the motion reward (§14.7 decision 2).
    Their seeds 1-10 cell runs straight at the grid winner."""
    out = {}
    for name, (anchor, fixed) in control_grid_spec(sp).items():
        heur = is_heuristic_anchor(anchor)
        if anchor not in gwin or not (heur or anchor.startswith(("pt_sweeps/", "ensemble_sweeps/", "nmr_sweeps/"))):
            continue
        fam = "heuristic" if heur else _control_fam(anchor)
        v = name[len(f"{CONTROL_DIR}/s4noterm_antmaze_"):-len(f"_{fam}")]
        out[f"{CONTROL_DIR}/atwin_noterm_antmaze_{v}_{fam}"] = (anchor, fixed, gwin[anchor], v, fam)
    return out


def control_ties_spec(sp, gwin):
    """{file name: (anchor, fixed, index, variant, family)}: the ties arm's IQL under the
    CANDIDATE protocol only (author, 2026-10-22; handoff §14.30).  Each ties-kept model
    (exp_spec "ties") without terminals, seeds 1-10, at its FAMILY's no-terminals grid
    winner -- frozen from the seed-0 tie-free grid, as §14.5 freezes every candidate
    index.  Written once that grid is complete."""
    out = {}
    for name, (anchor, fixed) in exp_spec(sp, "ties", _conditions()).items():
        if anchor not in gwin:
            continue
        fam, v = _control_fam(anchor), variant_of_name(anchor)
        out[f"{CONTROL_DIR}/ties_noterm_antmaze_{v}_{fam}"] = (anchor, dict(fixed, drop_terminals=True),
                                                              gwin[anchor], v, fam)
    return out


# The leveling ablation (§14.40, author 2026-10-24): medium_diverse only.  "No
# leveling" is gauge_reward none; every cell keeps its pair's fixed index.
LEVEL_VARIANT = "medium_diverse"
LEVEL_FAMILIES = {"mr": "mr_sweeps/sweep_antmaze_{v}", "pt": "pt_sweeps/sweep_antmaze_{v}",
                  "nmr": "nmr_sweeps/sweep_antmaze_{v}", "ens_mean": "ensemble_sweeps/sweep_antmaze_{v}_mean"}
LEVEL_R_INDEX = 7                                    # the PT pipeline's antmaze normalization (§13.13.2)


def ties_root(root):
    """The ties-kept models' root; the ensemble reads the MR ties runs' snapshots."""
    assert root.endswith("_eval"), root
    return root[: -len("_eval")] + "_ties_eval"


def leveling_spec(sp, winners, gwin):
    """{file name: (anchor, fixed, index, variant, family)} for the NEW cells of §14.40:
    A2 (terminals, no leveling, stage-4 index), R (terminals, no leveling, index 7),
    A4 (no terminals, no leveling, no-terminals index), B4 (no terminals, ties kept, no
    leveling, no-terminals index), and B3 for the ensemble mean (no terminals, ties kept,
    leveled), which the ties ablation did not include.  A file is listed only once its
    index is known."""
    v, out = LEVEL_VARIANT, {}
    for fam, pat in LEVEL_FAMILIES.items():
        anchor = pat.format(v=v)
        base = sp[anchor]
        name = lambda cell: f"{CONTROL_DIR}/lev_{cell}_antmaze_{v}_{fam}"
        if anchor in winners:
            out[name("A2")] = (anchor, dict(base, gauge_reward="none"), winners[anchor], v, fam)
            out[name("R")] = (anchor, dict(base, gauge_reward="none"), LEVEL_R_INDEX, v, fam)
        if anchor in gwin:
            nt = dict(base, drop_terminals=True)
            tie = dict(nt, reward_model_root=ties_root(base["reward_model_root"]))
            out[name("A4")] = (anchor, dict(nt, gauge_reward="none"), gwin[anchor], v, fam)
            out[name("B4")] = (anchor, dict(tie, gauge_reward="none"), gwin[anchor], v, fam)
            if fam == "ens_mean":
                out[name("B3")] = (anchor, tie, gwin[anchor], v, fam)
    return out


def cmd_control_leveling(sp, winners, do_write):
    path = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(path)) if os.path.exists(path) else {}
    n = 0
    for name, (anchor, fixed, index, v, fam) in leveling_spec(sp, winners, gwin).items():
        cell = name.split("/lev_")[1].split("_")[0]
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.40).  Lineage: CONTROL leveling-{cell}, seeds 1-10, "
                f"normalize_reward {index}.",
                f"# The leveling ablation, cell {cell}, {fam.upper()} on {v}."]
        params = lineage_params(fixed, "eval", index, grid_of(anchor))
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid", "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        # the source cell each new cell must equal, but for the keys its row in §14.40 changes
        if cell in ("A2", "R"):
            src, idx, allowed = sp[anchor], winners[anchor], {"gauge_reward"} | ({"normalize_reward"} if cell == "R" else set())
        else:
            src, idx = dict(sp[anchor], drop_terminals=True), gwin[anchor]
            allowed = {"gauge_reward"} if cell == "A4" else (
                {"gauge_reward", "reward_model_root"} if cell == "B4" else {"reward_model_root"})
        want = flat(lineage_params(src, "eval", idx, grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        assert diff == allowed, (name, diff, allowed)
        assert (got.get("gauge_reward") == "none") == (cell != "B3")
        if "reward_model_root" in diff:
            assert got["reward_model_root"].endswith("_ties_eval")
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        p = os.path.join(ROOT, name + ".yaml")
        old = open(p).read() if os.path.exists(p) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            open(p, "w").write(text)
        n += 1
        print(f"  {name:52s} idx {index}  {change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} leveling file(s){'' if do_write else ' -- dry run; --write to apply'}")
    return 0


def cmd_control_ties(sp, do_write):
    path = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(path)) if os.path.exists(path) else {}
    n = 0
    for name, (anchor, fixed, index, v, fam) in control_ties_spec(sp, gwin).items():
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.30).  Lineage: CONTROL ties-noterm, seeds 1-10, "
                f"normalize_reward {index}.",
                f"# The ties-kept {fam.upper()} models on {v}, WITHOUT terminals, at the family's frozen",
                f"# no-terminals index {index} (the seed-0 grid of the tie-free models)."]
        params = lineage_params(fixed, "eval", index, grid_of(anchor))
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid", "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        want = flat(lineage_params(dict(sp[anchor], drop_terminals=True), "eval", index, grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        # the tie-free arm's no-terminals cell at the same index, with only the models changed
        assert diff == {"reward_model_root"} and got["reward_model_root"].endswith(f"_{fam}_ties_eval"), (name, diff)
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        p = os.path.join(ROOT, name + ".yaml")
        old = open(p).read() if os.path.exists(p) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            open(p, "w").write(text)
        n += 1
        print(f"  {name:52s} idx {index}  {change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} ties-noterm file(s){'' if do_write else ' -- dry run; --write to apply'}")
    return 0


def cmd_control_atwin(sp, do_write):
    path = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(path)) if os.path.exists(path) else {}
    n = 0
    for name, (anchor, fixed, index, v, fam) in control_atwin_spec(sp, gwin).items():
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.16).  Lineage: CONTROL noterm-atwin, seeds 1-10, "
                f"normalize_reward {index}.",
                f"# The no-terminals grid for {anchor} (ctrl_sweeps/s4noterm_antmaze_{v}_{fam})",
                f"# as seeds 1-10 at its winner {index}: this family has no anchor-index",
                "# no-terminals cell, so this is its first."]
        params = lineage_params(fixed, "eval", index, grid_of(anchor))
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid", "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        want = flat(lineage_params(fixed, "stage4", grid=grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        # the grid file exactly, with only the lineage (seeds 1-10, the winning index) changed
        assert diff == {"seed", "normalize_reward"} and got["seed"] == EVAL_SEEDS, (name, diff)
        assert got["normalize_reward"] == index and got["drop_terminals"] is True
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        p = os.path.join(ROOT, name + ".yaml")
        old = open(p).read() if os.path.exists(p) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            open(p, "w").write(text)
        n += 1
        print(f"  {name:52s} idx {index}  {change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} at-winner file(s){'' if do_write else ' -- dry run; --write to apply'}")
    return 0


def cmd_control_rerun(sp, winners, do_write):
    path = os.path.join(ROOT, GRID_WINNERS)
    gwin = json.load(open(path)) if os.path.exists(path) else {}
    n = 0
    for name, (anchor, fixed, index) in control_rerun_spec(sp, winners, gwin).items():
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §13.14.7).  Lineage: CONTROL noterm-rerun, seeds 1-10, "
                f"normalize_reward {index}.",
                f"# The no-terminals control for {anchor} at its no-terminals grid winner {index}",
                f"# (the seeds 1-10 control ran at the anchor's {winners[anchor]})."]
        params = lineage_params(fixed, "eval", index, grid_of(anchor))
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid", "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        want = flat(lineage_params(sp[anchor], "eval", winners[anchor], grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        # the anchor evaluation file plus drop_terminals, with the index moved, nothing else
        assert diff == {"drop_terminals", "normalize_reward"} and got["normalize_reward"] == index, (name, diff)
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        p = os.path.join(ROOT, name + ".yaml")
        old = open(p).read() if os.path.exists(p) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            open(p, "w").write(text)
        n += 1
        print(f"  {name:52s} idx {winners[anchor]} -> {index}  {change}"
              f"{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} re-run file(s) from {GRID_WINNERS} ({len(gwin)} grid winner(s) recorded)"
          f"{'' if do_write else ' -- dry run; --write to apply'}")
    return 0


# Final-position diagnostics (§13.14.14): the no-terminals controls of these
# anchors, exactly, plus log_final_positions, to see where failed episodes end.
CONTROL_POSLOG = ("mr_sweeps/sweep_antmaze_medium_play", "bnn_sweeps/sweep_antmaze_medium_play_cvar")


def cmd_control_poslog(sp, winners, do_write):
    for anchor in CONTROL_POSLOG:
        v = variant_of_name(anchor)
        name = f"{CONTROL_DIR}/poslog_noterm_antmaze_{v}_{_control_fam(anchor)}"
        idx = winners[anchor]
        fixed = dict(sp[anchor], drop_terminals=True, log_final_positions=True)
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §13.14.14).  Lineage: CONTROL noterm-poslog, seeds 1-10, "
                f"normalize_reward {idx}.",
                f"# The no-terminals control for {anchor} with ONE added key, log_final_positions:",
                "# the same cell again, logging where every evaluation episode ends."]
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid",
               "parameters": lineage_params(fixed, "eval", idx, grid_of(anchor))}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        want = flat(lineage_params(dict(sp[anchor], drop_terminals=True), "eval", idx, grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        assert diff == {"log_final_positions"}, (name, diff)
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        if do_write and old != text:
            open(path, "w").write(text)
        print(f"  {name:52s} idx {idx}  {'unchanged' if old == text else ('CHANGED' if old else 'new')}"
              f"{' (written)' if do_write and old != text else ''}")
    return 0


# §14.78: the RESCALING COMPANION ARMS (author, 2026-11-01; descriptive, post hoc for MR, decided
# before PT's, NMR's and the ensemble mean's ladders were read).  Every candidate cell whose frozen
# no-terminals index does NOT rescale (0: raw; 1: r - 1) is re-run, full data and r16-r128, at
# the family's best RESCALING index (2-7) in the same seed-0 no-terminals grid that froze the
# original (control_readout section E).  Same reward models, same everything else, only the
# index differs; so whether a decline is lost information or the raw spread under an unscaled
# index.  Not part of §14.5's test, and no collector counts these sweeps (each checks the index).
RESCALE_ARM = {                       # anchor: companion index  (seed-0 grid, indices 2-7)
    "mr_sweeps/sweep_antmaze_medium_play": 2,               # .674 .593 .000 .008 .266 .269
    "pt_sweeps/sweep_antmaze_medium_play": 3,               # .001 .357 .005 .004 .350 .321
    "nmr_sweeps/sweep_antmaze_medium_play": 3,              # .595 .662 .000 .000 .326 .328
    "ensemble_sweeps/sweep_antmaze_medium_play_mean": 2,    # .499 .451 .001 .001 .325 .277
    "nmr_sweeps/sweep_antmaze_medium_diverse": 2,           # .385 .218 .002 .005 .320 .275
}


def rescale_arm_spec(sp, gwin, E=None):
    """{file name: (anchor, fixed, companion index, cond)}: full data (cond None), the sparsity
    ladder, and (author, 2026-11-01, before any noise-ladder IQL cell ran) the noise ladder's
    primary and sensitivity arms (the sensitivity arm exists for MR, PT and NMR on medium_play)."""
    E = E or _conditions()
    out = {}
    for anchor, k in RESCALE_ARM.items():
        assert gwin.get(anchor) in (0, 1) and 2 <= k <= 7 and not _held(anchor), anchor
        fam, v = _control_fam(anchor), variant_of_name(anchor)
        out[f"{CONTROL_DIR}/rescale_noterm_antmaze_{v}_{fam}"] = (anchor, dict(sp[anchor], drop_terminals=True), k, None)
        for cond in E.SPARSITY + E.NOISE_PRIMARY + E.NOISE_ORACLE:
            for name, (a, fixed, _) in exp_noterm_spec(sp, cond, gwin, E).items():
                if a == anchor:
                    out[name.replace("/noterm_", "/rescale_noterm_")] = (anchor, fixed, k, cond)
    return out


def cmd_control_rescale(sp, do_write):
    gwin = json.load(open(os.path.join(ROOT, GRID_WINNERS)))
    E = _conditions()
    n = 0
    for name, (anchor, fixed, k, cond) in rescale_arm_spec(sp, gwin, E).items():
        lineage = f"EXPERIMENT {cond}, RESCALE companion" if cond else "CONTROL rescale"
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.78).  Lineage: {lineage} (no terminals), seeds 1-10, "
                f"normalize_reward {k}.",
                f"# The candidate-protocol cell of {anchor}{' at ' + cond if cond else ', full data'} with ONE "
                f"change: the index {gwin[anchor]} -> {k},",
                "# the family's best RESCALING index in its seed-0 no-terminals grid.  Descriptive; not §14.5's test."]
        doc = {"project": IQL_PROJECT, "program": program_of(anchor), "method": "grid",
               "parameters": lineage_params(fixed, "eval", k, grid_of(anchor))}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        frozen = flat(lineage_params(fixed, "eval", gwin[anchor], grid_of(anchor)))
        diff = {x for x in set(got) | set(frozen) if got.get(x) != frozen.get(x)}
        assert diff == {"normalize_reward"} and got["drop_terminals"] is True, (name, diff)
        assert got["normalize_reward"] == k and got["seed"] == EVAL_SEEDS
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        if do_write and old != text:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(text)
        n += 1
        print(f"  {name:66s} idx {gwin[anchor]} -> {k}  {'unchanged' if old == text else ('CHANGED' if old else 'new')}"
              f"{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} rescaling-companion file(s) {'written' if do_write else 'checked (dry run; --write to apply)'}")
    return 0


# §14.75 check 3: where episodes end on a PLATEAU maze, under MR at full data, MR at r16 and
# the motion reward, all without terminals at their own frozen index.  Each file is an
# existing sweep file with ONE added key, log_final_positions; the medium layout is the one
# final_positions.py has checked against the live maze.
POSLOG_MECH = ("ctrl_sweeps/rerun_noterm_antmaze_medium_diverse_mr",
               "ctrl_sweeps/atwin_noterm_antmaze_medium_diverse_heuristic",
               "mr_sweeps/r16/noterm_sweep_antmaze_medium_diverse")


def poslog_mech_name(src):
    return f"{CONTROL_DIR}/poslog_{src.split('/')[-1]}" + ("_r16" if "/r16/" in src else "")


def cmd_control_poslog_mech(do_write):
    for src in POSLOG_MECH:
        doc = yaml.safe_load(open(os.path.join(ROOT, src + ".yaml")))
        params = dict(doc["parameters"])
        params["log_final_positions"] = {"value": True}
        idx = flat(params)["normalize_reward"]
        name = poslog_mech_name(src)
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.75, check 3).  Lineage: CONTROL noterm-poslog, seeds 1-10, "
                f"normalize_reward {idx}.",
                f"# {src} with ONE added key, log_final_positions: the same cell again,",
                "# logging where every evaluation episode ends."]
        out = {"project": doc["project"], "program": doc["program"], "method": doc["method"], "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(out, sort_keys=False)
        got, want = flat(yaml.safe_load(text)["parameters"]), flat(doc["parameters"])
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        assert diff == {"log_final_positions"} and got["drop_terminals"] is True, (name, diff)
        assert yaml.safe_load(text)["program"] == doc["program"] and got["seed"] == EVAL_SEEDS
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        if do_write and old != text:
            open(path, "w").write(text)
        print(f"  {name:60s} idx {idx}  {'unchanged' if old == text else ('CHANGED' if old else 'new')}"
              f"{' (written)' if do_write and old != text else ''}")
    return 0


# §14.82: the index-6/7 leak test.  Two no-terminals cells on large_diverse (where every
# learned and motion reward scored ~0 at indices 0-5 and ~0.1-0.15 only at 6-7), each an
# existing file with ONE added key, return_range_split "length": the same normalization, but
# with trajectory lengths cut every 1000 steps instead of at the terminals (goal arrivals).
LEAKFREE = ("ctrl_sweeps/atwin_noterm_antmaze_large_diverse_heuristic",     # motion, index 7
            "ctrl_sweeps/rerun_noterm_antmaze_large_diverse_mr")            # MR, index 6


def cmd_control_leakfree(do_write):
    for src in LEAKFREE:
        doc = yaml.safe_load(open(os.path.join(ROOT, src + ".yaml")))
        params = dict(doc["parameters"])
        params["return_range_split"] = {"value": "length"}
        idx = flat(params)["normalize_reward"]
        assert idx in (6, 7), src
        name = f"{CONTROL_DIR}/leakfree_{src.split('/')[-1]}"
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.82).  Lineage: CONTROL leakfree, seeds 1-10, normalize_reward {idx}.",
                f"# {src} with ONE added key, return_range_split \"length\": index {idx}'s trajectory lengths",
                "# cut every 1000 steps instead of at the terminals (goal arrivals).  Tests the index-6/7 leak."]
        out = {"project": doc["project"], "program": doc["program"], "method": doc["method"], "parameters": params}
        text = "\n".join(head) + "\n" + yaml.safe_dump(out, sort_keys=False)
        got, want = flat(yaml.safe_load(text)["parameters"]), flat(doc["parameters"])
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        assert diff == {"return_range_split"} and got["drop_terminals"] is True and got["seed"] == EVAL_SEEDS, (name, diff)
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        if do_write and old != text:
            open(path, "w").write(text)
        print(f"  {name:62s} idx {idx}  {'unchanged' if old == text else ('CHANGED' if old else 'new')}"
              f"{' (written)' if do_write and old != text else ''}")
    return 0


def leakfree_spec():
    """{file name: (anchor, fixed, index, variant, family)} for the leak control's cells
    (§14.82), read off their generated files so the readout matches what was launched.
    `fixed` keeps return_range_split "length", which is what keeps them apart from the
    cells they copy (match_entry is exact)."""
    out = {}
    for src in LEAKFREE:
        name = f"{CONTROL_DIR}/leakfree_{src.split('/')[-1]}"
        path = os.path.join(ROOT, name + ".yaml")
        if not os.path.exists(path):
            continue
        f = flat(yaml.safe_load(open(path))["parameters"])
        fam = src.rsplit("_", 1)[1]                              # heuristic | mr
        v = src.split("antmaze_")[1][:-len(fam) - 1]
        anchor = None if fam == "heuristic" else f"{fam}_sweeps/sweep_antmaze_{v}"
        out[name] = (anchor, {k: x for k, x in f.items() if k not in LINEAGE_KEYS}, f["normalize_reward"], v, fam)
    return out


def trivial_spec(sp):
    """{file name: fixed params}: every variant x mode x (with, without terminals)."""
    out = {}
    for v in VARIANTS:
        for mode in TRIVIAL_MODES:
            base = {"config_path": sp[f"tr_sweeps/sweep_antmaze_{v}"]["config_path"],
                    "trivial_reward": mode}
            out[f"{CONTROL_DIR}/trivial_{mode}_antmaze_{v}"] = base
            out[f"{CONTROL_DIR}/trivial_{mode}_noterm_antmaze_{v}"] = dict(base, drop_terminals=True)
    return out


def cmd_control_trivial(sp, do_write):
    n = 0
    for name, fixed in trivial_spec(sp).items():
        mode, noterm = fixed["trivial_reward"], fixed.get("drop_terminals", False)
        head = ["# GENERATED by phase2_sweeps.py -- do not hand-edit; regenerate instead",
                f"# (gp_reward-priors HANDOFF §14.2 item 2).  Lineage: CONTROL trivial, seeds 1-10, "
                f"normalize_reward {TRIVIAL_INDEX}.",
                f"# No reward model: trivial_reward {mode!r} ("
                + ("0 on every transition" if mode == "zero" else
                   "the task reward's dataset mean on every transition") + "), not gauged,",
                f"# {'WITHOUT' if noterm else 'with'} the dataset's terminals, at index "
                f"{TRIVIAL_INDEX} fixed in advance (§14.2)."]
        doc = {"project": IQL_PROJECT, "program": DEFAULT_PROGRAM, "method": "grid",
               "parameters": lineage_params(fixed, "eval", TRIVIAL_INDEX)}
        text = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False)
        got = flat(yaml.safe_load(text)["parameters"])
        want = {"config_path", "trivial_reward", "seed", "normalize_reward"} | ({"drop_terminals"} if noterm else set())
        assert set(got) == want, (name, set(got) ^ want)
        assert got["seed"] == EVAL_SEEDS and got["normalize_reward"] == TRIVIAL_INDEX
        assert got["trivial_reward"] == mode and got.get("drop_terminals", False) == noterm
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)      # never an anchor cell
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            open(path, "w").write(text)
        n += 1
        print(f"  {name:52s} {change}{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} trivial-reward file(s){'' if do_write else ' -- dry run; --write to apply'}")
    return 0


def cmd_control(sp, winners, do_write):
    n = bad = 0
    for name, (anchor, fixed, index) in control_spec(sp).items():
        if anchor is not None:
            if anchor not in winners:
                print(f"  {name:48s} NO ANCHOR WINNER for {anchor} -- not written")
                bad += 1
                continue
            index = winners[anchor]
        text = render_control(name, anchor, fixed, index)
        got = flat(yaml.safe_load(text)["parameters"])
        if anchor is not None:
            # The invariant: the anchor's evaluation file plus drop_terminals, nothing else.
            want = flat(lineage_params(sp[anchor], "eval", index, grid_of(anchor)))
            diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
            assert diff == {"drop_terminals"} and got["drop_terminals"] is True, (name, diff)
        else:
            assert got["heuristic_reward"] == "path_length" and "reward_model_root" not in got
        assert got["seed"] == EVAL_SEEDS and got["normalize_reward"] == index
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)   # never an anchor cell
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(text)
        n += 1
        print(f"  {name:48s} idx {index}  {change}{' (written)' if do_write and old != text else ''}")
    for name, (anchor, fixed) in control_grid_spec(sp).items():
        text = render_control_grid(name, anchor, fixed)
        got = flat(yaml.safe_load(text)["parameters"])
        # The invariant: the anchor's STAGE-4 file plus drop_terminals, nothing else
        # (for the motion reward: its control's params as a seed-0 grid, plus drop_terminals).
        base = control_spec(sp)[anchor][1] if is_heuristic_anchor(anchor) else sp[anchor]
        want = flat(lineage_params(base, "stage4", grid=grid_of(anchor)))
        diff = {k for k in set(got) | set(want) if got.get(k) != want.get(k)}
        assert diff == {"drop_terminals"} and got["seed"] == 0, (name, diff)
        assert not match_entry(yaml.safe_load(text)["parameters"], sp)
        path = os.path.join(ROOT, name + ".yaml")
        old = open(path).read() if os.path.exists(path) else ""
        change = "unchanged" if old == text else ("CHANGED" if old else "new")
        if do_write and old != text:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(text)
        n += 1
        print(f"  {name:48s} grid {list(grid_of(anchor))}  {change}"
              f"{' (written)' if do_write and old != text else ''}")
    print(f"\n  {n} control file(s) {'written' if do_write else 'checked (dry run; --write to apply)'}"
          + (f"; {bad} skipped" if bad else ""))
    return 1 if bad else 0


def selftest():
    # run_done (§14.90): summary _step OR last history step; never a run that is not finished
    class _R:
        def __init__(self, state, step, last):
            self.state, self.summary, self.lastHistoryStep = state, {"_step": step}, last
    assert run_done(_R("finished", TOTAL_STEPS, TOTAL_STEPS))
    assert run_done(_R("finished", 999_750, TOTAL_STEPS))          # the aqszat8y case
    assert not run_done(_R("finished", 999_750, 999_750))
    assert not run_done(_R("running", TOTAL_STEPS, TOTAL_STEPS))
    assert not run_done(_R("crashed", TOTAL_STEPS, TOTAL_STEPS))
    sp = spec()
    assert len(sp) == 32, len(sp)
    assert sum(1 for n in sp if n.startswith("nmr_")) == 4
    nf = sp["nmr_sweeps/sweep_antmaze_large_play"]
    assert nf["nmr_reward_model"] is True and nf["query_length"] == 100 and nf["seq_labeller"] == 2
    assert nf["reward_model_root"].endswith("antmaze_large_play_nmr_eval")
    assert method_of("nmr_sweeps/sweep_antmaze_large_play") == "NMR"
    assert match_entry(lineage_params(nf, "stage4"), sp) == ["nmr_sweeps/sweep_antmaze_large_play"]
    assert match_entry(lineage_params(sp["pt_sweeps/sweep_antmaze_large_play"], "stage4"), sp) == \
        ["pt_sweeps/sweep_antmaze_large_play"]
    assert sum(1 for n in sp if n.startswith("tr_")) == 4
    assert sum(1 for n in sp if n.startswith("bnn_")) == 8
    for n, f in sp.items():
        if n.startswith(("bnn_", "ensemble_")):
            assert f["centre_draws"] is True, n            # item F, both families
        if n.startswith("bnn_"):
            assert f["bnn_n_samples"] == -1, n
            assert f["bnn_alpha"] == (0.95 if n.endswith("cvar") else 0.0), n
    # lineages differ only in seed/normalize_reward
    f = sp["bnn_sweeps/sweep_antmaze_large_play_cvar"]
    a, b = flat(lineage_params(f, "stage4")), flat(lineage_params(f, "eval", 3))
    assert {k for k in a if a[k] != b[k]} == {"seed", "normalize_reward"}
    assert a["seed"] == 0 and a["normalize_reward"] == list(range(8))
    assert b["seed"] == list(range(1, 11)) and b["normalize_reward"] == 3
    # render round-trips and audits clean
    t = render("x", lineage_params(f, "eval", 3), "eval", 3)
    lin, probs = audit("x", yaml.safe_load(t), f)
    assert lin == "eval" and not probs, (lin, probs)
    # the pre-fix file (no centre_draws, no bnn_alpha) must FAIL the audit
    old = {"program": "algorithms/offline/iql_eval.py", "parameters": {
        k: {"value": v} for k, v in f.items() if k not in ("centre_draws", "bnn_alpha")}}
    old["parameters"].update(seed={"value": 0}, normalize_reward={"values": list(range(8))})
    lin, probs = audit("x", old, f)
    assert any("centre_draws missing" in p for p in probs), probs
    # a sweep maps to exactly one entry; mean and cvar are distinguishable
    hits = match_entry(lineage_params(f, "stage4"), sp)
    assert hits == ["bnn_sweeps/sweep_antmaze_large_play_cvar"], hits
    assert match_entry(lineage_params(sp["ensemble_sweeps/sweep_antmaze_medium_play_mean"],
                                      "stage4"), sp) == \
        ["ensemble_sweeps/sweep_antmaze_medium_play_mean"]
    # MR best-model and MR ensemble share a root but must not collide
    assert match_entry(lineage_params(sp["mr_sweeps/sweep_antmaze_medium_play"],
                                      "stage4"), sp) == ["mr_sweeps/sweep_antmaze_medium_play"]
    try:
        lineage_params(f, "eval", 9)
        raise AssertionError("accepted index 9")
    except ValueError:
        pass
    # oracle: iql.py, grid 0-3, config_path only, and it maps to itself alone
    o = "tr_sweeps/sweep_antmaze_large_play"
    fo = sp[o]
    assert set(fo) == {"config_path"} and program_of(o).endswith("/iql.py")
    ts = render(o, lineage_params(fo, "stage4", None, grid_of(o)), "stage4")
    lin, probs = audit(o, yaml.safe_load(ts), fo)
    assert lin == "stage4" and not probs, (lin, probs)
    assert "Lineage: STAGE 4" in ts and "grid 0-3" in ts and "iql.py" in ts
    assert flat(yaml.safe_load(ts)["parameters"])["normalize_reward"] == [0, 1, 2, 3]
    te = render(o, lineage_params(fo, "eval", 1, grid_of(o)), "eval", 1)
    lin, probs = audit(o, yaml.safe_load(te), fo)
    assert lin == "eval" and not probs and "Lineage: EVALUATION" in te
    assert match_entry(lineage_params(fo, "stage4", None, grid_of(o)), sp) == [o]
    # an 8-index grid is NOT the oracle's stage 4, and index 5 is not a valid winner
    assert audit(o, {"program": ORACLE_PROGRAM, "parameters": lineage_params(
        fo, "stage4")}, fo)[0] == "INVALID"
    try:
        lineage_params(fo, "eval", 5, grid_of(o))
        raise AssertionError("accepted oracle index 5")
    except ValueError:
        pass
    # the oracle file audited as a learned-reward program must fail
    bad = yaml.safe_load(ts); bad["program"] = DEFAULT_PROGRAM
    assert any("program" in x for x in audit(o, bad, fo)[1])
    # ---- register ----
    assert method_of("bnn_sweeps/sweep_antmaze_large_play_cvar") == "BNN_CVAR"
    assert method_of("ensemble_sweeps/sweep_antmaze_medium_diverse_mean") == "ENS_MEAN"
    assert method_of("mr_sweeps/sweep_antmaze_medium_play") == "MR"
    assert method_of("pt_sweeps/sweep_antmaze_large_diverse") == "PT"
    assert method_of(o) == "task_reward"
    assert dataset_of("bnn_sweeps/sweep_antmaze_medium_diverse_cvar") == \
        "antmaze-medium-diverse-v2" == dataset_of("mr_sweeps/sweep_antmaze_medium_diverse")
    b = "bnn_sweeps/sweep_antmaze_large_play_cvar"
    W = {b: 3}
    assert classify(b, 3, True, 10, W)[0] == "REGISTER"
    assert classify(b, 3, False, 6, W)[0] == "PENDING"
    assert classify(b, 2, True, 10, W)[0] == "REJECT"           # not the winner
    assert classify(b, 3, True, 10, {})[0] == "REJECT"          # no winner on record
    assert classify(o, 1, True, 10, {})[0] == "R1"       # stage 4 pending: not a winner yet
    assert classify(o, 2, True, 10, {})[0] == "REJECT"
    assert classify(o, 1, True, 10, {o: 1})[0] == "REGISTER"
    assert classify(o, 1, True, 10, {o: 2})[0] == "R1"          # kept as conventional
    assert classify(o, 2, True, 10, {o: 2})[0] == "REGISTER"
    assert classify(o, 3, True, 10, {o: 2})[0] == "REJECT"
    L, M = "antmaze-large-play-v2", "antmaze-medium-play-v2"
    om = "tr_sweeps/sweep_antmaze_medium_play"
    # large_play: stage 4 picked 2 and both sweeps are complete; medium_play: index 1 won
    reg, notes, probs, conv = build_registry(
        [(b, "aaa", "REGISTER", "idx 3 (stage-4 winner)"),
         (o, "ooo", "R1", "idx 1 (conventional; stage 4 picked 2)"),
         (o, "nnn", "REGISTER", "idx 2 (stage-4 winner)"),
         (om, "ppp", "REGISTER", "idx 1 (stage-4 winner)"),
         ("mr_sweeps/sweep_antmaze_large_play", "mmm", "PENDING", "idx 3, 4/10 seeds")], sp)
    assert not probs
    assert reg[L]["BNN_CVAR"] == "aaa" and reg[L]["MR"] is None
    assert "running: mmm" in notes[(L, "MR")]
    # the main table carries the WINNING index only; index 1 never enters it
    assert reg[L]["task_reward"] == "nnn" and reg[M]["task_reward"] == "ppp"
    assert all("task_reward_r1" not in v for v in reg.values())
    assert conv == {L: "ooo", M: "ppp"}                # index-1 sweeps, both variants
    ns = {}
    exec(registry_cell(reg, notes, conv, {L: 2, M: 1}), ns)      # valid Python
    assert ns["SWEEPS"][L]["task_reward"] == "nnn" and ns["SWEEPS"][L]["MR"] is None
    assert len(ns["SWEEPS"]) == 4 and len(ns["METHOD_COLUMNS"]) == 5   # 8 less the 3 held (14.26); no r1 column
    assert not any(m in ("BNN_CVAR", "BNN_MEAN", "ENS_CVAR") for m, _ in ns["METHOD_COLUMNS"])
    assert all(set(row) == {m for m, _ in ns["METHOD_COLUMNS"]} for row in ns["SWEEPS"].values())
    assert [m for m, _ in ns["METHOD_COLUMNS"]].count("task_reward") == 1
    assert ns["ORACLE_CONVENTIONAL"][L] == "ooo" and ns["ORACLE_CONVENTIONAL"][M] == "ppp"
    assert ns["ORACLE_INDEX"][L] == 2 and ns["ORACLE_INDEX"][M] == 1
    assert ns["ORACLE_INDEX"]["antmaze-large-diverse-v2"] is None
    # winning index picked but its sweep not complete: the main cell is BLANK,
    # the conventional sweep is still available for the comparison section
    reg5, _, _, conv5 = build_registry(
        [(o, "ooo", "R1", "idx 1 (conventional; stage 4 picked 3)")], sp)
    assert reg5[L]["task_reward"] is None and conv5 == {L: "ooo"}
    # oracle stage 4 still pending: the index-1 sweep is NOT in the main table
    reg6, notes6, _, conv6 = build_registry(
        [(o,) + ("ooo",) + classify(o, 1, True, 10, {})], sp)
    assert reg6[L]["task_reward"] is None and conv6 == {L: "ooo"}
    assert "ooo" in notes6[(L, "task_reward")]
    # the winning-index sweep is running: its note survives a complete conventional sweep
    _, notes7, _, _ = build_registry([(o, "nnn", "PENDING", "idx 2 (stage-4 winner), 5/10 seeds"),
                                      (o, "ooo", "R1", "idx 1 (conventional; stage 4 picked 2)")], sp)
    assert notes7[(L, "task_reward")].startswith("running: nnn")
    _, _, probs, _ = build_registry(
        [(b, "aaa", "REGISTER", ""), (b, "bbb", "REGISTER", "")], sp)
    assert probs and "two complete sweeps" in probs[0]
    # ---- a paged listing that returns one sweep twice yields it once ----
    class _Sw:
        def __init__(self, i):
            self.id = i

    class _Api:
        def project(self, *a, **k):
            return self

        def sweeps(self):
            return [_Sw("a"), _Sw("b"), _Sw("b"), _Sw("c")]
    assert [s.id for s in iql_sweeps(_Api(), known=False)] == ["a", "b", "c"]
    # ---- the no-terminals registry ----
    ntsp = noterm_spec(sp)
    assert len(ntsp) == 28 and all(f["drop_terminals"] is True for f in ntsp.values())
    assert all({k: v for k, v in ntsp[n].items() if k != "drop_terminals"} == sp[n] for n in ntsp)
    assert not any(n.startswith("ensemble_sweeps/") and n.endswith("_cvar") for n in ntsp)
    mr = "mr_sweeps/sweep_antmaze_large_play"
    nt_ctrl = lineage_params(ntsp[mr], "eval", 3)                 # the control, at the anchor's index
    assert match_entry(nt_ctrl, ntsp) == [mr] and not match_entry(nt_ctrl, sp)
    # neither a leveling cell (gauge none) nor a ties cell (other models) is a no-terminals cell
    assert not match_entry(lineage_params(dict(ntsp[mr], gauge_reward="none"), "eval", 6), ntsp)
    assert not match_entry(lineage_params(dict(ntsp[mr], reward_model_root=ties_root(
        ntsp[mr]["reward_model_root"])), "eval", 6), ntsp)
    G = {mr: 6, o: 2}
    assert classify_noterm(mr, 6, True, 10, G)[0] == "REGISTER"
    assert classify_noterm(mr, 6, False, 4, G)[0] == "PENDING"
    assert classify_noterm(mr, 3, True, 10, G)[0] == "IGNORE"     # superseded by its re-run
    assert classify_noterm(mr, 6, True, 10, {})[0] == "IGNORE"    # grid not complete
    assert classify_noterm(o, 1, True, 10, G)[0] == "R1"
    assert classify_noterm(o, 1, False, 3, G)[0] == "IGNORE"
    found = [(mr, "m6", *classify_noterm(mr, 6, True, 10, G)), (mr, "m3", *classify_noterm(mr, 3, True, 10, G)),
             (o, "o2", *classify_noterm(o, 2, True, 10, G)), (o, "o1", *classify_noterm(o, 1, True, 10, G))]
    nreg, nnotes, nprobs, nconv = build_noterm_registry(found, ntsp, G)
    assert not nprobs and nreg[L]["MR"] == "m6" and nreg[L]["task_reward"] == "o2" and nconv == {L: "o1"}
    assert nreg[L]["ENS_CVAR"] is None and "not in §14.5" in nnotes[(L, "ENS_CVAR")]
    assert nnotes[(L, "PT")] == "no-terminals grid not complete"
    ns = {"INCLUDE_HELD": False, "HELD": ("BNN_CVAR", "BNN_MEAN", "ENS_CVAR")}
    exec(registry_cell_noterm(nreg, nnotes, nconv, G, ntsp), ns)          # valid Python
    assert ns["SWEEPS_NOTERM"][L]["MR"] == "m6" and "BNN_CVAR" not in ns["SWEEPS_NOTERM"][L]
    assert set(ns["SWEEPS_NOTERM"][L]) == {"task_reward", "MR", "PT", "NMR", "ENS_MEAN"}
    assert ns["NOTERM_INDEX"][L]["MR"] == 6 and ns["NOTERM_INDEX"][L]["PT"] is None
    assert ns["ORACLE_NOTERM_CONVENTIONAL"][L] == "o1" and ns["ORACLE_NOTERM_CONVENTIONAL"][M] is None
    doc = registry_doc_noterm(nreg, nnotes, nprobs, ntsp)
    assert "**2 of 28 cells registered.**" in doc and "no-terminals grid not complete" in doc
    assert _as_source("a\nb") == ["a\n", "b"]
    compile(ORACLE_CODE, "<oracle cell>", "exec")               # the cell parses
    nbt = {"cells": [{"id": "x", "cell_type": "code", "source": []}]}
    ensure_cell(nbt, ORACLE_DOC_CELL, "markdown", "a\nb")
    ensure_cell(nbt, ORACLE_CODE_CELL, "code", "c")
    ensure_cell(nbt, ORACLE_CODE_CELL, "code", "d")              # neither a 2nd copy nor a rewrite
    assert [c["id"] for c in nbt["cells"]] == ["x", ORACLE_DOC_CELL, ORACLE_CODE_CELL]
    assert nbt["cells"][-1]["source"] == ["c"] and nbt["cells"][-1]["outputs"] == []
    assert "outputs" not in nbt["cells"][1]
    # ---- exp ----
    E = _conditions()
    assert variant_of_name("ensemble_sweeps/sweep_antmaze_large_diverse_mean") == "large_diverse"
    assert exp_name("bnn_sweeps/sweep_antmaze_large_play_cvar", "r32") == \
        "bnn_sweeps/r32/sweep_antmaze_large_play_cvar"
    es = exp_spec(sp, "r32", E)
    assert len(es) == 28 and not any(n.startswith("tr_") for n in es)        # no oracle; + NMR (14.17)
    a, f = es["bnn_sweeps/r32/sweep_antmaze_large_play_cvar"]
    assert a == "bnn_sweeps/sweep_antmaze_large_play_cvar"
    assert f["reward_model_root"] == "~/iqlpref/exp/reward_learning/antmaze_large_play_bnn_r32_eval"
    assert {k: v for k, v in f.items() if k != "reward_model_root"} == \
        {k: v for k, v in sp[a].items() if k != "reward_model_root"}
    # the ensemble reads the MR models of the same condition
    assert es["ensemble_sweeps/r32/sweep_antmaze_medium_play_cvar"][1]["reward_model_root"] \
        .endswith("/antmaze_medium_play_mr_r32_eval")
    assert es["pt_sweeps/r32/sweep_antmaze_medium_play"][1]["reward_model_root"] \
        .endswith("/antmaze_medium_play_pt_r32_eval")
    # every condition's roots are distinct from each other and from the anchor's
    roots = {f["reward_model_root"] for c in ("r16", "r32", "n01") for _, f in exp_spec(sp, c, E).values()}
    et = exp_spec(sp, "ties", E)
    assert sorted(et) == sorted(f"{f}_sweeps/ties/sweep_antmaze_{v}" for f in ("mr", "pt", "nmr")
                                for v in ("large_play", "medium_diverse")), sorted(et)
    assert all(is_condition_root(f["reward_model_root"]) for _, f in et.values())
    assert len(roots) == 3 * 16 and not roots & {f.get("reward_model_root") for f in sp.values()}
    # the sensitivity arm: MR best-model, PT and NMR (14.18) on medium_play, nothing else
    assert sorted(exp_spec(sp, "n02o", E)) == ["mr_sweeps/n02o/sweep_antmaze_medium_play",
                                               "nmr_sweeps/n02o/sweep_antmaze_medium_play",
                                               "pt_sweeps/n02o/sweep_antmaze_medium_play"]
    tx = render_exp("bnn_sweeps/r32/sweep_antmaze_large_play_cvar", a, f, "r32", 3)
    d = yaml.safe_load(tx)
    assert "Lineage: EXPERIMENT r32," in tx and d["program"] == DEFAULT_PROGRAM
    fx = flat(d["parameters"])
    assert fx["seed"] == EVAL_SEEDS and fx["normalize_reward"] == 3 and fx["centre_draws"] is True
    assert "Lineage: EVALUATION" not in tx and "Lineage: STAGE 4" not in tx
    try:
        exp_spec(sp, "r256", E)
        raise AssertionError("accepted r256")
    except ValueError:
        pass
    assert is_condition_root("~/iqlpref/exp/reward_learning/antmaze_large_play_bnn_r32_eval")
    assert is_condition_root("~/x/antmaze_medium_play_mr_n045o_eval")
    assert not is_condition_root("~/iqlpref/exp/reward_learning/antmaze_large_play_bnn_eval")
    assert not is_condition_root(None) and not is_condition_root("")
    for c in ("r16", "n01", "n045o"):                     # every generated root is recognised
        assert all(is_condition_root(f["reward_model_root"]) for _, f in exp_spec(sp, c, E).values())
    assert not any(is_condition_root(f.get("reward_model_root")) for f in sp.values())
    # ---- exp, candidate protocol (§14.5, §14.46) ----
    gw = {"mr_sweeps/sweep_antmaze_large_play": 6, "ensemble_sweeps/sweep_antmaze_large_play_mean": 6,
          "bnn_sweeps/sweep_antmaze_large_play_cvar": 0}
    ns = exp_noterm_spec(sp, "r32", gw, E)
    assert len(ns) == 16 and not any(n.startswith("bnn_") or n.endswith("_cvar") for n in ns)   # the hold
    a_, f_, i_ = ns["mr_sweeps/r32/noterm_sweep_antmaze_large_play"]
    assert a_ == "mr_sweeps/sweep_antmaze_large_play" and i_ == 6 and f_["drop_terminals"] is True
    assert f_ == dict(es["mr_sweeps/r32/sweep_antmaze_large_play"][1], drop_terminals=True)
    assert ns["pt_sweeps/r32/noterm_sweep_antmaze_large_play"][2] is None        # no winner given
    tx = render_exp_noterm("mr_sweeps/r32/noterm_sweep_antmaze_large_play", a_, f_, "r32", 6)
    assert "Lineage: EXPERIMENT r32," in tx and "CANDIDATE" in tx                 # stage4_queue's @r32
    fx = flat(yaml.safe_load(tx)["parameters"])
    assert fx["normalize_reward"] == 6 and fx["seed"] == EVAL_SEEDS and fx["drop_terminals"] is True
    # ---- control ----
    cs = control_spec(sp)
    assert len(cs) == 20
    ws = {"mr_sweeps/sweep_antmaze_medium_play": 0, "bnn_sweeps/sweep_antmaze_medium_play_cvar": 2}
    rs = control_rerun_spec(sp, ws, {"mr_sweeps/sweep_antmaze_medium_play": 1,
                                     "bnn_sweeps/sweep_antmaze_medium_play_cvar": 2})
    assert list(rs) == ["ctrl_sweeps/rerun_noterm_antmaze_medium_play_mr"]      # only where it differs
    assert rs["ctrl_sweeps/rerun_noterm_antmaze_medium_play_mr"][2] == 1
    gs = control_grid_spec(sp)
    assert len(gs) == 32                     # + PT, ensemble mean (§14.2 item 5), motion (§14.7), NMR (§14.17)
    assert gs["ctrl_sweeps/s4noterm_antmaze_large_play_nmr"][0] == "nmr_sweeps/sweep_antmaze_large_play"
    ha, hf = gs["ctrl_sweeps/s4noterm_antmaze_large_play_heuristic"]
    assert ha == "ctrl_sweeps/heuristic_antmaze_large_play" and is_heuristic_anchor(ha)
    assert hf == {"config_path": sp["tr_sweeps/sweep_antmaze_large_play"]["config_path"],
                  "heuristic_reward": "path_length", "drop_terminals": True}
    hp = lineage_params(hf, "stage4", grid=grid_of(ha))
    assert flat(hp)["normalize_reward"] == list(range(8))
    assert match_entry(hp, {n: f for n, (_, f) in gs.items()}) == ["ctrl_sweeps/s4noterm_antmaze_large_play_heuristic"]
    assert not match_entry(hp, {n: f for n, (_, f, _) in control_spec(sp).items()})   # not the seeds 1-10 control
    for fam, anchor in (("pt", "pt_sweeps/sweep_antmaze_large_play"),
                        ("ens_mean", "ensemble_sweeps/sweep_antmaze_large_play_mean")):
        ga, gf = gs[f"ctrl_sweeps/s4noterm_antmaze_large_play_{fam}"]
        assert ga == anchor and gf == dict(sp[anchor], drop_terminals=True)
        gp = lineage_params(gf, "stage4", grid=grid_of(anchor))
        # exactly one grid entry (the ensemble shares MR's root), and never an anchor cell
        assert match_entry(gp, {n: f for n, (_, f) in gs.items()}) == [f"ctrl_sweeps/s4noterm_antmaze_large_play_{fam}"]
        assert not match_entry(gp, sp)
    # §14.10: PT carries the fixed-labeller key; an older PT sweep matches nothing
    for v in VARIANTS:
        assert sp[f"pt_sweeps/sweep_antmaze_{v}"]["seq_labeller"] == (3 if v in PT_ONE_HEAD else 2)   # §14.28
    old_pt = {k: x for k, x in sp["pt_sweeps/sweep_antmaze_large_play"].items() if k != "seq_labeller"}
    assert not match_entry(lineage_params(old_pt, "eval", 3), sp)
    assert is_pre_fix_seq(flat(lineage_params(old_pt, "eval", 3)))
    assert not is_pre_fix_seq(flat(lineage_params(sp["pt_sweeps/sweep_antmaze_large_play"], "eval", 3)))
    assert not is_pre_fix_seq(flat(lineage_params(sp["mr_sweeps/sweep_antmaze_large_play"], "eval", 3)))
    # §14.16: at-winner cells for the grid-only families, only for complete grids
    aw = control_atwin_spec(sp, {"ensemble_sweeps/sweep_antmaze_medium_play_mean": 1,
                                 "ctrl_sweeps/heuristic_antmaze_large_play": 0,
                                 "mr_sweeps/sweep_antmaze_medium_play": 1})        # MR: not grid-only
    assert sorted(aw) == ["ctrl_sweeps/atwin_noterm_antmaze_large_play_heuristic",
                          "ctrl_sweeps/atwin_noterm_antmaze_medium_play_ens_mean"], sorted(aw)
    a_, f_, i_, v_, fam_ = aw["ctrl_sweeps/atwin_noterm_antmaze_medium_play_ens_mean"]
    assert (a_, i_, v_, fam_) == ("ensemble_sweeps/sweep_antmaze_medium_play_mean", 1, "medium_play", "ens_mean")
    assert f_ == dict(sp[a_], drop_terminals=True)
    assert not match_entry(lineage_params(f_, "eval", 1), sp)
    # §14.30: the ties arm without terminals, only where the family's grid is complete
    tw = control_ties_spec(sp, {"mr_sweeps/sweep_antmaze_large_play": 6, "pt_sweeps/sweep_antmaze_medium_play": 3,
                                "mr_sweeps/sweep_antmaze_medium_play": 1})
    assert sorted(tw) == ["ctrl_sweeps/ties_noterm_antmaze_large_play_mr"], sorted(tw)   # medium_play: no ties arm
    ta, tf, ti, tv, tfam = tw["ctrl_sweeps/ties_noterm_antmaze_large_play_mr"]
    assert (ta, ti, tv, tfam) == ("mr_sweeps/sweep_antmaze_large_play", 6, "large_play", "mr")
    assert tf["drop_terminals"] is True and tf["reward_model_root"].endswith("antmaze_large_play_mr_ties_eval")
    assert is_control(tf) and is_condition_root(tf["reward_model_root"])
    # §14.40: the leveling cells appear only once their indices are known
    lw = {"mr_sweeps/sweep_antmaze_medium_diverse": 2, "ensemble_sweeps/sweep_antmaze_medium_diverse_mean": 3}
    lg = {"mr_sweeps/sweep_antmaze_medium_diverse": 7, "ensemble_sweeps/sweep_antmaze_medium_diverse_mean": 7}
    ls = leveling_spec(sp, lw, lg)
    assert sorted(n.split("/lev_")[1] for n in ls) == sorted(
        ["A2_antmaze_medium_diverse_mr", "R_antmaze_medium_diverse_mr", "A4_antmaze_medium_diverse_mr",
         "B4_antmaze_medium_diverse_mr", "A2_antmaze_medium_diverse_ens_mean", "R_antmaze_medium_diverse_ens_mean",
         "A4_antmaze_medium_diverse_ens_mean", "B4_antmaze_medium_diverse_ens_mean",
         "B3_antmaze_medium_diverse_ens_mean"]), sorted(ls)
    a_, f_, i_, _, _ = ls["ctrl_sweeps/lev_B4_antmaze_medium_diverse_ens_mean"]
    assert i_ == 7 and f_["gauge_reward"] == "none" and f_["mr_ensemble"] is True
    assert f_["reward_model_root"].endswith("antmaze_medium_diverse_mr_ties_eval") and f_["drop_terminals"] is True
    assert ls["ctrl_sweeps/lev_R_antmaze_medium_diverse_mr"][2] == 7 and is_control(f_)
    assert "gauge_reward" not in ls["ctrl_sweeps/lev_B3_antmaze_medium_diverse_ens_mean"][1]
    ts = trivial_spec(sp)
    assert len(ts) == 16 and all(is_control(f) for f in ts.values())
    assert ts["ctrl_sweeps/trivial_zero_noterm_antmaze_large_play"] == {
        "config_path": sp["tr_sweeps/sweep_antmaze_large_play"]["config_path"],
        "trivial_reward": "zero", "drop_terminals": True}
    assert "drop_terminals" not in ts["ctrl_sweeps/trivial_mean_antmaze_large_play"]
    ga, gf = gs["ctrl_sweeps/s4noterm_antmaze_large_play_bnn_mean"]
    assert ga == "bnn_sweeps/sweep_antmaze_large_play_mean" and gf == dict(sp[ga], drop_terminals=True)
    gt = render_control_grid("x", "tr_sweeps/sweep_antmaze_medium_play",
                             gs["ctrl_sweeps/s4noterm_antmaze_medium_play_task"][1])
    assert flat(yaml.safe_load(gt)["parameters"])["normalize_reward"] == ORACLE_INDICES
    assert "Lineage: CONTROL stage4-noterm" in gt
    a, f, i = cs["ctrl_sweeps/noterm_antmaze_medium_play_task"]
    # the task reward runs under iql_eval.py with no reward model: iql.py's path exactly
    assert a == "tr_sweeps/sweep_antmaze_medium_play" and f == dict(sp[a], drop_terminals=True)
    a, f, i = cs["ctrl_sweeps/noterm_antmaze_large_play_bnn_cvar"]
    assert a == "bnn_sweeps/sweep_antmaze_large_play_cvar" and f["drop_terminals"] is True
    assert {k: v for k, v in f.items() if k != "drop_terminals"} == sp[a]
    a, f, i = cs["ctrl_sweeps/heuristic_antmaze_medium_play"]
    assert a is None and i == HEURISTIC_INDEX and f["heuristic_reward"] == "path_length"
    tx = render_control("ctrl_sweeps/noterm_antmaze_large_play_mr", "mr_sweeps/sweep_antmaze_large_play",
                        cs["ctrl_sweeps/noterm_antmaze_large_play_mr"][1], 3)
    assert "Lineage: CONTROL noterm," in tx and "Lineage: EVALUATION" not in tx
    assert not match_entry(yaml.safe_load(tx)["parameters"], sp)
    assert is_control(flat(yaml.safe_load(tx)["parameters"]))
    assert not any(is_control(fx) for fx in sp.values())
    # ---- rescaling companion arms (§14.78) ----
    gw2 = {a: 1 for a in RESCALE_ARM}
    gw2["nmr_sweeps/sweep_antmaze_medium_diverse"] = 0
    rs = rescale_arm_spec(sp, gw2, E)
    # full data + r16-r128 + n01-n045 per cell, and n01o-n045o for MR, PT, NMR on medium_play
    assert len(rs) == len(RESCALE_ARM) * 10 + 3 * 5, len(rs)
    assert not any("/n01o/" in n_ and ("ensemble" in n_ or "medium_diverse" in n_) for n_ in rs)
    for n_, (a_, f_, k_, c_) in rs.items():
        assert "rescale_noterm" in n_ and f_["drop_terminals"] is True and k_ == RESCALE_ARM[a_]
        # the companion matches its frozen cell's spec entry, so collectors separate them by the
        # index alone: classify_noterm IGNOREs it, as collect_exp / collect_controls do
        assert classify_noterm(a_, k_, True, 10, gw2)[0] == "IGNORE"
        if c_ is None:
            assert match_entry(lineage_params(f_, "eval", k_, grid_of(a_)), noterm_spec(sp)) == [a_]
    # ---- superseded sweeps (§14.73): skipped, as are listing duplicates ----
    class _Sw:
        def __init__(self, i):
            self.id = i

    class _Api:
        def project(self, *a, **k):
            return self

        def sweeps(self):
            return [_Sw("a"), _Sw("old"), _Sw("b"), _Sw("a")]
    assert [s.id for s in iql_sweeps(_Api(), skip={"old"}, known=False)] == ["a", "b"]
    assert [s.id for s in iql_sweeps(_Api(), skip=(), known=False)] == ["a", "old", "b"]
    # ---- a known sweep the listing skips is fetched by id (§14.264) ----
    import tempfile

    class _Api2(_Api):
        fetched = []

        def sweeps(self):
            return [_Sw("a"), _Sw("b")]

        def sweep(self, path):
            if path.endswith("/gone"):
                raise ValueError("not found")
            self.fetched.append(path)
            return _Sw(path.rsplit("/", 1)[1])
    with tempfile.TemporaryDirectory() as d:
        kp = os.path.join(d, "known.json")
        json.dump({"a": "t", "c": "t", "old": "t", "gone": "t"}, open(kp, "w"))
        got = [s.id for s in iql_sweeps(_Api2(), skip={"old"}, known=kp)]
        assert got == ["a", "b", "c"], got
        assert _Api2.fetched == [f"{ENTITY}/{IQL_PROJECT}/c"], _Api2.fetched
        assert set(json.load(open(kp))) == {"a", "b", "c", "old", "gone"}
        _remember(os.path.join(d, "new.json"), {"x"})
        assert not _real_api(_Api2())
        # ---- a check's shared listing (§14.264): id and config from the file, the rest live by id ----
        lp = os.path.join(d, "listing.json")
        json.dump({"made_utc": "t", "sweeps": [{"id": "a", "config": {"k": 1}}, {"id": "old", "config": {}},
                                               {"id": "c", "config": {"k": 3}}]}, open(lp, "w"))
        keep = os.environ.get(LISTING_ENV)
        os.environ[LISTING_ENV] = lp
        try:
            _Api2.fetched = []
            got = list(iql_sweeps(_Api2(), skip={"old"}, known=kp))
            assert [g.id for g in got] == ["a", "c"] and got[1].config == {"k": 3} and _Api2.fetched == []
            assert got[0].__class__ is _ListedSweep
            _Sw.runs = ["r"]
            assert got[1].runs == ["r"] and _Api2.fetched == [f"{ENTITY}/{IQL_PROJECT}/c"]
            assert [g.id for g in iql_sweeps(_Api2(), skip={"old"}, known=kp, shared=False)] == ["a", "b", "c"]
            assert [g.id for g in iql_sweeps(_Api(), skip={"old"})] == ["a", "b"]   # a fake api, default file: live
        finally:
            if keep is None:
                os.environ.pop(LISTING_ENV, None)
            else:
                os.environ[LISTING_ENV] = keep
        assert set(json.load(open(os.path.join(d, "new.json")))) == {"x"}
    sup = superseded()
    assert all(set(v) >= {"file", "reason"} for v in sup.values()), "superseded entries need file and reason"
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?",
                    choices=("check", "stage4", "eval", "winners", "register", "exp", "control", "listing"))
    ap.add_argument("--trivial", action="store_true",
                    help="control: write the trivial-reward controls (§14.2 item 2)")
    ap.add_argument("--poslog", action="store_true",
                    help="control: write the final-position diagnostic re-runs (§13.14.14)")
    ap.add_argument("--rescale", action="store_true",
                    help="control: write §14.78's rescaling companion arms (unscaled candidate cells "
                         "re-run at the best rescaling index, full data and r16-r128)")
    ap.add_argument("--leakfree", action="store_true",
                    help="control: write §14.82's index-6/7 leak test (large_diverse, motion and MR, "
                         "return_range_split length)")
    ap.add_argument("--poslog-mech", action="store_true",
                    help="control: write §14.75 check 3's final-position cells (medium_diverse: MR full, "
                         "MR r16, motion; no terminals)")
    ap.add_argument("--leveling", action="store_true",
                    help="control: write the leveling ablation's new cells (§14.40)")
    ap.add_argument("--ties", action="store_true",
                    help="control: write the ties arm's IQL under the candidate protocol (§14.30)")
    ap.add_argument("--atwin", action="store_true",
                    help="control: write the seeds 1-10 cells at the no-terminals grid winners "
                         "of PT, the ensemble mean and the motion reward (§14.16)")
    ap.add_argument("--rerun", action="store_true",
                    help="control: write the re-runs at the no-terminals grid winners (§13.14.7)")
    ap.add_argument("--conds", default=None,
                    help='exp: experiment conditions, e.g. "r16 r32 r64 r128"')
    ap.add_argument("--candidate", action="store_true",
                    help="exp: write the CANDIDATE protocol's ladder files (no terminals, at the "
                         "no-terminals grid winners; §14.5, §14.46) instead of the standard ones")
    ap.add_argument("sweep_ids", nargs="*")
    ap.add_argument("--winners", default=None, help="JSON {file: index} for eval")
    ap.add_argument("--out", default="phase2_winners.json")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", default=None, metavar="PREFIX",
                    help="restrict stage4/eval to files starting with PREFIX "
                         "(e.g. tr_sweeps).  `stage4 --write` with no --only "
                         "rewrites EVERY file to the stage-4 lineage.")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    sp = spec()
    if a.cmd == "listing":
        return cmd_listing()
    if a.cmd == "check":
        return cmd_check(sp)
    if a.cmd == "stage4":
        return write_all(sp, "stage4", {}, a.write, a.only)
    if a.cmd == "eval":
        if not a.winners:
            ap.error("eval needs --winners winners.json (from `winners`)")
        return write_all(sp, "eval", json.load(open(a.winners)), a.write, a.only)
    if a.cmd == "exp":
        if not a.conds:
            ap.error('exp needs --conds, e.g. --conds "r16 r32 r64 r128"')
        if a.candidate:
            return cmd_exp_noterm(sp, a.conds.split(), a.write)
        wpath = a.winners or a.out
        return cmd_exp(sp, a.conds.split(), json.load(open(wpath)), a.write)
    if a.cmd == "control":
        w = json.load(open(a.winners or a.out))
        if a.trivial:
            return cmd_control_trivial(sp, a.write)
        if a.atwin:
            return cmd_control_atwin(sp, a.write)
        if a.ties:
            return cmd_control_ties(sp, a.write)
        if a.leveling:
            return cmd_control_leveling(sp, w, a.write)
        if a.leakfree:
            return cmd_control_leakfree(a.write)
        if a.rescale:
            return cmd_control_rescale(sp, a.write)
        if a.poslog_mech:
            return cmd_control_poslog_mech(a.write)
        if a.poslog:
            return cmd_control_poslog(sp, w, a.write)
        return cmd_control_rerun(sp, w, a.write) if a.rerun else cmd_control(sp, w, a.write)
    if a.cmd == "register":
        return cmd_register(sp, a.winners or a.out, a.write)
    if a.cmd == "winners":
        if not a.sweep_ids:
            ap.error("winners needs the stage-4 sweep ids launch.sh printed")
        return cmd_winners(a.sweep_ids, sp, a.out)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
