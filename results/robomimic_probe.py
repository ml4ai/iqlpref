#!/usr/bin/env python
"""robomimic_probe.py -- does the box's robosuite reproduce the robomimic v0.1 data?  (gp_reward-priors
HANDOFF §14.192; §14.185 step 1's prerequisite: "test them ... first")

Run before any robomimic IQL run, in the environment that will run it.  No IQL, no reward model.
  (1) robosuite: importable? version? simulator backend (mujoco_py or mujoco)?
  (2) THE LOADER (robomimic_env.qlearning_robomimic, PT's flattening): per task, transitions,
      observation and action dims, and the transition count against step 0's PT-flattening
      lengths (§14.187: Lift 30,827, Can 62,456, Square 80,431).
  (3) DEMO REPLAY: the first --demos demos per task, each reset to its recorded initial state
      (the demo's model_file and states[0], as robomimic's own playback does) and driven
      open-loop by its recorded actions.  Per demo: the max |sim state - recorded state| over
      the first 50 steps and over the whole demo, the flat observation's max error at t = 0,
      and whether the replay reaches success.  A simulator matching the data replays the
      states closely and succeeds; a version mismatch drifts within a few steps.
  (4) THE EVAL ENV (robomimic_env.RobomimicEnv): reset and 20 random steps per task; its
      observation dim must equal the dataset's; reward 0 unless solved.

    ON THE BOX, from ~/iqlpref, in the environment that will run robomimic IQL:
        python results/robomimic_probe.py [--root ~/robomimic] [--demos 5]
    -> prints the report; writes exp/robomimic_probe/probe.json (copy it, and the printout, over)
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "algorithms", "offline"))
OUT = os.path.join(ROOT, "exp", "robomimic_probe")
STEP0_LEN = {"lift": 30827, "can": 62456, "square": 80431}       # §14.187, PT's flattening


def robosuite_info():
    try:
        import robosuite
    except Exception as e:                                       # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    info = {"ok": True, "version": getattr(robosuite, "__version__", "?"), "file": robosuite.__file__}
    for m in ("mujoco_py", "mujoco"):
        try:
            mod = __import__(m)
            info[m] = getattr(mod, "__version__", "present")
        except Exception:                                        # noqa: BLE001
            info[m] = None
    return info


def _obs_now(env):
    for kw in ({"force_update": True}, {}):
        try:
            return env._get_observations(**kw)
        except TypeError:
            continue
    return env._get_observations()


def replay(task, path, n_demos, out=print):
    import h5py
    import robomimic_env as RE
    e = RE.RobomimicEnv(task, path=path)
    env = e.env
    rows = []
    with h5py.File(path, "r") as f:
        for ep in list(f["data"].keys())[:n_demos]:
            g = f[f"data/{ep}"]
            states, actions = np.asarray(g["states"]), np.asarray(g["actions"])
            xml = g.attrs.get("model_file")
            env.reset()
            if xml is not None:
                try:
                    from robosuite.utils.mjcf_utils import postprocess_model_xml
                    xml = postprocess_model_xml(xml)
                except Exception:                                # noqa: BLE001  older robosuite: use as recorded
                    pass
                env.reset_from_xml_string(xml)
                env.sim.reset()
            env.sim.set_state_from_flattened(states[0])
            env.sim.forward()
            RE.activate_robomimic_observables(env)          # the rebuilt model may have reset them
            o0 = e._flat(_obs_now(env))
            d0 = RE._flat_obs(g["obs"], RE.PT_OBS_KEYS, slice(0, 1))[0]
            errs, success = [], False
            for t in range(len(actions)):
                env.step(actions[t])
                success = success or bool(env._check_success())
                if t + 1 < len(states):
                    s = env.sim.get_state().flatten()
                    errs.append(float(np.abs(s - states[t + 1]).max()) if s.shape == states[t + 1].shape else float("nan"))
            r = {"demo": ep, "T": int(len(actions)), "obs0_err": float(np.abs(o0 - d0).max()),
                 "state_err_50": float(np.nanmax(errs[:50])) if errs else float("nan"),
                 "state_err_all": float(np.nanmax(errs)) if errs else float("nan"), "success": success}
            rows.append(r)
            out(f"    {ep}: T {r['T']}; obs error at t=0 {r['obs0_err']:.2e}; max state error first 50 steps "
                f"{r['state_err_50']:.2e}, whole demo {r['state_err_all']:.2e}; replay reaches success: {success}")
    e.close()
    return rows


def env_check(task, path, dim, out=print):
    import robomimic_env as RE
    e = RE.RobomimicEnv(task, path=path)
    e.seed(0)
    o = e.reset()
    rs, dn = [], False
    for _ in range(20):
        o, r, dn, info = e.step(e.action_space.sample() if hasattr(e.action_space, "sample")
                                else np.random.uniform(-1, 1, e.action_space.shape))
        rs.append(r)
        if dn:
            break
    e.close()
    res = {"obs_dim": int(o.shape[0]), "matches_dataset": int(o.shape[0]) == dim, "rewards": rs, "done": bool(dn)}
    out(f"    eval env: obs dim {res['obs_dim']} ({'=' if res['matches_dataset'] else '!= '}dataset {dim}); "
        f"20 random steps, reward sum {sum(rs):.0f}, done {dn}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/robomimic"))
    ap.add_argument("--demos", type=int, default=5)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.environ["ROBOMIMIC_ROOT"] = a.root
    import robomimic_env as RE
    rep = {"robosuite": robosuite_info(), "tasks": {}}
    print("ROBOMIMIC PROBE (handoff §14.192): no IQL, no reward model")
    print(f"(1) robosuite: {rep['robosuite']}")
    for task in RE.TASKS:
        path = RE.dataset_path(task)
        t = rep["tasks"][task] = {"file": path}
        print(f"\n=== {task}: {path}")
        if not os.path.exists(path):
            print("    file not found")
            continue
        ds = RE.qlearning_robomimic(path)
        n, dim = len(ds["rewards"]), int(ds["observations"].shape[1])
        t["loader"] = {"transitions": n, "obs_dim": dim, "act_dim": int(ds["actions"].shape[1]),
                       "terminals": int(ds["terminals"].sum()), "reward_sum": float(ds["rewards"].sum()),
                       "matches_step0": n == STEP0_LEN[task]}
        print(f"(2) loader: {n} transitions ({'=' if n == STEP0_LEN[task] else '!= '}step 0's {STEP0_LEN[task]}); "
              f"obs dim {dim}, action dim {t['loader']['act_dim']}; terminals {t['loader']['terminals']}; "
              f"reward-1 transitions {t['loader']['reward_sum']:.0f}")
        if not rep["robosuite"]["ok"]:
            print("(3)(4) skipped: robosuite is not importable here")
            continue
        try:
            print("(3) demo replay:")
            t["replay"] = replay(task, path, a.demos)
            print("(4)")
            t["env"] = env_check(task, path, dim)
        except Exception as e:                                   # noqa: BLE001
            t["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"    FAILED: {t['error']}")
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "probe.json")
    json.dump(rep, open(p, "w"), indent=1, default=str)
    print(f"\nwritten {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
