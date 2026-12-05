"""robomimic_env.py -- robomimic (robosuite) data and evaluation for IQL (gp_reward-priors HANDOFF
§14.185 step 1's prerequisite; loadings fixed in §14.187 and §14.191; built §14.192).

THE DATASET (`qlearning_robomimic`).  PT's own flattening, so that PT's human-label indices
address the same transitions (§14.187: the only consistent loading):
    demos in FILE order (`list(f["data"].keys())`, h5py's lexicographic order: demo_0, demo_1,
    demo_10, ...), and in each demo the transitions t = 0 .. T-2 (`range(traj_len - 1)`: the
    last step of each demo is dropped, its observation kept only as the last next_observation).
    observation = the concatenation of PT's keys, in PT's order (PT_OBS_KEYS).
    rewards = the dataset's sparse 0/1 success reward; terminals = the dataset's `dones` (they
    mark success steps, §14.187).  Run with drop_terminals (§14.185: success terminals are task
    labels, cleared as on AntMaze).
Verified in the self-test against PT's loop, transcribed from PT's `qlearning_robosuite_dataset`.

THE EVALUATION ENV (`RobomimicEnv`, gym ids `robomimic-{lift,can,square}-mh-v0`).  The robosuite
env the dataset was collected in, rebuilt from the file's own `env_args`; observations flattened
with PT_OBS_KEYS; reward 1 on the step the task is solved (robosuite's `_check_success`), 0
otherwise; the episode ENDS at success or after HORIZON = 500 steps (robomimic's horizon for
these tasks, and PT's).  So an episode's return is 1 for a success and 0 for a failure, and
eval_actor's mean return is the success rate (x100 in the readout).  robosuite is imported only
when an env is built, so the loader works without it.

The dataset file: $ROBOMIMIC_ROOT/<task>/mh/low_dim.hdf5 (default ~/robomimic, §14.186): v0.1.
"""

import json
import os

import numpy as np

try:
    import gym
except ImportError:                     # the analysis Mac has no gym; the box always does.  A minimal
    import types                        # stand-in, so the loader and the env logic self-test here.

    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low, self.high = np.broadcast_to(low, shape or np.shape(low)), np.broadcast_to(high, shape or np.shape(high))
            self.shape = shape or np.shape(low)

    gym = types.SimpleNamespace(Env=object, spaces=types.SimpleNamespace(Box=_Box), envs=None, register=None)

PT_OBS_KEYS = ("object", "robot0_joint_pos", "robot0_joint_pos_cos", "robot0_joint_pos_sin",
               "robot0_joint_vel", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
               "robot0_gripper_qvel")
TASKS = ("lift", "can", "square")
HORIZON = 500


def is_robomimic(env_name):
    return str(env_name).startswith("robomimic-")


def task_of(env_name):
    t = str(env_name).split("-")[1]
    if t not in TASKS:
        raise ValueError(f"unknown robomimic task in {env_name!r}; one of {TASKS}")
    return t


def dataset_path(env_name_or_task):
    t = task_of(env_name_or_task) if is_robomimic(env_name_or_task) else env_name_or_task
    root = os.path.expanduser(os.environ.get("ROBOMIMIC_ROOT", "~/robomimic"))
    return os.path.join(root, t, "mh", "low_dim.hdf5")


def _flat_obs(obs_group_or_dict, keys, sl=slice(None)):
    return np.concatenate([np.asarray(obs_group_or_dict[k][sl], dtype=np.float32).reshape(
        np.asarray(obs_group_or_dict[k][sl]).shape[0], -1) for k in keys], axis=1)


def qlearning_robomimic(path, obs_keys=PT_OBS_KEYS):
    """IQL's dataset dict from a robomimic hdf5, flattened exactly as PT's loader flattens it."""
    import h5py
    obs, nxt, act, rew, done, traj, seg = [], [], [], [], [], [], []
    with h5py.File(path, "r") as f:
        for ep in list(f["data"].keys()):                    # PT: demos = list(f['data'].keys())
            g = f[f"data/{ep}"]
            T = g["actions"].shape[0]
            if T < 2:
                continue
            o = _flat_obs(g["obs"], obs_keys)
            obs.append(o[: T - 1])                             # PT: for i in range(traj_len - 1)
            nxt.append(o[1:T])
            act.append(np.asarray(g["actions"][: T - 1], dtype=np.float32))
            rew.append(np.asarray(g["rewards"][: T - 1], dtype=np.float32))
            done.append(np.asarray(g["dones"][: T - 1]).astype(bool))
            traj.append(np.full(T - 1, int(ep[5:]), dtype=np.int64))   # PT: int(ep[5:])
            seg.append(np.arange(T - 1, dtype=np.int64))
        env_args = f["data"].attrs.get("env_args")
    return {"observations": np.concatenate(obs), "actions": np.concatenate(act),
            "next_observations": np.concatenate(nxt), "rewards": np.concatenate(rew),
            "terminals": np.concatenate(done), "traj_indices": np.concatenate(traj),
            "seg_indices": np.concatenate(seg),
            "env_meta": json.loads(env_args) if env_args is not None else None}


def env_meta(path):
    import h5py
    with h5py.File(path, "r") as f:
        return json.loads(f["data"].attrs["env_args"])


def compat_for_robosuite_1_2():
    """robosuite 1.2.0 (2020) on Python 3.12 / numpy 2 (handoff §14.194): it still uses names those
    removed -- collections.Iterable etc. (moved to collections.abc in Python 3.10) and numpy's
    np.float / np.int / np.bool aliases (removed in numpy 1.24).  Restore them as aliases, only if
    missing, before robosuite is imported.  Adds names; changes nothing that exists."""
    import collections
    import collections.abc
    added = []
    for name in ("Iterable", "Mapping", "MutableMapping", "Sequence", "MutableSequence", "Callable",
                 "Set", "MutableSet", "Hashable"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
            added.append(f"collections.{name}")
    import warnings
    for name, typ in (("float", float), ("int", int), ("bool", bool), ("object", object), ("complex", complex)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                getattr(np, name)
        except AttributeError:
            setattr(np, name, typ)
            added.append(f"np.{name}")
    return added


def activate_robomimic_observables(env):
    """robosuite >= 1.2 computes joint positions and eef velocities but leaves them inactive by
    default; robomimic's own EnvRobosuite switches on every observable whose name contains
    "joint_pos" or "eef_vel", and that is how they are in the robomimic data.  Do the same."""
    names = getattr(env, "observation_names", None)
    if names is None or not hasattr(env, "modify_observable"):
        return []
    on = sorted(n for n in names if "joint_pos" in n or "eef_vel" in n)
    for n in on:
        env.modify_observable(observable_name=n, attribute="active", modifier=True)
    return on


def fresh_observation(env, fallback=None):
    """The env's observation dict recomputed now (robosuite >= 1.2: _get_observations(force_update))."""
    f = getattr(env, "_get_observations", None)
    if f is None:
        return fallback
    for kw in ({"force_update": True}, {}):
        try:
            return f(**kw)
        except TypeError:
            continue
    return fallback


class RobomimicEnv(gym.Env):
    """The dataset's robosuite env with PT's flat observation, a success reward and HORIZON."""

    metadata = {"render.modes": []}

    def __init__(self, task, path=None, horizon=HORIZON, obs_keys=PT_OBS_KEYS, _make=None):
        self.path = path or dataset_path(task)
        self.meta = env_meta(self.path)
        self.obs_keys = tuple(obs_keys)
        self.horizon = int(horizon)
        kw = dict(self.meta.get("env_kwargs", {}))
        kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                  ignore_done=True, reward_shaping=False)
        if _make is None:
            self.compat_added = compat_for_robosuite_1_2()
            import robosuite
            _make = robosuite.make
        self.env = _make(self.meta["env_name"], **kw)
        self.activated = activate_robomimic_observables(self.env)
        low, high = self.env.action_spec
        self.action_space = gym.spaces.Box(np.asarray(low, np.float32), np.asarray(high, np.float32))
        dim = self.reset().shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.t = 0

    def _flat(self, od):
        od = dict(od)
        if "object" not in od and "object-state" in od:           # robosuite's name; robomimic's is "object"
            od["object"] = od["object-state"]
        return np.concatenate([np.asarray(od[k], np.float32).reshape(-1) for k in self.obs_keys])

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed)                                    # robosuite's placement draws use numpy's RNG
        return [seed]

    def reset(self):
        self.t = 0
        od = self.env.reset()
        if activate_robomimic_observables(self.env):            # a hard reset may rebuild the observables
            od = fresh_observation(self.env, od)
        return self._flat(od)

    def step(self, action):
        od, _, _, info = self.env.step(np.asarray(action, np.float64))
        self.t += 1
        success = bool(self.env._check_success())
        info = dict(info or {}, success=success)
        return self._flat(od), float(success), bool(success or self.t >= self.horizon), info

    def close(self):
        try:
            self.env.close()
        except Exception:                                           # noqa: BLE001
            pass


def _registered():
    reg = gym.envs.registry
    return set(reg.keys()) if hasattr(reg, "keys") else set(reg.env_specs)


if gym.register is not None:
    for _t in TASKS:
        _id = f"robomimic-{_t}-mh-v0"
        try:
            if _id not in _registered():
                gym.register(id=_id, entry_point="robomimic_env:RobomimicEnv", kwargs={"task": _t},
                             max_episode_steps=HORIZON)
        except Exception as _e:         # noqa: BLE001  never break an importer over registration
            import warnings
            warnings.warn(f"could not register {_id}: {type(_e).__name__}: {_e}")


def _pt_reference_loop(path, obs_keys=PT_OBS_KEYS):
    """PT's `qlearning_robosuite_dataset` loop, transcribed (JaxPref/reward_transform.py, printed
    verbatim by addsel_step0.py on the box, §14.187) -- for the self-test only."""
    import h5py
    f = h5py.File(path, "r")
    demos = list(f["data"].keys())
    obs_, next_obs_, action_, reward_, done_, traj_idx_, seg_idx_ = [], [], [], [], [], [], []
    for ep in demos:
        ep_grp = f[f"data/{ep}"]
        traj_len = ep_grp["actions"].shape[0]
        for i in range(traj_len - 1):
            total_obs = ep_grp["obs"]
            obs = np.concatenate([total_obs[key][i].tolist() for key in obs_keys], axis=0)
            new_obs = np.concatenate([total_obs[key][i + 1].tolist() for key in obs_keys], axis=0)
            obs_.append(obs)
            next_obs_.append(new_obs)
            action_.append(ep_grp["actions"][i])
            reward_.append(ep_grp["rewards"][i])
            done_.append(bool(ep_grp["dones"][i]))
            traj_idx_.append(int(ep[5:]))
            seg_idx_.append(i)
    f.close()
    return {"observations": np.array(obs_), "actions": np.array(action_), "next_observations": np.array(next_obs_),
            "rewards": np.array(reward_), "terminals": np.array(done_), "traj_indices": np.array(traj_idx_),
            "seg_indices": np.array(seg_idx_)}


def selftest():
    import tempfile
    import h5py
    rng = np.random.default_rng(0)
    dims = {"object": 10, "robot0_joint_pos": 7, "robot0_joint_pos_cos": 7, "robot0_joint_pos_sin": 7,
            "robot0_joint_vel": 7, "robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2,
            "robot0_gripper_qvel": 2, "robot0_eef_vel_lin": 3}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "lift", "mh", "low_dim.hdf5")
        os.makedirs(os.path.dirname(p))
        with h5py.File(p, "w") as f:
            g = f.create_group("data")
            g.attrs["env_args"] = json.dumps({"env_name": "Lift", "type": 1,
                                              "env_kwargs": {"robots": ["Panda"], "control_freq": 20}})
            for i in (0, 1, 2, 10, 11, 100):                    # file order: demo_0, demo_1, demo_10, demo_100, ...
                T = int(rng.integers(5, 12))
                dm = g.create_group(f"demo_{i}")
                for k, n in dims.items():
                    dm.create_dataset(f"obs/{k}", data=rng.normal(0, 1, (T, n)))
                dm["actions"] = rng.uniform(-1, 1, (T, 7))
                r = np.zeros(T)
                r[-3:] = 1
                dm["rewards"], dm["dones"] = r, r.copy()
        mine, ref = qlearning_robomimic(p), _pt_reference_loop(p)
        for k in ref:
            assert np.allclose(np.asarray(mine[k], float), np.asarray(ref[k], float), atol=1e-6), k
        assert mine["observations"].shape[1] == 10 + 7 * 4 + 3 + 4 + 2 + 2          # PT's keys only
        assert list(np.unique(mine["traj_indices"], return_index=True)[0]) == [0, 1, 2, 10, 11, 100]
        assert mine["traj_indices"][0] == 0 and mine["traj_indices"][-1] in (2, 100)
        assert dataset_path("robomimic-can-mh-v0").endswith(os.path.join("can", "mh", "low_dim.hdf5"))
        assert is_robomimic("robomimic-lift-mh-v0") and not is_robomimic("hopper-medium-replay-v2")

        # the env, on a stand-in robosuite env: flat obs, success reward, the episode ends at success or HORIZON
        class Fake:
            action_spec = (-np.ones(7), np.ones(7))

            def __init__(self, name, **kw):
                self.name, self.kw, self.n, self.active = name, kw, 0, set()
                self.observation_names = {k for k in dims if k != "object"} | {"object-state"}

            def modify_observable(self, observable_name, attribute, modifier):
                assert attribute == "active" and modifier is True
                self.active.add(observable_name)

            def _obs(self):
                hidden = {k for k in dims if ("joint_pos" in k or "eef_vel" in k) and k not in self.active}
                od = {k: np.full(n, float(self.n)) for k, n in dims.items() if k != "object" and k not in hidden}
                od["object-state"] = np.full(10, float(self.n))
                return od

            def reset(self):
                self.n = 0
                return self._obs()

            def step(self, a):
                self.n += 1
                return self._obs(), 0.0, False, {}

            def _check_success(self):
                return self.n >= 7

        made = {}

        def mk(name, **kw):
            made["e"] = Fake(name, **kw)
            return made["e"]

        e = RobomimicEnv("lift", path=p, _make=mk)
        assert e.activated == ["robot0_eef_vel_lin", "robot0_joint_pos", "robot0_joint_pos_cos", "robot0_joint_pos_sin"], e.activated
        bare = Fake("Lift")                                        # without activation, robosuite 1.2's failure
        try:
            e._flat(bare.reset())
            raise AssertionError("inactive joint_pos was not missing")
        except KeyError:
            pass
        import collections
        compat_for_robosuite_1_2()
        assert collections.Iterable is __import__("collections.abc").abc.Iterable and np.float is float
        assert made["e"].name == "Lift" and made["e"].kw["ignore_done"] and not made["e"].kw["has_renderer"]
        assert made["e"].kw["robots"] == ["Panda"] and made["e"].kw["reward_shaping"] is False
        o = e.reset()
        assert o.shape == (49,) and e.observation_space.shape == (49,) and (o == 0).all()
        ret, steps = 0.0, 0
        for _ in range(HORIZON + 5):
            o, r, dn, info = e.step(np.zeros(7))
            ret += r
            steps += 1
            if dn:
                break
        assert steps == 7 and ret == 1.0 and info["success"] and o[0] == 7.0     # ends at success, return 1
        e2 = RobomimicEnv("lift", path=p, horizon=4, _make=mk)
        e2.reset()
        rs = [e2.step(np.zeros(7)) for _ in range(4)]
        assert [x[2] for x in rs] == [False, False, False, True] and sum(x[1] for x in rs) == 0.0   # horizon, failure
        if gym.register is not None:
            assert "robomimic-lift-mh-v0" in _registered()
    print("selftest OK")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
