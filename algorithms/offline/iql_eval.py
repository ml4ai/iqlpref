# source: https://github.com/gwthomas/IQL-PyTorch
# https://arxiv.org/pdf/2110.06169.pdf
#
# iql_eval.py — seed-tied reward-model variant of iql.py.
#
# Identical to iql.py except that the reward-model directory is derived from the
# training ``seed`` instead of being a fixed path.  The antmaze eval reward-model
# training scripts (run_{bnn,mr,pt}_training_antmaze_eval.py) write each run to a
# deterministic, per-seed directory ``{OUT_DIR}_{seed}``.  Here you pass that
# ``{OUT_DIR}`` base as ``reward_model_root`` and iql_eval appends ``_{seed}``,
# guaranteeing the IQL global seed and the reward model it evaluates always match.
#
# Set ``reward_model_root`` (not ``reward_model_path``) in the sweeps.  If both are
# given, ``reward_model_root`` wins.  All other behaviour is unchanged from iql.py.
import copy
import os
import random
import re
import sys
import uuid
import warnings
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import d4rl
import gym
import numpy as np
import pyrallis
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
import yaml
from torch.distributions import Normal
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../gp_reward-priors")
)
import contextlib
import glob as _glob
import shutil
import tempfile

import reward_label_cache as _rlc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:                    # registers robomimic-{lift,can,square}-mh-v0 (handoff §14.192).  Guarded: a
    import robomimic_env  # noqa: E402  robomimic problem must never break a D4RL (AntMaze) run.
except Exception as _e:  # noqa: BLE001
    robomimic_env = None
    warnings.warn(f"robomimic support unavailable ({type(_e).__name__}: {_e}); D4RL runs are unaffected")

from optbnn.bnn.nets.mlp import MLP as RewardMLP
from optbnn.bnn.nets.pref_trans import PT as RewardPT
from optbnn.bnn.nets.nmr import NMR as RewardNMR

TensorBatch = List[torch.Tensor]


EXP_ADV_MAX = 100.0
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


@dataclass
class TrainConfig:
    # wandb project name
    project: str = "IQL-pref"
    # wandb group name
    group: str = "IQL-D4RL"
    # wandb run name
    name: str = "IQL"
    # training dataset and evaluation environment
    env: str = "halfcheetah-medium-expert-v2"
    # discount factor
    discount: float = 0.99
    # coefficient for the target critic Polyak's update
    tau: float = 0.005
    # actor update inverse temperature, similar to AWAC
    # small beta -> BC, big beta -> maximizing Q-value
    beta: float = 3.0
    # coefficient for asymmetric critic loss
    iql_tau: float = 0.7
    # whether to use deterministic actor
    iql_deterministic: bool = False
    # total gradient updates during training
    max_timesteps: int = int(1e6)
    # maximum size of the replay buffer
    buffer_size: int = 2_000_000
    # training batch size
    batch_size: int = 256
    # whether to normalize states
    normalize: bool = True
    # whether to normalize reward (like in IQL) (0 is none, other integers lead to different types of normalizations)
    normalize_reward: int = 0
    # How return_reward_range cuts the dataset into "trajectories" for normalization
    # indices 2-7 (handoff §14.82).  "terminals" (the original; every run before §14.82):
    # at every terminal or every 1000 steps.  On antmaze the terminals ARE the goal
    # arrivals, so at indices 6-7 -- whose per-transition offset is min_ret / trajectory
    # length -- consecutive goal steps become length-1 segments with a large bonus, and
    # the goal leaks into the reward even under drop_terminals.  "length": cut every 1000
    # steps only (no terminal information; leak-free).
    return_range_split: str = "terminals"
    # Gauge fixing for LEARNED reward models (handoff HANDOFF_HP_SELECTION.md
    # section 5.1).  A preference-trained reward is only identified up to an
    # additive constant -- Bradley-Terry depends on Phi_1 - Phi_2, so f and
    # f + c fit the data identically -- but IQL is NOT invariant to that
    # constant on antmaze, because episodes terminate at the goal and truncate
    # at 1000 steps, so a constant accumulates differently by
    # time-to-termination and does not cancel from the advantage.  Left
    # unfixed, the level of every learned reward field is an arbitrary sampler
    # artefact, it is not reproducible across seeds, and a CVaR-vs-mean
    # comparison confounds conservative shaping with a global downward shift.
    #   "max0" — subtract max(r) so all rewards are <= 0 and the best
    #            state-action sits at 0.  The closest analogue of the antmaze
    #            task reward convention (-1/0), where every step is a penalty.
    #   "mean0" — subtract mean(r).
    #   "none"  — leave the level alone (pre-2026-08-30 behaviour).
    # Applied to MR, PT and BNN identically, BEFORE modify_reward, and NEVER to
    # the D4RL oracle reward, whose 0/1 level is the task definition (gauging it
    # would silently reproduce normalize_reward=1 and double-apply with it).
    # This is gauge fixing, not hyperparameter selection: the offset is
    # unidentified by the likelihood, so pinning it changes nothing the data
    # constrains.  It must stay identical across families or it breaks the
    # cross-family comparability it exists to protect.
    gauge_reward: str = "max0"
    # ---- CONTROLS (handoff §13.14).  Both OFF by default. ----------------
    # antmaze's D4RL `terminals` are exactly the goal arrivals (§13.13.1), so a
    # terminal tells IQL where the goal is whatever the reward says.
    #   drop_terminals    zero every terminal AFTER the reward is built, gauged
    #                     and normalized (so the normalization constants are the
    #                     anchor's), leaving the reward as the only goal signal.
    #   heuristic_reward  "path_length": the reward of a transition is the torso
    #                     displacement ||xy' - xy|| (raw, before state
    #                     normalization).  No reward model; gauged like a learned
    #                     reward.  The policy-level twin of Chapter 3's
    #                     trivial-heuristic floor.
    #   trivial_reward    (handoff §14.2 item 2; Shin et al. 2023's references)
    #                     "zero": 0 on every transition.  "mean": the task
    #                     reward's mean over this offline dataset, on every
    #                     transition.  No reward model, NOT gauged, and only at
    #                     normalize_reward 0.  With terminals a positive constant
    #                     makes ending an episode bad and zero makes it neutral,
    #                     so these also check the sign effect of §13.14.2.
    drop_terminals: bool = False
    heuristic_reward: Optional[str] = None
    trivial_reward: Optional[str] = None
    # trivial_task_scale (handoff §14.196): 0 (default, every run before §14.196) = the "mean"
    # constant is the RAW task reward's mean.  k > 0 = the mean of the task reward AFTER
    # modify_reward at index k, so the constant sits on the scale the task-reward run trains on
    # (locomotion: 1000 / (max return - min return), §14.185).  normalize_reward stays 0 for the
    # trivial run itself (a zero reward has no return range).  Ignored for "zero".
    trivial_task_scale: int = 0
    # Log every evaluation episode's FINAL torso (x, y), raw (un-normalized), its
    # success and length, to final_positions.csv in the wandb run (§13.14.14).
    # Diagnostic only; OFF by default.
    log_final_positions: bool = False
    # V-critic function learning rate
    vf_lr: float = 3e-4
    # Q-critic learning rate
    qf_lr: float = 3e-4
    # actor learning rate
    actor_lr: float = 3e-4
    #  where to use dropout for policy network, optional
    actor_dropout: Optional[float] = None
    # how often to push metrics to wandb (steps)
    log_freq: int = 250
    # evaluation frequency, will evaluate every eval_freq training steps
    eval_freq: int = int(5e3)
    # number of episodes to run during evaluation
    n_episodes: int = 10
    # path for checkpoints saving, optional
    checkpoints_path: Optional[str] = None
    load_model: str = ""
    # file name for loading a reward model, optional
    reward_model_path: str = ""
    # Base output dir of the per-seed reward-model training run, WITHOUT the
    # trailing ``_{seed}`` (e.g. ".../exp/reward_learning/antmaze_medium_play_bnn_eval").
    # When set, the actual reward_model_path is derived in __post_init__ as
    # ``{reward_model_root}_{seed}`` so the IQL seed and the reward model always
    # match.  Takes precedence over reward_model_path when both are given.
    reward_model_root: Optional[str] = None
    # The normalization test (handoff §14.104, §14.108) reuses Study 1's reward models 0-10
    # on NEW IQL seeds 50-60: the model loaded is ``{reward_model_root}_{seed - offset}``.  An
    # offset (not a second seed) so that one fixed value per sweep pairs model s with IQL seed
    # s + offset under a grid over seeds.  0, the default, is Study 1's loading exactly.
    reward_model_seed_offset: int = 0
    # required for when loading a reward model. If ==1 then MR, if >1 then PT
    query_length: int = 1
    # Sequence-model labeller version (handoff §14.10).  Must be 2 whenever
    # query_length > 1: version 2 is the fixed window builder of
    # qlearning_dataset_pt.  A PT run that does not declare it is refused, so an
    # old sweep file can never run, and a box without the fix rejects the key.
    seq_labeller: Optional[int] = None
    # set True when reward_model_path points to a BNN (fSGHMC) posterior save dir
    bnn_reward_model: bool = False
    # NMR (LSTM) sequence reward model (handoff §14.2 item 1): labelled through the
    # same fixed window labeller as PT (qlearning_dataset_pt, last step of each
    # query_length window), as the PT repository labels its NMR.
    nmr_reward_model: bool = False
    # CVaR risk level α ∈ [0,1): r̃(s,a) = mean of worst (1-α) fraction of posterior samples
    # higher α = more conservative; α=0.95 averages the worst 5% (recommended starting point)
    # α=0.0 disables conservatism entirely and returns the plain posterior mean reward
    bnn_alpha: float = 0.95
    # BNN posterior samples S used for CVaR; tail has (1-α)·S samples — target ≥ 30 tail samples
    # e.g. α=0.95 needs S≥600 for 30 tail samples; default 500 is safe for α≤0.90
    bnn_n_samples: int = 500
    # set True when reward_model_path points to an MR run dir holding a snapshot
    # ensemble (the per-epoch checkpoint_*.pt files written by run_mr_training.py)
    mr_ensemble: bool = False
    # CVaR risk level α ∈ [0,1) over the snapshot ensemble, as for bnn_alpha.
    # Ensembles are small (S ≈ epochs), so the tail is coarse: with S=10, any
    # α ≥ 0.9 selects a single snapshot, i.e. the worst-case member.
    # α=0.0 averages every snapshot (plain ensemble mean).
    mr_alpha: float = 0.95
    # Item F (handoff 4.3.114): centre each posterior draw before the CVaR
    # reduction, so the per-transition tail selection is driven by the
    # IDENTIFIED reward shape rather than by the draw's unidentified additive
    # constant -- which gauge_reward() overwrites a few lines later anyway.
    # DEFAULT FALSE so every result produced before 2026-09-18 reproduces
    # bit-identically; the round-5 configs set it True.  Applies to BOTH the BNN
    # posterior and the MR snapshot ensemble, or handoff 3.1's cross-family
    # comparability breaks.  MUST match the selection side's centre_draws.
    centre_draws: bool = False
    # skip checkpoint_{epoch}.pt with epoch < mr_burn_in; 0 keeps every snapshot.
    # checkpoint_0.pt is saved before any gradient step, so a burn-in of at least
    # 1 is usually wanted — undertrained snapshots otherwise dominate the CVaR tail.
    mr_burn_in: int = 0
    # training random seed
    seed: int = 0
    # training device
    device: str = "cuda"

    def __post_init__(self):
        self.name = f"{self.name}-{self.env}-{str(uuid.uuid4())[:8]}"
        if self.checkpoints_path is not None:
            self.checkpoints_path = os.path.join(self.checkpoints_path, self.name)
        # Tie the reward-model directory to the training seed: the eval training
        # scripts write each run to a deterministic "{root}_{seed}" directory.
        if self.reward_model_root:
            model_seed = self.seed - self.reward_model_seed_offset
            if model_seed < 0:
                raise ValueError(f"seed {self.seed} - reward_model_seed_offset {self.reward_model_seed_offset} < 0")
            self.reward_model_path = f"{self.reward_model_root}_{model_seed}"
        elif self.reward_model_seed_offset:
            raise ValueError("reward_model_seed_offset needs reward_model_root")
        if self.heuristic_reward is not None:
            if self.heuristic_reward != "path_length":
                raise ValueError(f"heuristic_reward must be 'path_length', got {self.heuristic_reward!r}")
            if self.reward_model_path:
                raise ValueError("heuristic_reward and a reward model are mutually exclusive")
        if self.nmr_reward_model and (self.query_length <= 1 or self.bnn_reward_model or self.mr_ensemble):
            raise ValueError("nmr_reward_model needs query_length > 1 (its window) and excludes "
                             "bnn_reward_model and mr_ensemble")
        # seq_labeller 2: the fixed windows (§14.10), loader assuming 4 PT heads;
        # seq_labeller 3: also the PT head count read correctly (§14.28).  2 stays
        # valid for a 4-head PT (and for NMR, which has no heads); train() refuses it
        # for any other PT.
        if self.query_length > 1 and self.seq_labeller not in (2, 3):
            raise ValueError("a sequence reward model (query_length > 1) needs seq_labeller 2 or 3, "
                             f"the fixed labeller (HANDOFF §14.10, §14.28); got {self.seq_labeller!r}")
        if self.trivial_reward is not None:
            if self.trivial_reward not in ("zero", "mean"):
                raise ValueError(f"trivial_reward must be 'zero' or 'mean', got {self.trivial_reward!r}")
            if self.reward_model_path or self.heuristic_reward is not None:
                raise ValueError("trivial_reward excludes a reward model and heuristic_reward")
            if self.normalize_reward != 0:
                raise ValueError("trivial_reward runs at normalize_reward 0 only (§14.2 item 2), "
                                 f"got {self.normalize_reward}")


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.lerp_(sp.data, tau)


def compute_mean_std(states: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    mean = states.mean(0)
    std = states.std(0) + eps
    return mean, std


def normalize_states(states: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (states - mean) / std


def wrap_env(
    env: gym.Env,
    state_mean: Union[np.ndarray, float] = 0.0,
    state_std: Union[np.ndarray, float] = 1.0,
    reward_scale: float = 1.0,
) -> gym.Env:
    # PEP 8: E731 do not assign a lambda expression, use a def
    def normalize_state(state):
        return (
            state - state_mean
        ) / state_std  # epsilon should be already added in std.

    def scale_reward(reward):
        # Please be careful, here reward is multiplied by scale!
        return reward_scale * reward

    env = gym.wrappers.TransformObservation(env, normalize_state)
    if reward_scale != 1.0:
        env = gym.wrappers.TransformReward(env, scale_reward)
    return env


class ReplayBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int,
        device: str = "cpu",
    ):
        self._buffer_size = buffer_size
        self._pointer = 0
        self._size = 0

        self._states = torch.zeros(
            (buffer_size, state_dim), dtype=torch.float32, device=device
        )
        self._actions = torch.zeros(
            (buffer_size, action_dim), dtype=torch.float32, device=device
        )
        self._rewards = torch.zeros((buffer_size, 1), dtype=torch.float32, device=device)
        self._next_states = torch.zeros(
            (buffer_size, state_dim), dtype=torch.float32, device=device
        )
        self._dones = torch.zeros((buffer_size, 1), dtype=torch.float32, device=device)
        self._device = device

    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.float32, device=self._device)

    # Loads data in d4rl format, i.e. from Dict[str, np.array].
    def load_d4rl_dataset(self, data: Dict[str, np.ndarray]):
        if self._size != 0:
            raise ValueError("Trying to load data into non-empty replay buffer")
        n_transitions = data["observations"].shape[0]
        if n_transitions > self._buffer_size:
            raise ValueError(
                "Replay buffer is smaller than the dataset you are trying to load!"
            )
        self._states[:n_transitions] = self._to_tensor(data["observations"])
        self._actions[:n_transitions] = self._to_tensor(data["actions"])
        self._rewards[:n_transitions] = self._to_tensor(data["rewards"][..., None])
        self._next_states[:n_transitions] = self._to_tensor(data["next_observations"])
        self._dones[:n_transitions] = self._to_tensor(data["terminals"][..., None])
        self._size += n_transitions
        self._pointer = min(self._size, n_transitions)

        print(f"Dataset size: {n_transitions}")

    def sample(self, batch_size: int) -> TensorBatch:
        indices = torch.randint(
            0, min(self._size, self._pointer), (batch_size,), device=self._device
        )
        return [
            self._states[indices],
            self._actions[indices],
            self._rewards[indices],
            self._next_states[indices],
            self._dones[indices],
        ]

    def add_transition(self):
        # Use this method to add new data into the replay buffer during fine-tuning.
        # I left it unimplemented since now we do not do fine-tuning.
        raise NotImplementedError


def set_seed(
    seed: int, env: Optional[gym.Env] = None, deterministic_torch: bool = False
):
    if env is not None:
        env.seed(seed)
        env.action_space.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic_torch)


def wandb_init(config: dict) -> None:
    wandb.init(
        config=config,
        project=config["project"],
        group=config["group"],
        name=config["name"],
        id=str(uuid.uuid4()),
    )
    # wandb.run.save()


def _make_eval_env(
    env_name: str,
    state_mean: Union[np.ndarray, float],
    state_std: Union[np.ndarray, float],
    seed: int,
) -> gym.Env:
    e = gym.make(env_name)
    e = wrap_env(e, state_mean=state_mean, state_std=state_std)
    e.seed(seed)
    return e


@contextlib.contextmanager
def _private_tempdir(prefix: str = "iql_eval_env_"):
    """Route ``tempfile`` into a private directory while the eval envs are built.

    D4RL's maze envs write each maze layout to ``tempfile.mkstemp(...)``'s ``.xml`` and
    never delete it.  Every eval builds 25 envs, so the files piled up in /tmp until the
    box's root filesystem filled and every eval worker died at start (handoff §14.72:
    16.8M files, 221 GB, 2026-10-31).  The worker processes fork INSIDE this block and
    inherit ``tempfile.tempdir``, so their files land here too.  The parent's setting is
    restored as soon as the block ends, and the directory is returned for removal once
    the envs are closed.  Only where a throwaway file lives changes; results do not.
    """
    d = tempfile.mkdtemp(prefix=prefix)
    old = tempfile.tempdir
    tempfile.tempdir = d
    try:
        yield d
    finally:
        tempfile.tempdir = old


@torch.inference_mode()
def eval_actor(
    env_name: str,
    actor: nn.Module,
    max_action: float,
    state_mean: Union[np.ndarray, float],
    state_std: Union[np.ndarray, float],
    device: str,
    n_episodes: int,
    seed: int,
    n_envs: int = 25,
    return_final: bool = False,
):
    """Evaluate the actor over ``n_episodes`` parallel episodes.

    Returns
    -------
    scores : np.ndarray, shape (n_episodes,)
        Undiscounted episode returns.
    steps_to_goal : List[int]
        For goal-conditioned envs (antmaze), the number of environment steps
        taken in each *successful* episode (one where the goal was reached, i.e.
        a reward of 1 was received).  Empty for non-antmaze envs or when no
        episode reached the goal.
    finals : List[(x, y, success, length)], only when ``return_final``: each
        episode's final torso (x, y), un-normalized, from the terminal
        observation the vector env reports (falling back to the last pre-step
        observation, one step earlier, where it reports none).
    """
    is_antmaze = "antmaze" in env_name.lower()
    n_envs = min(n_envs, n_episodes)
    env_fns = [
        partial(_make_eval_env, env_name, state_mean, state_std, seed + i)
        for i in range(n_envs)
    ]
    with _private_tempdir() as env_tmp:          # the maze XMLs (see _private_tempdir)
        try:
            vec_env = gym.vector.AsyncVectorEnv(env_fns)
        except BaseException:
            shutil.rmtree(env_tmp, ignore_errors=True)
            raise
    actor.eval()

    obs = vec_env.reset()  # (n_envs, obs_dim)
    ep_rewards = np.zeros(n_envs, dtype=np.float64)
    ep_steps = np.zeros(n_envs, dtype=np.int64)
    completed: List[float] = []
    steps_to_goal: List[int] = []
    finals: List[Tuple[float, float, int, int]] = []
    _mean = np.asarray(state_mean, dtype=np.float64)
    _std = np.asarray(state_std, dtype=np.float64)

    def _final_obs(infos, i, prev):
        # gym < 0.24: tuple of per-env dicts; gym >= 0.24: dict of arrays.
        keys = ("terminal_observation", "final_observation")
        if isinstance(infos, dict):
            for k in keys:
                if k in infos and infos[k][i] is not None:
                    return np.asarray(infos[k][i], dtype=np.float64)
        elif infos is not None:
            for k in keys:
                if k in infos[i]:
                    return np.asarray(infos[i][k], dtype=np.float64)
        return np.asarray(prev, dtype=np.float64)

    try:
        while len(completed) < n_episodes:
            states_t = torch.tensor(obs, dtype=torch.float32, device=device)
            policy_out = actor(states_t)
            if isinstance(policy_out, torch.distributions.Distribution):
                actions = (
                    torch.clamp(max_action * policy_out.mean, -max_action, max_action)
                    .cpu()
                    .numpy()
                )
            else:
                actions = (
                    torch.clamp(policy_out * max_action, -max_action, max_action)
                    .cpu()
                    .numpy()
                )

            prev_obs = obs
            obs, rewards, dones, infos = vec_env.step(actions)

            ep_rewards += rewards
            ep_steps += 1

            for i in range(n_envs):
                if dones[i]:
                    # Antmaze: a goal-reaching episode receives a sparse reward
                    # of 1 (and 0 otherwise), so a positive return means success.
                    if is_antmaze and ep_rewards[i] > 0.5:
                        steps_to_goal.append(int(ep_steps[i]))
                    if return_final:
                        raw = _final_obs(infos, i, prev_obs[i]) * _std + _mean
                        finals.append((float(raw[0]), float(raw[1]),
                                       int(ep_rewards[i] > 0.5), int(ep_steps[i])))
                    completed.append(float(ep_rewards[i]))
                    ep_rewards[i] = 0.0
                    ep_steps[i] = 0
                    if len(completed) >= n_episodes:
                        break
    finally:
        vec_env.close()
        shutil.rmtree(env_tmp, ignore_errors=True)

    actor.train()
    if return_final:
        return np.asarray(completed[:n_episodes]), steps_to_goal, finals[:n_episodes]
    return np.asarray(completed[:n_episodes]), steps_to_goal


def return_reward_range(dataset, max_episode_steps, cut_at_terminals=True):
    """cut_at_terminals=False (return_range_split "length", §14.82): segments end every
    max_episode_steps steps only, so no terminal (goal) information enters trj_lens."""
    returns, lengths = [], []
    ep_ret, ep_len = 0.0, 0
    i = 0
    trj_lens = np.zeros(dataset["rewards"].shape[0])
    for j, (r, d) in enumerate(zip(dataset["rewards"], dataset["terminals"])):
        ep_ret += float(r)
        ep_len += 1
        trj_lens[i : j + 1] = ep_len
        if (d and cut_at_terminals) or ep_len == max_episode_steps:
            i = j + 1
            returns.append(ep_ret)
            lengths.append(ep_len)
            ep_ret, ep_len = 0.0, 0
    lengths.append(ep_len)  # but still keep track of number of steps
    assert sum(lengths) == len(dataset["rewards"])
    return min(returns), max(returns), trj_lens


def gauge_reward(dataset, mode):
    """Pin the unidentified additive constant of a LEARNED reward field.

    See TrainConfig.gauge_reward and handoff section 5.1.  Call only when the
    rewards came from a reward model, never on the D4RL oracle reward, and
    always BEFORE modify_reward -- indices 0-5 of that grid pass the offset
    through (4/5 amplify it by roughly the trajectory length), so the level has
    to be settled first.

    Returns the constant subtracted, for logging.
    """
    if mode in (None, "", "none"):
        return 0.0
    r = np.asarray(dataset["rewards"], dtype=np.float64)
    if mode == "max0":
        c = float(r.max())
    elif mode == "mean0":
        c = float(r.mean())
    else:
        raise ValueError(
            f"gauge_reward must be one of 'max0', 'mean0', 'none'; got {mode!r}"
        )
    dataset["rewards"] = (r - c).astype(dataset["rewards"].dtype)
    return c


def heuristic_rewards(dataset, mode="path_length"):
    """Per-transition heuristic reward from RAW observations (handoff §13.14).

    path_length: ||xy' - xy||, the torso displacement of the step.  obs[:, :2]
    is the antmaze torso (x, y).  The per-segment sum of this is the statistic
    of Chapter 3's trivial-heuristic floor (§13.13)."""
    if mode != "path_length":
        raise ValueError(f"unknown heuristic reward {mode!r}")
    o = np.asarray(dataset["observations"])[:, :2]
    n = np.asarray(dataset["next_observations"])[:, :2]
    return np.linalg.norm(n - o, axis=1).astype(np.float32)


def trivial_rewards(dataset, mode, mean_value=None):
    """Constant per-transition reward (handoff §14.2 item 2), from the dataset's
    own task reward: "zero" -> 0, "mean" -> its mean over every transition (or
    ``mean_value``, the rescaled task reward's mean, §14.196)."""
    r = np.asarray(dataset["rewards"], dtype=np.float32)
    if mode == "zero":
        c = 0.0
    elif mode == "mean":
        c = float(r.mean()) if mean_value is None else float(mean_value)
    else:
        raise ValueError(f"unknown trivial reward {mode!r}")
    return np.full_like(r, c, dtype=np.float32), c


_return_reward_range = return_reward_range


def modify_reward(dataset, env_name, normalize_reward, max_episode_steps=1000, split="terminals"):
    if split not in ("terminals", "length"):
        raise ValueError(f"return_range_split must be 'terminals' or 'length', got {split!r}")
    # every return_reward_range below cuts at terminals unless split == "length" (§14.82)
    return_reward_range = partial(_return_reward_range, cut_at_terminals=(split == "terminals"))
    if any(s in env_name for s in ("halfcheetah", "hopper", "walker2d")):
        min_ret, max_ret, _ = return_reward_range(dataset, max_episode_steps)
        dataset["rewards"] /= max_ret - min_ret
        dataset["rewards"] *= max_episode_steps
    elif "antmaze" in env_name:
        if normalize_reward == 1:
            dataset["rewards"] -= 1.0
        elif normalize_reward == 2:
            min_ret, max_ret, _ = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
        elif normalize_reward == 3:
            min_ret, max_ret, _ = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
            dataset["rewards"] -= 1.0
        elif normalize_reward == 4:
            min_ret, max_ret, _ = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] -= min_ret
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
        elif normalize_reward == 5:
            min_ret, max_ret, _ = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] -= min_ret
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
            dataset["rewards"] -= 1.0
        elif normalize_reward == 6:
            min_ret, max_ret, trj_lens = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] -= min_ret / trj_lens
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
        else:
            min_ret, max_ret, trj_lens = return_reward_range(dataset, max_episode_steps)
            dataset["rewards"] -= min_ret / trj_lens
            dataset["rewards"] /= max_ret - min_ret
            dataset["rewards"] *= max_episode_steps
            dataset["rewards"] -= 1.0


def asymmetric_l2_loss(u: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.mean(torch.abs(tau - (u < 0).float()) * u**2)


class Squeeze(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(dim=self.dim)


class MLP(nn.Module):
    def __init__(
        self,
        dims,
        activation_fn: Callable[[], nn.Module] = nn.ReLU,
        output_activation_fn: Callable[[], nn.Module] = None,
        squeeze_output: bool = False,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        n_dims = len(dims)
        if n_dims < 2:
            raise ValueError("MLP requires at least two dims (input and output)")

        layers = []
        for i in range(n_dims - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(activation_fn())

            if dropout is not None:
                layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(dims[-2], dims[-1]))
        if output_activation_fn is not None:
            layers.append(output_activation_fn())
        if squeeze_output:
            if dims[-1] != 1:
                raise ValueError("Last dim must be 1 when squeezing")
            layers.append(Squeeze(-1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianPolicy(nn.Module):
    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        max_action: float,
        hidden_dim: int = 256,
        n_hidden: int = 2,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.net = MLP(
            [state_dim, *([hidden_dim] * n_hidden), act_dim],
            output_activation_fn=nn.Tanh,
            dropout=dropout,
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim, dtype=torch.float32))
        self.max_action = max_action

    def forward(self, obs: torch.Tensor) -> Normal:
        mean = self.net(obs)
        std = torch.exp(self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX))
        return Normal(mean, std)

    @torch.inference_mode()
    def act(self, state: np.ndarray, device: str = "cpu"):
        state = torch.tensor(state.reshape(1, -1), device=device, dtype=torch.float32)
        dist = self(state)
        action = dist.mean if not self.training else dist.sample()
        action = torch.clamp(self.max_action * action, -self.max_action, self.max_action)
        return action.cpu().data.numpy().flatten()


class DeterministicPolicy(nn.Module):
    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        max_action: float,
        hidden_dim: int = 256,
        n_hidden: int = 2,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.net = MLP(
            [state_dim, *([hidden_dim] * n_hidden), act_dim],
            output_activation_fn=nn.Tanh,
            dropout=dropout,
        )
        self.max_action = max_action

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.inference_mode()
    def act(self, state: np.ndarray, device: str = "cpu"):
        state = torch.tensor(state.reshape(1, -1), device=device, dtype=torch.float32)
        return (
            torch.clamp(self(state) * self.max_action, -self.max_action, self.max_action)
            .cpu()
            .data.numpy()
            .flatten()
        )


class TwinQ(nn.Module):
    def __init__(
        self, state_dim: int, action_dim: int, hidden_dim: int = 256, n_hidden: int = 2
    ):
        super().__init__()
        dims = [state_dim + action_dim, *([hidden_dim] * n_hidden), 1]
        self.q1 = MLP(dims, squeeze_output=True)
        self.q2 = MLP(dims, squeeze_output=True)

    def both(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], 1)
        return self.q1(sa), self.q2(sa)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.min(*self.both(state, action))


class ValueFunction(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256, n_hidden: int = 2):
        super().__init__()
        dims = [state_dim, *([hidden_dim] * n_hidden), 1]
        self.v = MLP(dims, squeeze_output=True)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.v(state)


class ImplicitQLearning:
    def __init__(
        self,
        max_action: float,
        actor: nn.Module,
        actor_optimizer: torch.optim.Optimizer,
        q_network: nn.Module,
        q_optimizer: torch.optim.Optimizer,
        v_network: nn.Module,
        v_optimizer: torch.optim.Optimizer,
        iql_tau: float = 0.7,
        beta: float = 3.0,
        max_steps: int = 1000000,
        discount: float = 0.99,
        tau: float = 0.005,
        device: str = "cpu",
    ):
        self.max_action = max_action
        self.qf = q_network
        self.q_target = copy.deepcopy(self.qf).requires_grad_(False).to(device)
        self.vf = v_network
        self.actor = actor
        self.v_optimizer = v_optimizer
        self.q_optimizer = q_optimizer
        self.actor_optimizer = actor_optimizer
        self.actor_lr_schedule = CosineAnnealingLR(self.actor_optimizer, max_steps)
        self.iql_tau = iql_tau
        self.beta = beta
        self.discount = discount
        self.tau = tau

        self.total_it = 0
        self.device = device
        self._device_type = device.split(":")[0]

    def _update_v(self, observations, actions, log_dict) -> torch.Tensor:
        # Update value function
        with torch.no_grad():
            target_q = self.q_target(observations, actions)

        v = self.vf(observations)
        adv = target_q - v
        v_loss = asymmetric_l2_loss(adv, self.iql_tau)
        log_dict["value_loss"] = v_loss.item()
        self.v_optimizer.zero_grad(set_to_none=True)
        v_loss.backward()
        self.v_optimizer.step()
        return adv

    def _update_q(
        self,
        next_v: torch.Tensor,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        terminals: torch.Tensor,
        log_dict: Dict,
    ):
        targets = rewards + (1.0 - terminals.float()) * self.discount * next_v.detach()
        qs = self.qf.both(observations, actions)
        q_loss = sum(F.mse_loss(q, targets) for q in qs) / len(qs)
        log_dict["q_loss"] = q_loss.item()
        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_optimizer.step()

        # Update target Q network
        soft_update(self.q_target, self.qf, self.tau)

    def _update_policy(
        self,
        adv: torch.Tensor,
        observations: torch.Tensor,
        actions: torch.Tensor,
        log_dict: Dict,
    ):
        exp_adv = torch.exp(self.beta * adv.detach()).clamp(max=EXP_ADV_MAX)
        policy_out = self.actor(observations)
        if isinstance(policy_out, torch.distributions.Distribution):
            bc_losses = -policy_out.log_prob(actions).sum(-1, keepdim=False)
        elif torch.is_tensor(policy_out):
            if policy_out.shape != actions.shape:
                raise RuntimeError("Actions shape missmatch")
            bc_losses = torch.sum((policy_out - actions) ** 2, dim=1)
        else:
            raise NotImplementedError
        policy_loss = torch.mean(exp_adv * bc_losses)
        log_dict["actor_loss"] = policy_loss.item()
        self.actor_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.actor_optimizer.step()
        self.actor_lr_schedule.step()

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        (
            observations,
            actions,
            rewards,
            next_observations,
            dones,
        ) = batch
        log_dict = {}

        with torch.amp.autocast(self._device_type, dtype=torch.bfloat16):
            with torch.no_grad():
                next_v = self.vf(next_observations)
            # Update value function
            adv = self._update_v(observations, actions, log_dict)
            rewards = rewards.squeeze(dim=-1)
            dones = dones.squeeze(dim=-1)
            # Update Q function
            self._update_q(next_v, observations, actions, rewards, dones, log_dict)
            # Update actor
            self._update_policy(adv, observations, actions, log_dict)

        return log_dict

    def state_dict(self) -> Dict[str, Any]:
        return {
            "qf": self.qf.state_dict(),
            "q_optimizer": self.q_optimizer.state_dict(),
            "vf": self.vf.state_dict(),
            "v_optimizer": self.v_optimizer.state_dict(),
            "actor": self.actor.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "actor_lr_schedule": self.actor_lr_schedule.state_dict(),
            "total_it": self.total_it,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.qf.load_state_dict(state_dict["qf"])
        self.q_optimizer.load_state_dict(state_dict["q_optimizer"])
        self.q_target = copy.deepcopy(self.qf)

        self.vf.load_state_dict(state_dict["vf"])
        self.v_optimizer.load_state_dict(state_dict["v_optimizer"])

        self.actor.load_state_dict(state_dict["actor"])
        self.actor_optimizer.load_state_dict(state_dict["actor_optimizer"])
        self.actor_lr_schedule.load_state_dict(state_dict["actor_lr_schedule"])

        self.total_it = state_dict["total_it"]


def qlearning_dataset_mr(env, r_model, dataset=None, terminate_on_end=False, **kwargs):
    if dataset is None:
        dataset = env.get_dataset(**kwargs)

    N = dataset["rewards"].shape[0]
    use_timeouts = "timeouts" in dataset
    obs_all = dataset["observations"].astype(np.float32)
    act_all = dataset["actions"].astype(np.float32)

    # Single pass to build the keep mask and track episode steps.
    keep = np.ones(N - 1, dtype=bool)
    ep = 0
    for i in range(N - 1):
        done_bool = bool(dataset["terminals"][i])
        final = (
            bool(dataset["timeouts"][i])
            if use_timeouts
            else ep == env._max_episode_steps - 1
        )
        if (not terminate_on_end) and final:
            keep[i] = False
            ep = 0
            continue
        if done_bool or final:
            ep = 0
        ep += 1

    # One batched forward pass for all N-1 transitions.
    device = next(r_model.parameters()).device
    obs_act = np.concatenate([obs_all[:-1], act_all[:-1]], axis=1)
    with torch.inference_mode():
        all_rewards = (
            r_model(torch.from_numpy(obs_act).to(device)).squeeze(-1).cpu().numpy()
        )

    return {
        "observations": obs_all[:-1][keep],
        "actions": act_all[:-1][keep],
        "next_observations": obs_all[1:][keep],
        "rewards": all_rewards[keep],
        "terminals": dataset["terminals"][:-1][keep],
    }


def empirical_cvar(samples: np.ndarray, alpha: float) -> float:
    """Compute CVaR_alpha from BNN posterior reward samples at a single (s, a).

    CVaR_alpha is the expected reward in the worst (1-alpha) fraction of the
    posterior predictive distribution.  It replaces the mean - beta*std penalty
    as the pessimistic reward estimate used for IQL training.

    Parameters
    ----------
    samples : np.ndarray, shape (S,)
        Reward samples drawn from the BNN posterior.
        Must NOT be pre-normalized; normalization is handled elsewhere in the
        pipeline and must not be duplicated here.
    alpha : float in [0, 1)
        Risk level.  Higher alpha = more conservative (smaller tail).
        E.g. alpha=0.95 averages the worst 5% of samples.
        alpha=0 returns the full posterior mean (no conservatism): the tail is
        the entire sample, so mean of worst 100% == mean.

    Returns
    -------
    float
        CVaR estimate used directly as r̃(s, a).
    """
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1), got {alpha!r}")
    sorted_samples = np.sort(samples)  # ascending: worst (lowest) first
    n_tail = max(1, int(np.floor((1.0 - alpha) * len(samples))))
    return float(sorted_samples[:n_tail].mean())


def cvar_stability_check(
    all_preds: np.ndarray,
    alpha: float,
    n_checks: int = 50,
    remedy: str = "Increase bnn_n_samples",
) -> float:
    """Check whether S is large enough for stable CVaR estimates.

    Compares CVaR computed from the full S samples vs the first S//2 samples
    at a random subset of transitions.  A mean relative difference > 0.05
    indicates that S is too small for the chosen alpha.

    Parameters
    ----------
    all_preds : np.ndarray, shape (S, N)
        Full prediction matrix; rows are posterior samples, columns are
        transitions.  Produced inside qlearning_dataset_bnn.
    alpha : float
        CVaR risk level (same value used for the main reward computation).
    n_checks : int
        Number of randomly-selected transitions to compare.
    remedy : str
        How the caller can enlarge S, quoted in the warning.  Differs per
        ensemble source: the BNN can draw more posterior samples, whereas an MR
        snapshot ensemble is capped by the number of training eval epochs.

    Returns
    -------
    float
        Mean relative CVaR difference.  Target: < 0.05.
    """
    if alpha == 0.0:
        # alpha=0 is the plain posterior mean, not a tail estimate — the
        # CVaR-tail stability notion does not apply, so skip the check.
        print("[CVaR stability] alpha=0 (posterior mean); stability check skipped")
        return 0.0
    S, N = all_preds.shape
    rng = np.random.default_rng(seed=42)
    indices = rng.choice(N, size=min(n_checks, N), replace=False)
    ratios = []
    for i in indices:
        cvar_full = empirical_cvar(all_preds[:, i], alpha)
        cvar_half = empirical_cvar(all_preds[: S // 2, i], alpha)
        if abs(cvar_full) > 1e-8:
            ratios.append(abs(cvar_full - cvar_half) / abs(cvar_full))
    if not ratios:
        return float("nan")
    mean_ratio = float(np.mean(ratios))
    status = "OK" if mean_ratio < 0.05 else "WARN"
    print(
        f"[CVaR stability] mean relative diff = {mean_ratio:.3f} "
        f"(target < 0.05) [{status}]"
    )
    if mean_ratio > 0.05:
        min_s = int(np.ceil(30.0 / (1.0 - alpha)))
        warnings.warn(
            f"CVaR stability check: mean relative difference {mean_ratio:.3f} > 0.05. "
            f"{remedy} (current S={S}). "
            f"Recommended minimum for alpha={alpha}: S >= {min_s}.",
            RuntimeWarning,
        )
    return mean_ratio


def _env_id(env):
    """The d4rl env id, for the label-cache key (handoff 3.2.9, to-do 17).

    Key material, so it must be stable and must never silently collapse two
    different datasets onto one entry.  If the id cannot be recovered we raise
    rather than fall back to a constant: a wrong-but-plausible key is the one
    failure mode this cache must not have.
    """
    spec = getattr(env, "spec", None) or getattr(getattr(env, "unwrapped", None),
                                                 "spec", None)
    env_id = getattr(spec, "id", None)
    if not env_id:
        raise RuntimeError(
            "cannot determine the env id for the reward-label cache key; "
            "refusing to cache under an ambiguous key")
    return str(env_id)


def _bnn_cvar_labels(reward_model_dir, alpha, n_samples, device,
                     centre_draws, obs_all, act_all, N):
    """The expensive half of qlearning_dataset_bnn: chains -> CVaR labels.

    Split out so `reward_label_cache` can skip it entirely (handoff 3.2.9,
    to-do 17).  The body below is UNCHANGED from when it lived inline; only
    two lines differ, both marked, and both purely to carry diagnostics out
    to the cache so a later HIT can still report them.

    Returns (penalized_r, meta) where penalized_r is the (N-1,) float32 CVaR
    reward BEFORE the keep mask, gauge_reward() and modify_reward().
    """
    # ------------------------------------------------------------------ #
    # Discover and load posterior weight samples from all chains.
    # ------------------------------------------------------------------ #
    sampling_dir = os.path.join(reward_model_dir, "sampling_f")
    weight_files = sorted(
        _glob.glob(
            os.path.join(sampling_dir, "chain_*/sampled_weights/sampled_weights_0000000")
        )
    )
    if not weight_files:
        raise FileNotFoundError(
            f"No BNN posterior weight files found under {sampling_dir}. "
            "Expected structure: sampling_f/chain_*/sampled_weights/sampled_weights_0000000"
        )

    all_weights: List = []
    for wf in weight_files:
        ckpt = torch.load(wf, map_location="cpu", weights_only=False)
        all_weights.extend(ckpt["sampled_weights"])

    if not all_weights:
        raise RuntimeError(
            f"BNN checkpoint at {reward_model_dir} contained no sampled weights."
        )

    available = len(all_weights)
    if n_samples > 0 and n_samples > available:
        warnings.warn(
            f"bnn_n_samples={n_samples} requested but only {available} posterior "
            f"samples are available. Using all {available} samples. "
            f"Add more chains / increase num_samples in the BNN training config.",
            RuntimeWarning,
        )
    if n_samples > 0 and n_samples < available:
        rng = np.random.default_rng(seed=0)
        idx = rng.choice(available, size=n_samples, replace=False)
        all_weights = [all_weights[i] for i in sorted(idx)]

    n_total = len(all_weights)

    # Warn if the CVaR tail is very thin (< 5 samples).
    n_tail = max(1, int(np.floor((1.0 - alpha) * n_total)))
    min_recommended = int(np.ceil(30.0 / (1.0 - alpha)))
    if n_tail < 5:
        warnings.warn(
            f"CVaR tail has only {n_tail} sample(s) with alpha={alpha} and "
            f"S={n_total}. CVaR estimates will be very noisy. "
            f"Recommended minimum: bnn_n_samples >= {min_recommended}.",
            RuntimeWarning,
        )
    print(
        f"[BNN/CVaR] S={n_total} samples from {len(weight_files)} chain(s), "
        f"alpha={alpha}, n_tail={n_tail}"
    )

    # ------------------------------------------------------------------ #
    # Infer architecture from the first sample's parameter shapes.
    #   weights[k] is a numpy array for the k-th net.parameters() entry.
    #   ModuleList ordering: hidden layers (W, b) × depth, then output (W, b).
    #   So: input_dim = w[0].shape[0], width = w[0].shape[1],
    #       depth (hidden layers) = (len(w) - 2) // 2
    # ------------------------------------------------------------------ #
    w0 = all_weights[0]
    input_dim = int(w0[0].shape[0])
    width = int(w0[0].shape[1])
    depth = (len(w0) - 2) // 2
    print(
        f"[BNN/CVaR] Inferred architecture: input_dim={input_dim}, "
        f"width={width}, depth={depth}"
    )

    net = RewardMLP(
        input_dim=input_dim,
        output_dim=1,
        hidden_dims=[width] * depth,
        activation_fn="relu",
    ).to(device)
    net.eval()

    # ------------------------------------------------------------------ #
    # Build the full (S, N-1) prediction matrix.
    # Each row is one posterior weight sample's predictions over all transitions.
    # obs_act_t lives on the GPU for the duration of inference.
    # ------------------------------------------------------------------ #
    obs_act = np.concatenate([obs_all[:-1], act_all[:-1]], axis=1)  # (N-1, input_dim)
    obs_act_t = torch.from_numpy(obs_act).to(device)
    all_preds = np.empty((n_total, N - 1), dtype=np.float32)  # (S, N-1)

    CHUNK = 4096  # transitions per GPU batch — bounds activation memory
    with torch.inference_mode():
        for k, weights in enumerate(all_weights):
            for param, w in zip(net.parameters(), weights):
                param.copy_(torch.from_numpy(np.asarray(w)).to(device))
            for cs in range(0, N - 1, CHUNK):
                ce = min(cs + CHUNK, N - 1)
                all_preds[k, cs:ce] = net(obs_act_t[cs:ce]).squeeze(-1).cpu().numpy()

    # Free GPU resources before the (potentially large) CPU operations below.
    del net, obs_act_t
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # Vectorized CVaR: for each transition, partial-sort its S reward samples
    # ascending and average the bottom n_tail (the worst (1-alpha) fraction).
    # np.partition is O(S) per column vs O(S log S) for a full sort.
    # ------------------------------------------------------------------ #
    # np.partition(all_preds, n_tail, axis=0) guarantees that for every column
    # the n_tail smallest values end up in rows 0:n_tail (order within that
    # block is arbitrary, which is fine — we only need their mean).
    # kth must be a valid row index in [0, S-1].  When alpha=0, n_tail == S
    # (the full posterior mean), so clamp the pivot to S-1; taking the first
    # n_tail == S rows still averages every sample, giving the plain mean.
    # ---- Item F (handoff 4.3.114): centre each draw before the CVaR --------
    # f_j = g_j + c_j, with c_j the draw's unidentified additive constant.  The
    # BT likelihood is exactly invariant to it and gauge_reward() overwrites the
    # reward's LEVEL a few lines downstream, so left in, c_j dominates the
    # per-transition sort below: the SAME draws are selected everywhere, the
    # penalty depth goes near-constant, and the CVaR reward collapses to
    # `mean - constant` whose conservatism the gauge then cancels.  Measured on
    # ten runs (handoff 4.3.113/4.3.114): raw CVaR accuracy was 0.80-0.92, i.e.
    # indistinguishable from the mean reward's.
    #
    # Centring subtracts a per-draw scalar, so the posterior MEAN reward changes
    # only by a constant that gauge_reward removes -- the mean-reward baseline
    # and the MR/PT comparison are untouched.
    #
    # MUST stay in step with the SELECTION side (gp_reward-priors
    # diagnose_sampling_tail.cvar_ce, centre_draws), or handoff 3.2.1's
    # selection-matches-deployment property breaks.
    if centre_draws:
        all_preds = all_preds - all_preds.mean(axis=1, keepdims=True)

    kth = min(n_tail, all_preds.shape[0] - 1)
    partitioned = np.partition(all_preds, kth, axis=0)  # (S, N-1)
    penalized_r = partitioned[:n_tail].mean(axis=0).astype(np.float32)  # (N-1,)

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    _stab = cvar_stability_check(all_preds, alpha)  # [moved: captured]

    posterior_mean = all_preds.mean(axis=0)
    print(
        f"[BNN/CVaR] Posterior mean reward: "
        f"{posterior_mean.mean():.4f} ± {posterior_mean.std():.4f}"
    )
    reward_label = "posterior mean reward" if alpha == 0.0 else f"CVaR reward (alpha={alpha})"
    print(
        f"[BNN/CVaR] {reward_label}: "
        f"{penalized_r.mean():.4f} ± {penalized_r.std():.4f}"
    )
    if penalized_r.std() < 1e-6:
        warnings.warn(
            "CVaR rewards have near-zero std — the penalty may have collapsed all "
            "rewards to the same value. Consider a smaller alpha or larger "
            "bnn_n_samples.",
            RuntimeWarning,
        )

    meta = {  # [moved: was `del all_preds, partitioned`]
        "n_draws": int(n_total), "n_chains": len(weight_files),
        "width": int(width), "depth": int(depth),
        "input_dim": int(input_dim), "n_tail": int(n_tail),
        "stability_rel_diff": float(_stab),
        "posterior_mean_mean": float(posterior_mean.mean()),
        "posterior_mean_std": float(posterior_mean.std()),
        "reward_mean": float(penalized_r.mean()),
        "reward_std": float(penalized_r.std()),
        "weights_digest": _rlc.digest_weights(all_weights),
    }
    del all_preds, partitioned
    return penalized_r, meta


def qlearning_dataset_bnn(
    env,
    reward_model_dir: str,
    alpha: float = 0.95,
    n_samples: int = 500,
    device: str = "cpu",
    dataset=None,
    terminate_on_end: bool = False,
    centre_draws: bool = False,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Build a qlearning dataset using empirical CVaR rewards from a BNN posterior.

    r̃(s,a) = CVaR_alpha over the BNN posterior predictive distribution:
        sort S reward samples ascending, return the mean of the worst (1-alpha)·S.

    Posterior weight samples are loaded from all chain subdirectories::

        <reward_model_dir>/sampling_f/chain_*/sampled_weights/sampled_weights_0000000

    The BNN architecture (input_dim, width, depth) is inferred automatically
    from the first sample's weight shapes, so no config.yaml is required.

    All S forward passes are stored in a (S, N-1) float32 array so that the
    CVaR can be computed with a single vectorized partial-sort.  For S=500 and
    N=1 million transitions this requires ~2 GB of CPU RAM.

    That work is done by `_bnn_cvar_labels` and is CACHED (handoff 3.2.9,
    to-do 17): the resulting (N-1,) labels are ~4 MB against up to 458 GB of
    chains, so the chains can be deleted after labelling, and stage 4's 8
    normalization indices share one labelling instead of repeating it.  See
    reward_label_cache.py; set REWARD_LABEL_CACHE_DIR to relocate the store.

    Args:
        reward_model_dir: path to the BNN run directory (OUT_DIR/name from
            run_bnn_training_f.py / run_bnn_full_training_f.py).
        alpha: CVaR risk level in [0, 1).  Higher = more conservative.
            alpha=0.95 averages the worst 5% of posterior reward samples.
            alpha=0.0 returns the plain posterior mean reward (no conservatism).
        n_samples: number of posterior weight samples S to use.  If fewer are
            available the maximum available count is used with a warning.
            Recommended minimum: ceil(30 / (1 - alpha)); e.g. 600 for alpha=0.95.
        device: torch device string for GPU inference.
    """
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"bnn_alpha must be in [0, 1), got {alpha!r}")

    if dataset is None:
        dataset = env.get_dataset(**kwargs)

    N = dataset["rewards"].shape[0]
    use_timeouts = "timeouts" in dataset
    obs_all = dataset["observations"].astype(np.float32)
    act_all = dataset["actions"].astype(np.float32)

    # Build keep mask (identical logic to qlearning_dataset_mr).
    keep = np.ones(N - 1, dtype=bool)
    ep = 0
    for i in range(N - 1):
        done_bool = bool(dataset["terminals"][i])
        final = (
            bool(dataset["timeouts"][i])
            if use_timeouts
            else ep == env._max_episode_steps - 1
        )
        if (not terminate_on_end) and final:
            keep[i] = False
            ep = 0
            continue
        if done_bool or final:
            ep = 0
        ep += 1

    # ---- Label cache (handoff 3.2.9, to-do 17) ---------------------------
    # 11 chain sets per variant is up to 5 TB; these labels are ~4 MB.  The
    # cache is also what removes the re-labelling cost from each of stage 4's
    # 8 normalization indices: gauge_reward() and modify_reward() are applied
    # DOWNSTREAM of this point, so every index shares one entry.
    _sampling_dir = os.path.join(reward_model_dir, "sampling_f")
    _chain_files = sorted(_glob.glob(os.path.join(
        _sampling_dir, "chain_*/sampled_weights/sampled_weights_0000000")))
    _inv = _rlc.inventory(_chain_files, reward_model_dir) if _chain_files else []
    _env_name = _env_id(env)
    _key, _payload = _rlc.make_key(
        "bnn", reward_model_dir, _env_name, N - 1,
        {"alpha": float(alpha), "n_samples": int(n_samples),
         "centre_draws": bool(centre_draws)},
    )
    penalized_r, _status = _rlc.load(_key, _payload, N - 1, _inv)
    if penalized_r is None:
        penalized_r, _meta = _bnn_cvar_labels(
            reward_model_dir, alpha, n_samples, device, centre_draws,
            obs_all, act_all, N)
        _meta.update({"source_dir": os.path.abspath(reward_model_dir),
                      "device": str(device), "env_name": _env_name})
        _rlc.save(_key, _payload, penalized_r, _inv, meta=_meta)
    else:
        # A HIT skips the forward pass, so re-emit what it would have printed.
        print(f"[BNN/CVaR] labels from cache: mean {penalized_r.mean():.4f} "
              f"+- {penalized_r.std():.4f} (alpha={alpha}, "
              f"centre_draws={centre_draws})")

    return {
        "observations": obs_all[:-1][keep],
        "actions": act_all[:-1][keep],
        "next_observations": obs_all[1:][keep],
        "rewards": penalized_r[keep],
        "terminals": dataset["terminals"][:-1][keep],
    }


def _discover_mr_snapshots(reward_model_dir: str, burn_in: int = 0) -> List[str]:
    """Collect the snapshot-ensemble members of an MR run directory.

    ``run_mr_training.py`` writes one ``checkpoint_{epoch}.pt`` per eval epoch
    plus a ``best_model.pt`` that duplicates whichever epoch scored best;
    ``best_model.pt`` is excluded so that snapshot is not counted twice.

    Returns the checkpoint paths ordered by epoch, keeping only epochs >= burn_in.
    """
    paths = _glob.glob(os.path.join(reward_model_dir, "checkpoint_*.pt"))
    epoch_re = re.compile(r"checkpoint_(\d+)\.pt$")
    found: List[Tuple[int, str]] = []
    for p in paths:
        m = epoch_re.search(os.path.basename(p))
        if m is not None:
            found.append((int(m.group(1)), p))
    if not found:
        raise FileNotFoundError(
            f"No MR snapshots found in {reward_model_dir}. "
            "Expected per-epoch checkpoint_{epoch}.pt files written by "
            "run_mr_training.py with checkpoints_path set."
        )

    kept = sorted((e, p) for e, p in found if e >= burn_in)
    if not kept:
        max_epoch = max(e for e, _ in found)
        raise ValueError(
            f"mr_burn_in={burn_in} discarded all {len(found)} snapshot(s) in "
            f"{reward_model_dir} (highest epoch present: {max_epoch})."
        )
    if len(kept) < len(found):
        print(
            f"[MR/CVaR] Burn-in {burn_in}: dropped {len(found) - len(kept)} "
            f"snapshot(s) below epoch {burn_in}"
        )
    return [p for _, p in kept]


def qlearning_dataset_mr_ensemble(
    env,
    reward_model_dir: str,
    alpha: float = 0.95,
    burn_in: int = 0,
    device: str = "cpu",
    dataset=None,
    terminate_on_end: bool = False,
    centre_draws: bool = False,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Build a qlearning dataset using CVaR rewards from an MR snapshot ensemble.

    The MR analogue of ``qlearning_dataset_bnn``: where that treats fSGHMC
    posterior weight samples as the reward distribution at each (s, a), this
    treats the per-epoch snapshots of a single MR training run as the ensemble.

        r̃(s,a) = mean of the worst (1-alpha) fraction of the S snapshot predictions

    Ensembles here are far smaller than a BNN posterior (S ≈ number of eval
    epochs, often ~10), so the tail is coarse: alpha=0.9 with S=10 leaves a
    single snapshot, making r̃ the per-transition worst-case member rather than a
    tail average.  alpha=0.0 returns the plain ensemble mean.

    Args:
        reward_model_dir: MR run directory holding config.yaml and the
            checkpoint_{epoch}.pt snapshots.
        alpha: CVaR risk level in [0, 1). Higher = more conservative.
        burn_in: skip snapshots from epochs below this (checkpoint_0.pt predates
            any gradient step).
        device: torch device string for inference.
    """
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"mr_alpha must be in [0, 1), got {alpha!r}")

    if dataset is None:
        dataset = env.get_dataset(**kwargs)

    N = dataset["rewards"].shape[0]
    use_timeouts = "timeouts" in dataset
    obs_all = dataset["observations"].astype(np.float32)
    act_all = dataset["actions"].astype(np.float32)

    # Build keep mask (identical logic to qlearning_dataset_mr).
    keep = np.ones(N - 1, dtype=bool)
    ep = 0
    for i in range(N - 1):
        done_bool = bool(dataset["terminals"][i])
        final = (
            bool(dataset["timeouts"][i])
            if use_timeouts
            else ep == env._max_episode_steps - 1
        )
        if (not terminate_on_end) and final:
            keep[i] = False
            ep = 0
            continue
        if done_bool or final:
            ep = 0
        ep += 1

    ckpt_paths = _discover_mr_snapshots(reward_model_dir, burn_in)
    n_total = len(ckpt_paths)

    n_tail = max(1, int(np.floor((1.0 - alpha) * n_total)))
    if n_tail < 5 and alpha > 0.0:
        warnings.warn(
            f"CVaR tail has only {n_tail} snapshot(s) with alpha={alpha} and "
            f"S={n_total}. The reward is close to a per-transition worst-case "
            f"over the ensemble rather than a tail average. Lower mr_alpha or "
            f"train the reward model with more eval epochs for a finer tail.",
            RuntimeWarning,
        )
    print(f"[MR/CVaR] S={n_total} snapshot(s), alpha={alpha}, n_tail={n_tail}")

    activations = _mr_activations(reward_model_dir)
    obs_act = np.concatenate([obs_all[:-1], act_all[:-1]], axis=1)  # (N-1, input_dim)
    obs_act_t = torch.from_numpy(obs_act).to(device)
    all_preds = np.empty((n_total, N - 1), dtype=np.float32)  # (S, N-1)

    net: Optional[nn.Module] = None
    CHUNK = 4096  # transitions per GPU batch — bounds activation memory
    with torch.inference_mode():
        for k, ckpt_path in enumerate(ckpt_paths):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = _strip_compile_prefix(ckpt["net"])
            # All snapshots of a run share one architecture — build it once.
            if net is None:
                net = _build_mlp_reward_model(state, activations, device)
                print(f"[MR/CVaR] Loaded architecture from {os.path.basename(ckpt_path)}")
            net.load_state_dict(state)
            net.eval()
            for cs in range(0, N - 1, CHUNK):
                ce = min(cs + CHUNK, N - 1)
                all_preds[k, cs:ce] = net(obs_act_t[cs:ce]).squeeze(-1).cpu().numpy()

    del net, obs_act_t
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Vectorized CVaR — see qlearning_dataset_bnn for the partition rationale.
    # ---- Item F (handoff 4.3.114): centre each draw before the CVaR --------
    # f_j = g_j + c_j, with c_j the draw's unidentified additive constant.  The
    # BT likelihood is exactly invariant to it and gauge_reward() overwrites the
    # reward's LEVEL a few lines downstream, so left in, c_j dominates the
    # per-transition sort below: the SAME draws are selected everywhere, the
    # penalty depth goes near-constant, and the CVaR reward collapses to
    # `mean - constant` whose conservatism the gauge then cancels.  Measured on
    # ten runs (handoff 4.3.113/4.3.114): raw CVaR accuracy was 0.80-0.92, i.e.
    # indistinguishable from the mean reward's.
    #
    # Centring subtracts a per-draw scalar, so the posterior MEAN reward changes
    # only by a constant that gauge_reward removes -- the mean-reward baseline
    # and the MR/PT comparison are untouched.
    #
    # MUST stay in step with the SELECTION side (gp_reward-priors
    # diagnose_sampling_tail.cvar_ce, centre_draws), or handoff 3.2.1's
    # selection-matches-deployment property breaks.
    if centre_draws:
        all_preds = all_preds - all_preds.mean(axis=1, keepdims=True)

    kth = min(n_tail, all_preds.shape[0] - 1)
    partitioned = np.partition(all_preds, kth, axis=0)  # (S, N-1)
    penalized_r = partitioned[:n_tail].mean(axis=0).astype(np.float32)  # (N-1,)

    cvar_stability_check(
        all_preds,
        alpha,
        remedy="Lower mr_alpha, or retrain the reward model with more eval epochs "
        "to grow the ensemble",
    )

    ensemble_mean = all_preds.mean(axis=0)
    print(
        f"[MR/CVaR] Ensemble mean reward: "
        f"{ensemble_mean.mean():.4f} ± {ensemble_mean.std():.4f}"
    )
    reward_label = (
        "ensemble mean reward" if alpha == 0.0 else f"CVaR reward (alpha={alpha})"
    )
    print(f"[MR/CVaR] {reward_label}: {penalized_r.mean():.4f} ± {penalized_r.std():.4f}")
    if penalized_r.std() < 1e-6:
        warnings.warn(
            "CVaR rewards have near-zero std — the penalty may have collapsed all "
            "rewards to the same value. Consider a smaller mr_alpha.",
            RuntimeWarning,
        )

    del all_preds, partitioned

    return {
        "observations": obs_all[:-1][keep],
        "actions": act_all[:-1][keep],
        "next_observations": obs_all[1:][keep],
        "rewards": penalized_r[keep],
        "terminals": dataset["terminals"][:-1][keep],
    }


def qlearning_dataset_pt(
    env, r_model, query_length=100, dataset=None, terminate_on_end=False, **kwargs
):
    if dataset is None:
        dataset = env.get_dataset(**kwargs)

    N = dataset["rewards"].shape[0]
    use_timeouts = "timeouts" in dataset
    obs_all = dataset["observations"].astype(np.float32)
    act_all = dataset["actions"].astype(np.float32)
    s_dim, a_dim = obs_all.shape[1], act_all.shape[1]

    # Single pass: keep mask + the GLOBAL row at which each transition's episode
    # starts.  An episode ends at a terminal or a timeout; the next row starts one.
    #
    # FIXED 2026-10-21 (gp_reward-priors HANDOFF §14.10): the windows used to be
    # indexed by the within-episode step as if it were a global row, so every
    # transition was labelled from a window of the dataset's FIRST episode at the
    # same step -- a reward depending on time since the episode start, not on the
    # state.  The bug was present from the first per-step version (before
    # 2ac29e1) and survived its vectorisation.  Windows now end at the
    # transition's own row and never cross into the previous episode.
    keep = np.ones(N - 1, dtype=bool)
    ep_start = np.zeros(N - 1, dtype=np.int64)
    ep, start = 0, 0
    for i in range(N - 1):
        ep_start[i] = start
        done_bool = bool(dataset["terminals"][i])
        final = (
            bool(dataset["timeouts"][i])
            if use_timeouts
            else ep == env._max_episode_steps - 1
        )
        if (not terminate_on_end) and final:
            keep[i] = False
            ep, start = 0, i + 1
            continue
        if done_bool or final:
            ep, start = 0, i + 1
            continue
        ep += 1

    # Chunked batched inference.  Every window ends at its transition's row and
    # is left-padded to query_length, so the reward is always read from
    # result["value"][:, 0, -1, 0] (the last token).  The conventions are the
    # original ones: a full window has timesteps 0..query_length-1; a short one
    # (the first query_length - 1 steps of an episode) carries 0..L-1
    # right-aligned, with attn_mask 0 on the padding.
    device = next(r_model.parameters()).device
    CHUNK = 256
    all_rewards = np.zeros(N - 1, dtype=np.float32)
    ts_template = np.arange(query_length, dtype=np.int64)

    with torch.inference_mode():
        for cs in range(0, N - 1, CHUNK):
            ce = min(cs + CHUNK, N - 1)
            rows = np.arange(cs, ce, dtype=np.int64)
            idx = rows[:, None] - (query_length - 1) + ts_template[None, :]   # [B, query_length]
            valid = idx >= ep_start[cs:ce, None]                               # inside the own episode
            L = valid.sum(axis=1)                                              # window length
            idx_c = np.where(valid, idx, 0)
            sts_c = np.where(valid[..., None], obs_all[idx_c], 0.0).astype(np.float32)
            acts_c = np.where(valid[..., None], act_all[idx_c], 0.0).astype(np.float32)
            ts_c = np.where(valid, ts_template[None, :] - (query_length - L)[:, None], 0).astype(np.int64)
            am_c = valid.astype(np.float32)

            result, _ = r_model(
                torch.from_numpy(sts_c).to(device),
                torch.from_numpy(acts_c).to(device),
                torch.from_numpy(ts_c).to(device),
                torch.from_numpy(am_c).to(device),
            )
            # value shape: [B, 1, query_length, 1] — take last token.
            all_rewards[cs:ce] = result["value"][:, 0, -1, 0].cpu().numpy()

    return {
        "observations": obs_all[:-1][keep],
        "actions": act_all[:-1][keep],
        "next_observations": obs_all[1:][keep],
        "rewards": all_rewards[keep],
        "terminals": dataset["terminals"][:-1][keep],
    }


def _strip_compile_prefix(state: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the ``_orig_mod.`` prefix that ``torch.compile`` adds to keys.

    Reward models trained with ``compile_model=True`` are wrapped by
    ``torch.compile``, which stores every parameter under ``_orig_mod.<name>``.
    Stripping it lets checkpoints saved with or without compile load the same
    way.  A no-op for uncompiled checkpoints.
    """
    prefix = "_orig_mod."
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state.items()
    }


def _build_mlp_reward_model(
    state: Dict[str, Any], activations: str, device: str = "cpu"
) -> nn.Module:
    """Instantiate a RewardMLP matching the architecture implied by ``state``."""
    input_dim = state["layers.0.W"].shape[0]
    hidden_dims = [state["layers.0.W"].shape[1]]
    i = 1
    while f"layers.linear_{i}.W" in state:
        hidden_dims.append(state[f"layers.linear_{i}.W"].shape[1])
        i += 1
    return RewardMLP(input_dim, 1, hidden_dims, activations).to(device)


def _mr_activations(model_dir: str) -> str:
    with open(os.path.join(model_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    return cfg.get("activations", "relu")


def load_mlp_reward_model(model_dir: str, device: str = "cpu") -> nn.Module:
    ckpt = torch.load(
        os.path.join(model_dir, "best_model.pt"), map_location=device, weights_only=False
    )
    state = _strip_compile_prefix(ckpt["net"])
    model = _build_mlp_reward_model(state, _mr_activations(model_dir), device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_nmr_reward_model(model_dir: str, state_dim: int, action_dim: int,
                          device: str = "cpu") -> nn.Module:
    """The NMR (LSTM) reward model of scripts_nmr/run_nmr_training_antmaze_eval.py."""
    with open(os.path.join(model_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(
        os.path.join(model_dir, "best_model.pt"), map_location=device, weights_only=False
    )
    state = _strip_compile_prefix(ckpt["net"])
    in_dim = state["pre.0.weight"].shape[1]
    if in_dim != state_dim + action_dim:
        raise ValueError(f"NMR input dim {in_dim} != state {state_dim} + action {action_dim}")
    model = RewardNMR(
        state_dim=state_dim,
        action_dim=action_dim,
        embd_dim=state["pre.0.weight"].shape[0],
        embd_dropout=cfg.get("embd_dropout", 0.1),
        activations=cfg.get("activations", "relu"),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def _pt_num_heads(cfg: Dict[str, Any], embd_dim: int) -> int:
    """The number of attention heads the training script used (handoff §14.28).

    run_pt_training_antmaze_eval.py derives num_heads = embd_dim // min(head_dim,
    embd_dim) in __post_init__, so it is not a dataclass field and is never written
    to config.yaml.  Reading cfg["num_heads"] with a default of 4 rebuilt every
    1-head PT (the medium_diverse and large_diverse winners) with 4 heads.
    head_dim in config.yaml is the expanded value (>= 8); a hand-written file may
    hold the log2 exponent (<= 7)."""
    if cfg.get("num_heads"):
        return int(cfg["num_heads"])
    hd = cfg.get("head_dim")
    if hd is None:
        raise ValueError("config.yaml has neither num_heads nor head_dim: cannot rebuild the PT")
    hd = 2 ** int(hd) if int(hd) <= 7 else int(hd)
    return embd_dim // min(hd, embd_dim)


def load_pt_reward_model(model_dir: str, device: str = "cpu") -> nn.Module:
    with open(os.path.join(model_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(
        os.path.join(model_dir, "best_model.pt"), map_location=device, weights_only=False
    )
    state = _strip_compile_prefix(ckpt["net"])
    state_dim = state["state_linear.weight"].shape[1]
    action_dim = state["action_linear.weight"].shape[1]
    embd_dim = state["state_linear.weight"].shape[0]
    max_episode_steps = state["timestep_embed.weight"].shape[0] - 1
    pref_attn_embd_dim = (state["pref_linear.weight"].shape[0] - 1) // 2
    num_layers = 0
    while f"gpt.layers.{num_layers}.layer_norm_0.weight" in state:
        num_layers += 1
    max_pos = state["gpt.layers.0.attention.causal_bias"].shape[2]
    intermediate_dim = cfg.get("intermediate_dim") or (4 * embd_dim)
    model = RewardPT(
        state_dim=state_dim,
        action_dim=action_dim,
        max_episode_steps=max_episode_steps,
        embd_dim=embd_dim,
        pref_attn_embd_dim=pref_attn_embd_dim,
        num_heads=_pt_num_heads(cfg, embd_dim),
        attn_dropout=cfg.get("attn_dropout", 0.1),
        resid_dropout=cfg.get("resid_dropout", 0.1),
        intermediate_dim=intermediate_dim,
        num_layers=num_layers,
        embd_dropout=cfg.get("embd_dropout", 0.1),
        max_pos=max_pos,
        eps=cfg.get("model_eps", 1e-5),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    model.num_heads_loaded = _pt_num_heads(cfg, embd_dim)   # checked against seq_labeller in train()
    return model


@pyrallis.wrap()
def _base_dataset(env, env_name):
    """The task-reward dataset: D4RL's qlearning_dataset, or for a robomimic env PT's own
    flattening of the robomimic file (robomimic_env.qlearning_robomimic; §14.187, §14.191)."""
    if str(env_name).startswith("robomimic-"):
        if robomimic_env is None:
            raise RuntimeError("robomimic env requested but robomimic_env failed to import (see the warning above)")
        return robomimic_env.qlearning_robomimic(robomimic_env.dataset_path(env_name))
    return d4rl.qlearning_dataset(env)


def train(config: TrainConfig):
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if str(config.env).startswith("robomimic-") and (config.reward_model_path or config.heuristic_reward):
        raise NotImplementedError(
            "robomimic: only the task and trivial references are built (§14.185 step 1); a learned or "
            "heuristic reward on robomimic is Study 2's, not yet built")
    env = gym.make(config.env)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    if config.reward_model_path:
        reward_model_path = os.path.expanduser(config.reward_model_path)
        if config.bnn_reward_model:
            # BNN: loads/discards posterior samples internally; no persistent model.
            dataset = qlearning_dataset_bnn(
                env,
                reward_model_path,
                alpha=config.bnn_alpha,
                n_samples=config.bnn_n_samples,
                device=config.device,
                centre_draws=config.centre_draws,
            )
        elif config.mr_ensemble:
            # MR snapshot ensemble: snapshots are loaded one at a time internally.
            dataset = qlearning_dataset_mr_ensemble(
                env,
                reward_model_path,
                alpha=config.mr_alpha,
                burn_in=config.mr_burn_in,
                device=config.device,
                centre_draws=config.centre_draws,
            )
        elif config.nmr_reward_model:
            reward_model = load_nmr_reward_model(reward_model_path, state_dim, action_dim,
                                                 device=config.device)
            dataset = qlearning_dataset_pt(env, reward_model, config.query_length)
            del reward_model
        elif config.query_length > 1:
            reward_model = load_pt_reward_model(reward_model_path, device=config.device)
            if config.seq_labeller == 2 and reward_model.num_heads_loaded != 4:
                raise ValueError(
                    f"seq_labeller 2 assumed a 4-head PT; this model has {reward_model.num_heads_loaded} "
                    "head(s).  Use seq_labeller 3 (HANDOFF §14.28).")
            dataset = qlearning_dataset_pt(env, reward_model, config.query_length)
            del reward_model
        else:
            reward_model = load_mlp_reward_model(reward_model_path, device=config.device)
            dataset = qlearning_dataset_mr(env, reward_model)
            del reward_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Gauge the LEARNED reward field before anything else consumes it
        # (handoff section 5.1).  Inside this branch deliberately: the oracle
        # reward in the else-branch below keeps its 0/1 level, which is the task
        # definition, not an unidentified constant.
        _gauge_c = gauge_reward(dataset, config.gauge_reward)
        _r = dataset["rewards"]
        print(
            f"[gauge_reward] mode={config.gauge_reward!r} subtracted {_gauge_c:.6g}"
            f" -> reward range [{float(_r.min()):.6g}, {float(_r.max()):.6g}],"
            f" mean {float(_r.mean()):.6g}"
        )
    elif config.heuristic_reward is not None:
        dataset = _base_dataset(env, config.env)
        dataset["rewards"] = heuristic_rewards(dataset, config.heuristic_reward)
        # Gauged exactly as a learned reward is: it stands in for one.
        _gauge_c = gauge_reward(dataset, config.gauge_reward)
        _r = dataset["rewards"]
        print(
            f"[heuristic_reward] {config.heuristic_reward}: gauge {config.gauge_reward!r} "
            f"subtracted {_gauge_c:.6g} -> range [{float(_r.min()):.6g}, {float(_r.max()):.6g}]"
        )
    elif config.trivial_reward is not None:
        dataset = _base_dataset(env, config.env)
        _task_mean = None
        if config.trivial_task_scale and config.trivial_reward == "mean":
            # the task reward rescaled as its own run rescales it (§14.196); only its mean is kept
            _tmp = {"rewards": np.array(dataset["rewards"], dtype=np.float64), "terminals": dataset["terminals"]}
            modify_reward(_tmp, config.env, config.trivial_task_scale, split=config.return_range_split)
            _task_mean = float(_tmp["rewards"].mean())
        dataset["rewards"], _c = trivial_rewards(dataset, config.trivial_reward, mean_value=_task_mean)
        # NOT gauged: max0 would turn the mean constant into zero.
        print(f"[trivial_reward] {config.trivial_reward}: {_c:.6g} on all "
              f"{len(dataset['rewards'])} transitions (not gauged)")
    else:
        dataset = _base_dataset(env, config.env)

    if config.normalize_reward:
        modify_reward(dataset, config.env, config.normalize_reward,
                      split=config.return_range_split)

    if config.drop_terminals:
        # AFTER modify_reward, whose return range is computed over trajectories
        # that the terminals help delimit: the normalization stays the anchor's.
        _n_term = int(np.asarray(dataset["terminals"]).sum())
        dataset["terminals"] = np.zeros_like(dataset["terminals"])
        print(f"[drop_terminals] zeroed {_n_term} terminals; the reward is the only goal signal")

    if config.normalize:
        state_mean, state_std = compute_mean_std(dataset["observations"], eps=1e-3)
    else:
        state_mean, state_std = 0, 1

    dataset["observations"] = normalize_states(
        dataset["observations"], state_mean, state_std
    )
    dataset["next_observations"] = normalize_states(
        dataset["next_observations"], state_mean, state_std
    )
    env = wrap_env(env, state_mean=state_mean, state_std=state_std)
    replay_buffer = ReplayBuffer(
        state_dim,
        action_dim,
        config.buffer_size,
        config.device,
    )
    replay_buffer.load_d4rl_dataset(dataset)

    max_action = float(env.action_space.high[0])

    if config.checkpoints_path is not None:
        print(f"Checkpoints path: {config.checkpoints_path}")
        os.makedirs(config.checkpoints_path, exist_ok=True)
        with open(os.path.join(config.checkpoints_path, "config.yaml"), "w") as f:
            pyrallis.dump(config, f)

    # Set seeds
    seed = config.seed
    set_seed(seed, env)

    q_network = TwinQ(state_dim, action_dim).to(config.device)
    v_network = ValueFunction(state_dim).to(config.device)
    actor = (
        DeterministicPolicy(
            state_dim, action_dim, max_action, dropout=config.actor_dropout
        )
        if config.iql_deterministic
        else GaussianPolicy(
            state_dim, action_dim, max_action, dropout=config.actor_dropout
        )
    ).to(config.device)
    use_fused = config.device.startswith("cuda") and torch.cuda.is_available()
    adam_kwargs = {"fused": True} if use_fused else {}
    v_optimizer = torch.optim.Adam(
        v_network.parameters(), lr=config.vf_lr, **adam_kwargs
    )
    q_optimizer = torch.optim.Adam(
        q_network.parameters(), lr=config.qf_lr, **adam_kwargs
    )
    actor_optimizer = torch.optim.Adam(
        actor.parameters(), lr=config.actor_lr, **adam_kwargs
    )

    kwargs = {
        "max_action": max_action,
        "actor": actor,
        "actor_optimizer": actor_optimizer,
        "q_network": q_network,
        "q_optimizer": q_optimizer,
        "v_network": v_network,
        "v_optimizer": v_optimizer,
        "discount": config.discount,
        "tau": config.tau,
        "device": config.device,
        # IQL
        "beta": config.beta,
        "iql_tau": config.iql_tau,
        "max_steps": config.max_timesteps,
    }

    print("---------------------------------------")
    print(f"Training IQL, Env: {config.env}, Seed: {seed}")
    print("---------------------------------------")

    # Initialize actor
    trainer = ImplicitQLearning(**kwargs)

    if config.load_model != "":
        policy_file = Path(config.load_model)
        trainer.load_state_dict(torch.load(policy_file, weights_only=False))
        actor = trainer.actor

    # Compile networks for faster execution (PyTorch 2.0+).
    if hasattr(torch, "compile"):
        trainer.qf = torch.compile(trainer.qf)
        trainer.q_target = torch.compile(trainer.q_target)
        trainer.vf = torch.compile(trainer.vf)
        trainer.actor = torch.compile(trainer.actor)
        actor = trainer.actor

    wandb_init(asdict(config))

    log_buffer: Dict[str, float] = {}
    for t in range(int(config.max_timesteps)):
        # Replay buffer already lives on config.device — no .to() needed.
        batch = replay_buffer.sample(config.batch_size)
        log_dict = trainer.train(batch)
        for k, v in log_dict.items():
            log_buffer[k] = log_buffer.get(k, 0.0) + v
        if (t + 1) % config.log_freq == 0:
            wandb.log(
                {k: v / config.log_freq for k, v in log_buffer.items()},
                step=trainer.total_it,
            )
            log_buffer = {}
        # Evaluate episode
        if (t + 1) % config.eval_freq == 0:
            _ev = eval_actor(
                config.env,
                actor,
                max_action=max_action,
                state_mean=state_mean,
                state_std=state_std,
                device=config.device,
                n_episodes=config.n_episodes,
                seed=config.seed,
                return_final=config.log_final_positions,
            )
            eval_scores, steps_to_goal = _ev[0], _ev[1]
            if config.log_final_positions:
                _fp = os.path.join(wandb.run.dir, "final_positions.csv")
                _new = not os.path.exists(_fp)
                with open(_fp, "a") as _f:
                    if _new:
                        _f.write("eval_step,episode,x,y,success,length\n")
                    for _k, (_x, _y, _s, _l) in enumerate(_ev[2]):
                        _f.write(f"{t + 1},{_k},{_x:.4f},{_y:.4f},{_s},{_l}\n")
                if _new:
                    wandb.save(_fp, base_path=wandb.run.dir, policy="live")
            mean_eval_score = eval_scores.mean()
            if config.checkpoints_path is not None:
                torch.save(
                    trainer.state_dict(),
                    os.path.join(config.checkpoints_path, f"checkpoint_{t}.pt"),
                )
            eval_log: Dict[str, float] = {"mean_score": mean_eval_score}
            # Goal-conditioned envs (antmaze): report avg steps-to-goal over the
            # successful episodes; -1 signals that none reached the goal.
            if "antmaze" in config.env.lower():
                eval_log["avg_steps_to_goal"] = (
                    float(np.mean(steps_to_goal)) if steps_to_goal else -1.0
                )
            wandb.log(eval_log, step=trainer.total_it)


if __name__ == "__main__":
    train()