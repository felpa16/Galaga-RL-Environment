"""
train.py
========
Train a PPO agent on GalagaEnv using Stable-Baselines3.

Usage
-----
    python train.py                        # train from scratch
    python train.py --resume models/best  # resume from saved model
    python train.py --eval models/best    # evaluate without training

Dependencies
------------
    pip install stable-baselines3[extra] gymnasium
"""

import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor
from gymnasium.wrappers import TimeLimit

from galaga_env import GalagaEnv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR = "models"
LOGS_DIR   = "logs"
BEST_MODEL = os.path.join(MODELS_DIR, "best_model")

# Hard cap on episode length. GalagaEnv only ever sets terminated=True (on game
# over) and never truncated — so a policy that never dies produces an infinite
# episode. That is exactly what happens during EvalCallback's *deterministic*
# rollout once the agent is decent: evaluate_policy() loops forever and training
# appears to hang. TimeLimit bounds every episode (train + eval) so it can't.
MAX_EPISODE_STEPS = 10_000


# ---------------------------------------------------------------------------
# Logging callback
# ---------------------------------------------------------------------------

class EpisodeStatsCallback(BaseCallback):
    """Print a one-line summary after each episode ends (across all envs)."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._ep_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep = info["episode"]
                self._ep_count += 1
                stage = info.get("stage", "?")
                score = info.get("score", "?")
                print(
                    f"  ep {self._ep_count:>5}  "
                    f"reward={ep['r']:>8.2f}  "
                    f"len={ep['l']:>5}  "
                    f"stage={stage}  score={score}"
                )
                # Game-specific curves for TensorBoard (alongside SB3's own
                # rollout/ep_rew_mean). record_mean averages across the episodes
                # that finish between two log dumps.
                self.logger.record_mean("rollout/ep_stage_mean", float(info.get("stage", 0)))
                self.logger.record_mean("rollout/ep_score_mean", float(info.get("score", 0)))
        return True


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def make_env(rank: int = 0):
    """Return a callable that creates a monitored GalagaEnv."""
    def _init():
        env = GalagaEnv(render_mode=None)   # headless
        env = TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
        env = Monitor(env)
        return env
    return _init


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train(args):
    # Per-run output dirs so several configs can train side by side on one box
    # without clobbering each other's checkpoints or TensorBoard curves.
    run_name   = args.run_name or "PPO"
    models_dir = os.path.join(MODELS_DIR, args.run_name) if args.run_name else MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(LOGS_DIR,   exist_ok=True)

    n_envs = args.n_envs
    # Run the N envs in parallel across CPU cores. DummyVecEnv (the default)
    # steps them sequentially in one GIL-bound process; advancing a Galaga
    # frame is CPU-bound Python, so SubprocVecEnv (one process per env) is a
    # large throughput win on a multi-core machine. Fall back to DummyVecEnv
    # for a single env, where subprocesses would only add overhead.
    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec_env = make_vec_env(make_env(), n_envs=n_envs, vec_env_cls=vec_env_cls)

    # Separate eval env (single, unvectorised). TimeLimit is essential here:
    # EvalCallback evaluates deterministically, and without a step cap a
    # non-dying episode would loop forever and hang training.
    eval_env = Monitor(
        TimeLimit(GalagaEnv(render_mode=None), max_episode_steps=MAX_EPISODE_STEPS)
    )

    if args.resume and os.path.exists(args.resume + ".zip"):
        print(f"Resuming from {args.resume}.zip")
        model = PPO.load(args.resume, env=vec_env, tensorboard_log=LOGS_DIR)
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            # --- architecture (CLI-tunable) ---
            policy_kwargs=dict(net_arch=[int(x) for x in args.net_arch.split(",")]),
            # --- PPO hypers (CLI-tunable) ---
            n_steps=args.n_steps,           # steps per env per rollout
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,               # long horizon — stage clears take ~30 s
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,         # encourage exploration early on
            vf_coef=0.5,
            max_grad_norm=0.5,
            learning_rate=args.lr,
            # --- misc ---
            verbose=0,
            tensorboard_log=LOGS_DIR,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.save_freq // n_envs, 1),
        save_path=models_dir,
        name_prefix="galaga_ppo",
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=LOGS_DIR,
        eval_freq=max(args.eval_freq // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )

    stats_cb = EpisodeStatsCallback()

    print(f"[{run_name}] Training for {args.total_steps:,} steps across {n_envs} envs …")
    model.learn(
        total_timesteps=args.total_steps,
        callback=[checkpoint_cb, eval_cb, stats_cb],
        reset_num_timesteps=not bool(args.resume),
        tb_log_name=run_name,
        progress_bar=True,
    )

    final_path = os.path.join(models_dir, "galaga_ppo_final")
    model.save(final_path)
    print(f"Saved final model to {final_path}.zip")
    vec_env.close()
    eval_env.close()


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def evaluate(model_path: str, n_episodes: int = 10, render: bool = False):
    render_mode = "human" if render else None
    env = Monitor(GalagaEnv(render_mode=render_mode))
    model = PPO.load(model_path, env=env)

    print(f"Evaluating {model_path} for {n_episodes} episodes …")
    rewards, stages, scores = [], [], []

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        stages.append(info.get("stage", 0))
        scores.append(info.get("score", 0))
        print(f"  ep {ep+1:>3}  reward={ep_reward:>8.2f}  "
              f"stage={info.get('stage','?')}  score={info.get('score','?')}")

    print(f"\nMean reward : {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Mean stage  : {np.mean(stages):.2f}")
    print(f"Mean score  : {np.mean(scores):.1f}")
    env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train / evaluate a PPO agent on GalagaEnv")
    p.add_argument("--resume",       default=None,
                   help="Path (without .zip) to a saved model to resume training")
    p.add_argument("--eval",         default=None,
                   help="Path (without .zip) to a saved model to evaluate (skips training)")
    p.add_argument("--render",       action="store_true",
                   help="Render during evaluation (requires a display)")
    p.add_argument("--n-envs",       type=int, default=8,
                   help="Number of parallel environments (default: 8)")
    p.add_argument("--total-steps",  type=int, default=10_000_000,
                   help="Total environment steps to train for (default: 10M)")
    p.add_argument("--save-freq",    type=int, default=500_000,
                   help="Save a checkpoint every N global steps (default: 500k)")
    p.add_argument("--eval-freq",    type=int, default=100_000,
                   help="Run evaluation every N global steps (default: 100k)")
    p.add_argument("--eval-eps",     type=int, default=10,
                   help="Episodes per evaluation run (default: 10)")
    # --- run identity (separate models dir + TensorBoard curve per run) ---
    p.add_argument("--run-name",     default=None,
                   help="Name for this run: models -> models/<name>/, TB curve -> logs/<name>_*")
    # --- PPO hyperparameters (for sweeps) ---
    p.add_argument("--lr",           type=float, default=3e-4,   help="learning rate")
    p.add_argument("--ent-coef",     type=float, default=0.01,   help="entropy coefficient")
    p.add_argument("--n-steps",      type=int,   default=2048,   help="rollout steps per env")
    p.add_argument("--batch-size",   type=int,   default=512,    help="minibatch size")
    p.add_argument("--n-epochs",     type=int,   default=10,     help="optimisation epochs per rollout")
    p.add_argument("--gamma",        type=float, default=0.995,  help="discount factor")
    p.add_argument("--gae-lambda",   type=float, default=0.95,   help="GAE lambda")
    p.add_argument("--clip-range",   type=float, default=0.2,    help="PPO clip range")
    p.add_argument("--net-arch",     default="256,256",
                   help="comma-separated hidden layer sizes (default: 256,256)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.eval:
        evaluate(args.eval, n_episodes=args.eval_eps, render=args.render)
    else:
        train(args)
