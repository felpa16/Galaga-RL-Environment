"""
evaluate.py
===========
Analyse a trained Galaga PPO agent. Produces two figures:

1. **Training evolution** — how the agent improved over the run, from three
   real training logs: the text log (per-episode reward / stage / score), the
   TensorBoard event file (`logs/PPO_0`: the SB3-logged `rollout/ep_rew_mean`
   training-reward curve vs timesteps) and the EvalCallback curve
   (`logs/evaluations.npz`: mean deterministic eval reward vs timesteps).

2. **Policy map** — what the trained policy actually *does*, measured from real
   rollouts: the action distribution, the action taken as a function of the
   player's screen position, and a 2-D dodging map (chosen action vs the nearest
   threat's relative position).

Usage
-----
    python evaluate.py                                   # uses defaults below
    python evaluate.py --model models/galaga_ppo_final
    python evaluate.py --episodes 50 --out eval_out --show

Dependencies
------------
    pip install stable-baselines3 gymnasium matplotlib
"""

import argparse
import os
import re

import numpy as np

# NOTE: galaga_env (pygame) and stable_baselines3 (torch) are imported lazily
# inside collect_policy_data() so the training-evolution figure — which only
# reads the log files — can be produced even where those heavier deps are not
# installed.

# ---------------------------------------------------------------------------
# Action + observation layout (see galaga_env._get_state_vector)
# ---------------------------------------------------------------------------
ACTION_LABELS = ["NOOP", "LEFT", "RIGHT", "FIRE", "LEFT+FIRE", "RIGHT+FIRE"]
N_ACTIONS = len(ACTION_LABELS)

IDX_PLAYER_X   = 0     # normalised player x  (0 = left edge, 1 = right edge)
IDX_DIVER0_X   = 55    # first (nearest) diving enemy: x, y at 55, 56
IDX_DIVER0_Y   = 56
IDX_BULLET0_X  = 91    # first (nearest) enemy bullet: x, y at 91, 92
IDX_BULLET0_Y  = 92
PLAYER_Y_NORM  = 0.92  # player sits near the bottom of the screen


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------
_EP_RE = re.compile(
    r"ep\s+(\d+)\s+reward=\s*(-?[\d.]+)\s+len=\s*(\d+)\s+stage=(\d+)\s+score=(\d+)"
)


def parse_train_log(path):
    """Return per-episode arrays (episode, reward, length, stage, score)."""
    eps, rew, ln, stg, sc = [], [], [], [], []
    with open(path) as fh:
        for line in fh:
            m = _EP_RE.search(line)
            if m:
                eps.append(int(m.group(1)))
                rew.append(float(m.group(2)))
                ln.append(int(m.group(3)))
                stg.append(int(m.group(4)))
                sc.append(int(m.group(5)))
    return (np.array(eps), np.array(rew), np.array(ln),
            np.array(stg), np.array(sc))


def load_evaluations(path):
    """Return (timesteps, mean_reward, std_reward) from EvalCallback's npz."""
    d = np.load(path)
    results = d["results"]                      # (n_evals, n_eval_episodes)
    return d["timesteps"], results.mean(axis=1), results.std(axis=1)


def load_tb_scalars(logdir, tags):
    """Read scalar curves from a TensorBoard run *without* importing TensorFlow.

    SB3 writes the real training curves (e.g. ``rollout/ep_rew_mean``) to the
    event file under ``logs/<run>/``. We parse the TFRecord framing by hand and
    decode each record with the pure-Python ``Event`` proto, so this works even
    when TF is broken/absent. Returns ``{tag: (steps, values)}`` for the tags
    found; missing tags (or an unreadable dir) are simply omitted.
    """
    import glob
    import struct
    from collections import defaultdict
    try:
        from tensorboard.compat.proto import event_pb2
    except Exception:
        return {}
    want = set(tags)
    acc = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(logdir, "events.out.*"))):
        with open(fp, "rb") as fh:
            data = fh.read()
        i, n = 0, len(data)
        while i + 12 <= n:                       # uint64 length + uint32 CRC
            length = struct.unpack("<Q", data[i:i + 8])[0]
            i += 12
            if i + length + 4 > n:
                break
            payload = data[i:i + length]
            i += length + 4                      # payload + trailing uint32 CRC
            ev = event_pb2.Event()
            try:
                ev.ParseFromString(payload)
            except Exception:
                continue
            if ev.HasField("summary"):
                for v in ev.summary.value:
                    if v.tag in want and v.HasField("simple_value"):
                        acc[v.tag].append((ev.step, v.simple_value))
    out = {}
    for tag, pts in acc.items():
        pts.sort()
        out[tag] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return out


def _rolling(a, w):
    """Centred-ish rolling mean; returns the valid region."""
    if len(a) < w:
        return a.astype(float)
    return np.convolve(a, np.ones(w) / w, mode="valid")


# ---------------------------------------------------------------------------
# Figure 1 — training evolution
# ---------------------------------------------------------------------------
def plot_training_evolution(plt, train_log, evals_path, out_path, tb_logdir=None):
    eps, rew, ln, stg, sc = parse_train_log(train_log)
    w = max(1, min(100, len(rew) // 20))        # smoothing window

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Galaga PPO — evolución del entrenamiento", fontsize=15, weight="bold")

    # (0,0) reward por episodio (del log de texto)
    ax[0, 0].scatter(eps, rew, s=4, alpha=0.15, color="tab:blue", label="por episodio")
    if len(rew) >= w:
        ax[0, 0].plot(eps[w - 1:], _rolling(rew, w), color="navy", lw=2,
                      label=f"media móvil ({w})")
    ax[0, 0].axhline(0, color="grey", lw=0.8, ls="--")
    ax[0, 0].set(title="Reward por episodio", xlabel="episodio", ylabel="reward")
    ax[0, 0].legend(loc="upper left", fontsize=8)

    # (0,1) reward vs pasos: curva de entrenamiento (TensorBoard) + evaluación
    # determinista (npz). Ambas curvas provienen de los logs del modelo y están
    # indexadas por timestep, por lo que se pueden superponer directamente.
    tb = load_tb_scalars(tb_logdir, ["rollout/ep_rew_mean"]) if tb_logdir else {}
    plotted = False
    if "rollout/ep_rew_mean" in tb:
        tx, ty = tb["rollout/ep_rew_mean"]
        ax[0, 1].plot(tx, ty, color="tab:blue", lw=1.6, alpha=0.85,
                      label="entrenamiento (rollout, estocástico)")
        plotted = True
    if evals_path and os.path.exists(evals_path):
        ts, mean, std = load_evaluations(evals_path)
        ax[0, 1].fill_between(ts, mean - std, mean + std, alpha=0.2, color="tab:green")
        ax[0, 1].plot(ts, mean, color="darkgreen", lw=2, marker="o", ms=3,
                      label="evaluación (determinista)")
        plotted = True
    if plotted:
        ax[0, 1].axhline(0, color="grey", lw=0.8, ls="--")
        ax[0, 1].set(title="Reward vs pasos: entrenamiento y evaluación",
                     xlabel="timestep", ylabel="reward medio")
        ax[0, 1].legend(loc="upper left", fontsize=8)
    else:
        ax[0, 1].text(0.5, 0.5, "sin curvas de reward\n(logs/PPO_0 o evaluations.npz)",
                      ha="center", va="center")
        ax[0, 1].set_axis_off()

    # (1,0) stage alcanzado (del log de texto)
    ax[1, 0].scatter(eps, stg, s=4, alpha=0.12, color="tab:orange")
    if len(stg) >= w:
        ax[1, 0].plot(eps[w - 1:], _rolling(stg, w), color="darkred", lw=2,
                      label=f"media ({w})")
        ax[1, 0].plot(eps[w - 1:], _rolling(np.maximum.accumulate(stg), w),
                      color="purple", lw=1.5, ls="--", label="mejor hasta ahora")
    ax[1, 0].set(title="Stage alcanzado", xlabel="episodio", ylabel="stage")
    ax[1, 0].legend(loc="upper left", fontsize=8)

    # (1,1) score del juego (del log de texto)
    ax[1, 1].scatter(eps, sc, s=4, alpha=0.12, color="tab:purple")
    if len(sc) >= w:
        ax[1, 1].plot(eps[w - 1:], _rolling(sc, w), color="indigo", lw=2,
                      label=f"media móvil ({w})")
    ax[1, 1].set(title="Score del juego", xlabel="episodio", ylabel="score")
    ax[1, 1].legend(loc="upper left", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=130)
    print(f"  saved {out_path}")
    return dict(episodes=len(eps),
                final_reward_mean=float(_rolling(rew, w)[-1]) if len(rew) >= w else float(rew.mean()),
                best_stage=int(stg.max()), best_score=int(sc.max()))


# ---------------------------------------------------------------------------
# Policy data collection (real rollouts)
# ---------------------------------------------------------------------------
def _nearest_threat(obs):
    """Return (dx, y) of the nearest threat relative to the player, or None.

    dx = threat_x - player_x  (negative = to the left), y in [0, 1] (1 = bottom).
    Considers the nearest diving enemy and the nearest enemy bullet; empty obs
    slots are zero-filled, so a slot counts only when it carries a position.
    """
    px = obs[IDX_PLAYER_X]
    cands = []
    dvx, dvy = obs[IDX_DIVER0_X], obs[IDX_DIVER0_Y]
    if dvx > 0 or dvy > 0:
        cands.append((dvx, dvy))
    bx, by = obs[IDX_BULLET0_X], obs[IDX_BULLET0_Y]
    if bx > 0 or by > 0:
        cands.append((bx, by))
    if not cands:
        return None
    tx, ty = min(cands, key=lambda c: (c[0] - px) ** 2 + (c[1] - PLAYER_Y_NORM) ** 2)
    return tx - px, ty


def collect_policy_data(model_path, n_episodes, max_steps=10_000):
    """Roll the policy out and record (player_x, threat_dx, threat_y, action)."""
    from stable_baselines3 import PPO   # lazy: only needed for the policy map
    from galaga_env import GalagaEnv
    env = GalagaEnv(render_mode=None, skip_frames=4)
    model = PPO.load(model_path)

    player_x, threat_dx, threat_y, actions = [], [], [], []
    ep_rewards, ep_stages, ep_scores = [], [], []

    for ep in range(n_episodes):
        obs, info = env.reset()
        done, ep_reward, steps = False, 0.0, 0
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            a = int(action)
            player_x.append(float(obs[IDX_PLAYER_X]))
            actions.append(a)
            thr = _nearest_threat(obs)
            if thr is not None:
                threat_dx.append(thr[0]); threat_y.append(thr[1])
            else:
                threat_dx.append(np.nan); threat_y.append(np.nan)
            obs, reward, terminated, truncated, info = env.step(a)
            ep_reward += reward
            done = terminated or truncated
            steps += 1
        ep_rewards.append(ep_reward)
        ep_stages.append(info.get("stage", 0))
        ep_scores.append(info.get("score", 0))
        print(f"  rollout ep {ep + 1:>3}/{n_episodes}  reward={ep_reward:>8.2f}  "
              f"stage={info.get('stage', '?')}  score={info.get('score', '?')}")
    env.close()
    return dict(
        player_x=np.array(player_x), threat_dx=np.array(threat_dx),
        threat_y=np.array(threat_y), actions=np.array(actions),
        ep_rewards=np.array(ep_rewards), ep_stages=np.array(ep_stages),
        ep_scores=np.array(ep_scores),
    )


# ---------------------------------------------------------------------------
# Figure 2 — policy map
# ---------------------------------------------------------------------------
def plot_policy_map(plt, data, out_path):
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(N_ACTIONS)]
    acts = data["actions"]

    fig = plt.figure(figsize=(16, 5))
    fig.suptitle("Galaga PPO — policy map (from deterministic rollouts)",
                 fontsize=15, weight="bold")

    # Panel 1: action frequency
    ax1 = fig.add_subplot(1, 3, 1)
    counts = np.bincount(acts, minlength=N_ACTIONS) / max(len(acts), 1)
    ax1.bar(range(N_ACTIONS), counts, color=colors)
    ax1.set_xticks(range(N_ACTIONS))
    ax1.set_xticklabels(ACTION_LABELS, rotation=40, ha="right", fontsize=8)
    ax1.set(title="Action distribution", ylabel="fraction of steps")

    # Panel 2: action mix vs player screen position (stacked)
    ax2 = fig.add_subplot(1, 3, 2)
    nb = 16
    edges = np.linspace(0, 1, nb + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    bin_idx = np.clip(np.digitize(data["player_x"], edges) - 1, 0, nb - 1)
    frac = np.zeros((nb, N_ACTIONS))
    for b in range(nb):
        sel = acts[bin_idx == b]
        if len(sel):
            frac[b] = np.bincount(sel, minlength=N_ACTIONS) / len(sel)
    bottom = np.zeros(nb)
    for a in range(N_ACTIONS):
        ax2.bar(centres, frac[:, a], width=1 / nb, bottom=bottom,
                color=colors[a], label=ACTION_LABELS[a])
        bottom += frac[:, a]
    ax2.set(title="Action vs player position", xlabel="player x  (0 = left, 1 = right)",
            ylabel="action fraction", xlim=(0, 1), ylim=(0, 1))
    ax2.legend(fontsize=7, ncol=2, loc="upper center")

    # Panel 3: 2-D dodging map — dominant action vs nearest-threat geometry
    ax3 = fig.add_subplot(1, 3, 3)
    dx, ty = data["threat_dx"], data["threat_y"]
    ok = ~np.isnan(dx)
    gx, gy = 18, 12
    xe = np.linspace(-1, 1, gx + 1)
    ye = np.linspace(0, 1, gy + 1)
    grid = np.full((gy, gx), np.nan)
    if ok.sum():
        bx = np.clip(np.digitize(dx[ok], xe) - 1, 0, gx - 1)
        by = np.clip(np.digitize(ty[ok], ye) - 1, 0, gy - 1)
        a_ok = acts[ok]
        for i in range(gx):
            for j in range(gy):
                sel = a_ok[(bx == i) & (by == j)]
                if len(sel) >= 3:
                    grid[j, i] = np.bincount(sel, minlength=N_ACTIONS).argmax()
    # Discrete colormap so each integer action maps to *exactly* its legend
    # colour (a continuous cmap would re-normalise 0..5 and mismatch the legend).
    from matplotlib.colors import ListedColormap, BoundaryNorm
    disc = ListedColormap(colors)
    disc.set_bad(color="white")
    norm = BoundaryNorm(np.arange(-0.5, N_ACTIONS + 0.5, 1.0), N_ACTIONS)
    ax3.imshow(np.ma.masked_invalid(grid), origin="lower", extent=[-1, 1, 0, 1],
               aspect="auto", cmap=disc, norm=norm)
    ax3.axvline(0, color="white", lw=1, ls="--")
    ax3.set(title="Dodging map: dominant action",
            xlabel="threat offset  (− left / + right of player)",
            ylabel="threat height  (1 = near player)")
    handles = [plt.Line2D([0], [0], marker="s", ls="", markersize=9,
                          color=colors[a], label=ACTION_LABELS[a])
               for a in range(N_ACTIONS)]
    ax3.legend(handles=handles, fontsize=7, loc="upper right", framealpha=0.9)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=130)
    print(f"  saved {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate / visualise a trained Galaga PPO agent")
    p.add_argument("--model",     default="models/best_model",
                   help="Path to the model WITHOUT .zip (default: models/best_model)")
    p.add_argument("--train-log", default="train.log",
                   help="Training text log to parse (default: train.log)")
    p.add_argument("--evals",     default="logs/evaluations.npz",
                   help="EvalCallback npz (default: logs/evaluations.npz)")
    p.add_argument("--tb-logdir", default="logs/PPO_0",
                   help="TensorBoard run dir with the training-reward curve "
                        "(default: logs/PPO_0)")
    p.add_argument("--episodes",  type=int, default=30,
                   help="Rollout episodes for the policy map (default: 30)")
    p.add_argument("--out",       default="eval_out",
                   help="Directory for the output PNGs (default: eval_out)")
    p.add_argument("--show",      action="store_true",
                   help="Open the figures in a window as well as saving them")
    p.add_argument("--no-evolution", action="store_true", help="Skip the evolution figure")
    p.add_argument("--no-policy",    action="store_true", help="Skip the policy-map figure")
    return p.parse_args()


def main():
    args = parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)

    if not args.no_evolution:
        if os.path.exists(args.train_log):
            print("Training evolution:")
            summary = plot_training_evolution(
                plt, args.train_log, args.evals,
                os.path.join(args.out, "training_evolution.png"),
                tb_logdir=args.tb_logdir)
            print(f"  {summary['episodes']} episodes | best stage {summary['best_stage']} "
                  f"| best score {summary['best_score']} "
                  f"| final reward ~{summary['final_reward_mean']:.1f}")
        else:
            print(f"[skip evolution] no train log at {args.train_log}")

    if not args.no_policy:
        print(f"Policy rollouts ({args.episodes} episodes):")
        data = collect_policy_data(args.model, args.episodes)
        print(f"  mean reward {data['ep_rewards'].mean():.2f} | "
              f"mean stage {data['ep_stages'].mean():.1f} | "
              f"mean score {data['ep_scores'].mean():.0f}")
        plot_policy_map(plt, data, os.path.join(args.out, "policy_map.png"))

    if args.show:
        plt.show()
    print("Done.")


if __name__ == "__main__":
    main()
