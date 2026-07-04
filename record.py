"""
record.py
=========
Record a trained Galaga agent playing one game to an .mp4.

Renders headless (SDL dummy) into the env's own surface, captures every frame,
and encodes with imageio/ffmpeg. Uses the same 4-frame action repeat as training
so the agent behaves as it was trained, rendered smoothly at one frame per step.

Usage
-----
    python record.py --model models/ent02_bignet/best_model --out gameplay.mp4

Dependencies
------------
    pip install stable-baselines3 gymnasium imageio imageio-ffmpeg
"""

import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import imageio
from stable_baselines3 import PPO

from galaga_env import GalagaEnv


def record_episode(model, env, max_frames, action_repeat, scale, deterministic=True, speed=1):
    obs, info = env.reset()
    frames, action, f, done = [], 0, 0, False
    while not done and f < max_frames:               # f counts game frames
        if f % action_repeat == 0:
            a, _ = model.predict(obs, deterministic=deterministic)
            action = int(a)
        obs, _, terminated, truncated, info = env.step(action)
        if f % speed == 0:                           # keep every speed-th -> faster video
            arr = pygame.surfarray.array3d(env._screen)      # (W, H, 3)
            arr = np.transpose(arr, (1, 0, 2))               # (H, W, 3)
            if scale > 1:
                arr = arr.repeat(scale, axis=0).repeat(scale, axis=1)
            frames.append(arr)
        f += 1
        done = terminated or truncated
    return frames, info


def main():
    ap = argparse.ArgumentParser(description="Record a trained agent playing one game to mp4")
    ap.add_argument("--model", default="models/best_model")
    ap.add_argument("--out", default="gameplay.mp4")
    ap.add_argument("--max-frames", type=int, default=1500, help="cap (~50s at 30fps)")
    ap.add_argument("--action-repeat", type=int, default=4)
    ap.add_argument("--scale", type=int, default=2, help="nearest-neighbour upscale")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--tries", type=int, default=10, help="episodes to try (keep the best)")
    ap.add_argument("--min-stage", type=int, default=8,
                    help="stop early once an episode reaches this stage")
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions (like training) instead of argmax — often plays better")
    ap.add_argument("--speed", type=int, default=1,
                    help="keep every Nth frame -> NxX faster video (game runs at 30fps)")
    args = ap.parse_args()

    pygame.init()
    env = GalagaEnv(render_mode=None, skip_frames=1)
    model = PPO.load(args.model)

    best = None
    for t in range(args.tries):
        frames, info = record_episode(model, env, args.max_frames, args.action_repeat,
                                      args.scale, deterministic=not args.stochastic, speed=args.speed)
        score = info.get("score", 0)
        print(f"try {t + 1}: {len(frames)} frames  stage={info.get('stage')}  score={score}")
        if best is None or score > best[1].get("score", 0):
            best = (frames, info)
        if info.get("stage", 0) >= args.min_stage:
            break

    frames, info = best
    imageio.mimwrite(args.out, frames, fps=args.fps, quality=8, macro_block_size=None)
    dur = len(frames) / args.fps
    print(f"saved {args.out}: {len(frames)} frames (~{dur:.0f}s)  "
          f"final stage={info.get('stage')}  score={info.get('score')}")
    env.close()


if __name__ == "__main__":
    main()
