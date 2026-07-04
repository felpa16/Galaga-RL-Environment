"""
watch_all.py
============
Watch several trained Galaga agents play *at the same time*, tiled in one window
(one little screen per run). Built for comparing a hyperparameter sweep visually.

Each run's model is loaded from  <models-dir>/<run>/best_model.zip  (falls back to
galaga_ppo_final.zip). Every run gets its own GalagaEnv rendering to its own
surface; we blit all of them into a grid.

Usage
-----
    python watch_all.py                       # all runs under models/
    python watch_all.py --runs h5_ent0,h1_baseline --cols 2
    python watch_all.py --screenshot grid.png # headless: save one frame and exit

Close the window or press ESC to stop.

Note: this script drives GalagaEnv's renderer directly into a shared window, so
it monkeypatches source.setup.setup_game to load the game assets *once* without
forcing the headless SDL driver (which would hide our window).
"""

import argparse
import os

import pygame
from stable_baselines3 import PPO

from source import constants as c
from source import setup as _setup
from galaga_env import GalagaEnv

GAME_W, GAME_H = c.GAME_SIZE.width, c.GAME_SIZE.height
LABEL_H = 18


def _patch_setup_once():
    """Load fonts/graphics once, using the already-created display, and skip the
    SDL-dummy + display.set_mode() that GalagaEnv would otherwise run."""
    state = {"loaded": False}

    def patched(headless=False):
        if state["loaded"]:
            return
        _setup.FONT = _setup.load_font()
        _setup.SOUNDS = {}
        _setup.GRAPHICS = _setup.load_all_gfx(
            os.path.join(c.RESOURCE_DIR, "graphics"), (".png", ".bmp")
        )
        _setup._headless = True
        state["loaded"] = True

    _setup.setup_game = patched


def _find_runs(models_dir, runs):
    if runs:
        names = [r.strip() for r in runs.split(",") if r.strip()]
    else:
        names = sorted(
            d for d in os.listdir(models_dir)
            if os.path.isdir(os.path.join(models_dir, d))
        )
    found = []
    for name in names:
        for cand in ("best_model", "galaga_ppo_final"):
            path = os.path.join(models_dir, name, cand)
            if os.path.exists(path + ".zip"):
                found.append((name, path))
                break
    return found


def main():
    ap = argparse.ArgumentParser(description="Watch several trained agents play at once")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--runs", default=None, help="comma-separated run names (default: all)")
    ap.add_argument("--cols", type=int, default=4, help="grid columns (default: 4)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--action-repeat", type=int, default=4)
    ap.add_argument("--screenshot", default=None, help="save one frame to this path and exit")
    ap.add_argument("--screenshot-steps", type=int, default=150)
    args = ap.parse_args()

    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    runs = _find_runs(args.models_dir, args.runs)
    if not runs:
        raise SystemExit(f"No models found under {args.models_dir}/<run>/best_model.zip")

    pygame.init()
    pygame.font.init()
    n = len(runs)
    cols = min(args.cols, n)
    rows = (n + cols - 1) // cols
    cell_w, cell_h = GAME_W, GAME_H + LABEL_H
    screen = pygame.display.set_mode((cell_w * cols, cell_h * rows))
    pygame.display.set_caption(f"Galaga — {n} agents")
    font = pygame.font.SysFont("menlo", 12)
    clock = pygame.time.Clock()

    _patch_setup_once()

    envs, models, obss, actions, frames, scores = [], [], [], [], [], []
    for name, path in runs:
        env = GalagaEnv(render_mode=None, skip_frames=1)
        obs, info = env.reset()
        envs.append(env)
        models.append(PPO.load(path))
        obss.append(obs)
        actions.append(0)
        frames.append(0)
        scores.append(0)
    print(f"Loaded {n} agents: {', '.join(name for name, _ in runs)}")

    def draw():
        screen.fill((10, 10, 20))
        for i, (name, _) in enumerate(runs):
            cx = (i % cols) * cell_w
            cy = (i // cols) * cell_h
            screen.blit(envs[i]._screen, (cx, cy + LABEL_H))
            label = f"{name}  {scores[i]}"
            screen.blit(font.render(label, True, (210, 210, 210)), (cx + 3, cy + 3))
            pygame.draw.rect(screen, (50, 50, 70), (cx, cy, cell_w, cell_h), 1)

    running = True
    steps = 0
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (
                ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE
            ):
                running = False
        for i in range(n):
            if frames[i] % args.action_repeat == 0:
                a, _ = models[i].predict(obss[i], deterministic=True)
                actions[i] = int(a)
            obss[i], _, term, trunc, info = envs[i].step(actions[i])
            scores[i] = info.get("score", scores[i])
            frames[i] += 1
            if term or trunc:
                obss[i], _ = envs[i].reset()
                frames[i] = 0
        draw()
        pygame.display.flip()
        steps += 1
        if args.screenshot and steps >= args.screenshot_steps:
            pygame.image.save(screen, args.screenshot)
            print(f"saved {args.screenshot}")
            break
        if not args.screenshot:
            clock.tick(args.fps)

    for env in envs:
        env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
