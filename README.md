# Galaga RL Environment

A complete **Gymnasium-compatible reinforcement learning environment** built on top of a Galaga (Namco 1981) recreation in Python/Pygame.

---

## Project structure

```
Galaga-Env/
├── galaga.py            # Launch the playable game
├── galaga_env.py        # GalagaEnv – Gymnasium RL wrapper
├── main.py              # Game Control loop
├── scores.txt           # Persistent high-score file
└── source/
    ├── constants.py     # All game + RL constants
    ├── setup.py         # Pygame init, asset loading (headless-aware)
    ├── tools.py         # Math / drawing utilities
    ├── stars.py         # Scrolling star background
    ├── scoring.py       # Score load / save
    ├── hud.py           # HUD rendering
    ├── sprites.py       # All sprites: Player, Bee, Butterfly, BossGalaga,
    │                    #   Missile, Explosion, ScoreText + dive path helpers
    ├── stage.py         # Stage / formation / attack / challenge-stage logic
    ├── states.py        # Title, GameOver, Demo, ScoreEntry states
    └── play.py          # Play state (wires everything together)
```

---

## Running the game

```bash
cd Galaga-Env
python galaga.py
```

Keyboard controls:

| Key | Action |
|-----|--------|
| ← → | Move left / right |
| Space | Fire |
| ESC | Skip intro / quit |
| R | Reset play state (debug) |
| K | Kill player (debug) |

---

## RL environment

### Installation

```bash
pip install gymnasium pygame numpy
```

### Quick start

```python
from galaga_env import GalagaEnv

env = GalagaEnv(render_mode='human')   # or None for headless training
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        obs, info = env.reset()

env.close()
```

### Gymnasium registration

After importing `galaga_env`, the environment is auto-registered as **`Galaga-v0`**:

```python
import gymnasium as gym
import galaga_env  # registers Galaga-v0

env = gym.make('Galaga-v0', render_mode=None)
```

---

## Spaces

### Observation space

```
Box(low=0, high=255, shape=(84, 84, 4), dtype=uint8)
```

Four stacked greyscale frames, each 84×84 pixels (following the Atari convention introduced by Mnih et al. 2015).

### Action space

```
Discrete(6)
```

| Index | Meaning |
|-------|---------|
| 0 | NOOP |
| 1 | LEFT |
| 2 | RIGHT |
| 3 | FIRE |
| 4 | LEFT + FIRE |
| 5 | RIGHT + FIRE |

---

## Reward

| Event | Reward |
|-------|--------|
| Bee destroyed (formation) | +50 |
| Bee destroyed (diving) | +100 |
| Butterfly destroyed (formation) | +80 |
| Butterfly destroyed (diving) | +160 |
| Boss destroyed (formation) | +150 |
| Boss diving alone | +400 |
| Boss diving + 1 escort | +800 |
| Boss diving + 2 escorts | +1600 |
| Player killed | −1 |

Rewards accumulate across `skip_frames` frames per `step()` call.

---

## Constructor parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `render_mode` | `None` | `'human'` opens a window; `None` is headless |
| `skip_frames` | `4` | Game frames advanced per `env.step()` call |

---

## Info dict

```python
{
  'score':       int,   # current cumulative score
  'stage':       int,   # current stage number (1-based)
  'lives':       int,   # remaining extra lives
  'num_enemies': int,   # enemies alive on screen
  'num_shots':   int,   # total player shots fired
  'num_hits':    int,   # total player shots that hit
}
```

---

## Enemy system

### Formation layout

```
Row 0:  [ ][ ][ ][B][B][B][B][ ][ ][ ]   4 Boss Galaga
Row 1:  [ ][F][F][F][F][F][F][F][F][ ]   8 Butterfly
Row 2:  [ ][F][F][F][F][F][F][F][F][ ]   8 Butterfly
Row 3:  [E][E][E][E][E][E][E][E][E][E]  10 Bee
Row 4:  [E][E][E][E][E][E][E][E][E][E]  10 Bee
```

Total: **40 enemies** per stage.

### Difficulty progression

| Stages | Attack prob | Max attackers | Bullet prob | Dive speed |
|--------|-------------|---------------|-------------|------------|
| 1–2 | 0.02 | 2 | 0.05 | ×1.0 |
| 3–5 | 0.04 | 3 | 0.10 | ×1.1 |
| 6–10 | 0.06 | 4 | 0.15 | ×1.2 |
| 11–20 | 0.10 | 5 | 0.25 | ×1.5 |
| 21+ | 0.15 | 6 | 0.35 | ×1.8 |

### Challenging stages

Stages 3, 7, 11, 15, 19, … are **challenging stages** with:
- No enemy bullets
- No tractor beams  
- Scripted flight paths only

### Boss Galaga special mechanics

- Requires **2 hits** to destroy while in formation.
- Can attack alone, or with 1–2 Butterfly escorts.
- Escort score multiplier: ×1 (alone) / ×2 (one) / ×4 (two).
- Can fire a **tractor beam** (visual implemented; full capture mechanic planned).

---

## Sprite sheet reference

All sprites come from `resources/graphics/sheet.png`.

| Sprite | x | y | w | h |
|--------|---|---|---|---|
| Player ship | 96 | 0 | 16 | 16 |
| Bee frame 0 | 0 | 32 | 16 | 16 |
| Bee frame 1 | 16 | 32 | 16 | 16 |
| Butterfly frame 0 | 32 | 32 | 16 | 16 |
| Butterfly frame 1 | 48 | 32 | 16 | 16 |
| Boss frame 0 | 64 | 32 | 16 | 16 |
| Boss frame 1 | 80 | 32 | 16 | 16 |
| Boss + captured fighter frame 0 | 64 | 48 | 16 | 32 |
| Boss + captured fighter frame 1 | 80 | 48 | 16 | 32 |
| Tractor beam frame 0 | 112 | 48 | 16 | 16 |
| Tractor beam frame 1 | 128 | 48 | 16 | 16 |
| Player missile | 246 | 67 | 3 | 8 |
| Enemy missile | 246 | 51 | 3 | 8 |

---

## Training tips

- Use **frame-skipping** (`skip_frames=4`) and **frame-stacking** (already built in) to match the standard Atari setup.
- Normalise observations: `obs / 255.0`.
- Standard algorithms that work well on Atari (DQN, PPO, A3C) should transfer directly.
- The environment is **fully deterministic** given a fixed random seed via `env.reset(seed=42)`.

---

## Planned extensions

- [ ] Full tractor beam / captured fighter rescue mechanic
- [ ] Dual Fighter mode
- [ ] Bonus life thresholds (20 000 / 60 000 pts)
- [ ] Challenging stage perfect-bonus detection
- [ ] Enemy transformations (Scorpion, Spy Ship, Galaxian Flagship)
- [ ] ROM-accurate trajectory tables
