"""
galaga_env.py
=============
A Gymnasium-compatible reinforcement learning environment wrapping the
Galaga game.

Observation space
------------------
A flat float32 vector built from the game's ground-truth state rather than
rendered pixels (no CNN / frame-stack needed — see the design rationale in
the project notes: at the in-game resolution, 2-3px bullets are easy to lose
to image downscaling, and a vector exposes exact positions/velocities
instead of making the agent re-derive motion from stacked frames).

Layout (123 values total):
  Player (3)            : player_x, extra_lives, fire_cooldown_remaining
  Formation mask (5x10) : 0 empty / 1 Bee / 2 Butterfly / 3 Boss / 4 Boss (damaged)
  Formation offsets (2) : x_offset, y_offset (formation "breathing" motion)
  Diving enemies (6x6)  : x, y, vx, vy, enemy_type, has_escort  (padded with 0)
  Enemy bullets  (8x4)  : x, y, vx, vy                          (padded with 0)

The tractor-beam / captured-fighter mechanic is not implemented in this
codebase, so it has no representation here.

Action space
------------
  Discrete(6)
    0 – NOOP
    1 – LEFT
    2 – RIGHT
    3 – FIRE
    4 – LEFT + FIRE
    5 – RIGHT + FIRE

Reward (event-based)
---------------------
  score delta * SCORE_SCALE   each step (kills, scaled so a max 1600-pt
                               escort-boss kill is worth 1.0)
  -5.0    player death (once, on the alive->dead transition)
  -20.0   game over (terminal)
  +10.0   stage cleared
  +15.0   perfect bonus (challenging stage, all 40 enemies destroyed)

Episode termination
--------------------
  terminated=True only on game over (no extra lives left). Individual
  player deaths do not end the episode — the agent experiences the full
  multi-life structure.

Usage
-----
    import gymnasium as gym
    from galaga_env import GalagaEnv

    env = GalagaEnv(render_mode='human')   # or None for headless
    obs, info = env.reset()
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break
    env.close()
"""

import os
import sys
import numpy as np

import pygame

# ---------------------------------------------------------------------------
# Gymnasium import (with graceful fallback so the game still runs without it)
# ---------------------------------------------------------------------------
try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_BASE = gym.Env
    _HAS_GYM  = True
except ImportError:
    _GYM_BASE = object
    _HAS_GYM  = False
    print("[GalagaEnv] gymnasium not installed – RL API disabled. "
          "Install with: pip install gymnasium")

# ---------------------------------------------------------------------------
# Game imports  (adjust sys.path if running this file standalone)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from source import constants as c
from source import setup as _setup
from source import sprites
from source import tools
from source.stars import StarField
from source.scoring import load_scores
from source.play import Play

# ---------------------------------------------------------------------------
# State vector layout
# ---------------------------------------------------------------------------
MAX_DIVERS  = 6
MAX_BULLETS = 8
FORMATION_ROWS = c.FORMATION_ROWS   # 5
FORMATION_COLS = c.FORMATION_COLS   # 10

PLAYER_FIELDS    = 3
FORMATION_FIELDS = FORMATION_ROWS * FORMATION_COLS
OFFSET_FIELDS    = 2
DIVER_FIELDS     = MAX_DIVERS * 6
BULLET_FIELDS    = MAX_BULLETS * 4

STATE_SIZE = (PLAYER_FIELDS + FORMATION_FIELDS + OFFSET_FIELDS
              + DIVER_FIELDS + BULLET_FIELDS)   # 123

# Enemy type codes used in both the formation mask and the diver slots
_TYPE_BEE       = 1
_TYPE_BUTTERFLY = 2
_TYPE_BOSS      = 3
_TYPE_BOSS_DMG  = 4   # formation-mask only (boss took one hit)

# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------
SCORE_SCALE          = 1.0 / 1600
REWARD_PLAYER_DEATH  = -5.0
REWARD_GAME_OVER     = -20.0
REWARD_STAGE_CLEAR   = 10.0
REWARD_PERFECT_BONUS = 15.0

# Action index -> (left, right, fire)
_ACTION_MAP = {
    c.RL_ACTION_NOOP:       (False, False, False),
    c.RL_ACTION_LEFT:       (True,  False, False),
    c.RL_ACTION_RIGHT:      (False, True,  False),
    c.RL_ACTION_FIRE:       (False, False, True),
    c.RL_ACTION_LEFT_FIRE:  (True,  False, True),
    c.RL_ACTION_RIGHT_FIRE: (False, True,  True),
}

# Fixed timestep (ms) for headless stepping
STEP_MS = 33   # ~30 fps

# Fire cooldown (ms) – matches FIRE_COOLDOWN in play.py
FIRE_COOLDOWN = 200


class GalagaEnv(_GYM_BASE):
    """
    Gymnasium environment for Galaga.

    Parameters
    ----------
    render_mode : str | None
        'human'  – opens a pygame window and renders each step.
        None     – headless (no window, much faster for training).
    skip_frames : int
        Number of game frames to advance per env.step() call
        (action repeated, reward accumulated).  Default 4.
    """

    metadata = {"render_modes": ["human"], "render_fps": c.FPS}

    def __init__(self, render_mode=None, skip_frames: int = 4):
        if _HAS_GYM:
            super().__init__()

        self.render_mode  = render_mode
        self.skip_frames  = max(1, skip_frames)
        self._headless    = render_mode != 'human'

        # Gymnasium spaces
        if _HAS_GYM:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(STATE_SIZE,),
                dtype=np.float32,
            )
            self.action_space = spaces.Discrete(c.RL_NUM_ACTIONS)

        # Internal pygame surface (always 224×288)
        self._screen: pygame.Surface = None

        # Play state (core game logic)
        self._play: Play = None

        # Synthetic key state used to drive the player
        self._fake_keys = None

        # Tracking
        self._fire_timer       = 0   # tracks cooldown manually
        self._current_time     = 0   # simulated pygame ticks (ms)
        self._stage_start_hits = 0   # num_hits snapshot at the start of the current stage

        self._initialized = False

    # ------------------------------------------------------------------ #
    # Initialisation
    # ------------------------------------------------------------------ #

    def _init_pygame(self):
        if self._initialized:
            return

        _setup.setup_game(headless=self._headless)

        if self._headless:
            self._screen = pygame.Surface(c.DEFAULT_SCREEN_SIZE)
        else:
            self._screen = pygame.display.get_surface()

        self._initialized = True

    def _make_persist(self):
        scores     = load_scores()
        high_score = max(scores, key=lambda r: r.score).score
        return c.Persist(
            stars=StarField(),
            scores=scores,
            current_score=0,
            one_up_score=0,
            high_score=high_score,
            num_shots=0,
            num_hits=0,
            stage_num=0,
        )

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #

    def reset(self, *, seed=None, options=None):
        if _HAS_GYM:
            super().reset(seed=seed)

        self._init_pygame()

        # Reset simulated time
        self._current_time     = 0
        self._fire_timer       = 0
        self._stage_start_hits = 0

        # Create a fresh Play state, skip intro (jump straight into gameplay)
        persist = self._make_persist()
        self._play = Play(persist)
        self._play.current_time = self._current_time

        # Fast-forward through the intro sequence so training starts at gameplay
        self._skip_intro()

        obs  = self._get_state_vector()
        info = self._get_info()
        return obs, info

    def step(self, action: int):
        assert action in _ACTION_MAP, f"Invalid action {action}"

        left, right, fire = _ACTION_MAP[action]
        total_reward = 0.0
        terminated   = False

        for _ in range(self.skip_frames):
            # Build fake key state
            self._fake_keys = _FakeKeys(left=left, right=right)

            # Handle fire cooldown
            shoot = fire and (self._current_time >= self._fire_timer + FIRE_COOLDOWN)
            if shoot:
                self._fire_timer = self._current_time

            # Inject a synthetic SPACE event if firing
            if shoot and self._play.is_player_alive and self._play.can_control_player:
                self._play.fighter_shoots()

            # Snapshot state used for edge-triggered reward events
            prev_score       = self._play.score
            prev_alive       = self._play.is_player_alive
            prev_lives       = self._play.extra_lives
            prev_stage_num   = self._play.stage_num
            was_challenging  = self._play.the_stage.is_challenging if self._play.the_stage else False

            # Advance game one frame
            self._advance_frame(STEP_MS)

            # Score delta, scaled so a max single-kill (boss + 2 escorts,
            # 1600 pts) is worth 1.0
            total_reward += (self._play.score - prev_score) * SCORE_SCALE

            # Player death — edge-triggered so it's only applied once per
            # death. kill_player() respawns synchronously within the same
            # update() call whenever lives remain, so is_player_alive never
            # stays False across a step() boundary except on the very last
            # life — extra_lives dropping is the reliable signal for those
            # in-between deaths; the alive-flag check catches the final one
            # (no respawn, game over follows).
            if prev_lives > self._play.extra_lives or (prev_alive and not self._play.is_player_alive):
                total_reward += REWARD_PLAYER_DEATH

            # Stage clear — edge-triggered on stage_num increasing.
            if self._play.stage_num != prev_stage_num:
                total_reward += REWARD_STAGE_CLEAR
                hits_this_stage = self._play.num_hits - self._stage_start_hits
                if was_challenging and hits_this_stage == 40:
                    total_reward += REWARD_PERFECT_BONUS
                self._stage_start_hits = self._play.num_hits

            # Game over?
            if self._play.is_done or (self._play.should_show_game_over
                                       and self._play.extra_lives == 0):
                total_reward += REWARD_GAME_OVER
                terminated = True
                break

        # Render
        self._play.display(self._screen)
        if not self._headless:
            pygame.display.update()

        obs       = self._get_state_vector()
        truncated = False
        info      = self._get_info()

        return obs, float(total_reward), terminated, truncated, info

    def render(self):
        if self.render_mode == 'human':
            if not self._headless:
                pygame.display.update()

    def close(self):
        if self._initialized:
            pygame.quit()
            self._initialized = False

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _advance_frame(self, dt: int):
        """Step the Play state by dt milliseconds."""
        self._current_time   += dt
        self._play.current_time = self._current_time
        self._play.update(dt, self._fake_keys)
        self._play.display(self._screen)

    def _skip_intro(self):
        """
        Advance through the intro sequence (START_DURATION + stage show + READY)
        so the agent starts in the 'is_ready' state with the player alive.
        """
        from source.play import START_DURATION, STAGE_DURATION, READY_DURATION
        total_skip = START_DURATION + STAGE_DURATION + READY_DURATION + 500
        fake = _FakeKeys(left=False, right=False)
        self._fake_keys = fake
        elapsed = 0
        while elapsed < total_skip:
            self._advance_frame(STEP_MS)
            elapsed += STEP_MS

    # ------------------------------------------------------------------ #
    # State vector construction
    # ------------------------------------------------------------------ #

    def _get_state_vector(self) -> np.ndarray:
        play = self._play

        player_part   = self._player_features(play)
        formation_part, offsets_part = self._formation_features(play)
        divers_part   = self._diver_features(play)
        bullets_part  = self._bullet_features(play)

        return np.concatenate([
            player_part, formation_part, offsets_part, divers_part, bullets_part,
        ]).astype(np.float32)

    def _player_features(self, play) -> np.ndarray:
        player_x = (play.player.x / c.GAME_SIZE.width) if play.player else 0.0
        fire_cooldown_remaining = max(
            0.0, (self._fire_timer + FIRE_COOLDOWN) - self._current_time
        ) / FIRE_COOLDOWN
        return np.array([
            player_x,
            play.extra_lives / 5.0,
            fire_cooldown_remaining,
        ], dtype=np.float32)

    def _formation_features(self, play):
        mask = np.zeros((FORMATION_ROWS, FORMATION_COLS), dtype=np.float32)
        x_off, y_off = 0.0, 0.0

        if play.the_stage:
            for (row, col), enemy in play.the_stage.get_grid().items():
                if isinstance(enemy, sprites.BossGalaga):
                    mask[row, col] = _TYPE_BOSS_DMG if enemy.formation_hits > 0 else _TYPE_BOSS
                elif isinstance(enemy, sprites.Butterfly):
                    mask[row, col] = _TYPE_BUTTERFLY
                elif isinstance(enemy, sprites.Bee):
                    mask[row, col] = _TYPE_BEE
            _spread, x_off, y_off = tools.calc_formation(self._current_time)

        offsets = np.array([x_off, y_off], dtype=np.float32)
        return mask.flatten(), offsets

    def _diver_features(self, play) -> np.ndarray:
        divers = [e for e in play.enemies if e.state == 'diving']
        divers.sort(key=lambda e: e.y, reverse=True)   # closest to player first
        divers = divers[:MAX_DIVERS]

        out = np.zeros((MAX_DIVERS, 6), dtype=np.float32)
        for i, e in enumerate(divers):
            if isinstance(e, sprites.BossGalaga):
                enemy_type = 2
                has_escort = 1.0 if any(esc.alive() for esc in e.escorts) else 0.0
            elif isinstance(e, sprites.Butterfly):
                enemy_type, has_escort = 1, 0.0
            else:
                enemy_type, has_escort = 0, 0.0

            out[i] = (
                e.x / c.GAME_SIZE.width,
                e.y / c.GAME_SIZE.height,
                e.vx,
                e.vy,
                enemy_type,
                has_escort,
            )
        return out.flatten()

    def _bullet_features(self, play) -> np.ndarray:
        player_y = play.player.y if play.player else c.STAGE_BOTTOM_Y - 16
        bullets = sorted(play.enemy_bullets, key=lambda b: abs(b.y - player_y))
        bullets = bullets[:MAX_BULLETS]

        out = np.zeros((MAX_BULLETS, 4), dtype=np.float32)
        for i, b in enumerate(bullets):
            out[i] = (
                b.x / c.GAME_SIZE.width,
                b.y / c.GAME_SIZE.height,
                b.vel.x,
                b.vel.y,
            )
        return out.flatten()

    def _get_info(self) -> dict:
        return {
            'score':       self._play.score,
            'stage':       self._play.stage_num,
            'lives':       self._play.extra_lives,
            'num_enemies': len(self._play.enemies),
            'num_shots':   self._play.num_shots,
            'num_hits':    self._play.num_hits,
        }


# ---------------------------------------------------------------------------
# Fake key state  (mimics pygame.key.get_pressed() dict-like object)
# ---------------------------------------------------------------------------

class _FakeKeys:
    """
    Simulates the dict-like object returned by pygame.key.get_pressed().
    Only LEFT and RIGHT are needed; FIRE is handled via synthetic events.
    """
    def __init__(self, left=False, right=False):
        self._map = {
            pygame.K_LEFT:  left,
            pygame.K_RIGHT: right,
            pygame.K_SPACE: False,
        }

    def __getitem__(self, key):
        return self._map.get(key, False)


# ---------------------------------------------------------------------------
# Convenience: register with Gymnasium if available
# ---------------------------------------------------------------------------
if _HAS_GYM:
    try:
        gym.register(
            id='Galaga-v0',
            entry_point='galaga_env:GalagaEnv',
            max_episode_steps=10_000,
        )
    except Exception:
        pass   # already registered or gym version mismatch


# ---------------------------------------------------------------------------
# Quick smoke-test  (python galaga_env.py)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("Running GalagaEnv smoke-test (headless, 200 random steps)…")
    env = GalagaEnv(render_mode=None, skip_frames=4)
    obs, info = env.reset()
    print(f"  obs shape: {obs.shape}, dtype: {obs.dtype}")
    print(f"  info: {info}")

    total_reward = 0.0
    for step_i in range(200):
        action = np.random.randint(0, c.RL_NUM_ACTIONS)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated:
            print(f"  Episode ended at step {step_i}")
            break

    print(f"  Total reward after {step_i+1} steps: {total_reward}")
    print(f"  Final info: {info}")
    env.close()
    print("Smoke-test complete.")
