# stage.py
"""
Manages the current stage's enemy formation, wave-entry spawning,
attack dispatching, and challenging-stage logic.

Two separate firing systems:
  1. Entry fire  – enemies can shoot while following their entry path into
                   the formation.  Probability scales with stage number.
                   Active from the very first enemy spawn.

  2. Formation attacks – once all enemies have spawned (plus a short idle),
                         enemies periodically break from the formation to dive
                         at the player, shooting during the dive.
                         Attack frequency, bullet density and dive speed all
                         increase with stage number.
"""

import math
import random
import pygame
from pygame.math import Vector2

from . import constants as c, tools
from . import sprites as sp


# ---------------------------------------------------------------------------
# Timing constants
# ---------------------------------------------------------------------------

# Gap between each successive enemy being added to the screen
SPAWN_DELAY = 220   # ms

# Short idle after the last enemy spawns before the first formation attack.
# The arcade game launches the first dive almost immediately after the
# formation fills, so keep this value small.
IDLE_BEFORE_ATTACKS = 800   # ms

# Maximum enemy bullets allowed on screen at once
MAX_ENEMY_BULLETS = 3

# Enemy projectile speed (pixels / ms)
ENEMY_BULLET_SPEED = 0.065

# Enemies may only open fire while positioned in the upper half of the play
# area — if they shot from just above the player there'd be no time to react.
ENEMY_FIRE_MAX_Y = (c.STAGE_TOP_Y + c.STAGE_BOTTOM_Y) / 2

# Overall multiplier applied to both entry-fire and dive-fire probabilities.
FIRE_PROB_MULTIPLIER = 2.0

# ---- Entry-fire (shooting while enemies enter the stage) ----
# Check interval: how often we roll for a shot during entry phase
ENTRY_FIRE_INTERVAL = 550   # ms

# Base probability per check at stage 1. Scales linearly up to a cap.
ENTRY_FIRE_BASE_PROB  = 0.04
ENTRY_FIRE_SCALE      = 0.012   # added per stage above 1
ENTRY_FIRE_MAX_PROB   = 0.55    # hard cap so stage 50 isn't absurd

# ---- Formation-attack dispatch ----
# Roll interval shrinks as stage number grows so attacks come more often.
ATTACK_INTERVAL_BASE = 900    # ms at stage 1
ATTACK_INTERVAL_MIN  = 180    # ms floor at very high stages

# ---- Formation-fire (shooting while diving) ----
# Separate timer from attack dispatch; checked every DIVE_FIRE_INTERVAL ms.
DIVE_FIRE_INTERVAL = 350    # ms


class Stage:
    """
    Encapsulates everything about one numbered stage.

    Parameters
    ----------
    stage_num : int
        1-based stage number.
    enemies_group : pygame.sprite.Group
        Shared sprite group managed by Play state.
    enemy_bullets_group : pygame.sprite.Group
        Shared sprite group for enemy projectiles.
    """

    def __init__(self, stage_num: int,
                 enemies_group: pygame.sprite.Group,
                 enemy_bullets_group: pygame.sprite.Group):

        self.stage_num = stage_num
        self.enemies_group = enemies_group
        self.enemy_bullets_group = enemy_bullets_group

        self.is_challenging = c.is_challenging_stage(stage_num)
        self.difficulty = c.get_difficulty(stage_num)

        # 2D grid  (row, col) -> Enemy
        self._grid: dict = {}

        # Spawn queue – enemies waiting to enter the screen
        self._spawn_queue: list = []
        self._spawn_timer: float = 0.0
        self._spawn_done: bool = False

        # ---- Attack gate ----
        # Enabled after _spawn_done + short idle.  Once True it stays True
        # for the remainder of the stage; individual enemy state does NOT
        # block it.
        self._idle_timer: float = 0.0
        self._attacks_enabled: bool = False

        # Rolling timer for formation-attack dispatch attempts
        self._attack_timer: float = 0.0

        # Rolling timer for dive-fire checks (enemies shooting while diving)
        self._dive_fire_timer: float = 0.0

        # Rolling timer for entry-fire checks
        self._entry_fire_timer: float = 0.0

        # Pre-compute how often to attempt attacks for this stage
        # Interval shrinks with higher stages so attacks come faster.
        stage_factor = min(self.stage_num / 30.0, 1.0)   # 0→1 as stage grows
        self._attack_interval = ATTACK_INTERVAL_BASE - stage_factor * (
            ATTACK_INTERVAL_BASE - ATTACK_INTERVAL_MIN)

        # Entry-fire probability for this stage
        raw = ENTRY_FIRE_BASE_PROB + (stage_num - 1) * ENTRY_FIRE_SCALE
        self._entry_fire_prob = min(raw, ENTRY_FIRE_MAX_PROB)

        # Build the formation (populates _grid and _spawn_queue)
        self._build_formation()

    # ------------------------------------------------------------------ #
    # Formation construction
    # ------------------------------------------------------------------ #

    def _formation_world_pos(self, col: int, row: int) -> tuple:
        """Static (non-oscillating) world position for a formation slot."""
        spread = (c.FORMATION_MIN_SPREAD + c.FORMATION_MAX_SPREAD) // 2
        x_off  = c.GAME_CENTER.x - (c.FORMATION_COLS * (16 + spread)) // 2
        x = x_off + col * (16 + spread)
        y = c.STAGE_TOP_Y + 16 + row * (16 + spread)
        return x, y

    def _build_formation(self):
        """
        Create all 40 Enemy objects and queue them for on-screen entry.

        Classic Galaga spawn order:
          Rows 4→3 (Bees, bottom rows first)
          Rows 2→1 (Butterflies)
          Row 0    (Bosses, last to arrive)
        """
        spawn_order = []

        # Bees – rows 4 and 3 (10 per row)
        for row in [4, 3]:
            for col in range(10):
                key = (row, col)
                if key not in c.FORMATION_MAP:
                    continue
                fx, fy = self._formation_world_pos(col, row)
                path = (sp.make_bee_entry_path_left(fx, fy) if col < 5
                        else sp.make_bee_entry_path_right(fx, fy))
                enemy = sp.Bee(col, row, path)
                self._grid[key] = enemy
                spawn_order.append(enemy)

        # Butterflies – rows 2 and 1 (8 per row)
        for row in [2, 1]:
            for col in range(1, 9):
                key = (row, col)
                if key not in c.FORMATION_MAP:
                    continue
                fx, fy = self._formation_world_pos(col, row)
                path = sp.make_butterfly_entry_path_top(fx, fy)
                enemy = sp.Butterfly(col, row, path)
                self._grid[key] = enemy
                spawn_order.append(enemy)

        # Bosses – row 0, cols 3-6
        for col in range(3, 7):
            key = (0, col)
            fx, fy = self._formation_world_pos(col, 0)
            path = sp.make_boss_entry_path(fx, fy)
            enemy = sp.BossGalaga(col, 0, path)
            self._grid[key] = enemy
            spawn_order.append(enemy)

        self._spawn_queue = spawn_order

    # ------------------------------------------------------------------ #
    # Spawning
    # ------------------------------------------------------------------ #

    def _spawn_next(self):
        """Pop the next enemy from the queue and add it to the live group."""
        if not self._spawn_queue:
            self._spawn_done = True
            return
        enemy = self._spawn_queue.pop(0)
        enemy.has_spawned = True
        self.enemies_group.add(enemy)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _living_in_state(self, *states) -> list:
        """All alive enemies whose state is one of the given values."""
        return [e for e in self.enemies_group
                if e.alive() and e.state in states]

    def _fire_at_player(self, shooter, player_x: float, player_y: float):
        """Spawn one enemy bullet aimed roughly at the player."""
        if len(self.enemy_bullets_group) >= MAX_ENEMY_BULLETS:
            return
        dx = player_x - shooter.x
        dy = player_y - shooter.y
        dist = max(1.0, math.sqrt(dx * dx + dy * dy))
        vx = ENEMY_BULLET_SPEED * dx / dist
        vy = ENEMY_BULLET_SPEED * dy / dist
        bullet = sp.Missile(shooter.x, shooter.y + 8,
                            Vector2(vx, vy), is_enemy=True)
        self.enemy_bullets_group.add(bullet)

    # ------------------------------------------------------------------ #
    # Entry fire – enemies shoot while still following their entry path
    # ------------------------------------------------------------------ #

    def _maybe_entry_fire(self, player_x: float, player_y: float):
        """
        During the spawn phase any entering enemy that is already on-screen
        and below the upper third of the play area may fire at the player.

        This is deliberately kept independent of _attacks_enabled so that
        players are under threat from the very first frame of the stage.
        """
        if self.is_challenging:
            return   # no bullets on bonus stages
        if len(self.enemy_bullets_group) >= MAX_ENEMY_BULLETS:
            return

        # Only consider enemies that are visible (y > top boundary + margin)
        # and still in the upper half of the play area.
        on_screen = [e for e in self._living_in_state('entering')
                     if c.STAGE_TOP_Y + 30 < e.y <= ENEMY_FIRE_MAX_Y]
        if not on_screen:
            return

        if random.random() > min(self._entry_fire_prob * FIRE_PROB_MULTIPLIER, 1.0):
            return

        shooter = random.choice(on_screen)
        self._fire_at_player(shooter, player_x, player_y)

    # ------------------------------------------------------------------ #
    # Dive fire – enemies shoot while performing a formation attack
    # ------------------------------------------------------------------ #

    def _maybe_dive_fire(self, player_x: float, player_y: float):
        """
        Any diving enemy that has its can_fire flag set may shoot.
        Probability comes from the stage difficulty table (bullet_prob).
        """
        if self.is_challenging:
            return
        if len(self.enemy_bullets_group) >= MAX_ENEMY_BULLETS:
            return

        divers = [e for e in self._living_in_state('diving')
                  if e.can_fire and e.y <= ENEMY_FIRE_MAX_Y]
        if not divers:
            return

        diff = self.difficulty
        if random.random() > min(diff['bullet_prob'] * FIRE_PROB_MULTIPLIER, 1.0):
            return

        shooter = random.choice(divers)
        self._fire_at_player(shooter, player_x, player_y)

    # ------------------------------------------------------------------ #
    # Formation-attack dispatch
    # ------------------------------------------------------------------ #

    def _try_dispatch_attack(self, player_x: float):
        """
        Possibly send one enemy (or a boss group) out of formation to dive.
        Runs on a timer once _attacks_enabled is True.
        """
        diff = self.difficulty

        # Probabilistic gate — even when the timer fires we don't always attack
        if random.random() > diff['attack_prob']:
            return

        # Don't exceed the max-simultaneous-divers cap for this stage
        diving_count = sum(1 for e in self.enemies_group if e.state == 'diving')
        if diving_count >= diff['max_attackers']:
            return

        candidates = self._living_in_state('formation')
        if not candidates:
            return

        attacker = random.choice(candidates)

        if isinstance(attacker, sp.BossGalaga):
            self._dispatch_boss_attack(attacker, player_x, diff)
        else:
            self._dispatch_solo_attack(attacker, player_x, diff)

    def _dispatch_solo_attack(self, enemy, player_x: float, diff: dict):
        if isinstance(enemy, sp.Bee):
            path = sp.make_bee_dive_path(enemy.x, enemy.y, player_x)
        elif isinstance(enemy, sp.Butterfly):
            path = sp.make_butterfly_dive_path(enemy.x, enemy.y, player_x)
        else:
            path = sp.make_boss_dive_path(enemy.x, enemy.y, player_x)
        enemy.start_dive(path, speed_mult=diff['dive_speed'])

    def _dispatch_boss_attack(self, boss: sp.BossGalaga,
                              player_x: float, diff: dict):
        """Boss optionally brings 0-2 Butterfly escorts."""
        butterfly_candidates = [e for e in self._living_in_state('formation')
                                if isinstance(e, sp.Butterfly)]
        num_escorts = min(random.choice([0, 0, 1, 2]),
                          len(butterfly_candidates))
        escorts = random.sample(butterfly_candidates, num_escorts)

        path = sp.make_boss_dive_path(boss.x, boss.y, player_x)
        boss.start_dive(path, speed_mult=diff['dive_speed'])
        boss.escorts = escorts

        for i, esc in enumerate(escorts):
            offset_x = (-1 if i == 0 else 1) * 20
            esc.is_escort     = True
            esc.escort_leader = boss
            esc.escort_offset = Vector2(offset_x, 4)
            esc.state = 'diving'

    # ------------------------------------------------------------------ #
    # Formation oscillation
    # ------------------------------------------------------------------ #

    def update_formation_positions(self, time_ms: int):
        """
        Move every formation-state enemy to its oscillating grid slot.
        Enemies that have been destroyed are pruned from the grid here.
        Enemies that are returning from a dive have their target updated
        so they home in on the (moving) slot rather than a stale position.
        """
        for key in list(self._grid.keys()):
            enemy = self._grid[key]
            if enemy.has_spawned and not enemy.alive():
                del self._grid[key]
                continue
            if not enemy.has_spawned:
                continue   # still waiting in the spawn queue, not destroyed
            fx, fy = enemy.formation_pos(time_ms)
            if enemy.state == 'formation':
                enemy.x = fx
                enemy.y = fy
            elif enemy.state == 'returning':
                enemy.set_return_target(fx, fy)

    # ------------------------------------------------------------------ #
    # Main update  (called every frame by Play state)
    # ------------------------------------------------------------------ #

    def update(self, delta_time: int, flash_flag: bool,
               current_time_ms: int,
               player_x: float, player_y: float):

        # ── 1. Trickle enemies onto the screen ────────────────────────────
        if not self._spawn_done:
            self._spawn_timer += delta_time
            if self._spawn_timer >= SPAWN_DELAY:
                self._spawn_timer -= SPAWN_DELAY
                self._spawn_next()

        # ── 2. Entry-fire: shoot at player while still entering ────────────
        #    Runs from the very first enemy spawn, regardless of attacks gate.
        self._entry_fire_timer += delta_time
        if self._entry_fire_timer >= ENTRY_FIRE_INTERVAL:
            self._entry_fire_timer -= ENTRY_FIRE_INTERVAL
            self._maybe_entry_fire(player_x, player_y)

        # ── 3. Enable formation attacks once spawning is complete ──────────
        #    We use a simple idle timer that starts counting as soon as
        #    _spawn_done flips True.  We do NOT require every enemy to be
        #    simultaneously in 'formation' state — that condition is almost
        #    never satisfied in practice because enemies die, dive, or return
        #    at all times.
        if not self._attacks_enabled:
            if self._spawn_done:
                self._idle_timer += delta_time
                if self._idle_timer >= IDLE_BEFORE_ATTACKS:
                    self._attacks_enabled = True

        # ── 4. Formation attacks and dive-fire ────────────────────────────
        if self._attacks_enabled:
            # Attack dispatch
            self._attack_timer += delta_time
            if self._attack_timer >= self._attack_interval:
                self._attack_timer -= self._attack_interval
                self._try_dispatch_attack(player_x)

            # Dive-fire (separate, faster timer)
            self._dive_fire_timer += delta_time
            if self._dive_fire_timer >= DIVE_FIRE_INTERVAL:
                self._dive_fire_timer -= DIVE_FIRE_INTERVAL
                self._maybe_dive_fire(player_x, player_y)

        # ── 5. Formation oscillation ───────────────────────────────────────
        self.update_formation_positions(current_time_ms)

        # ── 6. Advance all enemy sprites ──────────────────────────────────
        self.enemies_group.update(delta_time, flash_flag)

        # ── 7. Advance and cull enemy bullets ─────────────────────────────
        for bullet in list(self.enemy_bullets_group):
            bullet.update(delta_time, flash_flag)
            if (bullet.y < 0 or bullet.y > c.GAME_SIZE.height or
                    bullet.x < 0 or bullet.x > c.GAME_SIZE.width):
                bullet.kill()

    # ------------------------------------------------------------------ #
    # Status queries
    # ------------------------------------------------------------------ #

    def is_clear(self) -> bool:
        """True when every enemy has been destroyed and spawning is done."""
        return self._spawn_done and len(self.enemies_group) == 0

    def enemy_count(self) -> int:
        return len(self.enemies_group)

    def get_grid(self) -> dict:
        return dict(self._grid)
