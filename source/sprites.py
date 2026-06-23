# sprites.py
"""
All game sprites for Galaga.

Sprite sheet coordinate reference (x, y, w, h):
  Player ship     :  (96,  0, 16, 16)   grab_sheet(6*16, 0, 16, 16)
  Bee  frame 0    :  (128, 32, 16, 16)
  Bee  frame 1    :  (144, 32, 16, 16)
  Butterfly f0    :  (32, 32, 16, 16)
  Butterfly f1    :  (48, 32, 16, 16)
  Boss frame 0    :  (112, 96, 16, 16)
  Boss frame 1    :  (128, 96, 16, 16)
  Boss+cap frame0 :  (64, 48, 16, 32)   (boss with captured fighter beneath)
  Boss+cap frame1 :  (80, 48, 16, 32)
  Tractor beam    :  (112,48, 16, 16) / (128,48, 16, 16)
  Player missile  :  (246,67,  3,  8)
  Enemy  missile  :  (246,51,  3,  8)
  Explosion other :  (224,80, 16,16) (240,80,16,16) (224,96,16,16) (0,112,32,32) (32,112,32,32)
  Explosion player:  (64,112,32,32) (96,112,32,32) (128,112,32,32) (160,112,32,32)
"""

import math
import pygame
from pygame.math import Vector2

from . import constants as c, tools
from .constants import Rectangle
from .tools import grab_sheet, time_millis


# ---------------------------------------------------------------------------
# Base sprite
# ---------------------------------------------------------------------------

class GalagaSprite(pygame.sprite.Sprite):
    def __init__(self, x, y, width, height, *groups):
        super().__init__(*groups)
        self.rect = pygame.Rect(0, 0, width, height)
        self.x = x
        self.y = y
        self.image = None
        self.image_offset_x: int = 0
        self.image_offset_y: int = 0
        self.is_visible: bool = True
        self.flip_horizontal: bool = False
        self.flip_vertical: bool = False

    @property
    def x(self):
        return self.rect.centerx

    @x.setter
    def x(self, value):
        self.rect.centerx = int(value)

    @property
    def y(self):
        return self.rect.centery

    @y.setter
    def y(self, value):
        self.rect.centery = int(value)

    def update(self, delta_time: int, flash_flag: bool):
        pass

    def display(self, surface: pygame.Surface):
        if self.image is not None and self.is_visible:
            image = pygame.transform.flip(self.image, self.flip_horizontal, self.flip_vertical)
            w, h = image.get_size()
            x = self.x - w // 2 + self.image_offset_x
            y = self.y - h // 2 + self.image_offset_y
            surface.blit(image, (x, y))


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

class Player(GalagaSprite):
    def __init__(self, x, y):
        super().__init__(x, y, 14, 12)
        self.image = grab_sheet(6 * 16, 0 * 16, 16, 16)
        self.image_offset_x = 1

    def update(self, delta_time, keys):
        s = round(c.PLAYER_SPEED * delta_time)
        if keys[pygame.K_RIGHT]:
            self.x += s
        elif keys[pygame.K_LEFT]:
            self.x -= s


# ---------------------------------------------------------------------------
# Missile
# ---------------------------------------------------------------------------

class Missile(GalagaSprite):
    ENEMY_MISSILE  = (246, 51, 3, 8)
    PLAYER_MISSILE = (246, 67, 3, 8)

    def __init__(self, x, y, vel: Vector2, is_enemy: bool):
        super().__init__(x, y, 2, 10)
        self.vel = vel
        self.is_enemy = is_enemy
        ix, iy, w, h = self.ENEMY_MISSILE if is_enemy else self.PLAYER_MISSILE
        self.image = grab_sheet(ix, iy, w, h)

    def update(self, delta_time: int, flash_flag: bool):
        self.x += round(self.vel.x * delta_time)
        self.y += round(self.vel.y * delta_time)


# ---------------------------------------------------------------------------
# Explosion
# ---------------------------------------------------------------------------

class Explosion(GalagaSprite):
    PLAYER_FRAME_DURATION = 140
    OTHER_FRAME_DURATION  = 120

    PLAYER_FRAMES = [
        Rectangle(64,  112, 32, 32),
        Rectangle(96,  112, 32, 32),
        Rectangle(128, 112, 32, 32),
        Rectangle(160, 112, 32, 32),
    ]

    OTHER_FRAMES = [
        Rectangle(224, 80,  16, 16),
        Rectangle(240, 80,  16, 16),
        Rectangle(224, 96,  16, 16),
        Rectangle(0,   112, 32, 32),
        Rectangle(32,  112, 32, 32),
    ]

    def __init__(self, x: int, y: int, is_player_type=False):
        super().__init__(x, y, 16, 16)
        self.is_player_type = is_player_type
        self.frame_timer = 0
        if is_player_type:
            self.frames = iter(self.PLAYER_FRAMES)
            self.frame_duration = self.PLAYER_FRAME_DURATION
        else:
            self.frames = iter(self.OTHER_FRAMES)
            self.frame_duration = self.OTHER_FRAME_DURATION
        self.image = None
        self._next_frame()

    def _next_frame(self):
        frame = next(self.frames)
        self.image = grab_sheet(frame.x, frame.y, frame.width, frame.height)
        self.frame_timer = 0

    def update(self, delta_time: int, flash_flag: bool):
        self.frame_timer += delta_time
        if self.frame_timer >= self.frame_duration:
            try:
                self._next_frame()
            except StopIteration:
                self.kill()

    def display(self, surface: pygame.Surface):
        super().display(surface)


# ---------------------------------------------------------------------------
# Score pop-up text
# ---------------------------------------------------------------------------

def create_score_surface(number):
    sheet_y   = 240
    char_width  = 5
    char_height = 8
    sheet_char_width = 4

    number   = int(number)
    str_num  = str(number)
    length   = len(str_num)

    surface = pygame.Surface((char_width * length, char_height)).convert_alpha()
    color   = c.BLUE if number in (800, 1000) else c.YELLOW

    for i, character in enumerate(str_num):
        value      = int(character)
        sheet_x    = value * sheet_char_width
        num_sprite = grab_sheet(sheet_x, sheet_y, 4, 8)
        surface.blit(num_sprite, (i * char_width, 0))

    pixels = pygame.PixelArray(surface)
    pixels.replace((255, 255, 255), color)
    pixels.close()
    return surface


class ScoreText(GalagaSprite):
    text_sprites = pygame.sprite.Group()

    def __init__(self, x, y, number, lifetime=950):
        super().__init__(x, y, 1, 1, self.text_sprites)
        self.number   = number
        self.image    = create_score_surface(self.number)
        self.lifetime = lifetime

    def update(self, delta_time: int, flash_flag: bool):
        if self.lifetime < 0:
            self.kill()
            return
        self.lifetime -= delta_time


# ---------------------------------------------------------------------------
# Enemy base class
# ---------------------------------------------------------------------------

class Enemy(GalagaSprite):
    """
    Base class for all Galaga enemies.

    State machine:
      'entering'   – following entry path to formation slot
      'formation'  – hovering in formation (oscillates with it)
      'diving'     – following attack path
      'returning'  – returning to formation slot after attack
      'captured'   – (fighter only) being carried by boss

    Subclasses define:
      FRAMES       list of (x, y, w, h) tuples from sheet.png
      SCORE_FORMATION, SCORE_DIVING
    """

    FRAMES: list = []
    SCORE_FORMATION = 0
    SCORE_DIVING    = 0

    # Speed (pixels / ms) for path following
    ENTRY_SPEED    = 0.12
    DIVE_SPEED_BASE = 0.14
    RETURN_SPEED   = 0.10

    def __init__(self, formation_col: int, formation_row: int, entry_path: list):
        """
        formation_col / formation_row : grid position in the formation
        entry_path : list of (x, y) waypoints the enemy follows to reach its slot
        """
        super().__init__(-50, -50, 14, 14)

        self.formation_col = formation_col
        self.formation_row = formation_row

        # Path following
        self._path    = list(entry_path)
        self._path_i  = 0
        self._speed   = self.ENTRY_SPEED

        # Start position at first waypoint
        if self._path:
            self.x, self.y = self._path[0]

        # State
        self.state = 'entering'   # entering | formation | diving | returning

        # Dive path (set when dive starts)
        self._dive_path = []
        self._dive_i    = 0

        # Animation
        self._anim_frame = 0

        # Bullet cooldown (managed externally by stage / play state)
        self.can_fire = True

        # Whether this enemy is an escort follower (set by boss)
        self.is_escort    = False
        self.escort_offset = Vector2(0, 0)  # relative to leader
        self.escort_leader = None

        # Dive speed multiplier (set from difficulty)
        self.dive_speed_mult = 1.0

        # Set True by Stage._spawn_next() once this enemy is actually added
        # to the live sprite group. Needed because .alive() is also False
        # before that point (not yet in any group) — without this flag,
        # Stage.update_formation_positions() can't tell "destroyed" apart
        # from "still waiting in the spawn queue".
        self.has_spawned = False

        # Velocity (pixels / ms), recomputed each update() from position
        # deltas — used by external consumers (e.g. the RL env) that need
        # a diving enemy's heading without re-deriving it from raw frames.
        self.vx = 0.0
        self.vy = 0.0
        self._prev_x = self.x
        self._prev_y = self.y

        self._load_frame(0)

    # ------------------------------------------------------------------ #
    # Image
    # ------------------------------------------------------------------ #

    def _load_frame(self, frame_index: int):
        if not self.FRAMES:
            return
        idx = frame_index % len(self.FRAMES)
        x, y, w, h = self.FRAMES[idx]
        self.image = grab_sheet(x, y, w, h)

    # ------------------------------------------------------------------ #
    # Path helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _move_toward(ox, oy, tx, ty, speed, dt):
        """Move (ox,oy) toward (tx,ty) at speed*dt, return new pos + arrived flag."""
        dx   = tx - ox
        dy   = ty - oy
        dist = math.sqrt(dx * dx + dy * dy)
        step = speed * dt
        if step >= dist:
            return tx, ty, True
        ratio = step / dist
        return ox + dx * ratio, oy + dy * ratio, False

    def _follow_path(self, path, path_i, speed, dt):
        """Advance along path; return (new_x, new_y, new_i, finished)."""
        if path_i >= len(path):
            return self.x, self.y, path_i, True

        tx, ty = path[path_i]
        nx, ny, arrived = self._move_toward(self.x, self.y, tx, ty, speed, dt)
        if arrived:
            path_i += 1
            if path_i >= len(path):
                return tx, ty, path_i, True
        return nx, ny, path_i, False

    # ------------------------------------------------------------------ #
    # Formation position
    # ------------------------------------------------------------------ #

    def formation_pos(self, time_ms: int):
        """Return (x, y) world position for this enemy's formation slot."""
        spread, x_off, y_off = tools.calc_formation(time_ms)
        # Centre the formation horizontally on screen
        x_off += c.GAME_CENTER.x - (c.FORMATION_COLS * (16 + spread)) // 2
        x = x_off + self.formation_col * (16 + spread)
        y = c.STAGE_TOP_Y + 16 + self.formation_row * (16 + spread)
        return x, y

    # ------------------------------------------------------------------ #
    # State transitions
    # ------------------------------------------------------------------ #

    def start_dive(self, path: list, speed_mult=1.0):
        """Begin a dive attack along the given waypoint path."""
        self.state = 'diving'
        self._dive_path = list(path)
        self._dive_i    = 0
        self.dive_speed_mult = speed_mult

    def _finish_dive(self):
        """Called when the enemy exits the screen after a dive."""
        self.state = 'returning'
        self._speed = self.RETURN_SPEED

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #

    def update(self, delta_time: int, flash_flag: bool):
        self._anim_frame = 1 if flash_flag else 0
        self._load_frame(self._anim_frame)

        if self.state == 'entering':
            self._update_entering(delta_time)
        elif self.state == 'formation':
            self._update_formation(delta_time)
        elif self.state == 'diving':
            self._update_diving(delta_time)
        elif self.state == 'returning':
            self._update_returning(delta_time)

        if delta_time > 0:
            self.vx = (self.x - self._prev_x) / delta_time
            self.vy = (self.y - self._prev_y) / delta_time
        self._prev_x, self._prev_y = self.x, self.y

    def _update_entering(self, dt):
        nx, ny, self._path_i, done = self._follow_path(
            self._path, self._path_i, self._speed, dt)
        self.x, self.y = nx, ny
        if done:
            self.state = 'formation'

    def _update_formation(self, dt):
        # Formation oscillation handled by play state, which sets x/y each tick
        pass  # position set externally via formation_pos()

    def _update_diving(self, dt):
        if self.is_escort and self.escort_leader is not None:
            # If the leader was destroyed mid-dive, its sprite is removed
            # from the groups but its attributes (including .state) are
            # left untouched, so check .alive() first or the escort would
            # keep tailing a frozen leader and never return to formation.
            leader = self.escort_leader
            if not leader.alive() or leader.state != 'diving':
                self._finish_dive()
                return
            # Escort follows leader offset
            self.x = leader.x + self.escort_offset.x
            self.y = leader.y + self.escort_offset.y
            return

        speed = self.DIVE_SPEED_BASE * self.dive_speed_mult
        nx, ny, self._dive_i, done = self._follow_path(
            self._dive_path, self._dive_i, speed, dt)
        self.x, self.y = nx, ny
        if done:
            self._finish_dive()

    def _update_returning(self, dt):
        # Return to formation slot – use current_time from play state (injected externally)
        target_x, target_y = self._return_target if hasattr(self, '_return_target') else (self.x, self.y)
        nx, ny, arrived = self._move_toward(
            self.x, self.y, target_x, target_y, self.RETURN_SPEED, dt)
        self.x, self.y = nx, ny
        if arrived:
            self.state = 'formation'

    def set_return_target(self, x, y):
        self._return_target = (x, y)

    # ------------------------------------------------------------------ #
    # Score query
    # ------------------------------------------------------------------ #

    def get_score(self):
        if self.state == 'formation':
            return self.SCORE_FORMATION
        return self.SCORE_DIVING


# ---------------------------------------------------------------------------
# Bee  (Zako)
# ---------------------------------------------------------------------------

class Bee(Enemy):
    """
    Blue/yellow striped enemy. Cheapest, most numerous.
    Frames at row y=32 of sheet.
    """
    FRAMES = [
        (128, 32, 16, 16),   # wings up
        (144, 32, 16, 16),   # wings down
    ]
    SCORE_FORMATION = c.SCORE_BEE_FORMATION
    SCORE_DIVING    = c.SCORE_BEE_DIVING


# ---------------------------------------------------------------------------
# Butterfly  (Goei)
# ---------------------------------------------------------------------------

class Butterfly(Enemy):
    """
    Red butterfly enemy.
    Frames at y=32, x=32..48.
    """
    FRAMES = [
        (32, 32, 16, 16),
        (48, 32, 16, 16),
    ]
    SCORE_FORMATION = c.SCORE_BUTTERFLY_FORMATION
    SCORE_DIVING    = c.SCORE_BUTTERFLY_DIVING


# ---------------------------------------------------------------------------
# Boss Galaga
# ---------------------------------------------------------------------------

class BossGalaga(Enemy):
    """
    Large green flagship.
    Two animation frames at y=16, x=0..16 (full health, green/yellow).
    After taking one formation hit it turns purple/blue: x=128..144, y=16.
    Can carry a captured fighter: shows extended sprite at y=48.

    Tractor beam state machine:
      beam_state: None | 'loop' | 'positioning' | 'beaming' | 'returning'
    """

    FRAMES = [
        (0, 16, 16, 16),
        (16, 16, 16, 16),
    ]

    # Shown once the boss has taken one hit while in formation
    DAMAGED_FRAMES = [
        (128, 16, 16, 16),
        (144, 16, 16, 16),
    ]

    # When carrying a captured fighter
    CAPTURED_FRAMES = [
        (64, 48, 16, 32),
        (80, 48, 16, 32),
    ]

    # Tractor beam visual frames
    BEAM_FRAMES = [
        (112, 48, 16, 16),
        (128, 48, 16, 16),
    ]

    SCORE_FORMATION       = c.SCORE_BOSS_FORMATION
    SCORE_DIVING          = c.SCORE_BOSS_DIVING_ALONE
    SCORE_DIVING_ONE_ESC  = c.SCORE_BOSS_DIVING_ONE
    SCORE_DIVING_TWO_ESC  = c.SCORE_BOSS_DIVING_TWO

    # How many hits needed while in formation
    FORMATION_HITS_REQUIRED = 2

    def __init__(self, formation_col, formation_row, entry_path):
        # Set attributes BEFORE calling super().__init__() because the parent
        # constructor calls _load_frame(0), which BossGalaga overrides.
        self.has_captured_fighter = False
        self.beam_active  = False
        self.beam_timer   = 0
        self.beam_duration = 3000
        self._beam_anim   = 0
        self._beam_frame_timer = 0
        self.escorts: list = []
        self.formation_hits = 0
        super().__init__(formation_col, formation_row, entry_path)

    def _load_frame(self, frame_index: int):
        idx = frame_index % 2
        if self.has_captured_fighter:
            x, y, w, h = self.CAPTURED_FRAMES[idx]
        elif self.formation_hits > 0:
            x, y, w, h = self.DAMAGED_FRAMES[idx]
        else:
            x, y, w, h = self.FRAMES[idx]
        self.image = grab_sheet(x, y, w, h)

    def get_score(self):
        num_escorts = len([e for e in self.escorts if e.alive()])
        if self.state == 'formation':
            return self.SCORE_FORMATION
        if num_escorts == 0:
            return self.SCORE_DIVING
        if num_escorts == 1:
            return self.SCORE_DIVING_ONE_ESC
        return self.SCORE_DIVING_TWO_ESC

    def start_beam(self):
        self.beam_active = True
        self.beam_timer  = 0

    def update(self, delta_time: int, flash_flag: bool):
        super().update(delta_time, flash_flag)

        # Beam animation / lifetime
        if self.beam_active:
            self.beam_timer += delta_time
            self._beam_frame_timer += delta_time
            if self._beam_frame_timer >= 100:
                self._beam_frame_timer = 0
                self._beam_anim = 1 - self._beam_anim
            if self.beam_timer >= self.beam_duration:
                self.beam_active = False

    def display_beam(self, surface: pygame.Surface):
        """Draw tractor beam below boss position."""
        if not self.beam_active:
            return
        bx, by, bw, bh = self.BEAM_FRAMES[self._beam_anim]
        beam_img = grab_sheet(bx, by, bw, bh)
        # Draw several segments downward
        draw_y = self.y + 8
        while draw_y < c.STAGE_BOTTOM_Y:
            surface.blit(beam_img, (self.x - bw // 2, draw_y))
            draw_y += bh

    def display(self, surface: pygame.Surface):
        self.display_beam(surface)
        super().display(surface)

    def hit_in_formation(self):
        """Returns True when boss is fully destroyed (second hit)."""
        self.formation_hits += 1
        return self.formation_hits >= self.FORMATION_HITS_REQUIRED


# ---------------------------------------------------------------------------
# Tractor beam / capture mechanics (helper sprite – visual only)
# ---------------------------------------------------------------------------

class TractorBeam(GalagaSprite):
    """Visual sprite for the tractor beam – drawn by BossGalaga.display_beam instead."""
    pass   # kept for future extension


# ---------------------------------------------------------------------------
# Helper – build standard dive paths
# ---------------------------------------------------------------------------

def make_bee_dive_path(start_x, start_y, player_x):
    """
    S-curve dive: wide sine oscillation ending off bottom of screen.
    Returns list of (x, y) waypoints.
    """
    steps = 16
    points = []
    for i in range(steps + 1):
        t  = i / steps
        x  = start_x + 80 * math.sin(3 * math.pi * t)
        y  = start_y + (c.GAME_SIZE.height + 50) * t
        points.append((x, y))
    return points


def make_butterfly_dive_path(start_x, start_y, player_x):
    """Wider oscillation dive."""
    steps = 16
    points = []
    for i in range(steps + 1):
        t  = i / steps
        x  = start_x + 120 * math.sin(4 * math.pi * t)
        y  = start_y + (c.GAME_SIZE.height + 50) * t
        points.append((x, y))
    return points


def make_boss_dive_path(start_x, start_y, player_x):
    """Large sweeping curve."""
    steps = 16
    points = []
    for i in range(steps + 1):
        t  = i / steps
        x  = start_x + 180 * math.sin(2 * math.pi * t)
        y  = start_y + (c.GAME_SIZE.height + 50) * t
        points.append((x, y))
    return points


def make_bee_entry_path_left(formation_x, formation_y):
    """Entry path from left side of screen."""
    return [
        (-30, 50),
        (20,  80),
        (80,  120),
        (160, 70),
        (130, 160),
        (100, 230),
        (formation_x, formation_y),
    ]


def make_bee_entry_path_right(formation_x, formation_y):
    """Entry path from right side of screen (mirrored)."""
    W = c.GAME_SIZE.width
    return [
        (W + 30, 50),
        (W - 20,  80),
        (W - 80,  120),
        (W - 160, 70),
        (W - 130, 160),
        (W - 100, 230),
        (formation_x, formation_y),
    ]


def make_butterfly_entry_path_top(formation_x, formation_y):
    """Entry path from top of screen, looping down."""
    return [
        (c.GAME_CENTER.x, -20),
        (c.GAME_CENTER.x + 50, 60),
        (c.GAME_CENTER.x + 60, 130),
        (c.GAME_CENTER.x,      100),
        (formation_x, formation_y),
    ]


def make_boss_entry_path(formation_x, formation_y):
    """Boss enters from top centre with a loop."""
    cx = c.GAME_CENTER.x
    return [
        (cx, -20),
        (cx + 40, 40),
        (cx + 80, 100),
        (cx + 40, 140),
        (cx,      100),
        (formation_x, formation_y),
    ]


# ---------------------------------------------------------------------------
# Challenge-stage scripted paths
# ---------------------------------------------------------------------------

CHALLENGE_WAVE_PATHS = [
    # Wave 1 – left to right
    [(-50, 100), (50, 80), (150, 120), (250, 90), (350, 150), (c.GAME_SIZE.width + 50, -50)],
    # Wave 2 – right to left (mirrored)
    [(c.GAME_SIZE.width + 50, 100), (c.GAME_SIZE.width - 50, 80),
     (c.GAME_SIZE.width - 150, 120), (c.GAME_SIZE.width - 250, 90),
     (c.GAME_SIZE.width - 350, 150), (-50, -50)],
    # Wave 3 – top to bottom
    [(c.GAME_CENTER.x, -50), (c.GAME_CENTER.x + 40, 60),
     (c.GAME_CENTER.x - 40, 130), (c.GAME_CENTER.x, 200),
     (c.GAME_CENTER.x, c.GAME_SIZE.height + 50)],
]
