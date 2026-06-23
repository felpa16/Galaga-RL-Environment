# Constants for the rest of the game - no importing from other game code allowed here!
from collections import namedtuple

# persistent data shared between states
Persist = namedtuple("Persist", "stars scores current_score one_up_score high_score num_shots num_hits stage_num")

# Point tuple
Point = namedtuple("Point", "x y")

# Rectangle tuple
Rectangle = namedtuple("Rectangle", "x y width height")

# Area tuple
Area = namedtuple("Area", "width height")

StageBadges = namedtuple("StageBadges", "stage_1 stage_5 stage_10 stage_20 stage_30 stage_50")

# Game state keys
TITLE_STATE = 'title state'
PLAY_STATE = 'play state'
SCORE_ENTRY_STATE = 'score entry state'
GAME_OVER_STATE = 'game over state'
DEMO_STATE = 'demo state'

# String constants for in-game
TITLE = 'Galaga'
TITLE_FOOTER_TEXT = 'GALAGA \xa9 1981'
START_TEXT = 'START'
HI_SCORE_MESSAGE = 'HI-SCORE'
ONE_UP = '1UP'
ONE_UP_NUM_FORMAT = '{: =6}'
HI_SCORE_NUM_FORMAT = '{: =6}'
STAGE_FORMAT_STR = 'STAGE {: =3}'
READY = 'READY'
GAME_OVER_TEXT = 'GAME OVER'

# Sting messages for game over
RESULT_TEXT = "- Result -"
SHOTS_FIRED_TEXT = 'Shots fired {: >12}'
NUM_HITS_TEXT = 'Number of hits {: >9}'
HIT_MISS_RATIO = 'Hit-miss ratio {: >10.1%}'

# Resources and other file paths
RESOURCE_DIR = "resources"
SCORE_FILE = "scores.txt"

# Game space
GAME_SIZE = Area(224, 288)
GAME_CENTER = Point(GAME_SIZE.width // 2, GAME_SIZE.height // 2)
DEFAULT_SCREEN_SIZE = GAME_SIZE
STAGE_TOP_Y = 30
STAGE_BOTTOM_Y = GAME_SIZE.height - 20
BADGE_Y = GAME_SIZE.height - 19

# Timing and frequencies:
FPS = 30
ENEMY_ANIMATION_FREQ = 800  # milliseconds
TEXT_FLASH_FREQ = 300

# Scoring
NUM_TRACKED_SCORES = 5

# Used colors
RED = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
LIGHT_BLUE = (135, 206, 235)
LIGHT_GREEN = (144, 238, 144)

# Player
PLAYER_FIRE_COOLDOWN = 400
PLAYER_SPEED = 0.085

# Stage enemies formation
FORMATION_OFFSET_Y = 20
FORMATION_MIN_SPREAD = 4
FORMATION_MAX_SPREAD = 8
FORMATION_MAX_X = 16
FORMATION_CYCLE_TIME = 8000  # millis

# -------------------------------------------------------
# Enemy sprite sheet coordinates (x, y, w, h) from sheet.png
# -------------------------------------------------------

# Bee (Zako) - two animation frames
BEE_FRAMES = [
    (128, 32, 16, 16),   # frame 0
    (144, 32, 16, 16),   # frame 1
]

# Butterfly (Goei) - two animation frames
BUTTERFLY_FRAMES = [
    (32, 32, 16, 16),   # frame 0
    (48, 32, 16, 16),   # frame 1
]

# Boss Galaga - two animation frames (full health, green/yellow)
BOSS_FRAMES = [
    (0, 16, 16, 16),    # frame 0
    (16, 16, 16, 16),   # frame 1
]

# Boss Galaga after one formation hit (damaged, purple/blue)
BOSS_DAMAGED_FRAMES = [
    (128, 16, 16, 16),   # frame 0
    (144, 16, 16, 16),   # frame 1
]

# Boss Galaga with captured fighter on top
BOSS_CAPTURED_FRAMES = [
    (64, 48, 16, 32),   # frame 0
    (80, 48, 16, 32),   # frame 1
]

# Tractor beam sprite slices (drawn in segments)
TRACTOR_BEAM_FRAMES = [
    (112, 48, 16, 16),
    (128, 48, 16, 16),
]

# Enemy bullet
ENEMY_BULLET = (246, 51, 3, 8)

# -------------------------------------------------------
# Scoring values per enemy type / state
# -------------------------------------------------------
SCORE_BEE_FORMATION   = 50
SCORE_BEE_DIVING      = 100
SCORE_BUTTERFLY_FORMATION = 80
SCORE_BUTTERFLY_DIVING    = 160
SCORE_BOSS_FORMATION      = 150
SCORE_BOSS_DIVING_ALONE   = 400
SCORE_BOSS_DIVING_ONE     = 800
SCORE_BOSS_DIVING_TWO     = 1600

# -------------------------------------------------------
# Formation grid layout
# Row 0 = topmost (Boss), rows increase downward
# -------------------------------------------------------
#   Row 0: 4  Boss Galaga  (cols 3-6 centred)
#   Row 1: 8  Butterfly    (cols 1-8)
#   Row 2: 8  Butterfly    (cols 1-8)
#   Row 3: 10 Bee          (cols 0-9)
#   Row 4: 10 Bee          (cols 0-9)
FORMATION_ROWS = 5
FORMATION_COLS = 10

# Maps (row, col) -> enemy type string; None = empty cell
def build_formation_map():
    fm = {}
    # Boss row  – centred 4 enemies in cols 3,4,5,6
    for col in range(3, 7):
        fm[(0, col)] = 'boss'
    # Butterfly rows
    for col in range(1, 9):
        fm[(1, col)] = 'butterfly'
        fm[(2, col)] = 'butterfly'
    # Bee rows
    for col in range(0, 10):
        fm[(3, col)] = 'bee'
        fm[(4, col)] = 'bee'
    return fm

FORMATION_MAP = build_formation_map()

# -------------------------------------------------------
# Difficulty table  (stage_num -> parameters)
# -------------------------------------------------------
def get_difficulty(stage_num: int) -> dict:
    if stage_num <= 2:
        return dict(attack_prob=0.06, max_attackers=2, bullet_prob=0.18, dive_speed=1.0)
    elif stage_num <= 5:
        return dict(attack_prob=0.04, max_attackers=3, bullet_prob=0.10, dive_speed=1.1)
    elif stage_num <= 10:
        return dict(attack_prob=0.06, max_attackers=4, bullet_prob=0.15, dive_speed=1.2)
    elif stage_num <= 20:
        return dict(attack_prob=0.10, max_attackers=5, bullet_prob=0.25, dive_speed=1.5)
    else:
        return dict(attack_prob=0.15, max_attackers=6, bullet_prob=0.35, dive_speed=1.8)

# Challenging stages occur at: 3, 7, 11, 15, 19, …
def is_challenging_stage(stage_num: int) -> bool:
    return stage_num >= 3 and (stage_num - 3) % 4 == 0

# -------------------------------------------------------
# RL Environment constants
# -------------------------------------------------------
RL_OBS_WIDTH  = 84   # observation downscale width
RL_OBS_HEIGHT = 84   # observation downscale height
RL_OBS_STACK  = 4    # frame stacking depth

# Actions: 0=noop, 1=left, 2=right, 3=fire, 4=left+fire, 5=right+fire
RL_NUM_ACTIONS = 6
RL_ACTION_NOOP       = 0
RL_ACTION_LEFT       = 1
RL_ACTION_RIGHT      = 2
RL_ACTION_FIRE       = 3
RL_ACTION_LEFT_FIRE  = 4
RL_ACTION_RIGHT_FIRE = 5
