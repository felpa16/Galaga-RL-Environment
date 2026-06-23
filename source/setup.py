import os
from string import ascii_lowercase

import pygame

from . import constants as c

# font spritesheet coordinates and stuff
FONT_ALPHABET_Y = 224
FONT_CHAR_SIZE = 8

# Pygame key constants
START_KEYS = [pygame.K_SPACE, pygame.K_RETURN]

# Setup pygame
SCREEN = FONT = SOUNDS = GRAPHICS = None

_headless = False


def setup_game(headless=False):
    global SCREEN, FONT, SOUNDS, GRAPHICS, _headless
    _headless = headless

    os.environ['SDL_VIDEO_CENTERED'] = '1'
    if headless:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        os.environ['SDL_AUDIODRIVER'] = 'dummy'

    pygame.init()
    # Surface.convert()/convert_alpha() in load_all_gfx() require a video
    # mode to be set, even under the 'dummy' SDL driver — a bare
    # pygame.Surface() does not satisfy that, so always go through
    # display.set_mode().
    SCREEN = pygame.display.set_mode(c.DEFAULT_SCREEN_SIZE)
    if not headless:
        pygame.display.set_caption(c.TITLE)

    FONT    = load_font()
    SOUNDS  = load_all_sfx(os.path.join(c.RESOURCE_DIR, "audio"), (".ogg",))
    GRAPHICS = load_all_gfx(os.path.join(c.RESOURCE_DIR, "graphics"), ('.png', ".bmp"))


def load_all_gfx(directory, accept=('.png', '.bmp', '.gif'), color_key=pygame.Color('black')) -> dict:
    graphics = {}
    if not os.path.isdir(directory):
        return graphics
    for filename in os.listdir(directory):
        name, ext = os.path.splitext(filename)
        if ext.lower() in accept:
            img = pygame.image.load(os.path.join(directory, filename))
            if img.get_alpha():
                img = img.convert_alpha()
            else:
                img = img.convert()
                img.set_colorkey(color_key)
            graphics[name] = img
    return graphics


def load_all_sfx(directory, accept=(".ogg", ".wav")) -> dict:
    effects = {}
    if not os.path.isdir(directory):
        return effects
    if _headless:
        return effects  # skip audio in headless mode
    accept_all = len(accept) == 0
    for filename in os.listdir(directory):
        name, ext = os.path.splitext(filename)
        if accept_all or ext.lower() in accept:
            try:
                effects[name] = pygame.mixer.Sound(os.path.join(directory, filename))
            except Exception:
                pass
    return effects


def load_font() -> dict:
    row_2_y = FONT_ALPHABET_Y + FONT_CHAR_SIZE
    font = dict()
    for i, char in enumerate(ascii_lowercase):
        font[char] = (i * FONT_CHAR_SIZE, FONT_ALPHABET_Y)
    for i in range(10):
        font[str(i)] = (i * FONT_CHAR_SIZE, row_2_y)
    font['-']  = (10 * FONT_CHAR_SIZE, row_2_y)
    font[' ']  = (11 * FONT_CHAR_SIZE, row_2_y)
    font[None] = (12 * FONT_CHAR_SIZE, row_2_y)
    font[':']  = (13 * FONT_CHAR_SIZE, row_2_y)
    font['!']  = (14 * FONT_CHAR_SIZE, row_2_y)
    font[',']  = (15 * FONT_CHAR_SIZE, row_2_y)
    font['\xa9'] = (16 * FONT_CHAR_SIZE, row_2_y)
    font['.']  = (17 * FONT_CHAR_SIZE, row_2_y)
    font['%']  = (18 * FONT_CHAR_SIZE, row_2_y)
    return font


def get_sfx(sound_name: str):
    return SOUNDS.get(sound_name) if SOUNDS else None


def has_sfx(sound_name: str) -> bool:
    return get_sfx(sound_name) is not None


def get_image(image_name: str):
    return GRAPHICS.get(image_name) if GRAPHICS else None


def has_image(image_name: str) -> bool:
    return get_image(image_name) is not None


def get_from_font(character) -> tuple:
    return FONT.get(character) if FONT else None


def has_char_in_font(character: str) -> bool:
    return get_from_font(character) is not None


def play_sound(sound_name):
    sfx = get_sfx(sound_name)
    if sfx:
        sfx.play()


def stop_sounds():
    if not _headless:
        pygame.mixer.stop()
