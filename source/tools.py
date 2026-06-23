# tools.py

import math
import time
import pygame
from . import constants as c
from . import setup
from math import sin


def linear_interpolation(start: float, stop: float, percent: float) -> float:
    return (1 - percent) * start + percent * stop


def map_value(value, in_start, in_stop, out_start, out_stop):
    return out_start + (out_stop - out_start) * ((value - in_start) / (in_stop - in_start))


def _font_render(text: str, color: pygame.Color, bg_color=None):
    surf = pygame.Surface((len(text) * setup.FONT_CHAR_SIZE, setup.FONT_CHAR_SIZE))
    if bg_color is None:
        surf.set_colorkey(pygame.Color('black'))
    for i, char in enumerate(text):
        font_data = setup.get_from_font(char.lower())
        if not font_data:
            font_data = setup.get_from_font(None)
        if not font_data:
            continue
        glyph = grab_sheet(font_data[0], font_data[1], setup.FONT_CHAR_SIZE, setup.FONT_CHAR_SIZE)
        surf.blit(glyph, (i * setup.FONT_CHAR_SIZE, 0))
    pixels = pygame.PixelArray(surf)
    if bg_color:
        pixels.replace(pygame.Color('black'), bg_color)
    pixels.replace(pygame.Color('white'), color)
    pixels.close()
    return surf


def draw_text(surface, text, position, color, background_color=None, center_x=False, center_y=False):
    text_surface = _font_render(str(text), color, background_color)
    x, y = position
    width, height = text_surface.get_size()
    if center_x:
        x -= width // 2
    if center_y:
        y -= height // 2
    if surface is None:
        return text_surface
    else:
        return surface.blit(text_surface, (x, y))


def grab_sheet(x: int, y: int, width: int, height: int) -> pygame.Surface:
    sheet = setup.get_image('sheet')
    if sheet is None:
        surf = pygame.Surface((width, height))
        surf.fill((255, 0, 255))
        return surf
    return sheet.subsurface((x, y, width, height))


def create_center_rect(x: int, y: int, width: int, height: int) -> pygame.Rect:
    rect = pygame.Rect(0, 0, width, height)
    rect.center = (x, y)
    return rect


def distance(x1: float, y1: float, x2: float, y2: float):
    dx = x2 - x1
    dy = y2 - y1
    return math.sqrt(dx * dx + dy * dy)


def angle_between(x1: float, y1: float, x2: float, y2: float):
    dx = x2 - x1
    dy = y2 - y1
    return math.atan2(dy, dx)


def close_to_2d(x1, y1, x2, y2, max_distance=0.001):
    return distance(x1, y1, x2, y2) <= max_distance


def clamp_value(n, minimum, maximum):
    return max(minimum, min(n, maximum))


def range_2d(start_x, start_y, end_x, end_y):
    for x in range(start_x, end_x):
        for y in range(start_y, end_y):
            yield x, y


def irange_2d(start_x, start_y, end_x, end_y):
    for x, y in range_2d(start_x, start_y, end_x + 1, end_y + 1):
        yield x, y


def calc_stage_badges(stage_num):
    assert stage_num in range(256)
    w_stage = stage_num
    num_50 = w_stage // 50
    w_stage -= num_50 * 50
    num_30 = w_stage // 30
    w_stage -= num_30 * 30
    num_20 = w_stage // 20
    w_stage -= num_20 * 20
    num_10 = w_stage // 10
    w_stage -= num_10 * 10
    num_5 = w_stage // 5
    num_1 = w_stage - num_5 * 5
    return c.StageBadges(num_1, num_5, num_10, num_20, num_30, num_50)


def calc_formation(time_ms):
    mod_time  = time_ms % c.FORMATION_CYCLE_TIME
    norm_time = 2 * math.pi * mod_time / c.FORMATION_CYCLE_TIME

    middle_spread   = (c.FORMATION_MAX_SPREAD + c.FORMATION_MIN_SPREAD) / 2
    spread_magnitude = c.FORMATION_MAX_SPREAD - c.FORMATION_MIN_SPREAD
    spread = round(middle_spread + sin(norm_time) * spread_magnitude)

    center_x = 0
    x = round(center_x + sin(2 * norm_time) * c.FORMATION_MAX_X)

    return spread, x, c.FORMATION_OFFSET_Y


def calc_formation_pos_from_time(formation_x, formation_y, time_ms):
    spread, x_offset, y_offset = calc_formation(time_ms)
    return calc_formation_pos(formation_x, formation_y, spread, x_offset, y_offset)


def calc_formation_pos(formation_x, formation_y, formation_spread, formation_x_offset, formation_y_offset):
    x = formation_x_offset + formation_x * (16 + formation_spread)
    y = formation_y_offset + formation_y * (16 + formation_spread)
    return x, y


def time_millis():
    return time.perf_counter_ns() // 1_000_000
