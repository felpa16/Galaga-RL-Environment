# play.py

import pygame
from pygame.math import Vector2

from . import constants as c, tools, setup, hud, scoring, sprites
from .setup import play_sound, stop_sounds
from .stars import StarField
from .tools import calc_stage_badges, draw_text
from .states import State, draw_mid_text
from .stage import Stage

# Play state timings
STAGE_DURATION      = 1600
READY_DURATION      = 1600
INTRO_MUSIC_DURATION = 6600
START_NOISE_WAIT    = 0
START_DURATION      = START_NOISE_WAIT + INTRO_MUSIC_DURATION
STAGE_BADGE_DURATION = 200
FIRE_COOLDOWN       = 200
GAME_OVER_DURATION  = 3000   # ms before transitioning out of play on game over

# game area boundary
STAGE_BOUNDS = pygame.Rect(0, c.STAGE_TOP_Y,
                            c.GAME_SIZE.width,
                            c.STAGE_BOTTOM_Y - c.STAGE_TOP_Y)


class Play(State):

    def __init__(self, persist):
        State.__init__(self, persist)

        # Stars stop during stage intro, start when game starts
        self.persist.stars.moving = False

        # Score
        self.score      = 0
        self.one_up_score = self.persist.one_up_score
        self.high_score   = self.persist.high_score

        # Player
        self.is_player_alive  = False
        self.player           = None
        self.extra_lives      = 3
        self.can_control_player = False
        self.last_fire_time   = 0
        self.num_shots        = 0
        self.num_hits         = 0

        # Stage number and badge icons
        self.stage_num                   = 0
        self.num_badges                  = 0
        self.stage_badges                = tools.calc_stage_badges(0)
        self.is_animating_stage_badges   = False
        self.stage_badge_animation_step  = 0
        self.stage_badge_animation_timer = 0

        # Sprite groups
        self.missiles       = pygame.sprite.Group()   # player bullets
        self.enemy_bullets  = pygame.sprite.Group()   # enemy bullets
        self.explosions     = pygame.sprite.Group()
        self.enemies        = pygame.sprite.Group()

        # Stage object (created in next_stage)
        self.the_stage: Stage = None

        # Formation oscillation offset
        self.formation_spread   = 0
        self.formation_x_offset = 0
        self.formation_y_offset = c.STAGE_TOP_Y + 16

        # Timers
        self.blocking_timer       = 0
        self.flashing_text_timer  = 0
        self.animation_beat_timer = 0
        self.animation_flag       = False
        self.is_flashing_text     = False
        self.show_1up_text        = True

        # State flags
        self.is_starting            = True
        self.has_started_intro_music = False
        self.should_show_ready      = False
        self.should_show_stage      = False
        self.should_spawn_enemies   = False
        self.is_done_spawning_enemies = False
        self.is_ready               = False
        self.should_reform_enemies  = False
        self.should_show_game_over  = False

    # ------------------------------------------------------------------ #
    # State interface
    # ------------------------------------------------------------------ #

    def cleanup(self):
        return c.Persist(
            stars=self.persist.stars,
            scores=self.persist.scores,
            current_score=self.score,
            one_up_score=self.one_up_score,
            high_score=self.high_score,
            num_shots=self.num_shots,
            num_hits=self.num_hits,
            stage_num=self.stage_num,
        )

    # ------------------------------------------------------------------ #
    # Input handling
    # ------------------------------------------------------------------ #

    def get_event(self, event):
        if event.type != pygame.KEYDOWN:
            return
        key = event.key

        if key == pygame.K_SPACE and self.is_player_alive and self.can_control_player:
            if self.current_time >= self.last_fire_time + FIRE_COOLDOWN:
                self.fighter_shoots()
                self.last_fire_time = self.current_time

        elif key == pygame.K_ESCAPE:
            if not self.is_ready:
                self.done_starting()
                self.done_with_ready()
                self.done_showing_stage()
                stop_sounds()
            else:
                quit()

        elif key == pygame.K_r:
            self.__init__(self.persist)

        elif key == pygame.K_k:
            self.kill_player()

    # ------------------------------------------------------------------ #
    # Player actions
    # ------------------------------------------------------------------ #

    def fighter_shoots(self):
        play_sound('fighter_fire')
        v = Vector2(0, -0.350)
        x = self.player.rect.centerx
        y = self.player.rect.top + 10
        m = sprites.Missile(x, y, v, is_enemy=False)
        self.missiles.add(m)
        self.num_shots += 1

    def play_intro_music(self):
        stop_sounds()
        sfx = setup.get_sfx("theme")
        if sfx:
            sfx.play()
        self.has_started_intro_music = True

    # ------------------------------------------------------------------ #
    # Stage badge animation
    # ------------------------------------------------------------------ #

    def animate_stage_badges(self, delta_time):
        if not self.is_animating_stage_badges:
            return
        if self.stage_badge_animation_step > self.num_badges:
            self.is_animating_stage_badges = False
            return
        self.stage_badge_animation_timer += delta_time
        if (self.stage_badge_animation_timer >= STAGE_BADGE_DURATION and
                self.stage_badge_animation_step < self.num_badges):
            self.stage_badge_animation_step  += 1
            self.stage_badge_animation_timer  = 0
            play_sound('stage_award')

    # ------------------------------------------------------------------ #
    # Main update
    # ------------------------------------------------------------------ #

    def update(self, delta_time, keys):
        self.update_timers(delta_time)
        self.update_player(delta_time, keys)
        self.update_stage(delta_time)
        self.update_missiles(delta_time)
        self.update_enemy_bullets(delta_time)
        self.check_player_enemy_collision()
        self.check_stage_clear()
        self.update_text_sprites(delta_time)
        self.update_explosions(delta_time)
        self.update_stars(delta_time)
        self.animate_stage_badges(delta_time)

    def update_stage(self, delta_time):
        if self.the_stage and self.is_ready:
            player_x = self.player.x if self.player else c.GAME_CENTER.x
            player_y = self.player.y if self.player else c.STAGE_BOTTOM_Y - 16
            self.the_stage.update(
                delta_time,
                self.animation_flag,
                self.current_time,
                player_x,
                player_y,
            )

    def check_stage_clear(self):
        if (self.the_stage and self.is_ready and
                self.the_stage.is_clear() and not self.should_show_game_over):
            self.next_stage()
            self.should_show_stage = True
            self.is_ready = False
            self.can_control_player = False
            self.blocking_timer = 0

    def add_explosion(self, x, y, is_player_type=False):
        self.explosions.add(sprites.Explosion(x, y, is_player_type=is_player_type))

    # ------------------------------------------------------------------ #
    # Missile / collision logic
    # ------------------------------------------------------------------ #

    def update_missiles(self, delta_time):
        for missile in list(self.missiles.sprites()):
            missile.update(delta_time, self.animation_flag)

            # Kill out-of-bounds player missiles
            if not STAGE_BOUNDS.colliderect(missile.rect):
                missile.kill()
                continue

            # Check collision with enemies
            for enemy in list(self.enemies):
                if not enemy.is_visible:
                    continue
                if not enemy.rect.colliderect(missile.rect):
                    continue

                # Special handling: Boss needs 2 hits in formation
                if isinstance(enemy, sprites.BossGalaga) and enemy.state == 'formation':
                    if not enemy.hit_in_formation():
                        # First hit – show partial score, keep alive
                        missile.kill()
                        play_sound("enemy_hit_1")
                        break

                points = enemy.get_score()
                enemy.kill()
                missile.kill()
                self.num_hits += 1
                self.add_explosion(enemy.x, enemy.y)
                play_sound("enemy_hit_1")

                self.score       += points
                self.one_up_score = self.score
                self.high_score   = max(self.score, self.high_score)

                if points > 0:
                    sprites.ScoreText(enemy.x, enemy.y, points)
                break

    def update_enemy_bullets(self, delta_time):
        for bullet in list(self.enemy_bullets.sprites()):
            bullet.update(delta_time, self.animation_flag)

            if not STAGE_BOUNDS.colliderect(bullet.rect):
                bullet.kill()
                continue

            # Hit player
            if (self.player and self.is_player_alive and
                    bullet.rect.colliderect(self.player.rect)):
                bullet.kill()
                self.kill_player()

    # ------------------------------------------------------------------ #
    # Player state
    # ------------------------------------------------------------------ #

    def kill_player(self):
        if self.player is None or not self.is_player_alive:
            return
        play_sound("explosion")
        self.is_player_alive    = False
        self.can_control_player = False
        self.add_explosion(self.player.x, self.player.y, is_player_type=True)
        self.player.kill()
        self.player = None
        self.reform_enemies()

    def reform_enemies(self):
        self.is_ready             = False
        self.should_reform_enemies = True
        self.done_reforming_enemies()

    def done_reforming_enemies(self):
        self.should_reform_enemies = False
        self.should_show_ready     = True
        self.spawn_player()

    def decrement_lives(self):
        self.extra_lives -= 1

    def spawn_player(self):
        if self.extra_lives == 0:
            self.show_game_over()
            return
        self.decrement_lives()
        self.is_player_alive = True
        self.player = sprites.Player(
            x=c.GAME_SIZE.width // 2,
            y=c.STAGE_BOTTOM_Y - 16,
        )

    def show_game_over(self):
        self.should_show_game_over = True

    def done_showing_game_over(self):
        self.should_show_game_over = False
        self.is_done = True
        self.next_state_name = c.GAME_OVER_STATE

    # ------------------------------------------------------------------ #
    # Stage management
    # ------------------------------------------------------------------ #

    def done_starting(self):
        self.is_starting             = False
        self.blocking_timer          = 0
        self.spawn_player()
        self.stage_num = 0
        self.next_stage()
        self.should_show_stage = True
        self.is_flashing_text  = True

    def next_stage(self):
        self.stage_num += 1
        # Clear old enemies and bullets
        self.enemies.empty()
        self.enemy_bullets.empty()
        # Create new stage
        self.the_stage = Stage(self.stage_num, self.enemies, self.enemy_bullets)
        self.update_stage_badges()
        self.start_animating_stage_badges()

    def start_animating_stage_badges(self):
        self.is_animating_stage_badges  = True
        self.stage_badge_animation_step = 0

    def update_stage_badges(self):
        self.stage_badges = tools.calc_stage_badges(self.stage_num)
        self.num_badges   = sum(self.stage_badges)

    # ------------------------------------------------------------------ #
    # Timers
    # ------------------------------------------------------------------ #

    def update_timers(self, delta_time):
        if self.is_starting:
            self.blocking_timer += delta_time
            if not self.has_started_intro_music and self.blocking_timer >= START_NOISE_WAIT:
                self.play_intro_music()
            if self.blocking_timer >= START_DURATION:
                self.done_starting()

        elif self.should_show_stage:
            self.blocking_timer += delta_time
            if self.blocking_timer >= STAGE_DURATION:
                self.done_showing_stage()
                self.show_ready()

        elif self.should_show_ready:
            self.blocking_timer += delta_time
            if self.blocking_timer >= READY_DURATION:
                self.done_with_ready()

        elif self.should_show_game_over:
            self.blocking_timer += delta_time
            if self.blocking_timer >= GAME_OVER_DURATION:
                self.done_showing_game_over()

        # Animation beat
        self.animation_beat_timer += delta_time
        if self.animation_beat_timer >= c.ENEMY_ANIMATION_FREQ:
            self.animation_beat_timer = 0
            self.animation_flag = not self.animation_flag

        # 1UP text flashing
        if self.is_flashing_text:
            self.flashing_text_timer += delta_time
            if self.flashing_text_timer >= c.TEXT_FLASH_FREQ:
                self.flashing_text_timer = 0
                self.show_1up_text = not self.show_1up_text

    def show_ready(self):
        self.should_show_ready = True
        self.persist.stars.moving = 1

    def done_showing_stage(self):
        self.should_show_stage = False
        self.blocking_timer    = 0

    def done_with_ready(self):
        self.should_show_ready  = False
        self.can_control_player = True
        self.blocking_timer     = 0
        self.is_ready           = True

    # ------------------------------------------------------------------ #
    # Per-frame misc updates
    # ------------------------------------------------------------------ #

    def update_player(self, dt, keys):
        if not (self.player and self.is_player_alive):
            return
        if self.can_control_player:
            self.player.update(dt, keys)
        # Clamp to stage bounds
        e = 3
        if self.player.rect.left < STAGE_BOUNDS.left:
            self.player.rect.left = STAGE_BOUNDS.left
        elif self.player.rect.right > STAGE_BOUNDS.right - e:
            self.player.rect.right = STAGE_BOUNDS.right - e

    def update_text_sprites(self, delta_time):
        sprites.ScoreText.text_sprites.update(delta_time, self.animation_flag)

    def update_stars(self, delta_time):
        self.persist.stars.update(delta_time)

    def update_explosions(self, delta_time):
        self.explosions.update(delta_time, self.animation_flag)

    # ------------------------------------------------------------------ #
    # Player collision with enemies
    # ------------------------------------------------------------------ #

    def check_player_enemy_collision(self):
        if not (self.player and self.is_player_alive):
            return
        for enemy in list(self.enemies):
            if enemy.rect.colliderect(self.player.rect):
                self.add_explosion(enemy.x, enemy.y)
                enemy.kill()
                self.kill_player()
                return

    # ------------------------------------------------------------------ #
    # Display
    # ------------------------------------------------------------------ #

    def display(self, screen: pygame.Surface):
        screen.fill(c.BLACK)
        self.persist.stars.display(screen)

        # Enemies
        for enemy in self.enemies:
            enemy.display(screen)

        # Player
        if self.is_player_alive and self.player:
            self.player.display(screen)

        # Player missiles
        for m in self.missiles:
            m.display(screen)

        # Enemy bullets
        for b in self.enemy_bullets:
            b.display(screen)

        # Explosions
        for x in self.explosions:
            x.display(screen)

        # Score text pop-ups
        for ts in sprites.ScoreText.text_sprites:
            ts.display(screen)

        # HUD
        self.show_state(screen)
        hud.display(
            screen,
            one_up_score=self.one_up_score,
            high_score=self.high_score,
            offset_y=0,
            num_extra_lives=self.extra_lives,
            stage_badges=self.stage_badges,
            stage_badge_animation_step=self.stage_badge_animation_step,
            show_1up=self.show_1up_text,
        )

    def show_state(self, screen):
        if self.is_starting:
            draw_mid_text(screen, c.START_TEXT, c.RED)
        elif self.should_show_stage:
            draw_mid_text(screen, c.STAGE_FORMAT_STR.format(self.stage_num), c.LIGHT_BLUE)
        elif self.should_show_ready:
            draw_mid_text(screen, c.READY, c.RED)
        elif self.should_show_game_over:
            draw_mid_text(screen, c.GAME_OVER_TEXT, c.RED)
