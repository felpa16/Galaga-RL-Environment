# main.py

import pygame
from source import constants as c
from source.states import GameOver, Demo, Title, ScoreEntry, State
from source.play import Play


class Control:
    def __init__(self, state_dict: dict, initial_state_name: str, persist=None):
        self.state_dict  = state_dict
        self.state_name  = initial_state_name
        self.clock       = pygame.time.Clock()
        self.fps: int    = c.FPS
        self.running     = True
        self.screen      = pygame.display.get_surface()

        state_class: type = self.state_dict[self.state_name]
        self.state: State = state_class(persist=persist)

    def flip_state(self):
        persist           = self.state.cleanup()
        self.state_name   = self.state.next_state_name
        state_class       = self.state_dict[self.state_name]
        self.state        = state_class(persist)
        self.state.start_time = pygame.time.get_ticks()

    def poll_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                self.state.cleanup()
                return None
            self.state.get_event(event)
        return pygame.key.get_pressed()

    def main_loop(self):
        while self.running:
            delta_time   = self.clock.tick(self.fps)
            pressed_keys = self.poll_events()
            if not self.running:
                break

            self.state.current_time = pygame.time.get_ticks()
            self.state.update(delta_time, pressed_keys)

            if self.state.is_done:
                self.flip_state()
            elif self.state.is_quit:
                self.running = False

            self.state.display(self.screen)
            pygame.display.update()


def main():
    # Import setup here so it is only called once
    from source import setup
    setup.setup_game(headless=False)

    initial_state = c.TITLE_STATE
    state_dict = {
        c.TITLE_STATE:       Title,
        c.PLAY_STATE:        Play,
        c.SCORE_ENTRY_STATE: ScoreEntry,
        c.GAME_OVER_STATE:   GameOver,
        c.DEMO_STATE:        Demo,
    }

    the_galaga = Control(state_dict=state_dict,
                         initial_state_name=initial_state,
                         persist=None)
    the_galaga.main_loop()


if __name__ == '__main__':
    import sys
    main()
    pygame.quit()
    sys.exit()
