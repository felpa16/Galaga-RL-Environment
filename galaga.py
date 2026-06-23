#!/usr/bin/env python3
"""
galaga.py  –  entry point
Run:   python galaga.py          to play the game
Run:   python galaga_env.py      to run the RL smoke-test
"""
import sys
import pygame
from main import main

if __name__ == '__main__':
    main()
    pygame.quit()
    sys.exit()
