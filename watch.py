import argparse

import pygame
from stable_baselines3 import PPO

from galaga_env import GalagaEnv
from source import constants as c


def main():
    p = argparse.ArgumentParser(description="Watch a trained PPO agent play Galaga")
    p.add_argument("--model", default="models/best_model",
                   help="Path to the saved model, WITHOUT .zip (default: models/best_model)")
    p.add_argument("--episodes", type=int, default=5, help="Episodes to play (default: 5)")
    p.add_argument("--fps", type=int, default=c.FPS,
                   help=f"Render frame rate; game speed is {c.FPS} (use 0 for uncapped)")
    p.add_argument("--action-repeat", type=int, default=4,
                   help="Frames each action is held — training used 4 (default: 4)")
    args = p.parse_args()

    env = GalagaEnv(render_mode="human", skip_frames=1)   # render every frame
    model = PPO.load(args.model)
    clock = pygame.time.Clock()
    print(f"Loaded {args.model}.zip — playing {args.episodes} episode(s). "
          f"Close the window or press ESC to stop.")

    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        frame = 0
        action = 0
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    env.close()
                    print("Stopped.")
                    return

            if frame % args.action_repeat == 0:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            done = terminated or truncated
            frame += 1
            if args.fps > 0:
                clock.tick(args.fps)

        print(f"  ep {ep}: reward={ep_reward:>8.2f}  "
              f"stage={info.get('stage', '?')}  score={info.get('score', '?')}")

    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
