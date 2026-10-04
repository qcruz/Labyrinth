"""
Main entry point — train the dual architecture on the racetrack.

Usage:
    python run.py              # train only (no visualization)
    python run.py --render     # train with pygame visualization
    python run.py --demo       # load checkpoint and watch it drive
"""

import argparse
import torch
import torch.nn as nn

from src.world_model import WorldModel
from src.neural_net import ActionNetwork
from src.environments.racetrack import RacetrackEnv
from src.training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Continual Learner — Racetrack")
    parser.add_argument("--render", action="store_true", help="Show pygame visualization")
    parser.add_argument("--demo", action="store_true", help="Demo a saved checkpoint")
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes")
    parser.add_argument("--show-every", type=int, default=25, help="Render every N episodes (with --render)")
    parser.add_argument("--level", type=int, default=1, help="Track difficulty (1-4)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint file")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    env = RacetrackEnv(level=args.level)
    print(f"Track: {env.track_name} (Level {env.level})")
    print(f"Centerline points: {env.num_points}, Checkpoints: {env.num_checkpoints}")

    world_model = WorldModel(
        num_concept_slots=16,
        concept_dim=32,
        memory_len=8,
        obs_dim=env.obs_size(),
    )

    action_net = ActionNetwork(
        input_size=world_model.output_size(),
        num_actions=env.num_actions(),
        hidden_size=128,
    )

    print(f"World model output size: {world_model.output_size()}")
    print(f"Action network: {sum(p.numel() for p in action_net.parameters())} params")
    print(f"World model trainable: {sum(p.numel() for p in world_model.parameters())} params")

    if args.resume:
        ckpt = torch.load(args.resume, weights_only=True)
        world_model.load_state_dict(ckpt["world_model"])
        action_net.load_state_dict(ckpt["action_net"])
        prev_ep = ckpt["episode"]
        print(f"Resumed from {args.resume} (trained {prev_ep} episodes)")
        # Reset value head when transferring to a new environment —
        # stale value estimates from the old task poison early learning
        nn.init.xavier_uniform_(action_net.value_head.weight)
        nn.init.zeros_(action_net.value_head.bias)
        print("Value head reset for new environment")
    print()

    if args.demo:
        demo(world_model, action_net, env)
        return

    trainer = Trainer(
        world_model=world_model,
        action_net=action_net,
        env=env,
        lr=args.lr,
    )

    if args.render:
        train_with_render(trainer, args.episodes, args.show_every)
    else:
        trainer.train(args.episodes, print_every=10)

    # Save checkpoint
    torch.save({
        "world_model": world_model.state_dict(),
        "action_net": action_net.state_dict(),
        "episode": trainer.episode_count,
        "history": dict(trainer.history),
    }, f"checkpoints/level{args.level}.pt")
    print(f"\nCheckpoint saved to checkpoints/level{args.level}.pt")


def train_with_render(trainer: Trainer, num_episodes: int, show_every: int = 50):
    """
    Train headless in batches, render a live demo every `show_every` episodes.
    """
    import pygame
    import torch.nn.functional as F

    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Continual Learner — Racetrack")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 16)

    updates = num_episodes // trainer.batch_size
    for update in range(1, updates + 1):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        metrics = trainer.run_episode()
        ep = metrics["episode"]

        if update % 2 == 0:  # print every 2 updates (~10 episodes)
            print(
                f"Episode {ep:4d} | Reward: {metrics['total_reward']:7.1f} | "
                f"Best: {metrics['best_reward']:7.1f} | "
                f"EMA: {metrics['reward_ema']:7.1f} | "
                f"Steps: {metrics['steps']:4d} | "
                f"Value: {metrics['avg_value']:6.1f} | "
                f"Entropy: {metrics['entropy']:.3f} | "
                f"Concepts: {metrics['concept_norm_mean']:.3f}"
            )

        # Demo every show_every episodes
        if ep % show_every == 0 or ep == trainer.batch_size:
            obs = trainer.env.reset()
            trainer.world_model.reset_memory()
            done = False
            demo_reward = 0
            demo_steps = 0

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return

                trainer.world_model.observe(obs)
                state = trainer.world_model.get_state_tensor()
                action = trainer.action_net.select_action(state, epsilon=0.0)
                obs, reward, done, info = trainer.env.step(action)
                demo_reward += reward
                demo_steps += 1

                trainer.env.render(screen)

                hud_lines = [
                    f"DEMO after episode {ep}/{num_episodes}",
                    f"Reward: {demo_reward:.0f}  (EMA: {metrics['reward_ema']:.0f})",
                    f"Steps: {demo_steps}",
                    f"Speed: {info.get('speed', 0):.2f}",
                    f"Checkpoints: {info.get('checkpoints', 0)}",
                    f"Value: {metrics['avg_value']:.1f}",
                    f"Entropy: {metrics['entropy']:.3f}",
                    f"Concepts: {metrics['concept_norm_mean']:.3f}",
                ]
                for i, text in enumerate(hud_lines):
                    surf = font.render(text, True, (200, 200, 200))
                    screen.blit(surf, (10, 10 + i * 20))

                pygame.display.flip()
                clock.tick(60)

            print(f"  >> Demo at ep {ep}: reward={demo_reward:.0f}, steps={demo_steps}")

    pygame.quit()


def demo(world_model, action_net, env):
    """Load checkpoint and visualize the agent."""
    import pygame

    ckpt = torch.load(f"checkpoints/level{env.level}.pt", weights_only=True)
    world_model.load_state_dict(ckpt["world_model"])
    action_net.load_state_dict(ckpt["action_net"])
    print(f"Loaded checkpoint from episode {ckpt['episode']}")

    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Continual Learner — Demo")
    clock = pygame.time.Clock()

    while True:
        obs = env.reset()
        world_model.reset_memory()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            world_model.observe(obs)
            state = world_model.get_state_tensor()
            action = action_net.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)

            env.render(screen)
            pygame.display.flip()
            clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
