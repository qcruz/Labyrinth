"""
Continual Learner Dashboard

Multi-domain training dashboard. Select simulation type and difficulty,
watch the model run, train with T, observe cross-domain transfer.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pygame
from collections import defaultdict

from src.world_model import WorldModel, GraphWorldModel
from src.neural_net import ActionNetwork
from src.environments.racetrack import RacetrackEnv, TRACKS
from src.environments.dodge import DodgeEnv
from src.environments.math_game import MathGameEnv
from src.environments.sequence_memory import SequenceMemoryEnv
from src.environments.navigation import NavigationEnv
from src.environments.pattern_match import PatternMatchEnv
from src.training.trainer import Trainer

# Colors
BG = (22, 22, 30)
PANEL = (30, 30, 42)
ACCENT = (80, 140, 255)
GREEN = (80, 220, 120)
RED = (255, 80, 80)
YELLOW = (255, 220, 80)
ORANGE = (255, 160, 60)
PURPLE = (180, 100, 255)
WHITE = (220, 220, 220)
GRAY = (120, 120, 140)
DIM = (60, 60, 80)

SW, SH = 1200, 800

# Simulation registry
CYAN = (80, 220, 220)
PINK = (255, 120, 180)

SIMS = {
    "racing": {
        "name": "Racing",
        "color": GREEN,
        "levels": {i: TRACKS[i]["name"] for i in TRACKS},
        "make_env": lambda level: RacetrackEnv(level=level),
    },
    "dodge": {
        "name": "Dodge",
        "color": ORANGE,
        "levels": {1: "Easy", 2: "Medium", 3: "Hard"},
        "make_env": lambda level: DodgeEnv(difficulty=level),
    },
    "math": {
        "name": "Math",
        "color": PURPLE,
        "levels": {1: "Basic", 2: "Intermediate", 3: "Advanced"},
        "make_env": lambda level: MathGameEnv(difficulty=level),
    },
    "sequence": {
        "name": "Sequence",
        "color": CYAN,
        "levels": {1: "Short", 2: "Medium", 3: "Long"},
        "make_env": lambda level: SequenceMemoryEnv(difficulty=level),
    },
    "navigation": {
        "name": "Navigate",
        "color": YELLOW,
        "levels": {1: "Small", 2: "Medium", 3: "Large"},
        "make_env": lambda level: NavigationEnv(difficulty=level),
    },
    "pattern": {
        "name": "Pattern",
        "color": PINK,
        "levels": {1: "Easy", 2: "Medium", 3: "Hard"},
        "make_env": lambda level: PatternMatchEnv(difficulty=level),
    },
}


WM_ARCHITECTURES = ["v0_attention", "v1_graph"]


def ckpt_path(sim_key: str, level: int, arch: str = "v0_attention") -> str:
    if arch == "v0_attention":
        return f"checkpoints/{sim_key}_level{level}.pt"
    return f"checkpoints/{sim_key}_level{level}_{arch}.pt"


class Dashboard:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SW, SH))
        pygame.display.set_caption("Continual Learner")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 14)
        self.font_sm = pygame.font.SysFont("monospace", 11)
        self.font_lg = pygame.font.SysFont("monospace", 20, bold=True)
        self.font_xl = pygame.font.SysFont("monospace", 32, bold=True)
        self.font_md = pygame.font.SysFont("monospace", 20)

        self.mode = "menu"
        self.running = True
        self.current_sim = "racing"
        self.current_level = 1
        self.current_arch = "v1_graph"  # default to new architecture
        self.training_active = False
        self.demo_speed = 1

        self.ckpt_info = {}
        self._refresh_ckpt_info()

        # Models (set on enter_observe)
        self.env = None
        self.world_model = None
        self.action_net = None
        self.trainer = None
        self.train_history = defaultdict(list)
        self.total_eps = 0
        self.last_metrics = {}

        # Component provenance: (sim_key, level) or "fresh"
        self.wm_source = "fresh"
        self.an_source = "fresh"

        # Demo state
        self.obs = None
        self.ep_reward = 0
        self.ep_steps = 0
        self.ep_done = True
        self.demo_info = {}

        self.track_surface = None
        self._cached_bounds_level = None

    def _refresh_ckpt_info(self):
        self.ckpt_info = {}
        for sim_key, sim in SIMS.items():
            for level in sim["levels"]:
                for arch in WM_ARCHITECTURES:
                    path = ckpt_path(sim_key, level, arch)
                    if os.path.exists(path):
                        try:
                            ckpt = torch.load(path, weights_only=False, map_location="cpu")
                            self.ckpt_info[(sim_key, level, arch)] = ckpt.get("episode", 0)
                        except Exception:
                            pass

    def _make_world_model(self, arch: str, obs_dim: int):
        if arch == "v1_graph":
            return GraphWorldModel(num_nodes=32, node_dim=32, obs_dim=obs_dim)
        else:
            return WorldModel(
                num_concept_slots=16, concept_dim=32, memory_len=8, obs_dim=obs_dim,
            )

    def _enter_observe(self, sim_key: str, level: int):
        self.current_sim = sim_key
        self.current_level = level
        sim = SIMS[sim_key]
        self.env = sim["make_env"](level)

        self.world_model = self._make_world_model(self.current_arch, self.env.obs_size())
        self.action_net = ActionNetwork(
            input_size=self.world_model.output_size(),
            num_actions=self.env.num_actions(), hidden_size=128,
        )
        self.trainer = Trainer(
            world_model=self.world_model, action_net=self.action_net,
            env=self.env, lr=3e-4, batch_size=5, ppo_epochs=4,
        )

        path = ckpt_path(sim_key, level, self.current_arch)
        self.total_eps = 0
        self.train_history = defaultdict(list)
        self.wm_source = "fresh"
        self.an_source = "fresh"
        if os.path.exists(path):
            try:
                ckpt = torch.load(path, weights_only=False, map_location="cpu")
                self.world_model.load_state_dict(ckpt["world_model"])
                self.action_net.load_state_dict(ckpt["action_net"])
                self.total_eps = ckpt.get("episode", 0)
                self.train_history = defaultdict(list, ckpt.get("history", {}))
                self.wm_source = (sim_key, level)
                self.an_source = (sim_key, level)
            except Exception as e:
                print(f"Could not load checkpoint {path}: {e}")

        self.last_metrics = {}
        self.ep_done = True
        self.training_active = False
        self.track_surface = None
        self._cached_bounds_level = None
        self.mode = "observe"

    def _available_sources(self) -> list:
        """Return list of available checkpoint sources for current arch."""
        sources = []
        for sim_key, sim in SIMS.items():
            for level in sim["levels"]:
                path = ckpt_path(sim_key, level, self.current_arch)
                if os.path.exists(path):
                    sources.append((sim_key, level))
        return sources

    def _source_label(self, source) -> str:
        if source == "fresh":
            return "Fresh (random)"
        sim_key, level = source
        eps = self.ckpt_info.get((sim_key, level, self.current_arch), 0)
        name = SIMS[sim_key]["name"]
        return f"{name} L{level} ({eps}ep)"

    def _swap_world_model(self, source):
        """Load world model weights from a different checkpoint."""
        if source == "fresh":
            self.world_model = self._make_world_model(self.current_arch, self.env.obs_size())
            self.wm_source = "fresh"
        else:
            sim_key, level = source
            path = ckpt_path(sim_key, level, self.current_arch)
            try:
                ckpt = torch.load(path, weights_only=False, map_location="cpu")
                self.world_model.load_state_dict(ckpt["world_model"])
                self.wm_source = source
            except Exception as e:
                print(f"Failed to load WM from {path}: {e}")
                return
        self.trainer = Trainer(
            world_model=self.world_model, action_net=self.action_net,
            env=self.env, lr=3e-4, batch_size=5, ppo_epochs=4,
        )
        self.ep_done = True

    def _swap_action_net(self, source):
        """Load action net weights from a different checkpoint."""
        if source == "fresh":
            self.action_net = ActionNetwork(
                input_size=self.world_model.output_size(),
                num_actions=self.env.num_actions(), hidden_size=128,
            )
            self.an_source = "fresh"
        else:
            sim_key, level = source
            path = ckpt_path(sim_key, level, self.current_arch)
            try:
                ckpt = torch.load(path, weights_only=False, map_location="cpu")
                self.action_net.load_state_dict(ckpt["action_net"])
                self.an_source = source
                if sim_key != self.current_sim:
                    nn.init.xavier_uniform_(self.action_net.value_head.weight)
                    nn.init.zeros_(self.action_net.value_head.bias)
                    print(f"Value head reset (cross-domain transfer from {sim_key})")
            except Exception as e:
                print(f"Failed to load AN from {path}: {e}")
                return
        self.trainer = Trainer(
            world_model=self.world_model, action_net=self.action_net,
            env=self.env, lr=3e-4, batch_size=5, ppo_epochs=4,
        )
        self.ep_done = True

    def _cycle_source(self, component: str, direction: int = 1):
        """Cycle WM or AN source through available checkpoints."""
        sources = ["fresh"] + self._available_sources()
        current = self.wm_source if component == "wm" else self.an_source
        try:
            idx = sources.index(current)
        except ValueError:
            idx = 0
        idx = (idx + direction) % len(sources)
        new_source = sources[idx]
        if component == "wm":
            self._swap_world_model(new_source)
        else:
            self._swap_action_net(new_source)

    def _save(self):
        if self.world_model is None:
            return
        os.makedirs("checkpoints", exist_ok=True)
        path = ckpt_path(self.current_sim, self.current_level, self.current_arch)
        torch.save({
            "world_model": self.world_model.state_dict(),
            "action_net": self.action_net.state_dict(),
            "episode": self.total_eps,
            "history": dict(self.train_history),
            "arch": self.current_arch,
        }, path)
        self.ckpt_info[(self.current_sim, self.current_level, self.current_arch)] = self.total_eps

    def _step_demo(self):
        if self.ep_done:
            self.obs = self.env.reset()
            self.world_model.reset_memory()
            self.ep_reward = 0
            self.ep_steps = 0
            self.ep_done = False
        self.world_model.observe(self.obs)
        state = self.world_model.get_state_tensor()
        action = self.action_net.select_action(state, epsilon=0.0)
        self.obs, reward, self.ep_done, self.demo_info = self.env.step(action)
        self.ep_reward += reward
        self.ep_steps += 1

    def _train_one_batch(self):
        metrics = self.trainer.run_episode()
        self.total_eps += self.trainer.batch_size
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.train_history[k].append(v)
        self.last_metrics = metrics
        # Auto-save every 50 episodes
        if self.total_eps % 50 == 0:
            self._save()

    def run(self):
        while self.running:
            self._events()
            if self.mode == "menu":
                self._draw_menu()
            else:
                for _ in range(self.demo_speed):
                    self._step_demo()
                if self.training_active:
                    self._train_one_batch()
                self._draw_observe()
            pygame.display.flip()
            self.clock.tick(60)
        self._save()
        pygame.quit()

    def _events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if self.mode == "observe":
                        self._save()
                        self._refresh_ckpt_info()
                        self.mode = "menu"
                    else:
                        self.running = False
                elif self.mode == "observe":
                    if ev.key == pygame.K_t:
                        self.training_active = not self.training_active
                    elif ev.key == pygame.K_s:
                        self.demo_speed = self.demo_speed * 2 if self.demo_speed < 8 else 1
                    elif ev.key == pygame.K_r:
                        self.ep_done = True
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if self.mode == "menu":
                    self._menu_click(ev.pos)
                elif self.mode == "observe":
                    self._observe_click(ev.pos)

    def _observe_click(self, pos):
        # "Back" button
        if 15 <= pos[0] <= 135 and SH - 40 <= pos[1] <= SH - 10:
            self._save()
            self._refresh_ckpt_info()
            self.mode = "menu"
        # "Quit" button
        elif 145 <= pos[0] <= 225 and SH - 40 <= pos[1] <= SH - 10:
            self.running = False
        # "Train" toggle button
        elif 235 <= pos[0] <= 365 and SH - 40 <= pos[1] <= SH - 10:
            self.training_active = not self.training_active
        # WM source cycle buttons (< and > arrows in architecture panel)
        elif 445 <= pos[0] <= 465 and 540 <= pos[1] <= 558:
            self._cycle_source("wm", -1)
        elif 605 <= pos[0] <= 625 and 540 <= pos[1] <= 558:
            self._cycle_source("wm", 1)
        # AN source cycle buttons
        elif 445 <= pos[0] <= 465 and 565 <= pos[1] <= 583:
            self._cycle_source("an", -1)
        elif 605 <= pos[0] <= 625 and 565 <= pos[1] <= 583:
            self._cycle_source("an", 1)

    def _menu_click(self, pos):
        # Architecture toggle
        if SW - 320 <= pos[0] <= SW - 20 and SH - 60 <= pos[1] <= SH - 20:
            idx = WM_ARCHITECTURES.index(self.current_arch)
            self.current_arch = WM_ARCHITECTURES[(idx + 1) % len(WM_ARCHITECTURES)]
            self._refresh_ckpt_info()
            return

        # 2 columns, 3 rows grid layout
        y_start = 220
        col_w = 580
        row_h = 100
        for si, (sim_key, sim) in enumerate(SIMS.items()):
            col = si % 2
            row = si // 2
            base_x = 30 + col * col_w
            base_y = y_start + row * (row_h + 20)
            for li, (level, level_name) in enumerate(sim["levels"].items()):
                bx = base_x + 10 + li * 140
                by = base_y + 20
                if bx <= pos[0] <= bx + 130 and by <= pos[1] <= by + 60:
                    self._enter_observe(sim_key, level)
                    return

    # ── Drawing helpers ─────────────────────────────

    def _text(self, text, x, y, color=WHITE, font=None):
        s = (font or self.font).render(str(text), True, color)
        self.screen.blit(s, (x, y))

    def _panel(self, x, y, w, h):
        pygame.draw.rect(self.screen, PANEL, (x, y, w, h), 0, 6)
        pygame.draw.rect(self.screen, DIM, (x, y, w, h), 1, 6)

    # ── Menu ────────────────────────────────────────

    def _draw_menu(self):
        self.screen.fill(BG)
        self._text("CONTINUAL LEARNER", SW // 2 - 140, 30, ACCENT, self.font_lg)
        self._text("Multi-Domain Training Dashboard", SW // 2 - 165, 60, GRAY)

        # Architecture summary
        self._panel(60, 100, SW - 120, 100)
        lines = [
            "Architecture: World Model (16 concepts + relations + memory) -> 896d tensor -> Actor-Critic MLP",
            "Training: PPO | Same architecture across all domains | Transfer via shared world model",
            "Goal: observe if knowledge from one domain accelerates learning in another",
        ]
        for i, line in enumerate(lines):
            self._text(line, 80, 115 + i * 22, WHITE if i < 2 else DIM, self.font_sm)

        # Simulation categories — 2 columns, 3 rows
        y_start = 220
        col_w = 580
        row_h = 100
        for si, (sim_key, sim) in enumerate(SIMS.items()):
            col = si % 2
            row = si // 2
            base_x = 30 + col * col_w
            base_y = y_start + row * (row_h + 20)

            # Sim header
            self._text(f"{sim['name']}", base_x + 10, base_y, sim["color"], self.font)

            for li, (level, level_name) in enumerate(sim["levels"].items()):
                bx = base_x + 10 + li * 140
                by = base_y + 20
                trained = self.ckpt_info.get((sim_key, level, self.current_arch), 0)

                pygame.draw.rect(self.screen, PANEL, (bx, by, 130, 60), 0, 6)
                border_color = sim["color"] if trained > 0 else DIM
                pygame.draw.rect(self.screen, border_color, (bx, by, 130, 60), 2, 6)

                self._text(f"L{level}: {level_name}", bx + 8, by + 5, WHITE, self.font_sm)
                if trained:
                    self._text(f"{trained} eps", bx + 8, by + 22, GREEN, self.font_sm)
                else:
                    self._text("Untrained", bx + 8, by + 22, GRAY, self.font_sm)
                self._text("Click", bx + 8, by + 42, DIM, self.font_sm)

        # Architecture selector
        arch_label = "v0 Attention" if self.current_arch == "v0_attention" else "v1 Graph"
        arch_color = ACCENT if self.current_arch == "v0_attention" else GREEN
        self._panel(SW - 320, SH - 60, 300, 40)
        self._text(f"Architecture: {arch_label}", SW - 310, SH - 52, arch_color, self.font)
        self._text("(click to switch)", SW - 310 + 220, SH - 48, DIM, self.font_sm)

        self._text("ESC: quit | Click a level to observe and train", 100, SH - 30, DIM, self.font_sm)

    # ── Observe mode ────────────────────────────────

    def _draw_observe(self):
        self.screen.fill(BG)
        sim = SIMS[self.current_sim]

        # Left: simulation view
        self._panel(10, 10, 620, 480)
        sim_surface = pygame.Surface((610, 470))
        sim_surface.fill(PANEL)

        if self.current_sim == "racing":
            self._render_racing(sim_surface)
        elif self.current_sim == "dodge":
            self._render_dodge(sim_surface)
        elif self.current_sim == "math":
            self._render_math(sim_surface)
        elif self.current_sim == "sequence":
            self._render_sequence(sim_surface)
        elif self.current_sim == "navigation":
            self._render_navigation(sim_surface)
        elif self.current_sim == "pattern":
            self._render_pattern(sim_surface)

        self.screen.blit(sim_surface, (15, 15))
        self._text(
            f"{sim['name']} — Level {self.current_level}: {sim['levels'][self.current_level]}",
            20, 15, sim["color"],
        )

        # Left bottom: stats + architecture
        self._panel(10, 500, 300, 290)
        self._text("Live Episode", 20, 505, ACCENT, self.font_sm)
        stats = [
            ("Reward", f"{self.ep_reward:.1f}"),
            ("Steps", f"{self.ep_steps}"),
            ("Speed", f"{self.demo_info.get('speed', 0):.2f}"),
            ("Score", f"{self.demo_info.get('score', self.demo_info.get('checkpoints', 0))}"),
            ("Demo Speed", f"{self.demo_speed}x"),
        ]
        for i, (k, v) in enumerate(stats):
            self._text(f"{k}:", 25, 525 + i * 18, GRAY, self.font_sm)
            self._text(v, 140, 525 + i * 18, WHITE, self.font_sm)

        diag = self.world_model.get_diagnostics()
        self._text("World Model", 25, 625, YELLOW, self.font_sm)
        if hasattr(self.world_model, 'num_nodes'):
            # Graph world model
            wm = [
                ("Active Nodes", f"{diag.get('active_nodes', 0)}/{self.world_model.num_nodes}"),
                ("Concept Sim", f"{diag.get('concept_similarity', 0):.3f}"),
                ("Edge Density", f"{diag.get('relation_density', 0):.3f}"),
                ("Stability", f"{diag.get('avg_stability', 0):.3f}"),
                ("Utilization", f"{diag.get('utilization_spread', 0):.3f}"),
            ]
        else:
            wm = [
                ("Concept Norm", f"{diag['concept_norm_mean']:.3f}"),
                ("Relation Density", f"{diag['relation_density']:.3f}"),
                ("Memory Usage", f"{diag['memory_utilization']:.0%}"),
            ]
        for i, (k, v) in enumerate(wm):
            self._text(f"{k}:", 25, 645 + i * 18, GRAY, self.font_sm)
            self._text(v, 170, 645 + i * 18, YELLOW, self.font_sm)

        # Training status
        self._text(f"Total Trained: {self.total_eps} episodes", 25, 710, WHITE, self.font_sm)
        if self.training_active:
            self._text("TRAINING ACTIVE (T to pause)", 25, 730, GREEN, self.font_sm)
        else:
            self._text("Training paused (T to start)", 25, 730, RED, self.font_sm)

        # Component source panel (mix & match)
        self._panel(320, 500, 310, 290)
        self._text("Components (click arrows to swap)", 330, 505, ACCENT, self.font_sm)

        # WM source row
        wm_label = self._source_label(self.wm_source)
        wm_color = YELLOW if self.wm_source != "fresh" else GRAY
        self._text("World Model:", 335, 528, WHITE, self.font_sm)
        # < button
        pygame.draw.rect(self.screen, DIM, (445, 540, 20, 18), 0, 3)
        self._text("<", 450, 540, WHITE, self.font_sm)
        # source label
        self._text(wm_label, 470, 543, wm_color, self.font_sm)
        # > button
        pygame.draw.rect(self.screen, DIM, (605, 540, 20, 18), 0, 3)
        self._text(">", 610, 540, WHITE, self.font_sm)

        # AN source row
        an_label = self._source_label(self.an_source)
        an_color = GREEN if self.an_source != "fresh" else GRAY
        self._text("Action Net:", 335, 555, WHITE, self.font_sm)
        # < button
        pygame.draw.rect(self.screen, DIM, (445, 565, 20, 18), 0, 3)
        self._text("<", 450, 565, WHITE, self.font_sm)
        # source label
        self._text(an_label, 470, 568, an_color, self.font_sm)
        # > button
        pygame.draw.rect(self.screen, DIM, (605, 565, 20, 18), 0, 3)
        self._text(">", 610, 565, WHITE, self.font_sm)

        # Transfer indicator
        is_cross = (self.wm_source != "fresh" and self.an_source != "fresh" and
                    self.wm_source != self.an_source)
        is_mixed = (self.wm_source != self.an_source)
        if is_cross:
            self._text("CROSS-DOMAIN MIX", 335, 595, ORANGE, self.font_sm)
        elif is_mixed:
            self._text("MIXED COMPONENTS", 335, 595, YELLOW, self.font_sm)
        else:
            self._text("MATCHED COMPONENTS", 335, 595, DIM, self.font_sm)

        # Architecture details
        arch_name = "v1 Graph" if self.current_arch == "v1_graph" else "v0 Attention"
        if hasattr(self.world_model, 'num_nodes'):
            wm_desc = f"WM: {self.world_model.num_nodes} nodes x {self.world_model.node_dim}d (Graph)"
        else:
            wm_desc = f"WM: {self.world_model.num_concept_slots} slots x {self.world_model.concept_dim}d (Attn)"
        arch = [
            f"Arch: {arch_name} | Output: {self.world_model.output_size()}d",
            wm_desc,
            f"AN: {sum(p.numel() for p in self.action_net.parameters()):,} params",
            f"Obs: {self.env.obs_size()}d | Actions: {self.env.num_actions()} | PPO batch={self.trainer.batch_size}",
        ]
        for i, line in enumerate(arch):
            self._text(line, 335, 620 + i * 16, DIM, self.font_sm)

        if self.last_metrics:
            self._text("Last Training Batch", 335, 695, ACCENT, self.font_sm)
            for i, k in enumerate(["total_reward", "best_reward", "entropy", "avg_value"]):
                if k in self.last_metrics:
                    self._text(f"{k}: {self.last_metrics[k]:.2f}", 335, 713 + i * 16, GRAY, self.font_sm)

        # Right: Charts
        self._panel(640, 10, 550, 780)
        self._text(f"Training Progress ({self.total_eps} eps)", 650, 15, ACCENT)

        charts = [
            ("total_reward", "Avg Reward", GREEN),
            ("best_reward", "Best Reward", (100, 255, 150)),
            ("entropy", "Entropy", YELLOW),
            ("avg_value", "Value Estimate", ACCENT),
            ("concept_norm_mean", "Concept Strength", RED),
            ("policy_loss", "Policy Loss", PURPLE),
        ]
        for i, (key, label, color) in enumerate(charts):
            row, col = i // 2, i % 2
            self._draw_chart(650 + col * 270, 40 + row * 250, 260, 220,
                             self.train_history.get(key, []), label, color)

        self._text(
            "S: speed | R: reset ep | ESC: menu",
            640, SH - 15, DIM, self.font_sm,
        )

        # Bottom-left buttons
        # Back button
        pygame.draw.rect(self.screen, ACCENT, (15, SH - 40, 120, 30), 0, 6)
        self._text("Back", 50, SH - 35, WHITE, self.font_sm)
        # Quit button
        pygame.draw.rect(self.screen, RED, (145, SH - 40, 80, 30), 0, 6)
        self._text("Quit", 165, SH - 35, WHITE, self.font_sm)
        # Train toggle button
        train_color = GREEN if self.training_active else (80, 80, 100)
        train_label = "Training ON" if self.training_active else "Train"
        pygame.draw.rect(self.screen, train_color, (235, SH - 40, 130, 30), 0, 6)
        self._text(train_label, 260, SH - 35, WHITE, self.font_sm)

    # ── Simulation renderers ────────────────────────

    def _render_racing(self, surface):
        """Render racetrack onto surface."""
        bounds = self._track_bounds()
        n = self.env.num_points

        # Static track (draw every frame for simplicity - it's fast enough)
        for i in range(n):
            j = (i + 1) % n
            ci, cj = self.env.centerline[i], self.env.centerline[j]
            ni, nj = self.env.normals[i], self.env.normals[j]
            l1 = self._tx(ci[0] + ni[0] * ci[2], ci[1] + ni[1] * ci[2], bounds)
            l2 = self._tx(cj[0] + nj[0] * cj[2], cj[1] + nj[1] * cj[2], bounds)
            r1 = self._tx(ci[0] - ni[0] * ci[2], ci[1] - ni[1] * ci[2], bounds)
            r2 = self._tx(cj[0] - nj[0] * cj[2], cj[1] - nj[1] * cj[2], bounds)
            pygame.draw.polygon(surface, (45, 45, 55), [l1, l2, r2, r1])

        # Edges
        for i in range(0, n, 2):
            j = (i + 1) % n
            ci, cj = self.env.centerline[i], self.env.centerline[j]
            ni, nj = self.env.normals[i], self.env.normals[j]
            l1 = self._tx(ci[0] + ni[0] * ci[2], ci[1] + ni[1] * ci[2], bounds)
            l2 = self._tx(cj[0] + nj[0] * cj[2], cj[1] + nj[1] * cj[2], bounds)
            r1 = self._tx(ci[0] - ni[0] * ci[2], ci[1] - ni[1] * ci[2], bounds)
            r2 = self._tx(cj[0] - nj[0] * cj[2], cj[1] - nj[1] * cj[2], bounds)
            pygame.draw.line(surface, (80, 80, 90), l1, l2, 1)
            pygame.draw.line(surface, (80, 80, 90), r1, r2, 1)

        # Active checkpoint
        ci_idx = self.env.next_checkpoint
        if ci_idx < len(self.env.checkpoint_indices):
            ckpt_i = self.env.checkpoint_indices[ci_idx]
            cp = self.env.centerline[ckpt_i]
            ni = self.env.normals[ckpt_i]
            p1 = self._tx(cp[0] + ni[0] * cp[2], cp[1] + ni[1] * cp[2], bounds)
            p2 = self._tx(cp[0] - ni[0] * cp[2], cp[1] - ni[1] * cp[2], bounds)
            pygame.draw.line(surface, GREEN, p1, p2, 2)

        # Car
        car = self._tx(self.env.car_x, self.env.car_y, bounds)
        pts = []
        for da in [0, 2.4, -2.4]:
            px = self.env.car_x + math.cos(self.env.car_heading + da) * 8
            py = self.env.car_y + math.sin(self.env.car_heading + da) * 8
            pts.append(self._tx(px, py, bounds))
        pygame.draw.polygon(surface, RED, pts)

        # Rays
        for i in range(self.env.NUM_RAYS):
            angle = self.env.car_heading + (2 * math.pi * i / self.env.NUM_RAYS)
            dist = self.env._raycast(angle, 200.0)
            ep = self._tx(
                self.env.car_x + math.cos(angle) * dist,
                self.env.car_y + math.sin(angle) * dist, bounds,
            )
            pygame.draw.line(surface, (200, 200, 0), car, ep, 1)

    def _render_dodge(self, surface):
        """Render dodge game onto surface."""
        sw, sh = surface.get_size()
        sx = sw / self.env.ARENA_W
        sy = sh / self.env.ARENA_H

        # Obstacles
        for o in self.env.obstacles:
            x, y = int(o[0] * sx), int(o[1] * sy)
            r = max(3, int(self.env.OBS_RADIUS * sx))
            pygame.draw.circle(surface, RED, (x, y), r)

        # Agent
        ax = int(self.env.agent_x * sx)
        ay = int(self.env.AGENT_Y * sy)
        ar = max(4, int(self.env.AGENT_SIZE * sx))
        pygame.draw.circle(surface, ACCENT, (ax, ay), ar)

        # Velocity indicator
        vx_end = int((self.env.agent_x + self.env.agent_vx * 5) * sx)
        pygame.draw.line(surface, (120, 220, 255), (ax, ay), (vx_end, ay), 2)

        # Score
        score = self.font.render(f"Dodged: {self.env.score}", True, WHITE)
        surface.blit(score, (10, sh - 25))

    def _render_math(self, surface):
        """Render math game onto surface."""
        sw, sh = surface.get_size()

        op_sym = ["+", "-", "x"][self.env.op_type]
        problem = f"{self.env.op1} {op_sym} {self.env.op2} = ?"
        surf = self.font_xl.render(problem, True, (220, 220, 255))
        surface.blit(surf, (sw // 2 - surf.get_width() // 2, 60))

        # Options
        for i, opt in enumerate(self.env.options):
            x = 40 + i * (sw // 5 - 10)
            y = 180
            w = sw // 5 - 30
            color = PURPLE if i == self.env.correct_idx else (60, 60, 80)
            pygame.draw.rect(surface, color, (x, y, w, 50), 0, 8)
            label = self.font_md.render(str(opt), True, WHITE)
            surface.blit(label, (x + w // 2 - label.get_width() // 2, y + 12))

        # Stats
        accuracy = self.env.correct_count / max(self.env.total_count, 1)
        stats = [
            f"Round {self.env.round}/{self.env.max_rounds}",
            f"Score: {self.env.correct_count}  Streak: {self.env.streak}  Acc: {accuracy:.0%}",
        ]
        for i, s in enumerate(stats):
            surf = self.font.render(s, True, GRAY)
            surface.blit(surf, (20, sh - 50 + i * 20))

    def _render_sequence(self, surface):
        """Render sequence memory game onto surface."""
        self.env.render(surface)

    def _render_navigation(self, surface):
        """Render navigation grid onto surface."""
        self.env.render(surface)

    def _render_pattern(self, surface):
        """Render pattern matching game onto surface."""
        self.env.render(surface)

    # ── Track helpers ───────────────────────────────

    def _track_bounds(self):
        if (not hasattr(self, '_cached_bounds') or
                self._cached_bounds_level != self.current_level or
                self.current_sim != getattr(self, '_cached_bounds_sim', None)):
            all_x = [p[0] for p in self.env.centerline]
            all_y = [p[1] for p in self.env.centerline]
            max_w = max(p[2] for p in self.env.centerline)
            min_x = min(all_x) - max_w - 10
            max_x = max(all_x) + max_w + 10
            min_y = min(all_y) - max_w - 10
            max_y = max(all_y) + max_w + 10
            margin = 30
            scale = min((610 - 2 * margin) / max(max_x - min_x, 1),
                        (470 - 2 * margin) / max(max_y - min_y, 1))
            self._cached_bounds = (min_x, min_y, scale, margin)
            self._cached_bounds_level = self.current_level
            self._cached_bounds_sim = self.current_sim
        return self._cached_bounds

    def _tx(self, x, y, bounds):
        min_x, min_y, scale, margin = bounds
        return (int((x - min_x) * scale + margin), int((y - min_y) * scale + margin))

    def _draw_chart(self, x, y, w, h, data, label, color):
        pygame.draw.rect(self.screen, (25, 25, 35), (x, y, w, h), 0, 4)
        self._text(label, x + 4, y + 3, color, self.font_sm)
        if len(data) < 2:
            self._text("No data", x + w // 2 - 25, y + h // 2, DIM, self.font_sm)
            return
        pts = data[-200:]
        mn, mx = min(pts), max(pts)
        rng = mx - mn if mx != mn else 1
        self._text(f"{mx:.1f}", x + w - 50, y + 3, DIM, self.font_sm)
        self._text(f"{mn:.1f}", x + w - 50, y + h - 16, DIM, self.font_sm)
        chart_y, chart_h = y + 18, h - 30
        px_list = []
        for i, v in enumerate(pts):
            px = x + 4 + int((w - 8) * i / max(len(pts) - 1, 1))
            py = chart_y + chart_h - int(chart_h * (v - mn) / rng)
            px_list.append((px, py))
        pygame.draw.lines(self.screen, color, False, px_list, 1)
        self._text(f"now: {pts[-1]:.2f}", x + 4, y + h - 16, color, self.font_sm)


if __name__ == "__main__":
    Dashboard().run()
