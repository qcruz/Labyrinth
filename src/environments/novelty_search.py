"""
Novelty Search — Learn to seek and absorb unfamiliar content.

The agent is presented with content pages. Each page has tokens — some
the WM knows, some it doesn't. The agent decides whether to absorb,
skip, or navigate to the next page.

Reward scales with novelty: absorbing a page with many unknown tokens
gives high reward. Absorbing a page of already-known tokens gives little.
Skipping costs nothing. This teaches the agent to evaluate content and
prefer the unfamiliar.

Actions:
  0: absorb  — add page tokens to WM (reward = novel token fraction)
  1: skip    — ignore this page (no reward, no cost)
  2: next    — see the next page (small cost for browsing)
  3: go_back — return to previous page
  4: done    — end the session
"""

import random
import torch
from .base import Environment


# Content pools — diverse topics the agent may or may not know
CONTENT_PAGES = [
    # Geography (likely known from facts_starter_library)
    ["Paris", "is", "the", "capital", "of", "France"],
    ["Tokyo", "is", "the", "capital", "of", "Japan"],
    ["Berlin", "is", "the", "capital", "of", "Germany"],

    # Science (likely known)
    ["oxygen", "has", "symbol", "O"],
    ["hydrogen", "has", "symbol", "H"],
    ["carbon", "has", "symbol", "C"],

    # Novel content (likely unknown)
    ["tectonic", "plates", "drift", "across", "the", "mantle"],
    ["mitochondria", "produce", "cellular", "energy", "through", "respiration"],
    ["fibonacci", "sequence", "appears", "in", "nature", "frequently"],
    ["glaciers", "carve", "valleys", "through", "erosion", "over", "millennia"],
    ["symbiosis", "benefits", "both", "organisms", "in", "the", "relationship"],
    ["aurora", "borealis", "occurs", "near", "magnetic", "poles"],
    ["enzyme", "catalysis", "accelerates", "chemical", "reactions", "dramatically"],
    ["stalactites", "form", "from", "mineral", "deposits", "in", "caves"],
    ["photovoltaic", "cells", "convert", "sunlight", "into", "electricity"],
    ["permafrost", "thaws", "releasing", "methane", "into", "atmosphere"],
    ["bioluminescence", "produces", "light", "in", "deep", "ocean", "creatures"],
    ["tidal", "forces", "from", "moon", "cause", "ocean", "level", "changes"],
    ["coral", "reefs", "support", "diverse", "marine", "ecosystems"],
    ["supernova", "explosion", "creates", "heavy", "elements", "like", "gold"],
]


class NoveltySearchEnv(Environment):
    """
    Learn to seek novel content. Reward = novelty of absorbed pages.

    The WM reference is needed to compute novelty. Pass it via set_wm().
    Context tokens show the current page content.
    Options: absorb, skip, next, go_back, done.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_steps: int = 40):
        self.max_steps = max_steps
        self._wm = None  # Set externally before training
        self.pages = list(CONTENT_PAGES)
        self.page_idx = 0
        self.step_count = 0
        self.absorbed_count = 0
        self.novel_score_total = 0.0
        self.context_tokens: list[str] = []
        self.options = ["absorb", "skip", "next", "go_back", "done"]
        self._history: list[int] = []  # Page indices visited

    def set_wm(self, wm):
        """Set the WM reference for novelty computation."""
        self._wm = wm

    def reset(self) -> torch.Tensor:
        random.shuffle(self.pages)
        self.page_idx = 0
        self.step_count = 0
        self.absorbed_count = 0
        self.novel_score_total = 0.0
        self._history = [0]
        self._setup_page()
        return self._get_obs()

    def _setup_page(self):
        """Set context tokens from the current page."""
        page = self.pages[self.page_idx % len(self.pages)]
        self.context_tokens = ["page"] + page

    def _compute_novelty(self, tokens: list[str]) -> float:
        """Fraction of tokens NOT in WM vocabulary."""
        if not self._wm or not tokens:
            return 0.5  # Default if no WM
        unknown = sum(1 for t in tokens if t not in self._wm.vocab)
        return unknown / len(tokens)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else "skip"
        page_tokens = self.pages[self.page_idx % len(self.pages)]

        reward = 0.0
        absorbed = False
        novelty = self._compute_novelty(page_tokens)

        if chosen == "absorb":
            # Reward proportional to novelty
            reward = novelty * 3.0  # 0 to 3.0
            self.absorbed_count += 1
            self.novel_score_total += novelty
            absorbed = True
            # Move to next page after absorbing
            self.page_idx += 1
            self._history.append(self.page_idx)
            self._setup_page()

        elif chosen == "skip":
            reward = 0.0
            self.page_idx += 1
            self._history.append(self.page_idx)
            self._setup_page()

        elif chosen == "next":
            reward = -0.05  # Tiny cost for browsing
            self.page_idx += 1
            self._history.append(self.page_idx)
            self._setup_page()

        elif chosen == "go_back":
            reward = -0.1
            if self.page_idx > 0:
                self.page_idx -= 1
            self._setup_page()

        elif chosen == "done":
            reward = 0.0

        done = (self.step_count >= self.max_steps
                or chosen == "done"
                or self.page_idx >= len(self.pages))

        avg_novelty = (self.novel_score_total / max(self.absorbed_count, 1))

        info = {
            "absorbed": absorbed,
            "novelty": novelty,
            "page_tokens": page_tokens if absorbed else [],
            "absorbed_count": self.absorbed_count,
            "avg_novelty": avg_novelty,
            "pages_seen": len(set(self._history)),
            "accuracy": avg_novelty,  # For training loop compatibility
        }

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
