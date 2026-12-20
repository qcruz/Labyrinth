"""Checkpoint-local time earned by voluntary sandbox submissions."""
import random

BASE = 320
CAP = 800


class SessionTime:
    def __init__(self, saved):
        self.budget = min(CAP, max(BASE, saved.get("budget", BASE)))
        self.hits = saved.get("hits", 0)
        self.since = saved.get("since")
        self.hit_step = None
        self.added = 0

    def submit(self, tokens, step):
        if self.hit_step is not None or " ".join(tokens) != "more time":
            return False
        self.hit_step = step
        self.hits += 1
        if self.budget < 640:
            self.added = min(640 - self.budget, 4 - (self.budget - BASE) // 80)
        elif self.budget < CAP:
            self.added = int(random.random() < (CAP - self.budget) / (2 * (CAP - 640)))
        self.budget += self.added
        return True

    def state(self, completed=False):
        since = self.since
        if self.hit_step is not None:
            since = 0
        elif completed and since is not None:
            since += 1
        return dict(budget=self.budget, hits=self.hits, since=since,
                    earned=self.budget - BASE, added=self.added, hit_step=self.hit_step)
