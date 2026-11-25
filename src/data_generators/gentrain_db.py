"""
GenTrain Question Database — persistent question store with per-question stats.

Questions are pre-generated cloze items from diverse text passages.
Each question tracks attempts, correctness, and difficulty tier.
Empirical difficulty adjusts based on actual training performance.

DB format: {
    "version": 2,
    "questions": [...],
    "passages": [...],
    "stats": {"total_attempts": N, "last_refresh": timestamp}
}
"""

import hashlib
import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "gentrain_db.json")

# Domain keyword lists for auto-tagging
DOMAIN_KEYWORDS = {
    "science": {"element", "atom", "molecule", "energy", "cell", "species",
                "chemical", "physics", "biology", "electron", "proton", "neutron",
                "reaction", "compound", "acid", "base", "organism", "dna", "gene",
                "protein", "enzyme", "photosynthesis", "evolution", "gravity",
                "force", "mass", "velocity", "acceleration", "wave", "light",
                "temperature", "pressure", "gas", "liquid", "solid"},
    "geography": {"country", "city", "capital", "continent", "river", "mountain",
                  "ocean", "island", "region", "climate", "desert", "forest",
                  "lake", "population", "border", "north", "south", "east", "west",
                  "hemisphere", "equator", "latitude", "longitude", "terrain"},
    "history": {"war", "century", "dynasty", "empire", "revolution", "king",
                "queen", "battle", "treaty", "colony", "ancient", "medieval",
                "civilization", "emperor", "republic", "independence", "conquest",
                "era", "period", "reign", "founded", "invaded", "alliance"},
    "math": {"number", "equation", "formula", "theorem", "proof", "integer",
             "fraction", "algebra", "geometry", "calculus", "probability",
             "statistics", "function", "variable", "coefficient", "matrix",
             "vector", "polynomial", "logarithm", "derivative", "integral"},
    "literature": {"novel", "poem", "author", "story", "character", "fiction",
                   "narrative", "chapter", "verse", "writer", "published",
                   "literary", "prose", "drama", "tragedy", "comedy", "plot",
                   "protagonist", "genre", "manuscript", "edition"},
    "music": {"music", "song", "composer", "symphony", "orchestra", "melody",
              "rhythm", "instrument", "piano", "guitar", "concert", "opera",
              "jazz", "classical", "harmony", "chord", "note", "album"},
    "technology": {"computer", "software", "hardware", "algorithm", "internet",
                   "network", "digital", "programming", "data", "server",
                   "processor", "memory", "database", "protocol", "encryption",
                   "artificial", "intelligence", "robot", "machine", "code"},
    "philosophy": {"philosophy", "logic", "ethics", "metaphysics", "epistemology",
                   "consciousness", "morality", "reason", "existence", "truth",
                   "justice", "virtue", "knowledge", "belief", "argument"},
    "medicine": {"disease", "treatment", "symptom", "diagnosis", "patient",
                 "surgery", "medicine", "hospital", "doctor", "virus", "bacteria",
                 "infection", "vaccine", "therapy", "organ", "blood", "immune"},
    "economics": {"economy", "market", "trade", "price", "currency", "inflation",
                  "gdp", "investment", "bank", "tax", "profit", "supply",
                  "demand", "capital", "labor", "industry", "export", "import"},
}

# Stop words for masking
STOP_WORDS = {
    "the", "a", "an", "is", "was", "were", "are", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or",
    "nor", "not", "so", "yet", "both", "either", "neither", "each",
    "every", "all", "any", "few", "more", "most", "other", "some", "such",
    "no", "only", "own", "same", "than", "too", "very", "just", "because",
    "if", "when", "while", "where", "how", "what", "which", "who", "whom",
    "this", "that", "these", "those", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "then", "there", "here", "up", "out", "about", "over",
    "also", "much", "even", "still", "said", "one", "two", "upon", "now",
    "well", "like", "know", "see", "come", "make", "go", "get", "take",
}

# Thresholds
RETIRE_ATTEMPTS = 20        # Min attempts before retirement eligible
RETIRE_MASTERED = 1.00      # Success rate must be 100% to retire as mastered
RETIRE_BROKEN = 0.00        # Success rate must be 0% to retire as broken
REFRESH_INTERVAL = 300      # Seconds between refresh checks (5 min)
STALE_AGE_DAYS = 30         # Passages older than this get evicted
RERANK_INTERVAL = 50        # Re-rank tiers every N global attempts
RERANK_MIN_ATTEMPTS = 10    # Min attempts on a question before it's rankable
NUM_TIERS = 10              # Number of difficulty tiers (10pp bands: 90%+=T1 ... 1-9%=T10)


def _make_id(prefix: str, content: str) -> str:
    """Generate a short deterministic ID."""
    h = hashlib.md5(content.encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


def tag_domains(tokens: list[str]) -> list[str]:
    """Auto-tag domain(s) from passage tokens."""
    token_set = set(t.lower() for t in tokens)
    scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        overlap = len(token_set & keywords)
        if overlap > 0:
            scores[domain] = overlap
    if not scores:
        return ["general"]
    # Return top 1-2 domains
    sorted_domains = sorted(scores, key=scores.get, reverse=True)
    return sorted_domains[:2]


def estimate_difficulty(context_len: int, mask_len: int) -> int:
    """Estimate initial difficulty tier from question structure."""
    # Longer context + shorter mask = easier
    if mask_len == 1 and context_len >= 20:
        return 1
    elif mask_len == 1 and context_len >= 15:
        return 2
    elif mask_len <= 2 and context_len >= 12:
        return 3
    elif mask_len <= 2 and context_len >= 8:
        return 4
    elif mask_len <= 3:
        return 5
    else:
        return 5


def generate_questions_from_passage(passage: dict, max_questions: int = 8) -> list[dict]:
    """Generate cloze questions from a passage at various mask lengths.

    No stop word filter — every token is a valid mask target. The model
    needs to learn common words and punctuation just as much as content words.
    Distractors come from the same passage so they share WM signal characteristics.
    """
    tokens = passage.get("tokens", [])
    passage_id = passage.get("id", _make_id("p", " ".join(tokens[:20])))
    domain_tags = tag_domains(tokens)
    now = int(time.time())

    if len(tokens) < 6:
        return []

    questions = []

    # Generate at multiple mask lengths (1, 2, 3)
    for mask_len in [1, 2, 3]:
        # Any position is maskable — no stop word filter
        max_pos = len(tokens) - mask_len + 1
        if max_pos <= 0:
            continue
        maskable = list(range(max_pos))

        # Sample positions (don't generate too many from one passage)
        n_samples = min(len(maskable), max(1, max_questions // 3))
        positions = random.sample(maskable, n_samples)

        for pos in positions:
            masked = tokens[pos:pos + mask_len]

            # Context window: tokens around the mask
            ctx_radius = 12
            ctx_start = max(0, pos - ctx_radius)
            ctx_end = min(len(tokens), pos + mask_len + ctx_radius)

            context = (tokens[ctx_start:pos]
                       + ["[BLANK]"]
                       + tokens[pos + mask_len:ctx_end])

            # Build passage-local distractors (same passage, different positions)
            # This ensures distractors share WM signal characteristics with the answer
            local_distractors = []
            other_positions = [p for p in maskable if p != pos]
            random.shuffle(other_positions)
            for dp in other_positions:
                d_span = " ".join(tokens[dp:dp + mask_len])
                answer_span = " ".join(masked)
                if d_span != answer_span and d_span not in local_distractors:
                    local_distractors.append(d_span)
                if len(local_distractors) >= 4:
                    break

            ctx_len = len(context)
            diff = estimate_difficulty(ctx_len, mask_len)

            q_content = " ".join(context) + "|" + " ".join(masked)
            q_id = _make_id("q", q_content)

            questions.append({
                "id": q_id,
                "passage_id": passage_id,
                "context_tokens": context,
                "masked_tokens": masked,
                "distractors": local_distractors,
                "mask_len": mask_len,
                "domain_tags": domain_tags,
                "wm_cluster": None,
                "difficulty_tier": diff,
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "created_at": now,
                "retired": False,
            })

            if len(questions) >= max_questions:
                return questions

    return questions


class GenTrainDB:
    """Persistent question database for GenTrain."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.passages: list[dict] = []
        self.stats = {"total_attempts": 0, "last_refresh": 0}
        self._distractor_pool: list[str] = []
        self._loaded = False

    def load(self):
        """Load DB from disk."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("version") == 2:
                    self.questions = data.get("questions", [])
                    self.passages = data.get("passages", [])
                    self.stats = data.get("stats", self.stats)
                else:
                    # Old format — needs migration
                    self._migrate_from_cache(data)
            except (json.JSONDecodeError, IOError):
                pass
        self._build_distractor_pool()
        self._loaded = True

    def save(self):
        """Save DB to disk."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 2,
            "questions": self.questions,
            "passages": self.passages,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def _migrate_from_cache(self, old_data):
        """Migrate from old passage-list cache format."""
        if isinstance(old_data, list):
            passages = old_data
        else:
            return

        self.passages = []
        self.questions = []

        for p in passages:
            tokens = p.get("tokens", [])
            if len(tokens) < 8:
                continue
            p_id = _make_id("p", " ".join(tokens[:20]))
            passage = {
                "id": p_id,
                "source": p.get("source", "unknown"),
                "topic": p.get("topic", ""),
                "text": p.get("text", " ".join(tokens)),
                "tokens": tokens,
                "fetched_at": p.get("fetched_at", int(time.time())),
                "questions_generated": 0,
            }
            self.passages.append(passage)

            # Generate questions from this passage
            qs = generate_questions_from_passage(passage)
            passage["questions_generated"] = len(qs)
            self.questions.extend(qs)

    def _build_distractor_pool(self):
        """Build pool of distractor words from all passages.

        No filtering — every token is a valid distractor. The model must
        learn to distinguish any token, including common words and punctuation.
        """
        all_tokens = set()
        for p in self.passages:
            for t in p.get("tokens", []):
                all_tokens.add(t)
        self._distractor_pool = list(all_tokens)

    def get_distractors(self, question: dict, count: int = 4,
                        difficulty: int = None) -> list[str]:
        """Get distractor options for MC questions.

        Distractor source varies by difficulty (gradient):
          D1: 100% global/random distractors (easy — very different from answer)
          D2: 75% global, 25% passage-local
          D3: 50% global, 50% passage-local
          D4: 25% global, 75% passage-local
          D5+: 100% passage-local (hardest — share WM signal with answer)

        This gradient gives the AN easy distinctions at low difficulty and
        forces finer discrimination as difficulty increases.
        """
        answer_str = " ".join(question["masked_tokens"])
        mask_len = question.get("mask_len", len(question["masked_tokens"]))
        diff = difficulty if difficulty is not None else question.get("difficulty_tier", 3)

        # Passage-local fraction increases with difficulty
        # D1=0.0, D2=0.25, D3=0.5, D4=0.75, D5+=1.0
        local_fraction = min(1.0, max(0.0, (diff - 1) / 4.0))
        n_local = int(round(count * local_fraction))
        n_global = count - n_local

        # Gather passage-local distractors
        local_pool = list(question.get("distractors", []))
        random.shuffle(local_pool)
        local_distractors = [d for d in local_pool
                             if d != answer_str][:n_local]

        # Gather global/random distractors
        global_distractors = []
        if n_global > 0 or len(local_distractors) < n_local:
            need = count - len(local_distractors)
            pool = list(self._distractor_pool)
            random.shuffle(pool)
            if mask_len == 1:
                for w in pool:
                    if (w != answer_str and w not in local_distractors
                            and w not in global_distractors):
                        global_distractors.append(w)
                    if len(global_distractors) >= need:
                        break
            else:
                for i in range(0, len(pool) - mask_len, mask_len):
                    phrase = " ".join(pool[i:i + mask_len])
                    if (phrase != answer_str and phrase not in local_distractors
                            and phrase not in global_distractors):
                        global_distractors.append(phrase)
                    if len(global_distractors) >= need:
                        break

        distractors = local_distractors + global_distractors
        random.shuffle(distractors)

        while len(distractors) < count:
            distractors.append(f"word_{len(distractors)}")
        return distractors[:count]

    def active_questions(self) -> list[dict]:
        """Return non-retired questions."""
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = None,
                        domain: str = None) -> dict | None:
        """Sample a question with sliding-scale difficulty and freshness weighting.

        Sliding scale: each round picks a sub-difficulty from 1..difficulty.
        That sub-difficulty sets a minimum success rate threshold:
          min_rate = max(1%, 100% - sub_diff * 8%)
        Questions with success rate >= min_rate (or untested) are eligible.
        No difficulty cap — higher levels simply widen the pool to harder questions.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: pick an untested question to ensure new questions get ranked
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # Sliding scale difficulty
        if difficulty is not None:
            sub_diff = random.randint(1, max(1, difficulty))
            min_rate = max(0.01, 1.0 - sub_diff * 0.08)
            rate_pool = []
            for q in pool:
                attempts = q.get("attempts", 0)
                if attempts < RERANK_MIN_ATTEMPTS:
                    # Untested/low-attempt questions eligible at all levels
                    rate_pool.append(q)
                else:
                    rate = q.get("correct", 0) / attempts
                    if rate >= min_rate:
                        rate_pool.append(q)
            if rate_pool:
                pool = rate_pool

        # Filter by domain if specified
        if domain is not None:
            domain_pool = [q for q in pool
                           if domain in q.get("domain_tags", [])]
            if domain_pool:
                pool = domain_pool

        # Weight by freshness: fewer attempts → higher weight
        weights = []
        for q in pool:
            attempts = q.get("attempts", 0)
            # Inverse sqrt weighting — fresh questions get more exposure
            w = 1.0 / (1.0 + attempts ** 0.5)
            weights.append(w)

        total = sum(weights)
        if total == 0:
            return random.choice(pool)

        r = random.random() * total
        cumulative = 0
        for q, w in zip(pool, weights):
            cumulative += w
            if cumulative >= r:
                return q
        return pool[-1]

    @staticmethod
    def _rate_to_tier(rate: float) -> int:
        if rate >= 0.90: return 1
        if rate >= 0.80: return 2
        if rate >= 0.70: return 3
        if rate >= 0.60: return 4
        if rate >= 0.50: return 5
        if rate >= 0.40: return 6
        if rate >= 0.30: return 7
        if rate >= 0.20: return 8
        if rate >= 0.10: return 9
        return 10

    def record_attempt(self, question_id: str, correct: bool):
        """Record a training attempt on a question."""
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct"] = q.get("correct", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1

                # Update tier on every attempt
                if q["attempts"] > 0:
                    rate = q["correct"] / q["attempts"]
                    q["difficulty_tier"] = self._rate_to_tier(rate)

                # Periodic bulk rerank (handles retirement)
                total = self.stats.get("total_attempts", 0)
                if total > 0 and total % RERANK_INTERVAL == 0:
                    self.rerank_questions()
                break

    def rerank_questions(self):
        """Re-rank questions into difficulty tiers by fixed success rate bands.

        Tier assignment by success rate:
          Tier 1: 90-100%    Tier 6: 40-49%
          Tier 2: 80-89%     Tier 7: 30-39%
          Tier 3: 70-79%     Tier 8: 20-29%
          Tier 4: 60-69%     Tier 9: 10-19%
          Tier 5: 50-59%     Tier 10: 1-9%

        Retirement: 0% (broken) and 100% (mastered) — only if 1000+ active.
        """
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        can_retire = len(active) >= 1000

        for q in rankable:
            rate = q["correct"] / q["attempts"]

            if can_retire and rate == 0.0:
                q["retired"] = True
                q["retire_reason"] = "broken"
                continue

            if can_retire and rate == 1.0:
                q["retired"] = True
                q["retire_reason"] = "mastered"
                continue

            # Fixed rate bands: 90%+=T1, 80-89%=T2, ... 1-9%=T10
            if rate >= 0.90:
                tier = 1
            elif rate >= 0.80:
                tier = 2
            elif rate >= 0.70:
                tier = 3
            elif rate >= 0.60:
                tier = 4
            elif rate >= 0.50:
                tier = 5
            elif rate >= 0.40:
                tier = 6
            elif rate >= 0.30:
                tier = 7
            elif rate >= 0.20:
                tier = 8
            elif rate >= 0.10:
                tier = 9
            else:
                tier = 10

            q["difficulty_tier"] = tier

    def rotate_stale(self, max_age_days: int = STALE_AGE_DAYS) -> int:
        """Retire questions from passages older than max_age_days. Returns count."""
        cutoff = int(time.time()) - (max_age_days * 86400)
        stale_passage_ids = set()
        for p in self.passages:
            if p.get("fetched_at", 0) < cutoff:
                stale_passage_ids.add(p.get("id"))

        retired = 0
        for q in self.questions:
            if (q.get("passage_id") in stale_passage_ids
                    and not q.get("retired", False)):
                q["retired"] = True
                q["retire_reason"] = "stale"
                retired += 1
        return retired

    def add_passages(self, new_passages: list[dict],
                     max_questions_per: int = 8) -> int:
        """Add new passages and generate questions. Returns question count."""
        new_q_count = 0
        existing_ids = set(p.get("id") for p in self.passages)

        for p in new_passages:
            tokens = p.get("tokens", [])
            if len(tokens) < 8:
                continue

            p_id = _make_id("p", " ".join(tokens[:20]))
            if p_id in existing_ids:
                continue

            passage = {
                "id": p_id,
                "source": p.get("source", "unknown"),
                "topic": p.get("topic", ""),
                "text": p.get("text", " ".join(tokens)),
                "tokens": tokens,
                "fetched_at": p.get("fetched_at", int(time.time())),
                "questions_generated": 0,
            }
            self.passages.append(passage)
            existing_ids.add(p_id)

            qs = generate_questions_from_passage(passage, max_questions_per)
            passage["questions_generated"] = len(qs)
            self.questions.extend(qs)
            new_q_count += len(qs)

        self._build_distractor_pool()
        return new_q_count

    def trim_pool(self, per_tier: int = 100) -> int:
        """Retire excess questions so each tier has at most `per_tier` active.

        Keeps the questions with the most attempts (preserves data).
        Returns number of questions retired.
        """
        active = self.active_questions()

        # Group by tier
        by_tier: dict[int, list[dict]] = {}
        for q in active:
            t = q.get("difficulty_tier", 3)
            by_tier.setdefault(t, []).append(q)

        retired = 0
        for tier, qs in by_tier.items():
            if len(qs) <= per_tier:
                continue
            # Sort by attempts descending — keep most-tested questions
            qs.sort(key=lambda q: q.get("attempts", 0), reverse=True)
            for q in qs[per_tier:]:
                q["retired"] = True
                q["retire_reason"] = "pool_trim"
                retired += 1

        return retired

    def summary(self) -> dict:
        """Return DB stats summary."""
        active = self.active_questions()
        retired = [q for q in self.questions if q.get("retired", False)]
        domains = {}
        for q in active:
            for d in q.get("domain_tags", ["general"]):
                domains[d] = domains.get(d, 0) + 1
        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            tiers[t] = tiers.get(t, 0) + 1
        return {
            "total_questions": len(self.questions),
            "active": len(active),
            "retired": len(retired),
            "passages": len(self.passages),
            "domains": domains,
            "tiers": tiers,
            "total_attempts": self.stats.get("total_attempts", 0),
        }
