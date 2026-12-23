"""Train from one continuous observation per question, using only self-test updates."""
from collections import Counter, defaultdict
from statistics import fmean

from scripts import start_examples
from src.data_generators.replay_labels import answer
from src.environments.text_production import _maybe_save_db
from src.world_model.byte_test import correlations, pearson
from src.world_model.observation_stream import encode


def question_stream(q):
    prompt = encode(q["context_tokens"])
    media = q.get("image") or q.get("audio")
    if media:
        prompt += b" " + bytes(media)
    target = bytes(q["media_target"]) if q.get("generate") else encode(answer(q))
    if not target:
        raise ValueError("Reading requires a nonempty target")
    return prompt + b" " + target, len(prompt) + 1


class ReadingBatch:
    def __init__(self, env):
        self.env = env
        self.epoch = getattr(env, "view_epoch", 0)
        self.controls, self.combos = Counter(), Counter()
        self.rounds, self.behaviors = [], []
        self.outputs = set()
        self.forecasts, self.earned, self.values = [], [], []
        self.conf, self.nov = [], []
        self.by_type = defaultdict(lambda: [0, 0])
        self.byte_types = defaultdict(lambda: [0, 0])
        self.attempts = self.perfect = self.new = 0
        self.total = self.good = self.empty = 0
        self.outcomes = {True: [], False: []}

    def record(self, batch, prediction, length, wrong, earned, forecast, conf, nov):
        steps, _, controls, combos = batch[:4]
        self.controls.update(controls)
        self.combos.update(combos)
        self.rounds.append(batch[8])
        self.behaviors.append(batch[11])
        self.outputs.add(prediction.submission)
        self.forecasts.append(forecast)
        self.earned.append(earned)
        self.values.append(steps[0][7][1])
        self.conf.append(conf)
        self.nov.append(nov)
        self.total += length
        self.good += length - wrong
        self.empty += int(not length)
        self.complete &= bool(length and not wrong)
        # Preserve the library's exact, unseen answer rule without a second turn.
        if len(prediction.raw_prefix) == self.answer_at and getattr(self.env, "start_examples", None) is not None:
            plan = next(iter(combos), "").split("→")
            if len(plan) == len(steps):
                info = dict(exact_match=prediction.output_bytes == self.target,
                            forced_submit=bool(batch[8]["forced_submits"]))
                start_examples.collect(self.env, self.env._wm.input_mode, self.question,
                    plan, info, [s[0] for s in steps], [s[1] for s in steps], [s[2] for s in steps])

    def read(self, wm, tests, q):
        raw, self.answer_at = question_stream(q)
        self.target = raw[self.answer_at:]
        self.question, self.complete = q, True
        start_good, start_total = self.good, self.total + self.empty
        first = len(self.rounds)
        wm.reset_memory()
        if not tests.read_text(wm, raw, answer_at=self.answer_at, final_prompt=True):
            raise RuntimeError("Reading requires an active training policy")
        if len(self.rounds) == first:
            raise RuntimeError("Question finished without a prediction")
        good, total = self.good - start_good, self.total + self.empty - start_total
        self.new += int(self.env._db.record_attempt(q["id"], self.complete, byte_score=(good, total)))
        self.attempts += 1
        self.perfect += int(self.complete)
        self.outcomes[self.complete].append(first)
        kind = q.get("q_type") or "other"
        self.by_type[kind][0] += 1
        self.by_type[kind][1] += int(self.complete)
        self.byte_types[kind][0] += good
        self.byte_types[kind][1] += total

    def result(self):
        n = len(self.rounds)
        errors = [abs(a-b) for a,b in zip(self.forecasts, self.earned)]
        corr = pearson(self.forecasts, self.earned)
        head = dict(n_correct=self.perfect, n_wrong=self.attempts-self.perfect,
                    n_first_correct=self.new, exact_matches=self.perfect,
                    output_chars=self.total, extra_chars=self.total-self.good,
                    correct_output_chars=self.good, empty_submits=self.empty,
                    step_reward_mae=fmean(errors), nonterminal_reward_mae=None,
                    reward_corr_defined=corr is not None, alignment_by_outcome={},
                    head_correlations=correlations(self.conf,self.nov,self.values,self.forecasts,self.earned),
                    reading_stats=dict(reading=True, prediction_stops=n, submitted_bytes=self.total,
                                       correct_bytes=self.good, question_type_bytes=dict(self.byte_types)))
        for success, indices in self.outcomes.items():
            for key, values in (("conf", self.conf), ("nov", self.nov), ("rew", self.forecasts)):
                head[key + ("_correct" if success else "_wrong")] = (
                    fmean(values[i] for i in indices) if indices else None)
        for key in ("forced_submits", "n_transitions"):
            head[key] = sum(row[key] for row in self.rounds)
        for key in ("conf_mse", "nov_mse", "conf_context_mse", "nov_context_mse",
                    "novelty_skill_shadow", "mean_familiarity", "nov_mae", "nov_target_mean"):
            head[key] = fmean(row[key] for row in self.rounds)
        behavior = {key: fmean(row[key] for row in self.behaviors) for key in self.behaviors[0]}
        behavior.update(unique_outputs=len(self.outputs - {""}), empty_rate=self.empty/n)
        return ([], self.good/max(self.total + self.empty, 1), self.controls, self.combos, [], None,
                fmean(errors), corr or 0., head, dict(self.by_type), [], behavior)


def read_questions(wm, env, tests, batch_size):
    env._ensure_db()
    observer = ReadingBatch(env)
    tests.observer = observer
    try:
        for _ in range(batch_size):
            for _ in range(env.max_rounds):
                q = env._db.sample_question()
                if q is None:
                    raise RuntimeError("No active questions to read")
                observer.read(wm, tests, q)
            _maybe_save_db(env._db)
        return observer.result()
    finally:
        tests.observer = None
