"""Offline sibling comparisons on a trusted desktop checkpoint. No trainer lifecycle calls."""
import argparse
import gc
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from scripts import train_incremental as trainer
from scripts.sandbox_eval import SandboxLearner, probe, probe_questions, compare, panel_id
from scripts.train_focused import collect_episodes, ppo_update
from src.environments.text_production import TextProductionEnv
from src.world_model import TokenGraphWorldModel


class Guided(TextProductionEnv):
    """Sample from a separate panel in memory, with no DB or scorer writes."""
    def __init__(self, questions):
        super().__init__(max_rounds=64)
        self.max_steps = 64
        self.questions = questions
        self._db = self

    def sample_question(self, **kwargs):
        return random.choice(self.questions)

    def record_attempt(self, *args):
        return False

    def _on_done(self, info):
        self._db = None
        super()._on_done(info)


def guided(model, wm, scorer, textgen, pool):
    env = Guided(pool)
    env.set_tools(wm, textgen=textgen, an=model, teach_controls=False)
    env._enabled_controls = trainer.ENABLED_CONTROLS
    env._scoring_an = scorer
    learner = SandboxLearner(model)
    with torch.no_grad():
        batch = collect_episodes(wm, model, env, batch_size=1)
    steps = batch[0]
    if len(steps)!=64:
        raise RuntimeError("Incomplete guided segment")
    ppo_update(model,steps,learner.optimizer,entropy_coeff=.02,
               head_optimizer=learner.heads,head_train_samples=batch[10],value_batch=())


def run(path, mode, seed, questions, pool, blocks=4):
    random.seed(seed)
    torch.manual_seed(seed)
    state = torch.load(path,map_location="cpu",weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(state["wm_state"])
    model, scorer = trainer.build_an(wm), trainer.build_an(wm)
    model.load_state_dict(state["an_state"])
    scorer.load_state_dict(state["scoring_an_state"])
    model.eval()
    scorer.eval()
    textgen = trainer.TextGenTool()
    if state.get("textgen_state"):
        textgen.load_state_dict(state["textgen_state"])
    epoch = state["epoch"]
    del state
    def check():
        result = probe(wm,model,textgen,trainer.ENABLED_CONTROLS,questions,scorer)
        if len(result)!=len(questions):
            raise RuntimeError("Incomplete matched panel")
        return result
    before = check()
    history, summaries, errors, common = {}, [], [], []
    with TemporaryDirectory() as folder:
        for index in range(blocks):
            # Only consecutive sandbox actions may share a pending target queue.
            if mode=="mixed":
                random.seed(seed+1000+index)
                torch.manual_seed(seed+1000+index)
                guided(model,wm,scorer,textgen,pool)
            random.seed(seed+index)
            torch.manual_seed(seed+index)
            n = 256 if mode=="mixed" else 320
            learner = SandboxLearner(model)
            if mode=="continuous":
                learner.state = history
            trace = []
            stats = trainer.run_sandbox_observation(wm,model,scorer,textgen,epoch,n,False,
                                                     learner,trace,trial_dir=folder)
            if stats["actions"]!=n or stats["timed_out"] or stats["updates"]!=n//64:
                raise RuntimeError("Incomplete trial")
            samples = [abs(t-p) for t,p,_ in learner.metrics.get("results",[])]
            errors.extend(samples)
            common.extend(samples[-(n-255):])
            summaries.append(dict(actions=n,targets=len(samples),
                forced=stats["forced_submissions"],reward_mae=stats["net_reward_mae"],
                reward=stats["generated_per_action"]))
            del learner, trace
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Nonfinite trial")
    after = check()
    diff = compare(before,after)
    return dict(mode=mode,epoch=epoch,seed=seed,panel=panel_id(questions),
                guided_actions=64*blocks if mode=="mixed" else 0,
                targets=len(errors),value_mae=sum(errors)/len(errors),
                within_block_mae=sum(common)/len(common),blocks=summaries,
                **{k:diff[k] for k in ("n","pre","post","gained","lost","delta_pp")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path,help="Trusted, immutable checkpoint copy")
    ap.add_argument("--seed",type=int,default=106)
    ap.add_argument("--mode",choices=["reset","continuous","mixed","all"],default="all")
    args = ap.parse_args()
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1]/"data/textprod_db.json"
    panel = probe_questions(path,rng=random.Random(args.seed))
    excluded = {q["id"] for q in panel}
    pool = [q for q in json.loads(path.read_text())["questions"]
            if q["id"] not in excluded and not q.get("retired") and q.get("answer")]
    modes = ["reset","continuous","mixed"] if args.mode=="all" else [args.mode]
    for mode in modes:
        result = run(args.checkpoint,mode,args.seed,panel,pool)
        print(json.dumps(result),flush=True)
        gc.collect()


if __name__=="__main__":
    main()
