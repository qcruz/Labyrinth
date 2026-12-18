"""Run with python3 -m experiments.action_conditioned_heads from the repository root.

Read a checkpoint and question pool once. Score each successive batch before
training the copied scalar heads on it. The behavior policy remains frozen.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch import nn

from scripts import train_incremental as ti
from src.data_generators.textprod_db import TextProdDB
from src.environments.text_production import TextProductionEnv
from src.tools.text_gen import TextGenTool
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class ConditionalHeads(nn.Module):
    """Keep the checkpoint context paths. Initialize action effects to zero."""

    def __init__(self, an, wm, mode):
        super().__init__()
        self.context = nn.ModuleList(copy.deepcopy([an.confidence_head, an.novelty_head]))
        self.mode = mode
        self.register_buffer("ids", torch.tensor(sorted(wm._control_token_ids.values())))
        width = len(self.ids) + wm.activated_num_signals() - 1
        self.offset = nn.Parameter(torch.zeros(width, 2), requires_grad=mode != "context")

    def forward(self, context, options):
        # Either one selected action per row or a full candidate axis at inference.
        logits = torch.cat([head[:-1](context) for head in self.context], dim=-1)
        if options.ndim == context.ndim + 1:
            logits = logits.unsqueeze(-2)
        identity = (options[..., -2:-1] == self.ids).to(options.dtype)
        features = torch.cat((options[..., :-2], options[..., -1:]), dim=-1).tanh()
        if self.mode == "identity":
            features = torch.zeros_like(features)
        return (logits + torch.cat((identity, features), dim=-1) @ self.offset).sigmoid()

    def optimizer(self, state):
        opt = torch.optim.Adam(self.context.parameters(), lr=1e-3)
        # The comparison starts every action path from zero. Keep only the
        # shared context optimizer moments from an integrated checkpoint.
        group = state["param_groups"][0]
        opt.load_state_dict(copy.deepcopy(dict(param_groups=[group], state={
            k: v for k, v in state["state"].items() if k in group["params"]
        })))
        if self.offset.requires_grad:
            opt.add_param_group({"params": [self.offset]})
        return opt

    def update(self, opt, ctx, selected, targets):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            errors = (self(ctx, selected) - targets).square().mean(0)
            (0.5 * errors[0] + 0.3 * errors[1]).backward()
            nn.utils.clip_grad_norm_(self.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()


def compare(an, wm, state, panels):
    models = [ConditionalHeads(an, wm, mode) for mode in ("context", "identity", "both")]
    optimizers = [model.optimizer(state) for model in models]
    totals = torch.zeros(len(models), 3, dtype=torch.float64)
    decisions = 0
    for index, (ctx, selected, targets) in enumerate(panels):
        if index:
            decisions += len(ctx)
        print(f"Batch {index + 1}, {len(ctx)} decisions", flush=True)
        for j, (model, opt) in enumerate(zip(models, optimizers)):
            with torch.no_grad():
                pred = model(ctx, selected)
                errors = (pred - targets).square().mean(0)
                accuracy = ((pred[:, 0] > .5) == (targets[:, 0] > .5)).float().mean()
                if index:
                    totals[j] += len(ctx) * torch.cat((errors, accuracy.view(1))).double()
                print(f"{model.mode:9} confidence MSE {errors[0]:.7f} "
                      f"direction {accuracy:.2%} novelty MSE {errors[1]:.7f}", flush=True)
            model.update(opt, ctx, selected, targets)
    if decisions:
        print(f"After initialization, {decisions} decisions")
        for model, (conf, nov, acc) in zip(models, totals / decisions):
            print(f"{model.mode:9} confidence MSE {conf:.7f} "
                  f"direction {acc:.2%} novelty MSE {nov:.7f}")


def selected_data(steps, samples):
    assert len(steps) == len(samples)
    return (torch.stack([s[0] for s in samples]),
            torch.stack([s[1] for s in samples]),
            torch.tensor([[s[3], s[2]] for s in samples]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=ti.CKPT_PATH)
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(713)
    random.seed(713)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck["head_target"] != ti.HEAD_TARGET:
        raise ValueError("Incompatible transition targets")
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ck["wm_state"])
    an = ti.build_an(wm)
    state = dict(ck["an_state"])
    if "transition_offset" not in state:
        state.update(transition_offset=an.transition_offset.detach(), transition_ids=an.transition_ids)
    an.load_state_dict(state)
    generator = TextGenTool()
    generator.load_state_dict(ck["textgen_state"])
    env = TextProductionEnv()
    env.set_tools(wm, textgen=generator, an=an, teach_controls=False)
    env._enabled_controls = set(ti.ENABLED_CONTROLS)

    class ReplayDB(TextProdDB):
        def save(self):
            pass

        def flush(self):
            pass

    env._db = ReplayDB()
    env._db.questions = json.loads(Path(env._db.db_path).read_text())["questions"]
    print(f"Checkpoint epoch {ck['epoch']}", flush=True)

    def panels():
        for _ in range(args.batches):
            data = ti.collect_episodes(wm, an, env, batch_size=8)
            yield selected_data(data[0], data[10])

    compare(an, wm, ck["head_opt_state"], panels())


if __name__ == "__main__":
    main()
