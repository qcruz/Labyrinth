"""Frozen TextProd visual check. Run from the project root with python3 -m scripts.review_image_questions."""
from collections import defaultdict
import json
import random
import torch
from scripts.sandbox_eval import probe
from scripts.train_incremental import CKPT_PATH, ENABLED_CONTROLS, build_an
from src.tools.text_gen import TextGenTool
from src.world_model import TokenGraphWorldModel


def mismatch(questions, modality="image"):
    groups = defaultdict(list)
    for q in questions:
        groups[q["q_type"]].append(q)
    alt = {}
    for group in groups.values():
        ordered = sorted(group, key=lambda q: (q["answer"], q["id"]))
        for q, other in zip(ordered, ordered[5:] + ordered[:5]):
            assert q["answer"] != other["answer"]
            alt[q["id"]] = other[modality]
    return [dict(q,**{modality:alt[q["id"]]}) for q in questions]


@torch.no_grad()
def review(modality="image"):
    with open(f"data/benchmarks/{modality}_v1.json") as f:
        panel = json.load(f)["questions"]
    c = torch.load(CKPT_PATH, weights_only=False, map_location="cpu")
    wm = TokenGraphWorldModel()
    wm.load_state_dict(c["wm_state"])
    an, scorer = build_an(wm), build_an(wm)
    an.load_state_dict(c["an_state"])
    scorer.load_state_dict(c["scoring_an_state"])
    textgen = TextGenTool()
    if c.get("textgen_state"):
        textgen.load_state_dict(c["textgen_state"])
    print("Checkpoint", c["epoch"], wm.input_mode, flush=True)
    def evaluate(rows):
        torch.manual_seed(91)
        random.seed(91)
        result = probe(wm, an, textgen, ENABLED_CONTROLS, rows, scorer)
        assert len(result) == len(rows)
        return result
    correct, swapped = evaluate(panel), evaluate(mismatch(panel,modality))
    blank = evaluate([dict(q, **{modality:[0]*len(q[modality])}) for q in panel])
    print("Task, N, exact labels, swapped exact, blank exact")
    for task in sorted({q["q_type"] for q in panel}) + ["all"]:
        ids = [q["id"] for q in panel if task in ("all",q["q_type"])]
        print(task,len(ids),*(sum(r[i][3] for i in ids) for r in (correct,swapped,blank)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=("image","audio"), default="image")
    review(parser.parse_args().modality)
