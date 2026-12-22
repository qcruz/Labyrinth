"""Archive the active run and install a verified epoch-zero checkpoint."""
from datetime import datetime
from pathlib import Path
import filecmp
import os
import shutil
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.run_io import check_model_space, check_space, exclusive_run
from scripts.train_incremental import CKPT_PATH, HISTORY_PATH, HEAD_TARGET, build_optimizers
from scripts.train_focused import build_an
from src.world_model.byte_test import ByteTests, VALUE_TARGET
from scripts.checkpoint_storage import compact, dashboard_link
from src.tools.text_gen import TextGenTool
from src.world_model.token_graph_world_model import TokenGraphWorldModel

MODEL = Path(CKPT_PATH)
HISTORY = Path(HISTORY_PATH)
LOGS = [Path("logs", name) for name in ("sandbox_live.jsonl", "sandbox_comparisons.jsonl", "auto_train.log")]
FILES = [MODEL, HISTORY, *LOGS, Path("data/sandbox_snapshots/index.json")]


def archive():
    MODEL.parent.mkdir(exist_ok=True)
    check_space(MODEL.parent, sum(p.stat().st_size for p in FILES if p.is_file()))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = MODEL.parent / "archives" / stamp
    folder.mkdir(parents=True)
    for src in FILES:
        if src.is_file():
            dst = folder / src
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(src, dst)
            if not filecmp.cmp(src, dst, shallow=False):
                raise RuntimeError(f"Backup verification failed for {src}")
    if (folder / MODEL).exists():
        state = torch.load(folder / MODEL, weights_only=False, map_location="cpu")
        name = f"saved_ep{state['epoch']}_{stamp}.pt"
        # Keep the model discoverable in the dashboard's Restore menu.
        try:
            dashboard_link(MODEL.parent / name, folder / MODEL)
        except OSError:
            # Filesystems without symlink support still get a restore entry.
            check_space(MODEL.parent, (folder / MODEL).stat().st_size)
            shutil.copy2(folder / MODEL, MODEL.parent / name)
        else:
            compact(MODEL.parent, apply=True)
        print(f"Verified {name}", flush=True)
    return folder


def new_state(byte_shutter=False, direct_pack=False, *, feed_sources=None):
    from scripts.feed_world_model import apply_sources, SOURCES
    from src.world_model.capacity import budgets
    from src.utils.run_io import read_json_retry
    path = ROOT / 'dashboard/config.json'
    config = read_json_retry(path) if path.exists() else {}
    if feed_sources is None:
        feed_sources = config.get('wm_feed_sources', {k: True for k in SOURCES - {'web_pages'}})
    selected = {name for name, enabled in feed_sources.items() if enabled}
    wm = TokenGraphWorldModel()
    wm.node_limit, wm.edge_limit = budgets(config)
    if direct_pack:
        wm.input_mode = "encoded_v1"
        wm.round_tests = True
        wm.sparse_reward = True
    if byte_shutter or direct_pack:
        wm.enable_shutter()
    else:
        selected.discard('web_pages')
    counts, seeded = apply_sources(wm, selected, ROOT)
    an, scorer = build_an(wm), build_an(wm)
    tests = ByteTests(rounds=wm.round_tests, sparse=wm.sparse_reward)
    tests.bind(an)
    policy, scoring, heads = build_optimizers(an, scorer)
    generator = TextGenTool()
    generator.build_vocab_from_wm(wm)
    generator._init_model()
    return dict(epoch=0, continual={"exact_only": True}, web_seed_bytes=seeded, initial_feed=dict(counts=counts, nodes=len(wm.vocab),
                edges=len(wm._edges) + wm.split_count, archived_web=bool(seeded and 'web_archive' in selected)),
                value_target=tests.target, byte_self_test=tests.state_dict(), wm_state=wm.state_dict(), an_state=an.state_dict(),
                scoring_an_state=scorer.state_dict(), opt_state=policy.state_dict(),
                scoring_opt_state=scoring.state_dict(), head_opt_state=heads.state_dict(),
                head_target=HEAD_TARGET, textgen_state=generator.state_dict(),
                domain_levels={}, episode_counts={}, running_avgs={}, rotate_idx=0,
                overall_accuracy=0.0)


def install(restore=None, *, byte_shutter=False, direct_pack=False, pretrain=False):
    with exclusive_run(MODEL.parent / ".auto_train.lock"), exclusive_run(MODEL.parent / ".trainer.lock"):
        _install(restore, byte_shutter=byte_shutter, direct_pack=direct_pack, pretrain=pretrain)


def _install(restore=None, *, byte_shutter=False, direct_pack=False, pretrain=False):
    MODEL.parent.mkdir(exist_ok=True)
    if restore:
        check_space(MODEL.parent, sum((restore / p).stat().st_size for p in FILES
                                      if (restore / p).is_file()))
    else:
        check_model_space(MODEL)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        stage = Path(tmp)
        targets = []
        for path in FILES:
            dest = stage / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if restore:
                if not (restore / path).is_file():
                    continue
                shutil.copy2(restore / path, dest)
            elif path == MODEL:
                initial = new_state(byte_shutter=byte_shutter, direct_pack=direct_pack)
                if pretrain:
                    from scripts.start_examples import initialize
                    initialize(initial)
                torch.save(initial, dest)
                del initial
            elif path == HISTORY:
                dest.write_text("[]")
            elif not path.exists():
                continue
            elif path in LOGS:
                dest.write_text("")
            else:
                dest.write_text("[]")
            targets.append(path)
        state = torch.load(stage / MODEL, weights_only=False, map_location="cpu")
        if not restore:
            assert state["wm_state"]["input_mode"] == ("encoded_v1" if direct_pack else "bands")
            assert state["epoch"] == 0
            assert bool(state["wm_state"]["vocab"]) == bool(state["initial_feed"]["counts"])
            assert not any(state[k]["state"] for k in ("opt_state", "head_opt_state", "scoring_opt_state"))
        backup = archive()
        written = []
        try:
            for path in targets:
                path.parent.mkdir(exist_ok=True, parents=True)
                os.replace(stage / path, path)
                written.append(path)
        except Exception:
            for path in reversed(written):
                if (backup / path).exists():
                    shutil.copy2(backup / path, path)
                else:
                    path.unlink()
            raise
        summary = state.get("pretraining")
        note = f" Pretrained on {summary['prompts']} examples." if pretrain and summary else ""
        if not restore:
            feed = state["initial_feed"]
            note += f" Fed {sum(feed['counts'].values()):,} sequences from {len(feed['counts'])} sources. Starting graph has {feed['nodes']:,} nodes and {feed['edges']:,} edges."
        print(f"Checkpoint epoch {state['epoch']} ready.{note} Previous run archived in {backup}")


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:] == ["--archive-only"]:
        archive()
    elif len(sys.argv) == 3 and sys.argv[1] == "--restore":
        import re
        match = re.fullmatch(r"saved_ep\d+_(\d{8}_\d{6}_\d{6})\.pt", sys.argv[2])
        if not match:
            raise ValueError("Invalid archive name")
        install(MODEL.parent / "archives" / match[1])
    elif sys.argv[1:] == ["--direct-pack", "--pretrain"]:
        install(direct_pack=True,pretrain=True)
    elif sys.argv[1:] == ["--direct-pack"]:
        install(direct_pack=True)
    elif sys.argv[1:] == ["--byte-shutter"]:
        install(byte_shutter=True)
    elif len(sys.argv) == 1:
        install()
    else:
        raise ValueError("Unexpected arguments")
