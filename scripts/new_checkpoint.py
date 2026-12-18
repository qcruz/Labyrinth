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
from scripts.value_rate import TARGET as VALUE_TARGET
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


def new_state(byte_shutter=False, direct_pack=False):
    wm = TokenGraphWorldModel()
    if direct_pack:
        wm.input_mode = "direct_v1"
    seeded = 0
    if byte_shutter or direct_pack:
        wm.enable_shutter()
        from src.tools.web_encoder import seed
        seeded = seed(wm)
    an, scorer = build_an(wm), build_an(wm)
    policy, scoring, heads = build_optimizers(an, scorer)
    generator = TextGenTool()
    generator.build_vocab_from_wm(wm)
    generator._init_model()
    return dict(epoch=0, web_seed_bytes=seeded, value_target=VALUE_TARGET, value_rate_state={}, wm_state=wm.state_dict(), an_state=an.state_dict(),
                scoring_an_state=scorer.state_dict(), opt_state=policy.state_dict(),
                scoring_opt_state=scoring.state_dict(), head_opt_state=heads.state_dict(),
                head_target=HEAD_TARGET, textgen_state=generator.state_dict(),
                domain_levels={}, episode_counts={}, running_avgs={}, rotate_idx=0,
                overall_accuracy=0.0)


def install(restore=None, *, byte_shutter=False, direct_pack=False):
    with exclusive_run(MODEL.parent / ".auto_train.lock"), exclusive_run(MODEL.parent / ".trainer.lock"):
        _install(restore, byte_shutter=byte_shutter, direct_pack=direct_pack)


def _install(restore=None, *, byte_shutter=False, direct_pack=False):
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
                torch.save(new_state(byte_shutter=byte_shutter, direct_pack=direct_pack), dest)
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
            assert state["wm_state"]["input_mode"] == ("direct_v1" if direct_pack else "bands")
            assert state["epoch"] == 0
            assert bool(state["wm_state"]["vocab"]) == bool(state["web_seed_bytes"])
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
        print(f"Checkpoint epoch {state['epoch']} ready. Previous run archived in {backup}")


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
    elif sys.argv[1:] == ["--direct-pack"]:
        install(direct_pack=True)
    elif sys.argv[1:] == ["--byte-shutter"]:
        install(byte_shutter=True)
    elif len(sys.argv) == 1:
        install()
    else:
        raise ValueError("Unexpected arguments")
