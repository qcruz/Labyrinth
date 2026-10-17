"""
Save/load checkpoints for WM + AN pairs.

Bundles world model state, action network weights, optimizer state,
and training metadata into a single file for multi-session training.

Supports both legacy ActionNetwork and TransformerActionNetwork.
"""

import os
import torch

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork


def save_checkpoint(
    path: str,
    wm: TokenGraphWorldModel,
    an: TransformerActionNetwork,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict | None = None,
    textgen=None,
) -> None:
    """Save WM + AN (+ optional TextGen) checkpoint to disk."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    ckpt = {
        "world_model": wm.state_dict(),
        "action_net": an.state_dict(),
        "an_config": {
            "num_actions": an.num_actions,
            "hidden_size": an.d_model,
            "num_signals": an._num_signals,
            "context_size": an._context_size,
            "input_size": sum(an.component_splits) if an.component_splits else None,
            "component_splits": an.component_splits,
        },
        "wm_config": {
            "node_dim": wm.node_dim,
            "max_window_nodes": wm.max_window_nodes,
        },
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if metadata is not None:
        ckpt["metadata"] = metadata
    if textgen is not None and hasattr(textgen, 'state_dict'):
        ckpt["textgen"] = textgen.state_dict()
    torch.save(ckpt, path)


def load_checkpoint(
    path: str,
    wm: TokenGraphWorldModel | None = None,
    an: TransformerActionNetwork | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """
    Load checkpoint from disk.

    If wm/an/optimizer are provided, their state is restored in-place.
    If not provided, new instances are created from saved config.

    Returns dict with 'wm', 'an', 'optimizer_state', 'metadata'.
    """
    ckpt = torch.load(path, weights_only=False, map_location="cpu")

    # Restore or create WM
    if wm is None:
        cfg = ckpt["wm_config"]
        wm = TokenGraphWorldModel(
            node_dim=cfg["node_dim"],
            max_window_nodes=cfg["max_window_nodes"],
        )
    wm.load_state_dict(ckpt["world_model"])

    # Restore or create AN
    if an is None:
        cfg = ckpt["an_config"]
        an = TransformerActionNetwork(
            input_size=cfg.get("input_size") or 114,
            num_actions=cfg["num_actions"],
            hidden_size=cfg["hidden_size"],
            context_size=cfg.get("context_size"),
            num_signals=cfg.get("num_signals", 9),
            component_splits=cfg.get("component_splits"),
        )
    an.load_state_dict(ckpt["action_net"])

    # Restore optimizer if provided and saved
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    # Restore TextGen if saved
    textgen = None
    if "textgen" in ckpt:
        from src.tools.text_gen import TextGenTool
        tg_cfg = ckpt["textgen"].get("config", {})
        textgen = TextGenTool(
            embed_dim=tg_cfg.get("embed_dim", 128),
            hidden_dim=tg_cfg.get("hidden_dim", 256),
            num_layers=tg_cfg.get("num_layers", 2),
        )
        textgen.load_state_dict(ckpt["textgen"])

    return {
        "wm": wm,
        "an": an,
        "textgen": textgen,
        "optimizer_state": ckpt.get("optimizer"),
        "metadata": ckpt.get("metadata", {}),
    }
